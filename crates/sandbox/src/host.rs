//! The safe wrapper the application actually uses.
//!
//! [`SandboxedPlugin`] hides every failure mode behind one rule: `process`
//! never panics, never blocks forever, and never hands the engine a buffer it
//! cannot trust. When the plugin misbehaves the host writes silence, bumps a
//! fault counter, and tries again on the next block.
//!
//! # The in-process fallback
//!
//! [`SandboxedPlugin::new`] prefers a real child process. If the worker cannot
//! be started — no worker binary, re-exec disabled, a platform without
//! `fork` — it falls back to running the plugin on the audio thread inside a
//! `catch_unwind`. That is **weaker isolation**: it survives a panic but not an
//! abort, a segfault, or a hang. The flag is reported honestly through
//! [`SandboxedPlugin::is_isolated`] (and [`SandboxedPlugin::mode`]), and the
//! fallback only happens when the plugin is present in the registry installed
//! with [`crate::worker::set_worker_registry`].
//!
//! A panicking in-process plugin is recreated from its factory, up to the same
//! restart budget as a child process. Once the budget is spent the instance is
//! poisoned: it keeps returning silence instead of re-entering code that has
//! already proven it can panic.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::Arc;

use fs_plugin_api::{AudioBuffer, Plugin, ProcessContext, Processor, MAX_BLOCK};

use crate::ipc::MAX_FRAMES;
use crate::worker::{worker_registry, SandboxError, Worker, WorkerConfig};

/// Where a [`SandboxedPlugin`] is executing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Mode {
    /// A child process; a crash or hang costs a block, not the session.
    Isolated,
    /// The audio thread, guarded by `catch_unwind` only.
    InProcess,
    /// Was isolated, lost its child too many times, now permanently silent.
    Poisoned,
}

impl Mode {
    /// Short label for logs and the plugin inspector.
    pub fn label(self) -> &'static str {
        match self {
            Mode::Isolated => "isolated",
            Mode::InProcess => "in-process",
            Mode::Poisoned => "poisoned",
        }
    }
}

enum Backend {
    Sandboxed(Worker),
    InProcess {
        plugin: Arc<dyn Plugin>,
        processor: Box<dyn Processor>,
        poisoned: bool,
    },
}

/// A plugin instance that cannot take the session down.
pub struct SandboxedPlugin {
    id: String,
    backend: Backend,
    sample_rate: f32,
    block: usize,
    faults: u32,
    restarts: u32,
    max_restarts: u32,
}

impl SandboxedPlugin {
    /// Builds a plugin instance, preferring a sandboxed child process.
    ///
    /// Uses [`WorkerConfig::new`] defaults: 250 ms per exchange, three
    /// restarts.
    pub fn new(plugin_id: &str, sample_rate: f32, block: usize) -> Result<Self, SandboxError> {
        Self::with_config(WorkerConfig::new(plugin_id, sample_rate, block))
    }

    /// Builds a plugin instance with an explicit worker configuration.
    ///
    /// The sandboxed path is tried first. On failure the registry installed
    /// with [`crate::worker::set_worker_registry`] is consulted; if the plugin
    /// is there it runs in-process, otherwise the original error is returned so
    /// the caller learns why the plugin is unavailable.
    pub fn with_config(config: WorkerConfig) -> Result<Self, SandboxError> {
        let id = config.plugin_id.clone();
        let sample_rate = config.sample_rate;
        let block = config.clamped_block();
        let max_restarts = config.max_restarts;

        match Worker::spawn(&config) {
            Ok(worker) => Ok(Self {
                id,
                backend: Backend::Sandboxed(worker),
                sample_rate,
                block,
                faults: 0,
                restarts: 0,
                max_restarts,
            }),
            Err(err) => {
                let Some(plugin) = worker_registry().and_then(|r| r.find(&id)) else {
                    return Err(match err.downcast::<SandboxError>() {
                        Ok(e) => e,
                        Err(other) => SandboxError::Spawn(other.to_string()),
                    });
                };
                let mut processor = plugin.create();
                processor.prepare(sample_rate, block);
                Ok(Self {
                    id,
                    backend: Backend::InProcess {
                        plugin,
                        processor,
                        poisoned: false,
                    },
                    sample_rate,
                    block,
                    faults: 0,
                    restarts: 0,
                    max_restarts,
                })
            }
        }
    }

    /// Adopts an already-spawned worker.
    ///
    /// Use this when the host manages the worker process itself (a dedicated
    /// worker binary, a pre-warmed pool, a remote transport). The plugin id and
    /// restart budget come from the worker's own configuration.
    pub fn from_worker(worker: Worker, sample_rate: f32, block: usize) -> Self {
        let config = worker.config().clone();
        let clamped = config.clamped_block().min(block.max(1));
        Self {
            id: config.plugin_id,
            backend: Backend::Sandboxed(worker),
            sample_rate,
            block: clamped,
            faults: 0,
            restarts: 0,
            max_restarts: config.max_restarts,
        }
    }

    /// Plugin id this instance was built for.
    pub fn plugin_id(&self) -> &str {
        &self.id
    }

    /// True when the plugin runs in its own address space.
    pub fn is_isolated(&self) -> bool {
        matches!(self.backend, Backend::Sandboxed(_))
    }

    /// Current execution mode.
    pub fn mode(&self) -> Mode {
        match &self.backend {
            Backend::Sandboxed(_) => Mode::Isolated,
            Backend::InProcess { poisoned, .. } if *poisoned => Mode::Poisoned,
            Backend::InProcess { .. } => Mode::InProcess,
        }
    }

    /// How many blocks were replaced with silence.
    pub fn faults(&self) -> u32 {
        self.faults
    }

    /// How many times the instance was recreated after a failure.
    pub fn restarts(&self) -> u32 {
        self.restarts
    }

    /// Sample rate the instance was prepared at.
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Maximum block size the instance was prepared for.
    pub fn block_size(&self) -> usize {
        self.block
    }

    /// Sets a parameter, ignoring failures.
    ///
    /// A parameter write that fails costs one fault, not the session.
    pub fn set_param(&mut self, id: u32, value: f32) {
        match &mut self.backend {
            Backend::Sandboxed(worker) => {
                if worker.set_param(id, value).is_err() {
                    self.faults = self.faults.saturating_add(1);
                }
            }
            Backend::InProcess {
                processor,
                poisoned,
                ..
            } => {
                if *poisoned {
                    return;
                }
                let ok = catch_unwind(AssertUnwindSafe(|| processor.set_param(id, value))).is_ok();
                if !ok {
                    self.faults = self.faults.saturating_add(1);
                    self.poison_or_restart();
                }
            }
        }
    }

    /// Renders one block in place.
    ///
    /// Never panics. On any plugin failure both channels are overwritten with
    /// silence and [`SandboxedPlugin::faults`] increases by one. Non-finite
    /// output is scrubbed to zero so a NaN cannot poison the mixer.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32]) {
        let n = left.len().min(right.len());
        let ok = match &mut self.backend {
            Backend::Sandboxed(worker) => worker.process(&mut left[..n], &mut right[..n]).is_ok(),
            Backend::InProcess {
                processor,
                poisoned,
                ..
            } => {
                if *poisoned {
                    false
                } else {
                    let sample_rate = self.sample_rate;
                    let frames = n;
                    let res = catch_unwind(AssertUnwindSafe(|| {
                        let ctx = ProcessContext {
                            sample_rate,
                            frames,
                            bpm: 120.0,
                            position_beats: -1.0,
                            playing: false,
                        };
                        let buffer = AudioBuffer {
                            left: &mut left[..],
                            right: &mut right[..],
                        };
                        processor.process(buffer, &ctx);
                    }));
                    res.is_ok()
                }
            }
        };

        if ok {
            scrub(&mut left[..n]);
            scrub(&mut right[..n]);
        } else {
            self.faults = self.faults.saturating_add(1);
            left[..n].fill(0.0);
            right[..n].fill(0.0);
            if matches!(&self.backend, Backend::InProcess { .. }) {
                self.poison_or_restart();
            }
        }
    }

    /// Recreates a panicked in-process processor, or poisons it for good.
    fn poison_or_restart(&mut self) {
        self.restarts = self.restarts.saturating_add(1);
        let sample_rate = self.sample_rate;
        let block = self.block;
        if let Backend::InProcess {
            plugin,
            processor,
            poisoned,
        } = &mut self.backend
        {
            if self.restarts > self.max_restarts {
                *poisoned = true;
                return;
            }
            let mut fresh = plugin.create();
            fresh.prepare(sample_rate, block);
            *processor = fresh;
            *poisoned = false;
        }
    }

    /// Shuts the worker down cleanly, or drops the in-process instance.
    pub fn shutdown(self) {
        if let Backend::Sandboxed(worker) = self.backend {
            worker.shutdown();
        }
    }
}

impl std::fmt::Debug for SandboxedPlugin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SandboxedPlugin")
            .field("id", &self.id)
            .field("mode", &self.mode())
            .field("faults", &self.faults)
            .field("restarts", &self.restarts)
            .finish()
    }
}

fn scrub(buf: &mut [f32]) {
    for v in buf.iter_mut() {
        if !v.is_finite() {
            *v = 0.0;
        }
    }
}

/// Largest block [`SandboxedPlugin`] will hand to a plugin.
pub const MAX_SANDBOX_BLOCK: usize = if MAX_BLOCK < MAX_FRAMES {
    MAX_BLOCK
} else {
    MAX_FRAMES
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support;

    fn plugin(id: &str) -> SandboxedPlugin {
        test_support::install();
        let mut config = WorkerConfig::new(id, 48_000.0, 64);
        config.max_restarts = 3;
        SandboxedPlugin::with_config(config).expect("fallback plugin should load")
    }

    #[test]
    fn falls_back_in_process_when_worker_cannot_start() {
        let p = plugin("test.count");
        assert!(!p.is_isolated());
        assert_eq!(p.mode(), Mode::InProcess);
        assert_eq!(p.mode().label(), "in-process");
        assert_eq!(p.plugin_id(), "test.count");
        assert_eq!(p.faults(), 0);
    }

    #[test]
    fn in_process_fallback_processes_audio() {
        let mut p = plugin("test.count");
        let mut l = vec![0.0f32; 32];
        let mut r = vec![0.0f32; 32];
        p.process(&mut l, &mut r);
        assert!(l.iter().all(|v| (*v - 1.0).abs() < 1e-6));
        assert_eq!(p.faults(), 0);
    }

    #[test]
    fn unknown_plugin_returns_error_without_panicking() {
        test_support::install();
        let res = SandboxedPlugin::new("test.does_not_exist", 48_000.0, 64);
        match res {
            Err(SandboxError::Spawn(_))
            | Err(SandboxError::Dead)
            | Err(SandboxError::Protocol(_))
            | Err(SandboxError::Timeout) => {}
            Err(other) => panic!("unexpected error: {other:?}"),
            Ok(_) => panic!("unknown plugin must not load"),
        }
    }

    #[test]
    fn crashing_plugin_increments_faults_and_keeps_running() {
        let mut p = plugin("test.crash");
        let mut faults_seen = 0u32;
        for block in 0..40 {
            let mut l = vec![0.25f32; 16];
            let mut r = vec![0.25f32; 16];
            p.process(&mut l, &mut r);
            if p.faults() > faults_seen {
                faults_seen = p.faults();
                assert!(
                    l.iter().all(|v| *v == 0.0),
                    "faulting block must be silent (block {block})"
                );
                assert!(r.iter().all(|v| *v == 0.0));
            }
        }
        assert!(p.faults() >= 1, "no faults recorded");
        assert_eq!(p.faults(), faults_seen);
        // The host is still alive and still answering.
        let mut l = vec![0.0f32; 8];
        let mut r = vec![0.0f32; 8];
        p.process(&mut l, &mut r);
        assert!(l.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn always_panicking_plugin_eventually_poisons() {
        let mut p = plugin("test.always_panic");
        for _ in 0..12 {
            let mut l = vec![1.0f32; 8];
            let mut r = vec![1.0f32; 8];
            p.process(&mut l, &mut r);
            assert!(l.iter().all(|v| *v == 0.0));
        }
        assert!(p.faults() >= 4);
        assert_eq!(p.mode(), Mode::Poisoned);
        // Poisoned instances short-circuit to silence without touching the plugin.
        let mut l = vec![1.0f32; 8];
        let mut r = vec![1.0f32; 8];
        p.process(&mut l, &mut r);
        assert!(l.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn non_finite_output_is_scrubbed() {
        let mut p = plugin("studio.ferrous.gain");
        // Gain's default is unity, so inject garbage directly.
        let mut l = vec![f32::NAN, f32::INFINITY, 1.0, f32::NEG_INFINITY];
        let mut r = vec![f32::NAN, 2.0, f32::INFINITY, 0.0];
        p.process(&mut l, &mut r);
        assert!(l.iter().all(|v| v.is_finite()));
        assert!(r.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn mismatched_channel_lengths_do_not_panic() {
        let mut p = plugin("test.count");
        let mut l = vec![0.0f32; 16];
        let mut r = vec![0.0f32; 4];
        p.process(&mut l, &mut r);
        assert_eq!(p.faults(), 0);
    }

    #[test]
    fn shutdown_is_clean_in_process() {
        let p = plugin("test.count");
        p.shutdown();
    }

    fn worker_args(id: &str) -> Vec<String> {
        vec![
            String::from(crate::worker::WORKER_FLAG),
            String::from(id),
            String::from(crate::worker::FD_FLAG),
            String::from("0"),
        ]
    }

    fn example_worker() -> Option<std::path::PathBuf> {
        let exe = std::env::current_exe().ok()?;
        // The test binary may live under `target/debug/deps` or a nested
        // build-script layout, so walk up looking for `examples/`.
        let mut dir = exe.parent()?;
        for _ in 0..8 {
            let candidate = dir.join("examples").join("sandbox_worker");
            if candidate.exists() {
                return Some(candidate);
            }
            dir = dir.parent()?;
        }
        None
    }

    #[test]
    fn real_child_crash_is_contained() {
        let Some(program) = example_worker() else {
            // `cargo test` builds examples; if this crate is built with
            // `--no-default-targets` the end-to-end check is simply skipped.
            eprintln!("example worker not built, skipping end-to-end sandbox test");
            return;
        };
        let mut config = WorkerConfig::new("test.worker.crash", 48_000.0, 64);
        config.max_restarts = 3;
        config.timeout_ms = 2_000;
        let args = worker_args("test.worker.crash");
        let worker = Worker::spawn_with_command(&config, &program, &args)
            .expect("example worker should complete the handshake");
        let mut p = SandboxedPlugin::from_worker(worker, 48_000.0, 64);
        assert!(p.is_isolated());
        assert_eq!(p.plugin_id(), "test.worker.crash");

        let mut saw_silence = false;
        for _ in 0..30 {
            let mut l = vec![0.5f32; 64];
            let mut r = vec![0.5f32; 64];
            p.process(&mut l, &mut r);
            if l.iter().all(|v| *v == 0.0) {
                saw_silence = true;
            }
            assert!(l.iter().all(|v| v.is_finite()));
        }
        assert!(saw_silence, "a crashed block must be replaced with silence");
        assert_eq!(p.faults(), 3, "three crashes, three restarts");
        assert_eq!(p.restarts(), 0, "restarts live inside the worker");
    }

    #[test]
    fn real_child_stays_up_when_plugin_is_healthy() {
        let Some(program) = example_worker() else {
            eprintln!("example worker not built, skipping end-to-end sandbox test");
            return;
        };
        let mut config = WorkerConfig::new("studio.ferrous.gain", 48_000.0, 64);
        config.timeout_ms = 2_000;
        let args = worker_args("studio.ferrous.gain");
        let worker = Worker::spawn_with_command(&config, &program, &args)
            .expect("example worker should complete the handshake");
        let mut p = SandboxedPlugin::from_worker(worker, 48_000.0, 64);
        for _ in 0..20 {
            let mut l = vec![0.25f32; 32];
            let mut r = vec![0.25f32; 32];
            p.process(&mut l, &mut r);
        }
        assert_eq!(p.faults(), 0);
        assert!(p.is_isolated());
        p.shutdown();
    }
}
