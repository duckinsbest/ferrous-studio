//! Crash isolation for third-party plug-ins.
//!
//! # Why this exists
//!
//! A VST 3 plug-in is arbitrary native code. It runs in the host's address
//! space, it can `abort()`, it can dereference a null pointer, it can spin
//! forever inside `process` while the audio thread waits. No amount of `Result`
//! plumbing protects you from a `SIGSEGV` in someone else's DSP — the process
//! dies with it.
//!
//! The only real answer is a **process boundary**. This module defines the
//! protocol and the type surface for one, and ships a working in-process
//! fallback so the rest of the host can be written against a stable trait while
//! the sandbox is still being built.
//!
//! # What a real sandbox needs
//!
//! 1. **A child process per plug-in.** `fork`+`exec` a small host binary that
//!    dlopens the bundle and speaks the protocol below. Nothing else runs in it.
//! 2. **Shared memory for audio.** A named POSIX shm segment (`shm_open` +
//!    `mmap`) or a memfd, mapped into both processes. Copying audio through a
//!    pipe costs a syscall per block and jitters; a ring buffer in shared memory
//!    does not. The ring must be single-producer/single-consumer with
//!    acquire/release fences on the head and tail indices.
//! 3. **A watchdog for hangs.** The parent stamps a monotonic deadline before
//!    each `process` request. If the child has not published a completion flag
//!    by [`SandboxConfig::timeout_ms`], the parent `SIGKILL`s it. A blocking
//!    `wait` on a wedged plug-in is a dead audio engine.
//! 4. **A respawn policy.** After a kill, restart the child and restore state
//!    from the last `save_state` blob, up to [`SandboxConfig::max_restarts`]
//!    times; after that, mark the plug-in permanently failed and bypass it. The
//!    host keeps playing — one dead plug-in must never take the session with it.
//! 5. **Latency compensation.** A process round-trip costs at least one block.
//!    The host must either render ahead by a block or report the extra latency
//!    so the graph stays aligned.
//!
//! # The wire protocol (fixed header + `f32` payload)
//!
//! Everything lives in one shared mapping. There is no serialisation crate and
//! no allocation on either side; both processes compute the same offsets from
//! the same constants.
//!
//! ```text
//! offset  size  field
//! 0x00      8  magic       b"FSVBX\0\0\0"
//! 0x08      4  version     u32, currently 1
//! 0x0C      4  header_len  u32, = 64
//! 0x10      4  frames      u32, frames per block (fixed at attach time)
//! 0x14      4  channels    u32, currently 2
//! 0x18      8  seq         u64, bumped by the producer per block
//! 0x20      8  deadline_ns u64, absolute monotonic deadline for this block
//! 0x28      4  status      u32, 0=idle 1=busy 2=done 3=failed
//! 0x2C      4  reserved
//! 0x30      8  payload_off u64, byte offset of the audio payload
//! 0x38      8  payload_len u64, byte length of the audio payload
//! 0x40    ...  payload: `channels * frames` little-endian f32, channel-major
//! ```
//!
//! The payload is deinterleaved and channel-major: `[L0..Ln][R0..Rn]`, matching
//! what [`crate::com::AudioBusBuffers`] expects. `status` is the only field that
//! uses release/acquire ordering; the rest is written before the status bump and
//! read after it.
//!
//! The child owns `status` transitions `idle → busy → done|failed`. The parent
//! owns `seq` and `deadline_ns`. That split means neither side ever needs a lock.
//!
//! # Current status
//!
//! [`OutOfProcessBackend`] implements this type surface and returns
//! [`Vst3Error::Unsupported`] from `process`. It does **not** silently fall back
//! to in-process execution: a caller that asked for isolation and got none
//! without being told would be worse off than a caller that got an honest error.

use crate::com::Sample32;
use crate::host::{Vst3Error, Vst3Plugin};

/// Fixed size of the shared-memory header, in bytes.
pub const SANDBOX_HEADER_LEN: usize = 64;
/// Magic written at offset 0 of the shared mapping.
pub const SANDBOX_MAGIC: [u8; 8] = *b"FSVBX\0\0\0";
/// Protocol version. Bumped on any layout change.
pub const SANDBOX_VERSION: u32 = 1;
/// `status` value: the child is waiting for work.
pub const STATUS_IDLE: u32 = 0;
/// `status` value: the child is processing a block.
pub const STATUS_BUSY: u32 = 1;
/// `status` value: the child finished the block successfully.
pub const STATUS_DONE: u32 = 2;
/// `status` value: the child failed; the parent should respawn.
pub const STATUS_FAILED: u32 = 3;

/// How a plug-in should be isolated.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SandboxConfig {
    /// Run the plug-in in a child process instead of in-process.
    ///
    /// `false` selects [`InProcessBackend`], which is faster and has zero
    /// marshalling cost but shares the host's fate.
    pub isolate: bool,
    /// How long the watchdog waits for a block before killing the child.
    ///
    /// Budget it as a multiple of the block period: at 48 kHz and 256 frames a
    /// block is 5.3 ms, so 50 ms is roughly ten blocks of slack.
    pub timeout_ms: u32,
    /// How many times to respawn a crashed child before giving up on the
    /// plug-in entirely.
    pub max_restarts: u32,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        SandboxConfig {
            isolate: false,
            timeout_ms: 50,
            max_restarts: 3,
        }
    }
}

impl SandboxConfig {
    /// In-process execution: no isolation, no marshalling, no watchdog.
    pub fn in_process() -> Self {
        SandboxConfig {
            isolate: false,
            ..Default::default()
        }
    }

    /// Out-of-process execution with the given watchdog budget.
    pub fn isolated(timeout_ms: u32, max_restarts: u32) -> Self {
        SandboxConfig {
            isolate: true,
            timeout_ms,
            max_restarts,
        }
    }
}

/// The one thing the mixer needs from any plug-in: process a stereo block.
///
/// Implementations are free to run in-process, in a child process, or over a
/// network; the mixer cannot tell the difference and does not care.
pub trait PluginBackend {
    /// Processes `l` and `r` in place.
    ///
    /// Implementations must not panic and must leave the buffers untouched on
    /// error, so the mixer can keep rendering.
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) -> Result<(), Vst3Error>;

    /// `true` when this backend actually isolates crashes.
    fn is_isolated(&self) -> bool;

    /// The plug-in's reported latency, in samples.
    fn latency_samples(&self) -> u32 {
        0
    }

    /// The plug-in's reported tail, in samples.
    fn tail_samples(&self) -> u32 {
        0
    }
}

/// Runs the plug-in in this process, with no isolation at all.
///
/// This is the fallback every other backend degrades to when isolation is
/// unavailable. A crash in the plug-in takes the host down with it — that is the
/// whole trade-off, stated plainly.
pub struct InProcessBackend {
    plugin: Vst3Plugin,
    /// Transport position advanced by one block per `process` call.
    position_beats: f64,
    bpm: f64,
    block: usize,
}

impl InProcessBackend {
    /// Wraps an already-instantiated plug-in.
    pub fn new(plugin: Vst3Plugin) -> Self {
        let block = plugin.block_size();
        InProcessBackend {
            plugin,
            position_beats: 0.0,
            bpm: 120.0,
            block,
        }
    }

    /// The underlying plug-in, for parameter edits and state access.
    pub fn plugin(&self) -> &Vst3Plugin {
        &self.plugin
    }

    /// Mutable access to the underlying plug-in.
    pub fn plugin_mut(&mut self) -> &mut Vst3Plugin {
        &mut self.plugin
    }

    /// Sets the transport the plug-in will see on the next block.
    pub fn set_transport(&mut self, position_beats: f64, bpm: f64) {
        if position_beats.is_finite() {
            self.position_beats = position_beats;
        }
        if bpm.is_finite() && bpm > 0.0 {
            self.bpm = bpm;
        }
    }

    /// The maximum frames this backend will hand the plug-in per call.
    pub fn block_size(&self) -> usize {
        self.block
    }

    /// Rewinds the internal transport counter to zero.
    pub fn rewind(&mut self) {
        self.position_beats = 0.0;
    }
}

impl PluginBackend for InProcessBackend {
    fn process(&mut self, l: &mut [f32], r: &mut [f32]) -> Result<(), Vst3Error> {
        if l.len() != r.len() {
            return Err(Vst3Error::Unsupported(
                "left and right buffers must be the same length".into(),
            ));
        }
        if l.is_empty() {
            return Ok(());
        }
        self.plugin.process(l, r, self.position_beats, self.bpm);
        // Advance the transport by exactly one block of quarter notes.
        let secs = l.len() as f64 / self.plugin.sample_rate() as f64;
        self.position_beats += secs * (self.bpm / 60.0);
        Ok(())
    }

    fn is_isolated(&self) -> bool {
        false
    }

    fn latency_samples(&self) -> u32 {
        self.plugin.latency_samples()
    }

    fn tail_samples(&self) -> u32 {
        self.plugin.tail_samples()
    }
}

/// The out-of-process backend.
///
/// Constructing one succeeds; `process` returns [`Vst3Error::Unsupported`] until
/// the child-process side of the protocol described in the module header is
/// implemented. There is deliberately no silent fallback to
/// [`InProcessBackend`] — asking for isolation and quietly not getting it is
/// worse than a clear error.
pub struct OutOfProcessBackend {
    config: SandboxConfig,
    /// Byte length of the shared mapping the child would need.
    mapping_len: usize,
    /// Frames per block the protocol is sized for.
    frames: usize,
    /// Channel count; the protocol is stereo-only for now.
    channels: usize,
    /// Restarts performed so far, against `config.max_restarts`.
    restarts: u32,
}

impl OutOfProcessBackend {
    /// Prepares a sandbox for `frames`-frame stereo blocks.
    ///
    /// Computes the shared-mapping size so a caller can allocate and inspect it
    /// before wiring the child process up.
    pub fn new(config: SandboxConfig, frames: usize, channels: usize) -> Self {
        let frames = frames.max(1);
        let channels = channels.max(1);
        OutOfProcessBackend {
            config,
            mapping_len: SANDBOX_HEADER_LEN + frames * channels * std::mem::size_of::<Sample32>(),
            frames,
            channels,
            restarts: 0,
        }
    }

    /// The configuration this backend was built with.
    pub fn config(&self) -> SandboxConfig {
        self.config
    }

    /// Total byte length of the shared mapping, header included.
    pub fn mapping_len(&self) -> usize {
        self.mapping_len
    }

    /// Frames per block the protocol is sized for.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// Channels per block the protocol is sized for.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// Restarts performed so far.
    pub fn restarts(&self) -> u32 {
        self.restarts
    }

    /// Renders the header bytes for a fresh mapping.
    ///
    /// Useful for a test harness that wants to assert the layout without a real
    /// child process: the returned slice is exactly [`SANDBOX_HEADER_LEN`] bytes
    /// and matches the table in the module docs field for field.
    pub fn header_bytes(&self) -> [u8; SANDBOX_HEADER_LEN] {
        let mut h = [0u8; SANDBOX_HEADER_LEN];
        h[0x00..0x08].copy_from_slice(&SANDBOX_MAGIC);
        h[0x08..0x0C].copy_from_slice(&SANDBOX_VERSION.to_le_bytes());
        h[0x0C..0x10].copy_from_slice(&(SANDBOX_HEADER_LEN as u32).to_le_bytes());
        h[0x10..0x14].copy_from_slice(&(self.frames as u32).to_le_bytes());
        h[0x14..0x18].copy_from_slice(&(self.channels as u32).to_le_bytes());
        // seq (0x18), deadline_ns (0x20) start at zero.
        h[0x28..0x2C].copy_from_slice(&STATUS_IDLE.to_le_bytes());
        h[0x30..0x38].copy_from_slice(&(SANDBOX_HEADER_LEN as u64).to_le_bytes());
        let payload = (self.frames * self.channels * std::mem::size_of::<Sample32>()) as u64;
        h[0x38..0x40].copy_from_slice(&payload.to_le_bytes());
        h
    }
}

impl PluginBackend for OutOfProcessBackend {
    fn process(&mut self, _l: &mut [f32], _r: &mut [f32]) -> Result<(), Vst3Error> {
        // Honest refusal rather than a fake success or a silent in-process run.
        Err(Vst3Error::Unsupported(
            "out-of-process backend not yet wired".into(),
        ))
    }

    fn is_isolated(&self) -> bool {
        // It is *intended* to isolate; until it does, claiming so would be a lie
        // to the mixer, so this reports the truth about the current build.
        false
    }
}

impl std::fmt::Debug for OutOfProcessBackend {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OutOfProcessBackend")
            .field("config", &self.config)
            .field("mapping_len", &self.mapping_len)
            .field("frames", &self.frames)
            .field("channels", &self.channels)
            .finish()
    }
}

/// Picks a backend for `config`.
///
/// Returns the out-of-process backend whenever isolation is requested, even
/// though it cannot yet process: the caller learns the truth immediately rather
/// than at the first dropped block.
pub fn backend_for(config: SandboxConfig, plugin: Vst3Plugin) -> Box<dyn PluginBackend> {
    if config.isolate {
        Box::new(OutOfProcessBackend::new(config, plugin.block_size(), 2))
    } else {
        Box::new(InProcessBackend::new(plugin))
    }
}

/* ════════════════════════════════ tests ═════════════════════════════════ */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_process_process_returns_unsupported() {
        let mut backend = OutOfProcessBackend::new(SandboxConfig::isolated(50, 3), 256, 2);
        let mut l = vec![0.0f32; 256];
        let mut r = vec![0.0f32; 256];
        let err = backend
            .process(&mut l, &mut r)
            .expect_err("must not pretend to work");
        assert!(matches!(err, Vst3Error::Unsupported(_)));
        assert!(err.to_string().contains("out-of-process"));
        // Buffers must be untouched on error.
        assert!(l.iter().all(|&x| x == 0.0));
        assert!(r.iter().all(|&x| x == 0.0));
        assert!(!backend.is_isolated());
        assert_eq!(backend.restarts(), 0);
    }

    #[test]
    fn sandbox_config_defaults_are_in_process() {
        let c = SandboxConfig::default();
        assert!(!c.isolate);
        assert_eq!(c.timeout_ms, 50);
        assert_eq!(c.max_restarts, 3);
        assert!(!SandboxConfig::in_process().isolate);
        let i = SandboxConfig::isolated(10, 1);
        assert!(i.isolate);
        assert_eq!(i.timeout_ms, 10);
        assert_eq!(i.max_restarts, 1);
    }

    #[test]
    fn header_layout_matches_the_documented_table() {
        let backend = OutOfProcessBackend::new(SandboxConfig::isolated(50, 3), 128, 2);
        let h = backend.header_bytes();
        assert_eq!(h.len(), SANDBOX_HEADER_LEN);
        assert_eq!(&h[0x00..0x08], &SANDBOX_MAGIC);
        assert_eq!(
            u32::from_le_bytes(h[0x08..0x0C].try_into().unwrap()),
            SANDBOX_VERSION
        );
        assert_eq!(u32::from_le_bytes(h[0x0C..0x10].try_into().unwrap()), 64);
        assert_eq!(u32::from_le_bytes(h[0x10..0x14].try_into().unwrap()), 128);
        assert_eq!(u32::from_le_bytes(h[0x14..0x18].try_into().unwrap()), 2);
        assert_eq!(
            u32::from_le_bytes(h[0x28..0x2C].try_into().unwrap()),
            STATUS_IDLE
        );
        assert_eq!(u64::from_le_bytes(h[0x30..0x38].try_into().unwrap()), 64);
        // 128 frames * 2 channels * 4 bytes.
        assert_eq!(u64::from_le_bytes(h[0x38..0x40].try_into().unwrap()), 1024);
        assert_eq!(backend.mapping_len(), 64 + 1024);
    }

    #[test]
    fn zero_frames_is_clamped_to_one() {
        let backend = OutOfProcessBackend::new(SandboxConfig::default(), 0, 0);
        assert_eq!(backend.frames(), 1);
        assert_eq!(backend.channels(), 1);
        assert_eq!(backend.mapping_len(), 64 + 4);
    }
}
