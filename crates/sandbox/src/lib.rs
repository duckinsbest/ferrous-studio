//! Ferrous Studio — plugin sandbox.
//!
//! One job: **a plugin that crashes or hangs must not take the session down.**
//!
//! The host loads a plugin into a child process, talks to it over a Unix
//! socket, and enforces a wall-clock budget on every exchange. A plugin that
//! panics, deadlocks, or answers with garbage is killed and respawned; the
//! block it was rendering is replaced with silence, the fault is counted, and
//! the transport keeps rolling.
//!
//! # Layout
//!
//! * [`ipc`] — the fixed-size frame format and its streaming reader/writer.
//! * [`protocol`] — the request/response messages and their binary encoding.
//! * [`worker`] — spawning the child, the restart policy, the child's `main`.
//! * [`host`] — [`host::SandboxedPlugin`], the only thing the app touches.
//! * [`demucs_weights`] — safetensors inspection for the Demucs checkpoint.
//!
//! # Why a process and not a `catch_unwind`
//!
//! Unwinding catches a panic, but it does not catch an abort, a segfault, an
//! infinite loop, or a plugin that corrupts its own heap and then returns
//! nonsense. Only a separate address space contains all four. The in-process
//! fallback in [`host`] exists for environments where `fork`/`exec` is
//! unavailable; it is explicitly less safe and reports itself as such through
//! [`host::SandboxedPlugin::is_isolated`].
//!
//! This crate is `forbid(unsafe_code)`: the piece that contains a misbehaving
//! plugin must not be a source of memory unsafety itself.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod demucs_weights;
pub mod host;
pub mod ipc;
pub mod protocol;
pub mod worker;

pub use host::SandboxedPlugin;
pub use ipc::Frame;
pub use protocol::{Request, Response};
pub use worker::{
    run_worker_main, serve, set_worker_registry, worker_registry, PluginSource, SandboxError,
    Worker, WorkerConfig,
};

/// Plugins used by this crate's tests, shared by every test module.
#[cfg(test)]
pub(crate) mod test_support {
    use fs_plugin_api::{
        AudioBuffer, GainPlugin, Plugin, PluginInfo, ProcessContext, Processor, Registry,
    };
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Once};

    use crate::worker::{set_worker_registry, PluginSource};

    static INSTALL: Once = Once::new();

    /// Plugin that adds `1.0` to every sample and counts its calls.
    pub struct CountPlugin {
        info: PluginInfo,
        pub calls: Arc<AtomicUsize>,
    }

    struct CountProcessor {
        calls: Arc<AtomicUsize>,
    }

    impl Plugin for CountPlugin {
        fn info(&self) -> &PluginInfo {
            &self.info
        }
        fn create(&self) -> Box<dyn Processor> {
            Box::new(CountProcessor {
                calls: self.calls.clone(),
            })
        }
    }

    impl Processor for CountProcessor {
        fn prepare(&mut self, _sr: f32, _block: usize) {}
        fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
            self.calls.fetch_add(1, Ordering::SeqCst);
            for v in buffer.left.iter_mut() {
                *v += 1.0;
            }
            for v in buffer.right.iter_mut() {
                *v += 1.0;
            }
        }
        fn set_param(&mut self, _id: u32, _v: f32) {}
        fn get_param(&self, _id: u32) -> f32 {
            0.0
        }
    }

    /// Plugin that panics on its tenth `process` call, then again every ten
    /// calls after a restart.
    pub struct CrashPlugin {
        info: PluginInfo,
    }

    struct CrashProcessor {
        calls: usize,
    }

    impl Plugin for CrashPlugin {
        fn info(&self) -> &PluginInfo {
            &self.info
        }
        fn create(&self) -> Box<dyn Processor> {
            Box::new(CrashProcessor { calls: 0 })
        }
    }

    impl Processor for CrashProcessor {
        fn prepare(&mut self, _sr: f32, _block: usize) {}
        fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
            self.calls += 1;
            if self.calls == 10 {
                panic!("plugin exploded on block 10");
            }
            for v in buffer.left.iter_mut() {
                *v *= 2.0;
            }
            for v in buffer.right.iter_mut() {
                *v *= 2.0;
            }
        }
        fn set_param(&mut self, _id: u32, _v: f32) {}
        fn get_param(&self, _id: u32) -> f32 {
            0.0
        }
    }

    /// Plugin that panics on every call.
    pub struct AlwaysPanicPlugin {
        info: PluginInfo,
    }

    struct AlwaysPanicProcessor;

    impl Plugin for AlwaysPanicPlugin {
        fn info(&self) -> &PluginInfo {
            &self.info
        }
        fn create(&self) -> Box<dyn Processor> {
            Box::new(AlwaysPanicProcessor)
        }
    }

    impl Processor for AlwaysPanicProcessor {
        fn prepare(&mut self, _sr: f32, _block: usize) {}
        fn process(&mut self, _buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
            panic!("always");
        }
        fn set_param(&mut self, _id: u32, _v: f32) {}
        fn get_param(&self, _id: u32) -> f32 {
            0.0
        }
    }

    fn info_with_id(id: &str) -> PluginInfo {
        let mut info = GainPlugin::new().info().clone();
        info.id = String::from(id);
        info.name = String::from(id);
        info
    }

    /// Every test plugin, keyed by id.
    pub fn registry_source() -> Arc<dyn PluginSource> {
        let mut r = Registry::new();
        r.register(Arc::new(GainPlugin::new()));
        r.register(Arc::new(CountPlugin {
            info: info_with_id("test.count"),
            calls: Arc::new(AtomicUsize::new(0)),
        }));
        r.register(Arc::new(CrashPlugin {
            info: info_with_id("test.crash"),
        }));
        r.register(Arc::new(AlwaysPanicPlugin {
            info: info_with_id("test.always_panic"),
        }));
        Arc::new(r)
    }

    /// Installs the shared registry and disables re-exec for this process.
    ///
    /// Both are process-wide; installing the same registry from several tests
    /// is harmless, and the re-exec flag stops a test binary from spawning
    /// itself as a worker.
    pub fn install() {
        INSTALL.call_once(|| {
            std::env::set_var("FS_SANDBOX_NO_REEXEC", "1");
            set_worker_registry(registry_source());
        });
    }
}
