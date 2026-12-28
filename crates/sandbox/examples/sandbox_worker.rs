//! A minimal sandbox worker, used by this crate's tests to exercise the real
//! `fork`/`exec` path.
//!
//! It installs a registry with a plugin that panics on its tenth block and one
//! that works normally, then hands control to [`fs_sandbox::run_worker_main`].
//! The host is expected to spawn this binary with
//! `--sandbox-worker <plugin_id> --sandbox-fd 0`.

use std::sync::Arc;

use fs_plugin_api::{
    AudioBuffer, GainPlugin, Plugin, PluginInfo, ProcessContext, Processor, Registry,
};
use fs_sandbox::{run_worker_main, set_worker_registry, PluginSource};

/// Panics on the tenth `process` call of every process instance.
struct CrashPlugin {
    info: PluginInfo,
}

struct CrashProcessor {
    calls: usize,
}

impl CrashPlugin {
    fn new() -> Self {
        let mut info = GainPlugin::new().info().clone();
        info.id = String::from("test.worker.crash");
        info.name = String::from("Crash");
        Self { info }
    }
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
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {}

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        self.calls += 1;
        if self.calls == 10 {
            panic!("worker plugin exploded on block 10");
        }
        for v in buffer.left.iter_mut() {
            *v *= 2.0;
        }
        for v in buffer.right.iter_mut() {
            *v *= 2.0;
        }
    }

    fn set_param(&mut self, _id: u32, _value: f32) {}

    fn get_param(&self, _id: u32) -> f32 {
        0.0
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut registry = Registry::new();
    registry.register(Arc::new(CrashPlugin::new()));
    registry.register(Arc::new(GainPlugin::new()));
    let source: Arc<dyn PluginSource> = Arc::new(registry);
    set_worker_registry(source);
    std::process::exit(run_worker_main(&args));
}
