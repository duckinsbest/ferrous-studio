//! Ferrous Studio — space and ambience effects.
//!
//! Five self-contained plugins share one allocation-free processing model:
//!
//! * [`ReverbPlugin`] — Freeverb-inspired algorithmic reverb.
//! * [`ConvolverPlugin`] — partitioned FFT convolution with a hand-written FFT.
//! * [`StereoPlugin`] — width, mid/side balance, bass mono and Haas rotation.
//! * [`WidenerPlugin`] — all-pass decorrelation and frequency-aware widening.
//! * [`RoomPlugin`] — geometric 12-tap early reflections.
//!
//! Every processor sizes its buffers in `prepare`; `process` performs no
//! allocation, takes no locks and cannot panic. The crate is `forbid(unsafe)`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use fs_model as _;

mod common;
mod convolver;
mod reverb;
mod room;
mod stereo;
mod widener;

use std::sync::Arc;

use fs_plugin_api::Registry;

pub use convolver::{ConvolverPlugin, ConvolverProcessor};
pub use reverb::ReverbPlugin;
pub use room::RoomPlugin;
pub use stereo::StereoPlugin;
pub use widener::WidenerPlugin;

/// Registers all five space effects into `registry`.
///
/// Returns the number of plugins that were actually inserted. Re-registering
/// the same registry returns `0` the second time because the ids are already
/// present.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut count = 0usize;
    if registry.register(Arc::new(ReverbPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(ConvolverPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(StereoPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(WidenerPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(RoomPlugin::new())) {
        count += 1;
    }
    count
}

/// Test scaffolding shared by the per-effect suites.
#[cfg(test)]
pub(crate) mod tests {
    use fs_plugin_api::{AudioBuffer, PluginInfo, ProcessContext, Processor};

    /// Renders one deterministic block and asserts every output sample is
    /// finite. `seed` decorrelates successive calls.
    pub(crate) fn render(proc: &mut dyn Processor, frames: usize, seed: u32) {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        for i in 0..frames {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            let noise = ((s >> 9) as f32 / (1u32 << 23) as f32) * 2.0 - 1.0;
            let t = i as f32 / 48_000.0;
            l[i] = 0.25 * (2.0 * std::f32::consts::PI * 220.0 * t).sin() + 0.05 * noise;
            r[i] = 0.25 * (2.0 * std::f32::consts::PI * 330.0 * t).sin() - 0.05 * noise;
        }
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &ctx);
        for i in 0..frames {
            assert!(l[i].is_finite(), "left[{i}] not finite");
            assert!(r[i].is_finite(), "right[{i}] not finite");
        }
    }

    /// Drives every parameter to its minimum and maximum, checking for
    /// panics and non-finite output.
    pub(crate) fn param_sweep(info: &PluginInfo, factory: &dyn Fn() -> Box<dyn Processor>) {
        for p in &info.params {
            for &v in &[p.min, p.max] {
                let mut proc = factory();
                proc.prepare(48_000.0, 256);
                proc.set_param(p.id, v);
                for k in 0..4 {
                    render(&mut *proc, 256, k + p.id);
                }
                assert!(
                    proc.get_param(p.id).is_finite(),
                    "param {} not finite",
                    p.id
                );
            }
        }
    }
}

#[cfg(test)]
mod crate_tests {
    use super::*;

    #[test]
    fn registers_all_five() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 5);
        assert_eq!(reg.len(), 5);
    }

    #[test]
    fn ids_and_categories() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for id in [
            "studio.ferrous.reverb",
            "studio.ferrous.convolver",
            "studio.ferrous.stereo",
            "studio.ferrous.widener",
            "studio.ferrous.room",
        ] {
            assert!(reg.find(id).is_some(), "missing {id}");
        }
        assert_eq!(reg.in_category("Reverb").len(), 3);
        assert_eq!(reg.in_category("Spatial").len(), 2);
        assert_eq!(reg.categories(), vec!["Reverb", "Spatial"]);
    }

    #[test]
    fn every_plugin_has_params_and_buses() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for p in reg.all() {
            let info = p.info();
            assert!(!info.params.is_empty(), "{} has no params", info.id);
            assert!(!info.inputs.is_empty());
            assert!(!info.outputs.is_empty());
            let mut ids: Vec<u32> = info.params.iter().map(|q| q.id).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(ids.len(), info.params.len(), "{} duplicate ids", info.id);
        }
    }

    #[test]
    fn register_twice_is_noop() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 5);
        assert_eq!(register_all(&mut reg), 0);
        assert_eq!(reg.len(), 5);
    }

    #[test]
    fn processors_create_and_prepare() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for p in reg.all() {
            let mut proc = p.create();
            proc.prepare(48_000.0, 256);
            super::tests::render(&mut *proc, 256, 7);
        }
    }
}
