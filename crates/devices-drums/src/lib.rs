//! Ferrous Studio — drum and sample-based instruments.
//!
//! Four self-contained devices built on [`fs_plugin_api`]:
//!
//! * [`DrumSynth`] — eight synthesised pads (`studio.ferrous.drumsynth`).
//! * [`Sampler`] — 32-voice mono sample player (`studio.ferrous.sampler`).
//! * [`Slicer`] — RMS transient slicer (`studio.ferrous.slicer`).
//! * [`Granular`] — free-running granular engine (`studio.ferrous.granular`).
//!
//! Every processor is allocation-free, lock-free and panic-free inside
//! [`fs_plugin_api::Processor::process`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod drums;
mod granular;
mod sampler;
mod slicer;
mod util;

pub use drums::{DrumProcessor, DrumSynth, FIRST_NOTE, PADS, PAD_PARAMS};
pub use granular::{Granular, GranularProcessor, GRAIN_POOL};
pub use sampler::{Sampler, SamplerProcessor, POLYPHONY};
pub use slicer::{Slicer, SlicerProcessor};

use std::sync::Arc;

use fs_plugin_api::Registry;

/// Registers every device in this crate with `registry`.
///
/// Returns the number of plugins actually added, which is four on a fresh
/// registry and zero when the same ids are already present.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut added = 0usize;
    if registry.register(Arc::new(DrumSynth::new())) {
        added += 1;
    }
    if registry.register(Arc::new(Sampler::new())) {
        added += 1;
    }
    if registry.register(Arc::new(Slicer::new())) {
        added += 1;
    }
    if registry.register(Arc::new(Granular::new())) {
        added += 1;
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, PluginKind, ProcessContext, Registry, MAX_BLOCK};

    fn ctx() -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames: MAX_BLOCK,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    #[test]
    fn registers_four_plugins() {
        let mut r = Registry::new();
        assert_eq!(register_all(&mut r), 4);
        assert_eq!(r.len(), 4);
        assert_eq!(register_all(&mut r), 0);

        for id in [
            "studio.ferrous.drumsynth",
            "studio.ferrous.sampler",
            "studio.ferrous.slicer",
            "studio.ferrous.granular",
        ] {
            let p = r.find(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(p.info().kind, PluginKind::Instrument);
            assert!(!p.info().params.is_empty());
            assert_eq!(p.info().outputs.len(), 1);
        }
    }

    #[test]
    fn total_parameter_count() {
        let mut r = Registry::new();
        register_all(&mut r);
        let total: usize = r.all().iter().map(|p| p.info().params.len()).sum();
        assert_eq!(total, 58 + 16 + 6 + 8);
    }

    #[test]
    fn every_plugin_survives_a_second_of_audio() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, MAX_BLOCK);
            let mut l = vec![0.0f32; 512];
            let mut r = vec![0.0f32; 512];
            let c = ctx();
            for _ in 0..94 {
                let mut buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &c);
                for v in l.iter().chain(r.iter()) {
                    assert!(
                        v.is_finite(),
                        "{} emitted non-finite audio",
                        plugin.info().id
                    );
                    assert!(v.abs() <= 4.0, "{} exceeded range", plugin.info().id);
                }
            }
        }
    }

    #[test]
    fn categories_are_drum_and_sampler() {
        let mut r = Registry::new();
        register_all(&mut r);
        assert_eq!(
            r.categories(),
            vec![String::from("Drum"), String::from("Sampler")]
        );
        assert_eq!(r.in_category("Drum").len(), 1);
        assert_eq!(r.in_category("Sampler").len(), 3);
    }
}
