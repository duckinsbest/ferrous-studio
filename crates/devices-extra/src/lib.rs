//! `fs-devices-extra` — five additional instruments for Ferrous Studio.
//!
//! | id | name | category | params |
//! |---|---|---|---|
//! | [`drumaxx::Drumaxx`] | Physical Drums | Drum | 82 |
//! | [`autogun::Autogun`] | Autogun | Synth | 7 |
//! | [`beepmap::BeepMap`] | BeepMap | Synth | 7 |
//! | [`wavetraveller::WaveTraveller`] | Wave Traveller | Synth | 15 |
//! | [`groovebox::GrooveBox`] | Groove Box | Drum | 173 |
//!
//! Every instrument is a pure-Rust [`fs_plugin_api::Plugin`]. Each concrete
//! processor exposes inherent `note_on` / `note_off` methods, and every one of
//! them also answers a trait-visible fallback: parameter id `100` triggers a
//! note packed as `note as f32 + velocity as f32 * 0.001`, parameter id `101`
//! is all-notes-off. That lets a host drive instruments from an automation
//! lane when it has no MIDI routing for them.
//!
//! The crate is `#![forbid(unsafe_code)]`; `process` never allocates, locks or
//! panics.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::Arc;

use fs_plugin_api::Registry;

pub mod autogun;
pub mod beepmap;
pub mod drumaxx;
pub mod groovebox;
mod util;
pub mod wavetraveller;

pub use autogun::{Autogun, AutogunProcessor};
pub use beepmap::{BeepMap, BeepMapProcessor};
pub use drumaxx::{Drumaxx, DrumaxxProcessor};
pub use groovebox::{GrooveBox, GrooveBoxProcessor};
pub use wavetraveller::{WaveTraveller, WaveTravellerProcessor};

/// Registers every device in this crate, returning how many were added.
///
/// Duplicate ids are silently skipped by [`Registry::register`], so the return
/// value is the number of plugins actually inserted.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut added = 0;
    if registry.register(Arc::new(Drumaxx::new())) {
        added += 1;
    }
    if registry.register(Arc::new(Autogun::new())) {
        added += 1;
    }
    if registry.register(Arc::new(BeepMap::new())) {
        added += 1;
    }
    if registry.register(Arc::new(WaveTraveller::new())) {
        added += 1;
    }
    if registry.register(Arc::new(GrooveBox::new())) {
        added += 1;
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, PluginKind, ProcessContext};

    const SR: f32 = 48_000.0;

    fn render_idle(proc: &mut dyn fs_plugin_api::Processor, frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let ctx = ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: -1.0,
            playing: false,
        };
        let mut buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &ctx);
        (l, r)
    }

    #[test]
    fn registers_five_plugins() {
        let mut reg = Registry::new();
        let n = register_all(&mut reg);
        assert_eq!(n, 5);
        assert_eq!(reg.len(), 5);
    }

    #[test]
    fn ids_are_unique_and_expected() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for id in [
            "studio.ferrous.drumaxx",
            "studio.ferrous.autogun",
            "studio.ferrous.beepmap",
            "studio.ferrous.wavetraveller",
            "studio.ferrous.groovebox",
        ] {
            assert!(reg.find(id).is_some(), "missing {id}");
        }
        assert_eq!(reg.by_kind(PluginKind::Instrument).len(), 5);
        assert_eq!(
            reg.categories(),
            vec![String::from("Drum"), String::from("Synth")]
        );
        assert_eq!(reg.in_category("Drum").len(), 2);
        assert_eq!(reg.in_category("Synth").len(), 3);
    }

    #[test]
    fn param_counts() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        let expect = [
            ("studio.ferrous.drumaxx", 82),
            ("studio.ferrous.autogun", 7),
            ("studio.ferrous.beepmap", 7),
            ("studio.ferrous.wavetraveller", 15),
            ("studio.ferrous.groovebox", 173),
        ];
        for (id, count) in expect {
            let plugin = reg.find(id).expect("registered");
            assert_eq!(plugin.info().params.len(), count, "{id}");
            assert!(
                plugin.info().param(100).is_some(),
                "{id} missing trigger lane"
            );
            assert!(
                plugin.info().param(101).is_some(),
                "{id} missing all-off lane"
            );
        }
    }

    #[test]
    fn every_plugin_has_a_description_and_version() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for p in reg.all() {
            assert!(!p.info().description.is_empty());
            assert!(!p.info().vendor.is_empty());
            assert_eq!(p.info().version_string(), "1.0.0");
            assert_eq!(p.info().outputs.len(), 1);
            assert!(p.info().inputs.is_empty());
        }
    }

    #[test]
    fn silent_before_any_note() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for p in reg.all() {
            let mut proc = p.create();
            proc.prepare(SR, 4096);
            let (l, r) = render_idle(proc.as_mut(), 2_048);
            assert!(l.iter().all(|v| *v == 0.0), "{} not silent", p.info().id);
            assert!(r.iter().all(|v| *v == 0.0), "{} not silent", p.info().id);
        }
    }

    #[test]
    fn trigger_lane_is_documented_on_every_plugin() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for p in reg.all() {
            let mut proc = p.create();
            proc.prepare(SR, 4096);
            proc.set_param(100, 38.100);
            proc.set_param(100, 60.100);
            let mut l = vec![0.0f32; 4_096];
            let mut r = vec![0.0f32; 4_096];
            let ctx = ProcessContext {
                sample_rate: SR,
                frames: 4_096,
                bpm: 120.0,
                position_beats: 0.0,
                playing: true,
            };
            let mut buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &ctx);
            assert!(
                l.iter().any(|v| v.abs() > 1.0e-6),
                "{} silent after trigger",
                p.info().id
            );
            proc.set_param(101, 1.0);
            let (l2, _) = render_idle(proc.as_mut(), 2_048);
            assert!(l2.iter().all(|v| v.is_finite()));
        }
    }
}
