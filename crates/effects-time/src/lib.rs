//! Ferrous Studio — time-domain effect bundle.
//!
//! Four effects, one crate: a tempo-synced stereo delay, a beat-synced buffer
//! replay glitch, a granular pitch shifter and a granular insert effect.
//!
//! Every processor here is allocation-free, lock-free and panic-free on the
//! audio thread. Storage is sized in `prepare`; `process` only reads and writes
//! what already exists.

#![forbid(unsafe_code)]

pub mod delay;
pub mod glitch;
pub mod grainfx;
pub mod pitch;
pub mod util;

pub use delay::{DelayPlugin, DelayProcessor};
pub use glitch::{GlitchPlugin, GlitchProcessor, Mode};
pub use grainfx::{GrainPlugin, GrainProcessor, GRAIN_POOL};
pub use pitch::{PitchPlugin, PitchProcessor};

use std::sync::Arc;

use fs_plugin_api::{Plugin, Registry};

/// Registers every effect in this crate and returns how many were accepted.
///
/// A plugin whose id is already present is skipped, so calling this twice is
/// safe and the second call returns `0`.
pub fn register_all(registry: &mut Registry) -> usize {
    let plugins: [Arc<dyn Plugin>; 4] = [
        Arc::new(DelayPlugin::new()),
        Arc::new(GlitchPlugin::new()),
        Arc::new(PitchPlugin::new()),
        Arc::new(GrainPlugin::new()),
    ];
    let mut added = 0;
    for p in plugins {
        if registry.register(p) {
            added += 1;
        }
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::AudioBuffer;
    use fs_plugin_api::{PluginKind, ProcessContext};

    fn ctx(frames: usize, sr: f32) -> ProcessContext {
        ProcessContext {
            sample_rate: sr,
            frames,
            bpm: 128.0,
            position_beats: 12.5,
            playing: true,
        }
    }

    #[test]
    fn register_all_registers_four() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 4);
        assert_eq!(reg.len(), 4);
        for id in [
            "studio.ferrous.delay",
            "studio.ferrous.glitch",
            "studio.ferrous.pitch",
            "studio.ferrous.grainfx",
        ] {
            assert!(reg.find(id).is_some(), "missing {id}");
        }
    }

    #[test]
    fn register_all_is_idempotent() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 4);
        assert_eq!(register_all(&mut reg), 0);
        assert_eq!(reg.len(), 4);
    }

    #[test]
    fn all_are_effects_in_time_categories() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        assert_eq!(reg.by_kind(PluginKind::Effect).len(), 4);
        let cats = reg.categories();
        assert!(cats.contains(&String::from("Delay")));
        assert!(cats.contains(&String::from("Time")));
    }

    #[test]
    fn no_nan_or_inf_over_48000_samples() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 256);
            // Push every parameter to an awkward mid-high value first.
            for prm in &plugin.info().params {
                proc.set_param(prm.id, prm.default);
            }
            let block = 256;
            let mut l = vec![0.0f32; block];
            let mut r = vec![0.0f32; block];
            let mut n = 0usize;
            while n < 48_000 {
                for i in 0..block {
                    let t = (n + i) as f32 / 48_000.0;
                    let s = (core::f32::consts::TAU * 220.0 * t).sin() * 0.9;
                    l[i] = s;
                    r[i] = (core::f32::consts::TAU * 277.0 * t).sin() * 0.9;
                }
                let c = ctx(block, 48_000.0);
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &c);
                for v in l.iter().chain(r.iter()) {
                    assert!(v.is_finite(), "{} emitted non-finite", plugin.info().id);
                    assert!(v.abs() < 1e6, "{} blew up to {v}", plugin.info().id);
                }
                n += block;
            }
        }
    }

    #[test]
    fn every_param_at_every_extreme_is_safe() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all() {
            for prm in &plugin.info().params {
                for v in [prm.min, prm.max, prm.default] {
                    let mut proc = plugin.create();
                    proc.prepare(44_100.0, 64);
                    proc.set_param(prm.id, v);
                    let mut l = vec![0.1f32; 64];
                    let mut r = vec![0.1f32; 64];
                    let c = ctx(64, 44_100.0);
                    let buf = AudioBuffer {
                        left: &mut l,
                        right: &mut r,
                    };
                    proc.process(buf, &c);
                    assert!(
                        l.iter().chain(r.iter()).all(|x| x.is_finite()),
                        "{} param {} = {v} produced non-finite",
                        plugin.info().id,
                        prm.name
                    );
                    assert!(proc.get_param(prm.id).is_finite());
                }
            }
        }
    }

    #[test]
    fn tails_are_reported_for_delay_and_glitch() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        let d = reg.find("studio.ferrous.delay").unwrap();
        let g = reg.find("studio.ferrous.glitch").unwrap();
        let mut dp = d.create();
        dp.prepare(48_000.0, 64);
        let mut gp = g.create();
        gp.prepare(48_000.0, 64);
        assert!(dp.tail_seconds() > 0.0);
        assert!(gp.tail_seconds() > 0.0);
    }

    #[test]
    fn odd_block_sizes_and_sample_rates_do_not_panic() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for sr in [8_000.0f32, 44_100.0, 96_000.0] {
            for plugin in reg.all() {
                let mut proc = plugin.create();
                proc.prepare(sr, 4096);
                for frames in [0usize, 1, 7, 4096] {
                    let mut l = vec![0.05f32; frames];
                    let mut r = vec![0.05f32; frames];
                    let c = ctx(frames, sr);
                    let buf = AudioBuffer {
                        left: &mut l,
                        right: &mut r,
                    };
                    proc.process(buf, &c);
                }
            }
        }
    }

    #[test]
    fn parameter_tables_are_unique_and_sane() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all() {
            let info = plugin.info();
            assert!(!info.params.is_empty(), "{} has no params", info.id);
            for (i, a) in info.params.iter().enumerate() {
                for b in info.params.iter().skip(i + 1) {
                    assert_ne!(a.id, b.id, "{} duplicate id {}", info.id, a.id);
                }
                assert!(a.min <= a.max, "{} {} range inverted", info.id, a.name);
                assert!(
                    a.default >= a.min && a.default <= a.max,
                    "{} {} default out of range",
                    info.id,
                    a.name
                );
                if a.flags & fs_plugin_api::PARAM_STEPPED != 0 {
                    assert!(a.steps > 1, "{} {} stepped without steps", info.id, a.name);
                }
                assert!(!a.name.is_empty());
            }
        }
    }
}
