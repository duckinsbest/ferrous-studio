//! Ferrous Studio — pitch and frequency bundle.
//!
//! Three effects, one crate:
//!
//! * [`pitchhiker`] — scale-aware vocal correction with hold, parallel and
//!   rotating harmony voices.
//! * [`frequency_shifter`] — single-sideband hertz shifter that destroys the
//!   harmonic series on purpose.
//! * [`pitch_shifter`] — a blunt creative transposer for sound design.
//!
//! Every processor here is allocation-free, lock-free and panic-free on the
//! audio thread. Storage is sized in `prepare`; `process` only touches what
//! already exists. Detection runs at control rate so the lag sweep never lands
//! on the per-sample path.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod dsp;
pub mod frequency_shifter;
pub mod pitch_shifter;
pub mod pitchhiker;

pub use frequency_shifter::{FrequencyShifterPlugin, FrequencyShifterProcessor};
pub use pitch_shifter::{PitchShifterPlugin, PitchShifterProcessor};
pub use pitchhiker::{PitchHikerPlugin, PitchHikerProcessor, VoiceMode};

use std::sync::Arc;

// Kept as a declared dependency for host-side model interop; this crate does
// not need the model types itself.
#[allow(unused_imports)]
use fs_model as _;

use fs_plugin_api::{Plugin, Registry};

/// Registers every effect in this crate and returns how many were accepted.
///
/// A plugin whose id is already present is skipped, so calling this twice is
/// safe and the second call returns `0`.
pub fn register_all(registry: &mut Registry) -> usize {
    let plugins: [Arc<dyn Plugin>; 3] = [
        Arc::new(PitchHikerPlugin::new()),
        Arc::new(FrequencyShifterPlugin::new()),
        Arc::new(PitchShifterPlugin::new()),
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
    use fs_plugin_api::{AudioBuffer, PluginKind, ProcessContext};

    fn ctx(frames: usize, sr: f32) -> ProcessContext {
        ProcessContext {
            sample_rate: sr,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    #[test]
    fn registers_three_effects() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 3);
        assert_eq!(reg.len(), 3);
        assert_eq!(register_all(&mut reg), 0);
        assert!(reg.find("studio.ferrous.pitchhiker").is_some());
        assert!(reg.find("studio.ferrous.frequency_shifter").is_some());
        assert!(reg.find("studio.ferrous.pitch_shifter_fx").is_some());
        assert_eq!(reg.by_kind(PluginKind::Effect).len(), 3);
        assert!(reg.categories().contains(&String::from("Vocal")));
        assert!(reg.categories().contains(&String::from("Time")));
    }

    #[test]
    fn every_plugin_reports_latency_and_params() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all() {
            let info = plugin.info();
            assert!(!info.params.is_empty(), "{} has no params", info.id);
            assert!(info.param(0).is_some(), "{} missing param 0", info.id);
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 256);
            assert!(proc.latency_samples() > 0, "{} latency 0", info.id);
            assert!(proc.tail_seconds() >= 0.0);
        }
    }

    #[test]
    fn ids_are_unique_and_stable() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        let mut ids: Vec<String> = reg.all().iter().map(|p| p.info().id.clone()).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), 3);
    }

    #[test]
    fn all_params_bounded_over_a_second() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 256);
            for block in 0..188 {
                let mut l = vec![0.0f32; 256];
                let mut r = vec![0.0f32; 256];
                for i in 0..256 {
                    let t = (block * 256 + i) as f32 / 48_000.0;
                    let v = 0.4 * (2.0 * std::f32::consts::PI * 330.0 * t).sin();
                    l[i] = v;
                    r[i] = v;
                }
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &ctx(256, 48_000.0));
                for v in l.iter().chain(r.iter()) {
                    assert!(v.is_finite(), "{} produced {v}", plugin.info().id);
                    assert!(v.abs() <= 4.0, "{} out of range {v}", plugin.info().id);
                }
            }
        }
    }

    #[test]
    fn state_roundtrips() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all() {
            let mut a = plugin.create();
            a.prepare(48_000.0, 256);
            a.set_param(0, 0.25);
            let saved = a.save_state();
            let mut b = plugin.create();
            b.prepare(48_000.0, 256);
            b.load_state(&saved);
            assert!(
                (b.get_param(0) - a.get_param(0)).abs() < 1e-6,
                "{}",
                plugin.info().id
            );
        }
    }
}
