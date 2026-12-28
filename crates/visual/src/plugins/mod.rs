//! The three visual-analysis utility plugins.

pub mod loudness_meter;
pub mod scope_plugin;
pub mod spectrum;

use std::sync::Arc;

use fs_plugin_api::{
    ParamInfo, Registry, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_READONLY, PARAM_SMOOTH,
    PARAM_STEPPED,
};

pub use loudness_meter::{LoudnessMeterPlugin, LoudnessProcessor};
pub use scope_plugin::{ScopePlugin, ScopeProcessor};
pub use spectrum::{SpectrumPlugin, SpectrumProcessor};

/// Registers the three plugins and returns how many were accepted.
///
/// Returns `3` on a fresh registry, or fewer if an id is already taken.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut count = 0;
    if registry.register(Arc::new(SpectrumPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(LoudnessMeterPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(ScopePlugin::new())) {
        count += 1;
    }
    count
}

/// Builds a continuous parameter descriptor.
pub(crate) fn param(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
    flags: u32,
    steps: u32,
) -> ParamInfo {
    ParamInfo {
        id,
        name: String::from(name),
        unit: String::from(unit),
        min,
        max,
        default,
        flags,
        steps,
    }
}

/// Builds a stepped parameter descriptor.
pub(crate) fn stepped(
    id: u32,
    name: &str,
    min: f32,
    max: f32,
    default: f32,
    steps: u32,
) -> ParamInfo {
    param(
        id,
        name,
        "",
        min,
        max,
        default,
        PARAM_AUTOMATABLE | PARAM_STEPPED,
        steps,
    )
}

/// Builds a read-only telemetry parameter.
pub(crate) fn readonly(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
) -> ParamInfo {
    param(id, name, unit, min, max, default, PARAM_READONLY, 0)
}

/// Clamps a value into a finite range, mapping non-finite input to `floor`.
pub(crate) fn finite_or(v: f32, floor: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        floor
    }
}

/// Shared flags used by the continuous display controls.
pub(crate) const SMOOTH_AUTOMATABLE: u32 = PARAM_AUTOMATABLE | PARAM_SMOOTH;
/// Flags for bipolar continuous controls.
pub(crate) const BIPOLAR_SMOOTH: u32 = PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR;
/// Flags for logarithmic continuous controls.
pub(crate) const LOG_SMOOTH: u32 = PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG;

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, Plugin, PluginInfo, ProcessContext, Processor, Registry};
    use std::f32::consts::PI;

    fn block(sr: f32, frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        for i in 0..frames {
            let s = 0.25 * (2.0 * PI * 440.0 * i as f32 / sr).sin();
            l[i] = s;
            r[i] = s;
        }
        (l, r)
    }

    fn exercise(plugin: &dyn Plugin) -> PluginInfo {
        let info = plugin.info().clone();
        let mut proc = plugin.create();
        proc.prepare(48_000.0, 512);

        let (mut l, mut r) = block(48_000.0, 512);
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 512,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &ctx,
        );
        for (i, s) in l.iter().chain(r.iter()).enumerate() {
            assert!(s.is_finite(), "{} output {i} is not finite", info.id);
        }

        for p in &info.params {
            for value in [p.min, p.max, p.default] {
                proc.set_param(p.id, value);
                let got = proc.get_param(p.id);
                assert!(
                    got.is_finite(),
                    "{} param {} ({}) read {got} at {value}",
                    info.id,
                    p.id,
                    p.name
                );
            }
            proc.set_param(p.id, p.min);
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &ctx,
            );
            for s in l.iter().chain(r.iter()) {
                assert!(s.is_finite(), "{} NaN after min params", info.id);
            }
            proc.set_param(p.id, p.max);
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &ctx,
            );
            for s in l.iter().chain(r.iter()) {
                assert!(s.is_finite(), "{} NaN after max params", info.id);
            }
        }
        proc.reset();
        info
    }

    #[test]
    fn all_three_register() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 3);
        assert_eq!(reg.len(), 3);
        for id in [
            "studio.ferrous.spectrum",
            "studio.ferrous.loudness_meter",
            "studio.ferrous.scope_plugin",
        ] {
            assert!(reg.find(id).is_some(), "missing {id}");
        }
        assert_eq!(register_all(&mut reg), 0);
    }

    #[test]
    fn every_plugin_processes_and_every_param_is_finite() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all() {
            let info = exercise(plugin.as_ref());
            assert_eq!(info.kind.label(), "utility");
            assert_eq!(info.category, "Utility");
            assert!(!info.params.is_empty());
        }
    }

    #[test]
    fn inherent_readouts_work() {
        let mut sp = SpectrumProcessor::new();
        sp.prepare(48_000.0, 512);
        let (mut l, mut r) = block(48_000.0, 512);
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 512,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        sp.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &ctx,
        );
        assert_eq!(sp.spectrum().bins.len(), 1024);
        assert_eq!(sp.spectrum().sample_rate, 48_000);

        let mut lm = LoudnessProcessor::new();
        lm.prepare(48_000.0, 512);
        for b in 0..300 {
            let (mut l, mut r) = block(48_000.0, 512);
            let _ = b;
            lm.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &ctx,
            );
        }
        assert!(lm.loudness().integrated_lufs.is_finite());

        let mut sc = ScopeProcessor::new();
        sc.prepare(48_000.0, 512);
        let (mut l, mut r) = block(48_000.0, 512);
        sc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &ctx,
        );
        assert!(!sc.capture().samples.is_empty());
    }
}
