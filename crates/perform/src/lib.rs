//! Ferrous Studio — performance and utility plugins.
//!
//! Six plugins that shape a live performance: an X/Y effector, a turntable
//! scratcher, a two-axis modulation source, a notebook, a re-usable automation
//! clip and a tempo-synced trance gate.
//!
//! Every processor here obeys the crate contract:
//! * no allocation, locks or panics inside [`fs_plugin_api::Processor::process`];
//! * all buffers are sized in `prepare`;
//! * the final output of every effect is slew-limited so a parameter jump can
//!   never click.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod automation_clip;
pub mod effector;
pub mod notebook;
pub mod scratcher;
pub mod trance_gate;
pub mod xy_controller;

use std::sync::Arc;

use fs_plugin_api::{ParamInfo, Registry};

pub use automation_clip::AutomationClipPlugin;
pub use effector::EffectorPlugin;
pub use notebook::NotebookPlugin;
pub use scratcher::ScratcherPlugin;
pub use trance_gate::TranceGatePlugin;
pub use xy_controller::XyControllerPlugin;

/// Registers every plugin in this crate and returns how many were added.
///
/// Duplicate ids are rejected by the registry, so calling this twice on the
/// same registry returns `0` the second time.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut n = 0;
    if registry.register(Arc::new(EffectorPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(ScratcherPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(XyControllerPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(NotebookPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(AutomationClipPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(TranceGatePlugin::new())) {
        n += 1;
    }
    n
}

/* ───────────────────────────── shared helpers ───────────────────────── */

/// Builds a [`ParamInfo`] without boilerplate.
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

/// Continuous, automatable, smoothed 0..1 parameter.
pub(crate) fn unit_norm(id: u32, name: &str, default: f32) -> ParamInfo {
    param(
        id,
        name,
        "",
        0.0,
        1.0,
        default,
        fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_SMOOTH,
        0,
    )
}

/// Stepped selector parameter.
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
        fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_STEPPED,
        steps,
    )
}

/// Read-only telemetry parameter.
pub(crate) fn readonly(id: u32, name: &str, unit: &str, min: f32, max: f32) -> ParamInfo {
    param(
        id,
        name,
        unit,
        min,
        max,
        0.0,
        fs_plugin_api::PARAM_READONLY,
        0,
    )
}

/// One-pole smoothing coefficient for a time constant in milliseconds.
pub(crate) fn one_pole(ms: f32, sample_rate: f32) -> f32 {
    if ms <= 0.0 || sample_rate <= 0.0 {
        1.0
    } else {
        1.0 - (-1.0 / (ms * 0.001 * sample_rate)).exp()
    }
}

/// Clamps a value to `0..1`, mapping non-finite input to zero.
pub(crate) fn unit(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Limits the sample-to-sample step of a signal, which is the hard guarantee
/// that no parameter move can ever produce a click.
#[inline]
pub(crate) fn slew(prev: f32, next: f32, limit: f32) -> f32 {
    let d = next - prev;
    if d > limit {
        prev + limit
    } else if d < -limit {
        prev - limit
    } else {
        next
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{
        AudioBuffer, ParamInfo, PluginKind, ProcessContext, Processor, Registry, MAX_BLOCK,
    };

    const SR: f32 = 48_000.0;

    fn ctx(frames: usize, bpm: f32, beats: f64) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm,
            position_beats: beats,
            playing: true,
        }
    }

    fn all_params() -> Vec<(String, ParamInfo)> {
        let mut r = Registry::new();
        assert_eq!(register_all(&mut r), 6);
        let mut out = Vec::new();
        for p in r.all() {
            for pi in &p.info().params {
                out.push((p.info().id.clone(), pi.clone()));
            }
        }
        out
    }

    fn make(id: &str) -> Box<dyn Processor> {
        let mut r = Registry::new();
        register_all(&mut r);
        let mut proc = r.find(id).expect("plugin").create();
        proc.prepare(SR, MAX_BLOCK);
        proc
    }

    #[test]
    fn param_counts_are_stable() {
        let mut r = Registry::new();
        register_all(&mut r);
        let expect = [
            ("studio.ferrous.effector", 6usize),
            ("studio.ferrous.scratcher", 6),
            ("studio.ferrous.xy_controller", 7),
            ("studio.ferrous.notebook", 2),
            ("studio.ferrous.automation_clip", 69),
            ("studio.ferrous.trance_gate", 37),
        ];
        let mut total = 0;
        for (id, n) in expect {
            let p = r.find(id).expect("registered");
            assert_eq!(p.info().params.len(), n, "{id}");
            total += n;
        }
        assert_eq!(total, 127);
    }

    #[test]
    fn registers_six() {
        let mut r = Registry::new();
        assert_eq!(register_all(&mut r), 6);
        assert_eq!(r.len(), 6);
        assert_eq!(register_all(&mut r), 0, "duplicates rejected");
        assert_eq!(r.in_category("Performance").len(), 3);
        assert_eq!(r.in_category("Utility").len(), 3);
        assert_eq!(r.by_kind(PluginKind::Utility).len(), 3);
    }

    #[test]
    fn ids_are_unique_and_documented() {
        let mut r = Registry::new();
        register_all(&mut r);
        let mut ids = Vec::new();
        for p in r.all() {
            assert!(ids.iter().all(|i| i != &p.info().id));
            ids.push(p.info().id.clone());
            assert!(!p.info().params.is_empty());
            for pi in &p.info().params {
                assert!(!pi.name.is_empty());
                assert!(pi.min <= pi.max);
                assert!(pi.default >= pi.min && pi.default <= pi.max);
                if pi.flags & fs_plugin_api::PARAM_STEPPED != 0 {
                    assert!(pi.steps >= 2);
                }
            }
        }
    }

    #[test]
    fn every_param_extreme_is_finite_and_safe() {
        for (id, pi) in all_params() {
            let mut proc = make(&id);
            for value in [pi.min, pi.max, pi.default] {
                proc.set_param(pi.id, value);
                let mut l = vec![0.25f32; 512];
                let mut r = vec![-0.25f32; 512];
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &ctx(512, 120.0, 0.0));
                assert!(
                    l.iter().all(|v| v.is_finite()),
                    "{id} param {} value {value}",
                    pi.id
                );
                assert!(
                    r.iter().all(|v| v.is_finite()),
                    "{id} param {} value {value}",
                    pi.id
                );
            }
        }
    }

    #[test]
    fn no_nan_or_inf_over_48k() {
        for id in [
            "studio.ferrous.effector",
            "studio.ferrous.scratcher",
            "studio.ferrous.xy_controller",
            "studio.ferrous.notebook",
            "studio.ferrous.automation_clip",
            "studio.ferrous.trance_gate",
        ] {
            let mut proc = make(id);
            let mut done = 0usize;
            let mut phase = 0.0f32;
            let mut beat = 0.0f64;
            while done < 48_000 {
                let n = 256.min(48_000 - done);
                let mut l = vec![0.0f32; n];
                let mut r = vec![0.0f32; n];
                for i in 0..n {
                    phase += 2.0 * std::f32::consts::PI * 440.0 / SR;
                    let s = phase.sin() * 0.7 + (phase * 3.0).sin() * 0.2;
                    l[i] = s;
                    r[i] = -s;
                }
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &ctx(n, 128.0, beat));
                for v in l.iter().chain(r.iter()) {
                    assert!(v.is_finite(), "{id} produced non-finite");
                    assert!(v.abs() < 1e6, "{id} exploded: {v}");
                }
                done += n;
                beat += n as f64 * 128.0 / 60.0 / SR as f64;
            }
        }
    }

    #[test]
    fn reset_is_safe() {
        for id in [
            "studio.ferrous.effector",
            "studio.ferrous.scratcher",
            "studio.ferrous.xy_controller",
            "studio.ferrous.notebook",
            "studio.ferrous.automation_clip",
            "studio.ferrous.trance_gate",
        ] {
            let mut proc = make(id);
            proc.reset();
            let mut l = vec![0.1f32; 64];
            let mut r = vec![0.1f32; 64];
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &ctx(64, 120.0, 0.0));
            assert!(l.iter().all(|v| v.is_finite()));
        }
    }
}
