//! Ferrous Studio — VFX and control utilities.
//!
//! Nine utility plugins that turn the mixer into a controllable surface:
//! a panel of named knobs, a three-axis modulator, MIDI routing for colour
//! groups and keyboard zones, a level scaler, a small scripting engine, a
//! transport-locked step sequencer, and an HTML notebook for the song.
//!
//! All of these are **pass-through** on the audio bus except
//! [`level_scaler::LevelScalerPlugin`]. The pass-through guarantee is literal:
//! [`fs_plugin_api::Processor::process`] never writes to the buffer, so the
//! samples that arrive are the samples that leave, bit for bit. The tests pin
//! this down with `assert_eq!` on the buffers rather than an epsilon compare.
//!
//! Control work runs at [`util::CONTROL_PERIOD`] samples, so a modulating
//! plugin costs one multiply per 64 frames regardless of block size, and a
//! partial tick is carried across block boundaries — timing is sample-accurate
//! even with a host that changes block size mid-render.
//!
//! # Contract
//!
//! Every processor is allocation-free, lock-free and panic-free inside
//! `process`. Allocation is confined to `compile`/`set_html`/`set_label` and to
//! state deserialisation, all of which run on the UI thread.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::Arc;

pub mod color_mapper;
pub mod control_surface;
pub mod html_notebook;
pub mod key_mapper;
pub mod keyboard_splitter;
pub mod level_scaler;
pub mod sequencer;
pub mod util;
pub mod vfx_script;
pub mod xyz_controller;

pub use color_mapper::{ColorMapperPlugin, ColorMapperProcessor};
pub use control_surface::{ControlSurfacePlugin, ControlSurfaceProcessor};
pub use html_notebook::{HtmlNotebookPlugin, HtmlNotebookProcessor};
pub use key_mapper::{KeyMapperPlugin, KeyMapperProcessor};
pub use keyboard_splitter::{KeyboardSplitterPlugin, KeyboardSplitterProcessor};
pub use level_scaler::{LevelScalerPlugin, LevelScalerProcessor};
pub use sequencer::{SequencerPlugin, SequencerProcessor};
pub use vfx_script::{ScriptPlugin, ScriptProcessor};
pub use xyz_controller::{XyzControllerPlugin, XyzControllerProcessor};

/// Registers all nine VFX plugins and returns how many were accepted.
///
/// Duplicate ids (a second registration into the same registry) are counted as
/// failures, so the return value is the number of new entries.
pub fn register_all(registry: &mut fs_plugin_api::Registry) -> usize {
    let mut n = 0;
    if registry.register(Arc::new(ControlSurfacePlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(XyzControllerPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(ColorMapperPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(KeyMapperPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(KeyboardSplitterPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(LevelScalerPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(ScriptPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(SequencerPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(HtmlNotebookPlugin::new())) {
        n += 1;
    }
    n
}

/// Every plugin id this crate ships, in registration order.
pub const PLUGIN_IDS: [&str; 9] = [
    "studio.ferrous.control_surface",
    "studio.ferrous.xyz_controller",
    "studio.ferrous.vfx_color_mapper",
    "studio.ferrous.vfx_key_mapper",
    "studio.ferrous.vfx_keyboard_splitter",
    "studio.ferrous.vfx_level_scaler",
    "studio.ferrous.vfx_script",
    "studio.ferrous.vfx_sequencer",
    "studio.ferrous.html_notebook",
];

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, ParamInfo, PluginKind, ProcessContext, Registry};

    fn ctx(frames: usize, beats: f64, playing: bool) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 128.0,
            position_beats: beats,
            playing,
        }
    }

    #[test]
    fn registers_nine() {
        let mut r = Registry::new();
        assert_eq!(register_all(&mut r), 9);
        assert_eq!(r.len(), 9);
        assert_eq!(register_all(&mut r), 0, "second call must be a no-op");
    }

    #[test]
    fn ids_are_unique_and_present() {
        let mut r = Registry::new();
        register_all(&mut r);
        for id in PLUGIN_IDS {
            assert!(r.find(id).is_some(), "missing {id}");
        }
        assert_eq!(r.len(), PLUGIN_IDS.len());
    }

    #[test]
    fn every_plugin_is_a_utility_in_one_category() {
        let mut r = Registry::new();
        register_all(&mut r);
        assert_eq!(r.by_kind(PluginKind::Utility).len(), 9);
        assert_eq!(r.by_kind(PluginKind::Effect).len(), 0);
        assert_eq!(r.by_kind(PluginKind::Instrument).len(), 0);
        assert_eq!(r.categories(), vec![String::from("Utility")]);
        assert_eq!(r.in_category("Utility").len(), 9);
    }

    #[test]
    fn every_plugin_has_a_stable_metadata_shape() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            let info = plugin.info();
            assert_eq!(info.vendor, "Ferrous Studio");
            assert_eq!(info.version_string(), "1.0.0");
            assert!(!info.description.is_empty());
            assert!(!info.params.is_empty());
            assert_eq!(info.inputs.len(), 1);
            assert_eq!(info.outputs.len(), 1);
            // Ids must be unique within a plugin.
            let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
            ids.sort_unstable();
            let before = ids.len();
            ids.dedup();
            assert_eq!(before, ids.len(), "duplicate param id in {}", info.id);
            // Names must be unique too: the browser shows them as a list.
            let mut names: Vec<&str> = info.params.iter().map(|p| p.name.as_str()).collect();
            names.sort_unstable();
            let before = names.len();
            names.dedup();
            assert_eq!(before, names.len(), "duplicate param name in {}", info.id);
        }
    }

    #[test]
    fn param_ranges_are_sane() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            for p in &plugin.info().params {
                assert!(p.min < p.max, "{}/{}: min >= max", plugin.info().id, p.name);
                assert!(
                    p.default >= p.min && p.default <= p.max,
                    "{}/{}: default outside range",
                    plugin.info().id,
                    p.name
                );
                if p.is_stepped() {
                    assert!(
                        p.steps >= 2,
                        "{}/{}: stepped with <2 steps",
                        plugin.info().id,
                        p.name
                    );
                }
                if p.flags & fs_plugin_api::PARAM_READONLY != 0 {
                    assert!(
                        p.flags & fs_plugin_api::PARAM_AUTOMATABLE == 0,
                        "{}/{}: readonly params must not be automatable",
                        plugin.info().id,
                        p.name
                    );
                }
            }
        }
    }

    #[test]
    fn stepped_params_quantise_onto_their_grid() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            for p in plugin.info().params.iter().filter(|p| p.is_stepped()) {
                let mut probe = ParamInfo::clone(p);
                probe.steps = p.steps;
                for i in 0..p.steps {
                    let t = i as f32 / (p.steps - 1).max(1) as f32;
                    let v = p.min + t * (p.max - p.min);
                    let q = p.sanitize(v);
                    assert!(
                        (q - v).abs() < 1e-4,
                        "{}/{}: grid point {i} moved {v} -> {q}",
                        plugin.info().id,
                        p.name
                    );
                }
            }
        }
    }

    /// Every plugin that claims pass-through must leave the buffer untouched.
    #[test]
    fn all_passthrough_plugins_are_bit_exact() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            // The level scaler is the one plugin that scales audio.
            if plugin.info().id == "studio.ferrous.vfx_level_scaler" {
                continue;
            }
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 1024);
            // Sweep every parameter to a non-default value first.
            for p in &plugin.info().params {
                if p.flags & fs_plugin_api::PARAM_READONLY == 0 {
                    proc.set_param(p.id, p.max);
                }
            }
            let mut l: Vec<f32> = (0..1024)
                .map(|i| ((i as f32) * 0.013_7).sin() * 0.75 - 0.125)
                .collect();
            let mut rr: Vec<f32> = (0..1024)
                .map(|i| ((i as f32) * 0.029_1).cos() * 0.5 + 0.062_5)
                .collect();
            // Include values a naive implementation would normalise away.
            l[0] = -0.0;
            rr[0] = f32::MIN_POSITIVE; // denormal
            l[1] = 0.0;
            rr[1] = -1.0;
            let (lb, rb) = (l.clone(), rr.clone());
            let c = ctx(1024, 3.25, true);
            for _ in 0..16 {
                proc.process(
                    AudioBuffer {
                        left: &mut l,
                        right: &mut rr,
                    },
                    &c,
                );
            }
            for i in 0..l.len() {
                assert_eq!(
                    l[i].to_bits(),
                    lb[i].to_bits(),
                    "{}: left[{i}] changed",
                    plugin.info().id
                );
                assert_eq!(
                    rr[i].to_bits(),
                    rb[i].to_bits(),
                    "{}: right[{i}] changed",
                    plugin.info().id
                );
            }
        }
    }

    /// No plugin may emit NaN, Inf or a denormal blow-up over a second of audio
    /// while every parameter is swept across its full range.
    #[test]
    fn no_nan_over_a_second_across_all_plugins() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            let info = plugin.info();
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 512);
            let mut l = vec![0.0f32; 512];
            let mut rr = vec![0.0f32; 512];
            // 48000 / 512 = 93.75 -> 94 blocks is slightly over a second.
            for block in 0..94 {
                for p in &info.params {
                    if p.flags & fs_plugin_api::PARAM_READONLY != 0 {
                        continue;
                    }
                    // Alternate between the extremes so every branch is hit.
                    let v = if block % 2 == 0 { p.min } else { p.max };
                    proc.set_param(p.id, v);
                }
                for (i, s) in l.iter_mut().enumerate() {
                    *s = ((block * 512 + i) as f32 * 0.01).sin() * 0.9;
                }
                for (i, s) in rr.iter_mut().enumerate() {
                    *s = ((block * 512 + i) as f32 * 0.017).cos() * 0.9;
                }
                let c = ctx(512, block as f64 * 0.25, true);
                proc.process(
                    AudioBuffer {
                        left: &mut l,
                        right: &mut rr,
                    },
                    &c,
                );
                for v in l.iter().chain(rr.iter()) {
                    assert!(v.is_finite(), "{}: non-finite sample", info.id);
                }
            }
        }
    }

    /// Every parameter at its minimum, then at its maximum, must be finite and
    /// must not panic. This is the "knob at the end of its travel" sweep.
    #[test]
    fn every_param_extreme_is_finite_and_safe() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            let info = plugin.info();
            for p in &info.params {
                for extreme in [p.min, p.max, p.min - 1e6, p.max + 1e6] {
                    let mut proc = plugin.create();
                    proc.prepare(48_000.0, 64);
                    proc.set_param(p.id, extreme);
                    let mut l = vec![0.5f32; 64];
                    let mut rr = vec![0.5f32; 64];
                    let c = ctx(64, 1.0, true);
                    proc.process(
                        AudioBuffer {
                            left: &mut l,
                            right: &mut rr,
                        },
                        &c,
                    );
                    assert!(l.iter().chain(rr.iter()).all(|v| v.is_finite()));
                    assert!(proc.get_param(p.id).is_finite(), "{} / {}", info.id, p.name);
                    assert_eq!(proc.latency_samples(), 0, "{}: latency", info.id);
                }
            }
        }
    }

    /// Unknown parameter ids must be ignored, never indexed into.
    #[test]
    fn unknown_param_ids_are_inert() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 32);
            for id in [u32::MAX, 9_999, 500] {
                proc.set_param(id, 0.5);
                assert_eq!(proc.get_param(id), 0.0);
            }
        }
    }

    /// A block larger than the declared maximum must not panic either.
    #[test]
    fn oversized_block_is_safe() {
        let mut r = Registry::new();
        register_all(&mut r);
        for plugin in r.all() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 256);
            let mut l = vec![0.25f32; 8192];
            let mut rr = vec![0.25f32; 8192];
            let c = ctx(8192, 0.0, true);
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut rr,
                },
                &c,
            );
            assert!(l.iter().all(|v| v.is_finite()));
        }
    }
}
