//! Ferrous Studio — extra visual utility plugins.
//!
//! Four pass-through utilities that give the app something to draw. None of
//! them touch a GPU, a window or a UI toolkit: they hand back plain data and
//! geometry, and the app renders it.
//!
//! * [`big_clock`] — transport readout in bars/beats/ticks/seconds/samples.
//! * [`video_player`] — timeline-sync data model for video playback.
//! * [`zge_visualizer`] — bounded scene-graph generator with eight presets.
//! * [`spectroman`] — spectrum analyser built on the local radix-2 FFT.
//! * [`fft`] — the hand-written transform the analyser uses.
//!
//! Every processor preallocates in `prepare` and never allocates, locks or
//! panics inside `process`. Audio is passed through bit-exactly.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![allow(unused_crate_dependencies)]

pub mod big_clock;
pub mod fft;
pub mod spectroman;
pub mod video_player;
pub mod zge_visualizer;

use std::sync::Arc;

use fs_plugin_api::{
    ParamInfo, Registry, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

pub use big_clock::{BigClockPlugin, BigClockProcessor, ClockFormat, TimeCode, TICKS_PER_BEAT};
pub use spectroman::{SpectromanPlugin, SpectromanProcessor, MAX_BANDS, MAX_FFT, MIN_FFT};
pub use video_player::{VideoPlayerPlugin, VideoPlayerProcessor, VideoTrack};
pub use zge_visualizer::{Node, Preset, Scene, VisualizerPlugin, VisualizerProcessor, MAX_NODES};

/// Registers all four plugins and returns how many the registry accepted.
///
/// Returns `4` on a fresh registry, fewer when an id is already taken.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut count = 0;
    if registry.register(Arc::new(BigClockPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(VideoPlayerPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(VisualizerPlugin::new())) {
        count += 1;
    }
    if registry.register(Arc::new(SpectromanPlugin::new())) {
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

/// Builds a stepped (discrete) parameter descriptor.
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

/// Smooth, automatable continuous parameter.
pub(crate) fn smooth(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
) -> ParamInfo {
    param(
        id,
        name,
        unit,
        min,
        max,
        default,
        PARAM_AUTOMATABLE | PARAM_SMOOTH,
        0,
    )
}

/// Smooth, automatable, bipolar continuous parameter.
pub(crate) fn bipolar(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
) -> ParamInfo {
    param(
        id,
        name,
        unit,
        min,
        max,
        default,
        PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
        0,
    )
}

/// Logarithmic, smooth, automatable parameter.
pub(crate) fn log_smooth(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
) -> ParamInfo {
    param(
        id,
        name,
        unit,
        min,
        max,
        default,
        PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
        0,
    )
}

/// Replaces a non-finite value with `fallback`.
pub(crate) fn finite_or(v: f32, fallback: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        fallback
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, PluginKind, ProcessContext};

    fn ctx(frames: usize, beats: f64) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: beats,
            playing: true,
        }
    }

    #[test]
    fn register_all_registers_four() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 4);
        assert_eq!(reg.len(), 4);
        assert_eq!(register_all(&mut reg), 0);
    }

    #[test]
    fn every_plugin_is_a_utility_with_unique_id_and_params() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        let ids = [
            "studio.ferrous.big_clock",
            "studio.ferrous.video_player",
            "studio.ferrous.zge_visualizer",
            "studio.ferrous.spectroman",
        ];
        for id in ids {
            let p = reg.find(id).expect("plugin present");
            let info = p.info();
            assert_eq!(info.kind, PluginKind::Utility);
            assert_eq!(info.category, "Utility");
            assert_eq!(info.inputs.len(), 1);
            assert_eq!(info.outputs.len(), 1);
            assert!(info.params.len() >= 4, "{id} has few params");
            let mut seen: Vec<u32> = Vec::new();
            for prm in &info.params {
                assert!(
                    !seen.contains(&prm.id),
                    "{id} duplicate param id {}",
                    prm.id
                );
                seen.push(prm.id);
                assert!(prm.min <= prm.max, "{id} param {} min>max", prm.id);
                assert!(
                    prm.default >= prm.min && prm.default <= prm.max,
                    "{id} default out of range"
                );
                assert!(!prm.name.is_empty());
            }
        }
    }

    #[test]
    fn all_four_pass_audio_through_bit_exactly() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all().iter() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 512);
            let mut l: Vec<f32> = (0..512).map(|i| (i as f32 * 0.017).sin() * 0.6).collect();
            let mut r: Vec<f32> = (0..512).map(|i| (i as f32 * 0.011).cos() * 0.4).collect();
            let want_l = l.clone();
            let want_r = r.clone();
            for _ in 0..8 {
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &ctx(512, 3.5));
            }
            for i in 0..512 {
                assert_eq!(
                    l[i].to_bits(),
                    want_l[i].to_bits(),
                    "{} left at {i}",
                    plugin.info().id
                );
                assert_eq!(
                    r[i].to_bits(),
                    want_r[i].to_bits(),
                    "{} right at {i}",
                    plugin.info().id
                );
            }
        }
    }

    #[test]
    fn every_param_extreme_is_finite_and_panics_free() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all().iter() {
            let info = plugin.info().clone();
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 256);
            for prm in &info.params {
                for v in [
                    prm.min,
                    prm.max,
                    prm.min - 10.0,
                    prm.max + 10.0,
                    f32::NAN,
                    f32::INFINITY,
                ] {
                    proc.set_param(prm.id, v);
                    let got = proc.get_param(prm.id);
                    assert!(got.is_finite(), "{} param {} -> {got}", info.id, prm.id);
                }
            }
        }
    }

    #[test]
    fn no_nan_or_inf_over_48k_samples() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all().iter() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 512);
            for prm in &plugin.info().params {
                proc.set_param(prm.id, prm.max);
            }
            let mut l = vec![0.0f32; 512];
            let mut r = vec![0.0f32; 512];
            let mut total = 0usize;
            let mut phase = 0.0f64;
            while total < 48_000 {
                for i in 0..512 {
                    let s = (phase + i as f64 * 0.02).sin() as f32 * 0.5;
                    l[i] = s;
                    r[i] = s;
                }
                phase += 512.0 * 0.02;
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &ctx(512, total as f64 / 24_000.0));
                for i in 0..512 {
                    assert!(l[i].is_finite(), "{} non-finite left", plugin.info().id);
                    assert!(r[i].is_finite(), "{} non-finite right", plugin.info().id);
                }
                total += 512;
            }
        }
    }
}
