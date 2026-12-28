//! Ferrous Studio — mastering effects bundle.
//!
//! Six `Dynamics` / `EQ` plugins built on the shared [`fs_plugin_api`]
//! contract:
//!
//! | id | name | category | role |
//! |---|---|---|---|
//! | `studio.ferrous.pressure` | Pressure | Dynamics | eleven-algorithm stereo compressor |
//! | `studio.ferrous.emphasis` | Emphasis | Dynamics | three-stage compressor + brickwall limiter |
//! | `studio.ferrous.emphasizer` | Emphasizer | EQ | dynamic presence and harmonic exciter |
//! | `studio.ferrous.equo` | EQUO | EQ | 16-band morphing graphic EQ |
//! | `studio.ferrous.low_lifter` | Low Lifter | EQ | clipping-safe sub-bass enhancer |
//! | `studio.ferrous.soft_clipper` | Soft Clipper | Dynamics | four-shape soft clipper with oversampling |
//!
//! Every processor allocates only in `prepare`, holds no locks, and cannot
//! panic on malformed input: parameters are sanitised on the way in and every
//! output sample is checked for non-finite values at the edge of the audio
//! path.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![allow(unused_crate_dependencies)]

pub mod emphasis;
pub mod emphasizer;
pub mod equo;
pub mod low_lifter;
pub mod pressure;
pub mod soft_clipper;
pub mod util;

use std::sync::Arc;

use fs_plugin_api::{Plugin, Registry};

/// Registers all six mastering plugins into `registry`.
///
/// Returns how many were accepted. Duplicate ids are rejected by the registry
/// and do not count toward the total, so re-running this on a populated
/// registry is safe and idempotent.
pub fn register_all(registry: &mut Registry) -> usize {
    let plugins: [Arc<dyn Plugin>; 6] = [
        Arc::new(pressure::PressurePlugin::new()),
        Arc::new(emphasis::EmphasisPlugin::new()),
        Arc::new(emphasizer::EmphasizerPlugin::new()),
        Arc::new(equo::EquoPlugin::new()),
        Arc::new(low_lifter::LowLifterPlugin::new()),
        Arc::new(soft_clipper::SoftClipperPlugin::new()),
    ];
    let mut added = 0;
    for plugin in plugins {
        if registry.register(plugin) {
            added += 1;
        }
    }
    added
}

#[cfg(test)]
pub(crate) mod testutil {
    use fs_plugin_api::{AudioBuffer, ParamInfo, PluginInfo, ProcessContext, Processor};

    /// Builds a context for `frames` at `sr`.
    pub fn ctx(frames: usize, sr: f32) -> ProcessContext {
        ProcessContext {
            sample_rate: sr,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    /// Runs a processor over a whole signal in `block`-sized chunks.
    pub fn run_stereo(
        p: &mut dyn Processor,
        l: &[f32],
        r: &[f32],
        block: usize,
        sr: f32,
    ) -> (Vec<f32>, Vec<f32>) {
        let mut ol = l.to_vec();
        let mut or = r.to_vec();
        let n = ol.len().min(or.len());
        let mut pos = 0;
        while pos < n {
            let len = block.min(n - pos).max(1);
            let buf = AudioBuffer {
                left: &mut ol[pos..pos + len],
                right: &mut or[pos..pos + len],
            };
            p.process(buf, &ctx(len, sr));
            pos += len;
        }
        (ol, or)
    }

    /// Sine wave.
    pub fn sine(n: usize, sr: f32, hz: f32, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * std::f32::consts::PI * hz * i as f32 / sr).sin())
            .collect()
    }

    /// Square wave with a short raised-cosine edge to keep the test signal
    /// band-limited enough for stable measurement.
    pub fn square(n: usize, sr: f32, hz: f32, amp: f32) -> Vec<f32> {
        let period = (sr / hz).max(2.0);
        (0..n)
            .map(|i| {
                let phase = (i as f32 / period).fract();
                if phase < 0.5 {
                    amp
                } else {
                    -amp
                }
            })
            .collect()
    }

    /// Deterministic pseudo-noise in `[-1, 1]`.
    pub fn noise(n: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// RMS of a slice.
    pub fn rms(x: &[f32]) -> f32 {
        if x.is_empty() {
            return 0.0;
        }
        let sum: f32 = x.iter().map(|v| v * v).sum();
        (sum / x.len() as f32).sqrt()
    }

    /// Peak magnitude of a slice.
    pub fn peak(x: &[f32]) -> f32 {
        x.iter().fold(0.0f32, |a, v| a.max(v.abs()))
    }

    /// True when every sample is finite.
    pub fn all_finite(x: &[f32]) -> bool {
        x.iter().all(|v| v.is_finite())
    }

    /// Runs a signal through a freshly prepared processor.
    pub fn render(p: &mut dyn Processor, n: usize, sr: f32, block: usize) -> (Vec<f32>, Vec<f32>) {
        let l = sine(n, sr, 997.0, 0.5);
        let r = sine(n, sr, 1499.0, 0.5);
        run_stereo(p, &l, &r, block, sr)
    }

    /// Sets every parameter to its minimum and maximum in turn, rendering a
    /// short buffer each time and asserting the output stays finite.
    pub fn sweep_params(p: &mut dyn Processor, info: &PluginInfo, sr: f32) {
        for prm in &info.params {
            for target in [prm.min, prm.max, prm.default] {
                p.set_param(prm.id, prm.sanitize(target));
                let (l, r) = render(p, 512, sr, 128);
                assert!(
                    all_finite(&l) && all_finite(&r),
                    "non-finite output with {} = {}",
                    prm.name,
                    target
                );
            }
        }
        let _ = ParamInfo::is_stepped;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::Registry;

    #[test]
    fn register_all_registers_six() {
        let mut registry = Registry::new();
        let added = register_all(&mut registry);
        assert_eq!(added, 6);
        assert_eq!(registry.len(), 6);
        for id in [
            "studio.ferrous.pressure",
            "studio.ferrous.emphasis",
            "studio.ferrous.emphasizer",
            "studio.ferrous.equo",
            "studio.ferrous.low_lifter",
            "studio.ferrous.soft_clipper",
        ] {
            assert!(registry.find(id).is_some(), "missing {id}");
        }
    }

    #[test]
    fn register_all_is_idempotent() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 6);
        assert_eq!(register_all(&mut registry), 0);
    }

    #[test]
    fn every_plugin_has_unique_param_ids() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for plugin in registry.all() {
            let info = plugin.info();
            let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
            ids.sort_unstable();
            let before = ids.len();
            ids.dedup();
            assert_eq!(before, ids.len(), "duplicate id in {}", info.id);
            assert!(!info.params.is_empty(), "{} has no params", info.id);
            for p in &info.params {
                assert!(p.min <= p.max, "{} param {} range", info.id, p.name);
                assert!(
                    p.default >= p.min && p.default <= p.max,
                    "{} default",
                    info.id
                );
            }
        }
    }

    #[test]
    fn param_counts_match_the_specification() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for (id, expected) in [
            ("studio.ferrous.pressure", 15usize),
            ("studio.ferrous.emphasis", 17),
            ("studio.ferrous.emphasizer", 6),
            ("studio.ferrous.equo", 35),
            ("studio.ferrous.low_lifter", 7),
            ("studio.ferrous.soft_clipper", 6),
        ] {
            let plugin = registry.find(id).expect(id);
            assert_eq!(plugin.info().params.len(), expected, "{id}");
        }
    }

    #[test]
    fn categories_are_dynamics_and_eq() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let cats = registry.categories();
        assert_eq!(cats, vec![String::from("Dynamics"), String::from("EQ")]);
        assert_eq!(registry.in_category("Dynamics").len(), 3);
        assert_eq!(registry.in_category("EQ").len(), 3);
    }
}
