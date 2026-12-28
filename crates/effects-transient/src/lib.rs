//! Ferrous Studio — transient and time-manipulation effects bundle.
//!
//! Five plugins sharing one allocation-free DSP core:
//!
//! | id | name | category | role |
//! |---|---|---|---|
//! | [`transient::PLUGIN_ID`] | Transient Processor | Dynamics | dual-envelope attack/sustain shaper |
//! | [`transmitter::PLUGIN_ID`] | Transmitter | Dynamics | transient/sustain splitter with per-path processing |
//! | [`transporter::PLUGIN_ID`] | Transporter | Time | tempo-locked slice replays |
//! | [`tuner::PLUGIN_ID`] | Tuner | Utility | autocorrelation pitch readout, bit-exact pass-through |
//! | [`spreader::PLUGIN_ID`] | Spreader | Spatial | mono-compatible stereo widener |
//!
//! Every processor allocates only in `prepare`, never in `process`, holds no
//! locks, and cannot panic: parameters are sanitised on the way in, every
//! buffer index is wrapped, and the audio path is checked for non-finite values
//! at the edges.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
// `fs-model` is part of the bundle's declared dependency surface; the
// processors themselves only need the plugin ABI.
#![allow(unused_crate_dependencies)]

pub mod spreader;
pub mod transient;
pub mod transmitter;
pub mod transporter;
pub mod tuner;
pub mod util;

use std::sync::Arc;

use fs_plugin_api::{Plugin, Registry};

/// Registers every plugin in this bundle into `registry`.
///
/// Returns how many were accepted. Duplicate ids are rejected by the registry
/// and do not count toward the total, so re-running this on a populated
/// registry is safe and idempotent.
pub fn register_all(registry: &mut Registry) -> usize {
    let plugins: [Arc<dyn Plugin>; 5] = [
        Arc::new(transient::TransientPlugin::new()),
        Arc::new(transmitter::TransmitterPlugin::new()),
        Arc::new(transporter::TransporterPlugin::new()),
        Arc::new(tuner::TunerPlugin::new()),
        Arc::new(spreader::SpreaderPlugin::new()),
    ];
    let mut added = 0;
    for plugin in plugins {
        if registry.register(plugin) {
            added += 1;
        }
    }
    added
}

/// Test-only helpers shared by the per-effect test modules.
#[cfg(test)]
pub(crate) mod testutil {
    use fs_plugin_api::{AudioBuffer, ProcessContext, Processor};

    /// Sample rate used by every test.
    pub const SR: f32 = 48_000.0;

    /// A transport context for a block of `frames`.
    pub fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    /// Root-mean-square of a slice.
    pub fn rms(x: &[f32]) -> f32 {
        if x.is_empty() {
            return 0.0;
        }
        let sum: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        (sum / x.len() as f64).sqrt() as f32
    }

    /// True when every sample is finite.
    pub fn all_finite(x: &[f32]) -> bool {
        x.iter().all(|v| v.is_finite())
    }

    /// Runs a mono signal through a processor and returns the left output.
    pub fn run_stereo(proc: &mut dyn Processor, input: &[f32], block: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(input.len());
        let mut pos = 0;
        while pos < input.len() {
            let n = block.min(input.len() - pos);
            let mut l = input[pos..pos + n].to_vec();
            let mut r = input[pos..pos + n].to_vec();
            let c = ctx(n);
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &c);
            out.extend_from_slice(&l);
            pos += n;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::PluginKind;

    #[test]
    fn register_all_registers_five() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 5);
        assert_eq!(registry.len(), 5);
    }

    #[test]
    fn register_all_is_idempotent() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 5);
        assert_eq!(register_all(&mut registry), 0);
        assert_eq!(registry.len(), 5);
    }

    #[test]
    fn ids_and_categories_are_exact() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let expected = [
            ("studio.ferrous.transient", "Dynamics"),
            ("studio.ferrous.transmitter", "Dynamics"),
            ("studio.ferrous.transporter", "Time"),
            ("studio.ferrous.tuner", "Utility"),
            ("studio.ferrous.spreader", "Spatial"),
        ];
        for (id, cat) in expected {
            let p = registry.find(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(p.info().category, cat, "{id} category");
            assert!(!p.info().params.is_empty());
            assert!(!p.info().outputs.is_empty());
        }
        assert_eq!(registry.in_category("Dynamics").len(), 2);
    }

    #[test]
    fn parameter_counts_are_stable() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let expected = [
            ("studio.ferrous.transient", 6usize),
            ("studio.ferrous.transmitter", 13),
            ("studio.ferrous.transporter", 6),
            ("studio.ferrous.tuner", 8),
            ("studio.ferrous.spreader", 6),
        ];
        for (id, n) in expected {
            let p = registry.find(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(p.info().params.len(), n, "{id} param count");
        }
        let total: usize = registry.all().iter().map(|p| p.info().params.len()).sum();
        assert_eq!(total, 39);
    }

    #[test]
    fn tuner_is_a_utility_the_rest_are_effects() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        assert_eq!(registry.by_kind(PluginKind::Utility).len(), 1);
        assert_eq!(registry.by_kind(PluginKind::Effect).len(), 4);
    }

    #[test]
    fn param_ids_are_unique_and_defaults_legal() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for p in registry.all() {
            let info = p.info();
            let mut ids: Vec<u32> = info.params.iter().map(|x| x.id).collect();
            let before = ids.len();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(before, ids.len(), "duplicate param id in {}", info.id);
            for prm in &info.params {
                assert!(prm.default >= prm.min && prm.default <= prm.max);
                assert_eq!(prm.sanitize(prm.default), prm.default);
                assert!(!prm.name.is_empty());
            }
        }
    }

    #[test]
    fn every_processor_prepares_and_reads_finite_params() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for p in registry.all() {
            let mut proc = p.create();
            proc.prepare(48_000.0, 512);
            for prm in &p.info().params {
                assert!(
                    proc.get_param(prm.id).is_finite(),
                    "{} {}",
                    p.info().id,
                    prm.name
                );
            }
        }
    }

    #[test]
    fn all_params_at_extremes_never_panic_or_go_non_finite() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let input: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f32 / 48_000.0;
                0.4 * (2.0 * std::f32::consts::PI * 180.0 * t).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 3.0 * t).sin()
            })
            .collect();
        for p in registry.all() {
            for &v in &[0.0f32, 1.0] {
                let mut proc = p.create();
                proc.prepare(48_000.0, 256);
                for prm in &p.info().params {
                    if prm.flags & fs_plugin_api::PARAM_READONLY == 0 {
                        let value = if v > 0.5 { prm.max } else { prm.min };
                        proc.set_param(prm.id, prm.sanitize(value));
                    }
                }
                let out = testutil::run_stereo(proc.as_mut(), &input, 256);
                assert_eq!(out.len(), 48_000);
                assert!(
                    testutil::all_finite(&out),
                    "non-finite output in {} at extreme {v}",
                    p.info().id
                );
            }
        }
    }
}
