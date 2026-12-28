//! Ferrous Studio — dynamics effects bundle.
//!
//! Five `Dynamics` plugins sharing one allocation-free DSP core:
//!
//! | id | name | role |
//! |---|---|---|
//! | [`compressor::PLUGIN_ID`] | Compressor | soft-knee, look-ahead, side-chain HPF |
//! | [`limiter::PLUGIN_ID`] | Limiter | look-ahead brickwall with ceiling |
//! | [`multiband::PLUGIN_ID`] | Multiband | 3-band LR4 compressor, exact band sum |
//! | [`ott::PLUGIN_ID`] | OTT | upward + downward 3-band compression |
//! | [`gate::PLUGIN_ID`] | Gate | hold + hysteresis noise gate |
//!
//! Every processor allocates only in `prepare`, never in `process`, holds no
//! locks, and cannot panic on malformed input: parameters are sanitised on the
//! way in and the audio path is checked for non-finite values at the edges.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
// `fs-model` is part of the bundle's declared dependency surface: host
// integrations read the same project types the rest of the workspace uses.
// The dynamics processors themselves only need the plugin ABI.
#![allow(unused_crate_dependencies)]

pub mod compressor;
pub mod gate;
pub mod limiter;
pub mod multiband;
pub mod ott;
pub mod util;

use std::sync::Arc;

use fs_plugin_api::{Plugin, Registry};

/// Registers every dynamics plugin into `registry`.
///
/// Returns how many were accepted. Duplicate ids are rejected by the registry
/// and do not count toward the total, so re-running this on a populated
/// registry is safe and idempotent.
pub fn register_all(registry: &mut Registry) -> usize {
    let plugins: [Arc<dyn Plugin>; 5] = [
        Arc::new(compressor::CompressorPlugin::new()),
        Arc::new(limiter::LimiterPlugin::new()),
        Arc::new(multiband::MultibandPlugin::new()),
        Arc::new(ott::OttPlugin::new()),
        Arc::new(gate::GatePlugin::new()),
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

    /// Mono sine generator.
    pub fn sine(freq: f32, amp: f32, frames: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / SR;
            out.push(amp * (2.0 * std::f32::consts::PI * freq * t).sin());
        }
        out
    }

    /// Root-mean-square of a slice.
    pub fn rms(x: &[f32]) -> f32 {
        if x.is_empty() {
            return 0.0;
        }
        let sum: f64 = x.iter().map(|v| (*v as f64) * (*v as f64)).sum();
        (sum / x.len() as f64).sqrt() as f32
    }

    /// Pushes a mono signal through a processor in `block`-sized chunks and
    /// returns the output.
    pub fn run_mono(proc: &mut Box<dyn Processor>, input: &[f32], block: usize) -> Vec<f32> {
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

    /// True when every sample is finite.
    pub fn all_finite(x: &[f32]) -> bool {
        x.iter().all(|v| v.is_finite())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::PluginKind;

    #[test]
    fn register_all_registers_five() {
        let mut registry = Registry::new();
        let n = register_all(&mut registry);
        assert_eq!(n, 5, "expected 5 registrations, got {n}");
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
    fn every_plugin_is_a_dynamics_effect() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        assert_eq!(registry.in_category("Dynamics").len(), 5);
        assert_eq!(registry.by_kind(PluginKind::Effect).len(), 5);
        for p in registry.all() {
            let info = p.info();
            assert!(info.id.starts_with("studio.ferrous."), "bad id {}", info.id);
            assert!(!info.params.is_empty());
            assert!(!info.inputs.is_empty());
            assert!(!info.outputs.is_empty());
            // Parameter ids must be unique.
            let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
            let before = ids.len();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(before, ids.len(), "duplicate param id in {}", info.id);
        }
    }

    #[test]
    fn every_plugin_creates_a_processor() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for p in registry.all() {
            let mut proc = p.create();
            proc.prepare(48_000.0, 512);
            let info = p.info();
            for param in &info.params {
                let v = proc.get_param(param.id);
                assert!(v.is_finite(), "{} param {} not finite", info.id, param.name);
            }
        }
    }

    #[test]
    fn default_params_are_in_range() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for p in registry.all() {
            for param in &p.info().params {
                assert!(
                    param.default >= param.min && param.default <= param.max,
                    "{} {} default {} outside [{}, {}]",
                    p.info().id,
                    param.name,
                    param.default,
                    param.min,
                    param.max
                );
                assert_eq!(param.sanitize(param.default), param.default);
            }
        }
    }
}
