//! Ferrous Studio — vocal effects.
//!
//! Five processors built against the [`fs_plugin_api`] contract:
//!
//! * `studio.ferrous.vocoder` — band-split vocoder with an internal modulator.
//! * `studio.ferrous.pitch_shift` — granular PSOLA-style transposer.
//! * `studio.ferrous.autotune` — autocorrelation pitch correction.
//! * `studio.ferrous.formant` — morphing vowel filter bank.
//! * `studio.ferrous.deesser` — split-band sibilance compressor.
//!
//! Every processor preallocates its working buffers in `prepare` and performs
//! no allocation, locking or panicking inside `process`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::Arc;

// The vocal crate is part of the Ferrous Studio model surface; keep the shared
// model linked so downstream feature wiring can use it from this crate.
use fs_model as _;
use fs_plugin_api::Registry;

pub mod autotune;
pub mod deesser;
pub mod formant;
pub mod pitch_shift;
pub mod util;
pub mod vocoder;

pub use autotune::{AutoTunePlugin, AutoTuneProcessor};
pub use deesser::{DeEsserPlugin, DeEsserProcessor};
pub use formant::{FormantPlugin, FormantProcessor};
pub use pitch_shift::{PitchShiftPlugin, PitchShiftProcessor};
pub use vocoder::{VocoderPlugin, VocoderProcessor};

/// Registers every vocal effect in `registry`.
///
/// Duplicate ids are ignored by the registry; the return value is the number
/// of plugins that were actually added.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut added = 0;
    if registry.register(Arc::new(VocoderPlugin::new())) {
        added += 1;
    }
    if registry.register(Arc::new(PitchShiftPlugin::new())) {
        added += 1;
    }
    if registry.register(Arc::new(AutoTunePlugin::new())) {
        added += 1;
    }
    if registry.register(Arc::new(FormantPlugin::new())) {
        added += 1;
    }
    if registry.register(Arc::new(DeEsserPlugin::new())) {
        added += 1;
    }
    added
}

#[cfg(test)]
pub(crate) mod testutil {
    //! Helpers shared by the per-effect test modules.

    use fs_plugin_api::{AudioBuffer, PluginInfo, ProcessContext, Processor};

    /// Test sample rate.
    pub const SR: f32 = 48_000.0;

    /// Builds a process context for one block.
    pub fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    /// Renders a mono signal in fixed blocks and returns the left output.
    pub fn run(proc: &mut dyn Processor, input: &[f32], block: usize) -> Vec<f32> {
        let block = block.max(1);
        let mut out = Vec::with_capacity(input.len());
        let mut l = vec![0.0f32; block];
        let mut r = vec![0.0f32; block];
        let mut pos = 0;
        while pos < input.len() {
            let n = block.min(input.len() - pos);
            l[..n].copy_from_slice(&input[pos..pos + n]);
            r[..n].copy_from_slice(&input[pos..pos + n]);
            {
                let buf = AudioBuffer {
                    left: &mut l[..n],
                    right: &mut r[..n],
                };
                proc.process(buf, &ctx(n));
            }
            out.extend_from_slice(&l[..n]);
            pos += n;
        }
        out
    }

    /// Sine generator at [`SR`].
    pub fn sine(freq: f32, amp: f32, frames: usize) -> Vec<f32> {
        (0..frames)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / SR).sin() * amp)
            .collect()
    }

    /// Deterministic white noise in `-1..1`.
    pub fn noise(frames: usize, seed: u32) -> Vec<f32> {
        let mut s = seed | 1;
        (0..frames)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                (s as f32 / u32::MAX as f32) * 2.0 - 1.0
            })
            .collect()
    }

    /// Mixed tone plus a little noise, used for stress tests.
    pub fn probe_signal(frames: usize) -> Vec<f32> {
        let tone = sine(220.0, 0.3, frames);
        let n = noise(frames, 0xDEAD_BEEF);
        tone.iter()
            .zip(n.iter())
            .map(|(a, b)| a + 0.1 * b)
            .collect()
    }

    /// RMS of a slice.
    pub fn rms(x: &[f32]) -> f32 {
        (x.iter().map(|v| v * v).sum::<f32>() / x.len().max(1) as f32).sqrt()
    }

    /// Zero-crossing frequency estimate at [`SR`].
    pub fn zcr_freq(x: &[f32]) -> f32 {
        let mut crossings = 0usize;
        for w in x.windows(2) {
            if (w[0] < 0.0) != (w[1] < 0.0) {
                crossings += 1;
            }
        }
        crossings as f32 * SR / (2.0 * x.len().max(1) as f32)
    }

    /// Goertzel magnitude squared at one frequency.
    pub fn energy_at(x: &[f32], freq: f32) -> f32 {
        let w = 2.0 * std::f32::consts::PI * freq / SR;
        let coeff = 2.0 * w.cos();
        let mut s1 = 0.0f32;
        let mut s2 = 0.0f32;
        for &v in x {
            let s0 = v + coeff * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        (s1 * s1 + s2 * s2 - coeff * s1 * s2).max(0.0)
    }

    /// True when every sample is finite.
    pub fn finite(x: &[f32]) -> bool {
        x.iter().all(|v| v.is_finite())
    }

    /// Drives every parameter to min, max and default, checking for NaN/panic.
    pub fn sweep_params(proc: &mut dyn Processor, info: &PluginInfo) {
        let probe = sine(330.0, 0.3, 1_024);
        for p in &info.params {
            for v in [p.min, p.max, p.default] {
                proc.set_param(p.id, v);
                let out = run(proc, &probe, 256);
                assert!(
                    finite(&out),
                    "param {} ({}) at {v} produced non-finite output",
                    p.id,
                    p.name
                );
            }
        }
        for p in &info.params {
            proc.set_param(p.id, p.default);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn register_all_registers_five() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 5);
        assert_eq!(registry.len(), 5);
        for id in [
            "studio.ferrous.vocoder",
            "studio.ferrous.pitch_shift",
            "studio.ferrous.autotune",
            "studio.ferrous.formant",
            "studio.ferrous.deesser",
        ] {
            assert!(registry.find(id).is_some(), "missing {id}");
        }
        assert_eq!(registry.in_category("Vocal").len(), 5);
    }
}
