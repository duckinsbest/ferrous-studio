//! Ferrous Studio — EQ and filter effects.
//!
//! Four effects, all built from the same cookbook biquad core:
//!
//! | id | name | category |
//! |---|---|---|
//! | [`param_eq`] | `studio.ferrous.param_eq` | EQ |
//! | [`filter`] | `studio.ferrous.filter` | Filter |
//! | [`love_filter`] | `studio.ferrous.love_filter` | Filter |
//! | [`eq3`] | `studio.ferrous.eq3` | EQ |
//!
//! Every processor here is allocation-free, lock-free and panic-free inside
//! [`fs_plugin_api::Processor::process`]. Coefficients are designed with the
//! RBJ Audio EQ Cookbook formulas in [`biquad`] and are always checked for
//! second-order stability before they reach the audio path, so a hostile
//! parameter sweep degrades to a bypass rather than a blow-up.
//!
//! # Example
//!
//! ```no_run
//! use fs_plugin_api::Registry;
//!
//! let mut registry = Registry::new();
//! let added = fs_effects_eq::register_all(&mut registry);
//! assert_eq!(added, 4);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod biquad;
pub mod eq3;
pub mod filter;
pub mod love_filter;
pub mod modulation;
pub mod param_eq;

pub use biquad::{Biquad, Coeffs, FilterType};
pub use eq3::{Eq3Plugin, Eq3Processor};
pub use filter::{FilterPlugin, FilterProcessor};
pub use love_filter::{LovePhilterPlugin, LovePhilterProcessor};
pub use param_eq::{ParamEqPlugin, ParamEqProcessor};

use fs_plugin_api::Registry;

/// Registers every effect in this crate.
///
/// Returns how many plugins were actually added — `4` on a fresh registry, and
/// fewer if some ids are already taken.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut added = 0;
    added += param_eq::register(registry);
    added += filter::register(registry);
    added += love_filter::register(registry);
    added += eq3::register(registry);
    added
}

/// Plugin ids this crate ships, in registration order.
pub const PLUGIN_IDS: [&str; 4] = [
    "studio.ferrous.param_eq",
    "studio.ferrous.filter",
    "studio.ferrous.love_filter",
    "studio.ferrous.eq3",
];

/// Measurement helpers shared by the per-effect test modules.
///
/// These drive a processor with synthetic signal and read the result back, so
/// every effect is verified against the same yardstick.
#[cfg(test)]
pub(crate) mod testutil {
    use core::f32::consts::PI;

    use fs_plugin_api::{AudioBuffer, ProcessContext, Processor};

    /// Block size used by every measurement.
    const BLOCK: usize = 256;

    fn context(sample_rate: f32) -> ProcessContext {
        ProcessContext {
            sample_rate,
            frames: BLOCK,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    /// Steady-state gain in dB for a sine at `freq`.
    ///
    /// Runs 8 192 warm-up samples to settle the filter, then compares the RMS
    /// of 32 768 input and output samples. Long enough that a 100 Hz sine
    /// completes more than 68 cycles, which keeps the measurement inside a
    /// few hundredths of a dB.
    pub fn measure_gain_db(proc: &mut dyn Processor, freq: f32, sample_rate: f32, amp: f32) -> f32 {
        const WARM_BLOCKS: usize = 32;
        const MEAS_BLOCKS: usize = 128;

        let ctx = context(sample_rate);
        let inc = 2.0 * PI * freq / sample_rate;
        let mut phase = 0.0f32;
        let mut left = vec![0.0f32; BLOCK];
        let mut right = vec![0.0f32; BLOCK];
        let mut source = vec![0.0f32; BLOCK];
        let mut in_energy = 0.0f64;
        let mut out_energy = 0.0f64;

        for block in 0..(WARM_BLOCKS + MEAS_BLOCKS) {
            for k in 0..BLOCK {
                let s = phase.sin() * amp;
                source[k] = s;
                left[k] = s;
                right[k] = s;
                phase += inc;
                if phase > 2.0 * PI {
                    phase -= 2.0 * PI;
                }
            }
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            proc.process(buffer, &ctx);
            if block >= WARM_BLOCKS {
                for k in 0..BLOCK {
                    let xi = source[k] as f64;
                    let yi = left[k] as f64;
                    in_energy += xi * xi;
                    out_energy += yi * yi;
                }
            }
        }

        if in_energy <= 1e-20 || out_energy <= 1e-20 {
            return -120.0;
        }
        (10.0 * (out_energy / in_energy).log10()) as f32
    }

    /// Maximum absolute sample error between input and output.
    ///
    /// Feeds a three-tone probe (110 Hz, 1 kHz, 5 kHz) and reports the worst
    /// deviation after the first eight blocks. A neutral plugin scores ~0.
    pub fn passthrough_error(proc: &mut dyn Processor, sample_rate: f32) -> f32 {
        const BLOCKS: usize = 48;
        const SETTLE: usize = 8;

        let ctx = context(sample_rate);
        let mut left = vec![0.0f32; BLOCK];
        let mut right = vec![0.0f32; BLOCK];
        let mut source = vec![0.0f32; BLOCK];
        let mut worst = 0.0f32;

        for block in 0..BLOCKS {
            for k in 0..BLOCK {
                let n = (block * BLOCK + k) as f32;
                let t = n / sample_rate;
                let s = 0.3
                    * ((2.0 * PI * 110.0 * t).sin()
                        + 0.5 * (2.0 * PI * 1_000.0 * t).sin()
                        + 0.25 * (2.0 * PI * 5_000.0 * t).sin());
                source[k] = s;
                left[k] = s;
                right[k] = s;
            }
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            proc.process(buffer, &ctx);
            if block >= SETTLE {
                for k in 0..BLOCK {
                    worst = worst.max((left[k] - source[k]).abs());
                    worst = worst.max((right[k] - source[k]).abs());
                }
            }
        }
        worst
    }

    /// Feeds a unit impulse then silence, and reports whether the tail decayed.
    ///
    /// A stable resonant filter rings and then dies. A self-oscillating one
    /// keeps going. This measures the last quarter of `frames` and demands the
    /// energy there be negligible.
    pub fn impulse_decays(proc: &mut dyn Processor, sample_rate: f32, frames: usize) -> bool {
        const BLOCK: usize = 128;

        let ctx = context(sample_rate);
        let mut left = vec![0.0f32; BLOCK];
        let mut right = vec![0.0f32; BLOCK];

        for k in 0..BLOCK {
            let s = if k == 0 { 1.0 } else { 0.0 };
            left[k] = s;
            right[k] = s;
        }
        {
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            proc.process(buffer, &ctx);
        }

        let blocks = frames.div_ceil(BLOCK);
        let tail_from = blocks - blocks / 4;
        let mut peak = 0.0f32;

        for block in 0..blocks {
            left.fill(0.0);
            right.fill(0.0);
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            proc.process(buffer, &ctx);
            for k in 0..BLOCK {
                let l = left[k];
                let r = right[k];
                if !l.is_finite() || !r.is_finite() {
                    return false;
                }
                if block >= tail_from {
                    peak = peak.max(l.abs());
                }
            }
        }
        peak < 1e-3
    }

    /// Runs `frames` samples of silence then a 440 Hz sine, checking every
    /// output sample is finite and not absurdly large.
    ///
    /// Returns `false` on the first non-finite or runaway sample.
    pub fn run_silent_and_sine(proc: &mut dyn Processor, sample_rate: f32, frames: usize) -> bool {
        const LIMIT: f32 = 1.0e9;

        let ctx = context(sample_rate);
        let inc = 2.0 * PI * 440.0 / sample_rate;
        let mut phase = 0.0f32;
        let mut left = vec![0.0f32; BLOCK];
        let mut right = vec![0.0f32; BLOCK];
        let blocks = frames.div_ceil(BLOCK);

        for block in 0..blocks {
            for k in 0..BLOCK {
                let s = if block < 4 { 0.0 } else { phase.sin() * 0.5 };
                phase += inc;
                if phase > 2.0 * PI {
                    phase -= 2.0 * PI;
                }
                left[k] = s;
                right[k] = s;
            }
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            proc.process(buffer, &ctx);
            for k in 0..BLOCK {
                let l = left[k];
                let r = right[k];
                if !l.is_finite() || !r.is_finite() {
                    return false;
                }
                if l.abs() > LIMIT || r.abs() > LIMIT {
                    return false;
                }
            }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::PluginKind;

    #[test]
    fn register_all_adds_four() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 4);
        assert_eq!(registry.len(), 4);
    }

    #[test]
    fn register_all_is_idempotent() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 4);
        assert_eq!(register_all(&mut registry), 0);
        assert_eq!(registry.len(), 4);
    }

    #[test]
    fn every_documented_id_is_present() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for id in PLUGIN_IDS {
            let plugin = registry.find(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(plugin.info().id, *id);
            assert_eq!(plugin.info().kind, PluginKind::Effect);
            assert_eq!(plugin.info().version_string(), "1.0.0");
            assert!(!plugin.info().description.is_empty());
            assert!(!plugin.info().params.is_empty());
        }
    }

    #[test]
    fn categories_are_eq_and_filter() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let categories = registry.categories();
        assert_eq!(categories, vec![String::from("EQ"), String::from("Filter")]);
        assert_eq!(registry.in_category("EQ").len(), 2);
        assert_eq!(registry.in_category("Filter").len(), 2);
    }

    #[test]
    fn parameter_tables_are_well_formed() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for plugin in registry.all() {
            let info = plugin.info();
            let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
            ids.sort_unstable();
            let unique = ids.len();
            ids.dedup();
            assert_eq!(ids.len(), unique, "{} has duplicate ids", info.id);

            for param in &info.params {
                assert!(param.min <= param.max, "{} {} range", info.id, param.name);
                assert!(
                    param.default >= param.min && param.default <= param.max,
                    "{} {} default out of range",
                    info.id,
                    param.name
                );
                if param.is_stepped() {
                    assert!(param.steps >= 2, "{} {} steps", info.id, param.name);
                }
            }
        }
    }

    #[test]
    fn every_plugin_creates_and_processes_silence() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for plugin in registry.all() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 256);
            assert!(
                testutil::run_silent_and_sine(proc.as_mut(), 48_000.0, 2_048),
                "{}",
                plugin.info().id
            );
        }
    }

    #[test]
    fn parameter_counts_match_the_contract() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let counts: Vec<(String, usize)> = registry
            .all()
            .iter()
            .map(|p| (p.info().id.clone(), p.info().params.len()))
            .collect();
        assert!(counts.contains(&(String::from("studio.ferrous.param_eq"), 44)));
        assert!(counts.contains(&(String::from("studio.ferrous.filter"), 9)));
        assert!(counts.contains(&(String::from("studio.ferrous.love_filter"), 17)));
        assert!(counts.contains(&(String::from("studio.ferrous.eq3"), 11)));
    }
}
