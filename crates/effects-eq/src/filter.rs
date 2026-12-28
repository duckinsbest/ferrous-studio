//! `studio.ferrous.filter` — resonant multimode filter with modulation.
//!
//! One filter core with four shapes, three slopes, and three ways to move the
//! cutoff: the knob, an audio-rate envelope follower, and an LFO. Slopes are
//! built from cascaded cookbook biquads in a Butterworth alignment, so 12, 24
//! and 48 dB per octave all share the same corner frequency and the same
//! passband flatness before resonance is added.
//!
//! Coefficients are refreshed every 16 samples. That is fast enough to track a
//! 20 Hz LFO without zipper noise, and slow enough that a swept cutoff costs a
//! fraction of what per-sample redesign would.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::biquad::{design, Biquad, Coeffs, FilterType};
use crate::modulation::{modulated_cutoff, EnvFollower, Lfo, LfoShape};

/// Samples between coefficient refreshes.
const CONTROL_INTERVAL: u32 = 16;

/// Fixed envelope follower times, in seconds.
const ENV_ATTACK: f32 = 0.005;
/// Fixed envelope follower release, in seconds.
const ENV_RELEASE: f32 = 0.080;

/// Octaves the envelope may open the cutoff at full depth.
const ENV_OCTAVES: f32 = 5.0;
/// Octaves the LFO swings at full depth.
const LFO_OCTAVES: f32 = 4.0;

/// Butterworth pole-Q tables for 2, 4 and 8 poles.
const BUTTERWORTH: [[f32; 4]; 3] = [
    [std::f32::consts::FRAC_1_SQRT_2, 0.0, 0.0, 0.0],
    [0.541_196_1, 1.306_563_0, 0.0, 0.0],
    [0.509_795_6, 0.601_344_6, 0.899_976_2, 2.562_915_2],
];

/// Parameter ids for the filter.
mod pid {
    /// Response shape.
    pub const TYPE: u32 = 0;
    /// Slope selector.
    pub const SLOPE: u32 = 1;
    /// Corner frequency.
    pub const CUTOFF: u32 = 2;
    /// Resonance amount.
    pub const RESONANCE: u32 = 3;
    /// Input drive in dB.
    pub const DRIVE: u32 = 4;
    /// Envelope follower depth.
    pub const ENV_AMOUNT: u32 = 5;
    /// LFO depth.
    pub const LFO_AMOUNT: u32 = 6;
    /// LFO rate in Hz.
    pub const LFO_RATE: u32 = 7;
    /// Dry/wet blend.
    pub const MIX: u32 = 8;
}

/// Maps the stepped type parameter onto a cookbook shape.
fn shape_from_index(index: u32) -> FilterType {
    match index {
        0 => FilterType::LowPass,
        1 => FilterType::HighPass,
        2 => FilterType::BandPass,
        _ => FilterType::Notch,
    }
}

/// Maps the stepped type parameter onto its menu index.
fn index_from_shape(kind: FilterType) -> u32 {
    match kind {
        FilterType::LowPass => 0,
        FilterType::HighPass => 1,
        FilterType::BandPass => 2,
        _ => 3,
    }
}

/// Soft clipper with unity slope at zero.
///
/// `g` is the drive gain; `tanh(x*g)/g` passes small signals untouched and
/// saturates large ones, so raising drive adds harmonics without jumping level.
#[inline]
fn saturate(x: f32, g: f32) -> f32 {
    crate::modulation::soft_clip(x, g)
}

/// Descriptor for the multimode filter.
#[derive(Debug)]
pub struct FilterPlugin {
    info: PluginInfo,
}

impl Default for FilterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl FilterPlugin {
    /// Builds the descriptor and its parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.filter"),
                name: String::from("Filter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Filter"),
                description: String::from(
                    "Multimode filter with 12/24/48 dB slopes, drive, envelope follower and LFO.",
                ),
                params: vec![
                    ParamInfo {
                        id: pid::TYPE,
                        name: String::from("Type"),
                        unit: String::new(),
                        min: 0.0,
                        max: 3.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 4,
                    },
                    ParamInfo {
                        id: pid::SLOPE,
                        name: String::from("Slope"),
                        unit: String::new(),
                        min: 0.0,
                        max: 2.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 3,
                    },
                    ParamInfo {
                        id: pid::CUTOFF,
                        name: String::from("Cutoff"),
                        unit: String::from("Hz"),
                        min: 20.0,
                        max: 20_000.0,
                        default: 8_000.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::RESONANCE,
                        name: String::from("Resonance"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.15,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::DRIVE,
                        name: String::from("Drive"),
                        unit: String::from("dB"),
                        min: 0.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::ENV_AMOUNT,
                        name: String::from("Env Amt"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::LFO_AMOUNT,
                        name: String::from("LFO Amt"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::LFO_RATE,
                        name: String::from("LFO Rate"),
                        unit: String::from("Hz"),
                        min: 0.01,
                        max: 20.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::MIX,
                        name: String::from("Mix"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for FilterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FilterProcessor::new())
    }
}

/// Live instance of the multimode filter.
#[derive(Debug, Clone)]
pub struct FilterProcessor {
    kind: FilterType,
    slope_index: u32,
    cutoff: f32,
    resonance: f32,
    drive_db: f32,
    env_amount: f32,
    lfo_amount: f32,
    lfo_rate: f32,
    mix: f32,
    stages: [[Biquad; 2]; 4],
    active_stages: usize,
    lfo: Lfo,
    env: EnvFollower,
    sample_rate: f32,
    countdown: u32,
}

impl Default for FilterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl FilterProcessor {
    /// Fresh instance at the factory defaults.
    pub fn new() -> Self {
        let mut this = Self {
            kind: FilterType::LowPass,
            slope_index: 0,
            cutoff: 8_000.0,
            resonance: 0.15,
            drive_db: 0.0,
            env_amount: 0.0,
            lfo_amount: 0.0,
            lfo_rate: 1.0,
            mix: 1.0,
            stages: [[Biquad::default(); 2]; 4],
            active_stages: 1,
            lfo: Lfo::new(),
            env: EnvFollower::new(),
            sample_rate: 48_000.0,
            countdown: 0,
        };
        this.design_stages(this.sample_rate);
        this
    }

    /// Number of cascaded biquads the current slope selector asks for.
    pub fn active_stages(&self) -> usize {
        self.active_stages
    }

    /// Corner frequency actually in use, including envelope and LFO offsets.
    pub fn current_cutoff(&self) -> f32 {
        let env_oct = self.env.octaves(self.env_amount, ENV_OCTAVES);
        let lfo_oct = self.lfo.value() * self.lfo_amount * LFO_OCTAVES;
        modulated_cutoff(self.cutoff, env_oct + lfo_oct, self.sample_rate)
    }

    fn stage_count(&self) -> usize {
        match self.slope_index {
            0 => 1,
            1 => 2,
            _ => 4,
        }
    }

    fn butterworth_row(&self) -> usize {
        match self.slope_index {
            0 => 0,
            1 => 1,
            _ => 2,
        }
    }

    fn design_stages(&mut self, sample_rate: f32) {
        let n = self.stage_count();
        self.active_stages = n;
        let row = self.butterworth_row();
        let res = self.resonance.clamp(0.0, 1.0);
        let env_oct = self.env.octaves(self.env_amount, ENV_OCTAVES);
        let lfo_oct = self.lfo.value() * self.lfo_amount * LFO_OCTAVES;
        let fc = modulated_cutoff(self.cutoff, env_oct + lfo_oct, sample_rate);

        for stage in 0..4 {
            let coeffs = if stage < n {
                let base_q = BUTTERWORTH[row][stage].max(0.05);
                // Resonance belongs on the first pole pair; the rest keep their
                // Butterworth alignment so the passband stays flat.
                let q = if stage == 0 {
                    (base_q * (1.0 + res * 12.0)).clamp(0.05, 30.0)
                } else {
                    base_q
                };
                design(self.kind, fc, q, 0.0, sample_rate)
            } else {
                Coeffs::IDENTITY
            };
            self.stages[stage][0].set_coeffs(coeffs);
            self.stages[stage][1].set_coeffs(coeffs);
        }
    }
}

impl Processor for FilterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.countdown = 0;
        self.design_stages(self.sample_rate);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = if ctx.sample_rate.is_finite() && ctx.sample_rate >= 8_000.0 {
            ctx.sample_rate
        } else {
            self.sample_rate
        };
        if (sr - self.sample_rate).abs() > 0.5 {
            self.sample_rate = sr;
            self.design_stages(sr);
        }

        let mix = self.mix.clamp(0.0, 1.0);
        let drive_gain = 10f32.powf(self.drive_db / 20.0);
        let driven = self.drive_db > 0.01;

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];

            // The follower runs every sample so its attack is sample-accurate;
            // only the coefficient refresh is decimated.
            self.env
                .process((dry_l + dry_r) * 0.5, ENV_ATTACK, ENV_RELEASE, sr);

            if self.countdown == 0 {
                self.lfo.tick(self.lfo_rate, LfoShape::Sine, sr);
                self.design_stages(sr);
                self.countdown = CONTROL_INTERVAL;
            }
            self.countdown -= 1;

            let mut wet_l = if driven {
                saturate(dry_l, drive_gain)
            } else {
                dry_l
            };
            let mut wet_r = if driven {
                saturate(dry_r, drive_gain)
            } else {
                dry_r
            };

            for stage in 0..self.active_stages {
                wet_l = self.stages[stage][0].process(wet_l);
                wet_r = self.stages[stage][1].process(wet_r);
            }

            buffer.left[i] = dry_l + (wet_l - dry_l) * mix;
            buffer.right[i] = dry_r + (wet_r - dry_r) * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            pid::TYPE => self.kind = shape_from_index(v.clamp(0.0, 3.0).round() as u32),
            pid::SLOPE => self.slope_index = v.clamp(0.0, 2.0).round() as u32,
            pid::CUTOFF => self.cutoff = v.clamp(20.0, 20_000.0),
            pid::RESONANCE => self.resonance = v.clamp(0.0, 1.0),
            pid::DRIVE => self.drive_db = v.clamp(0.0, 24.0),
            pid::ENV_AMOUNT => self.env_amount = v.clamp(0.0, 1.0),
            pid::LFO_AMOUNT => self.lfo_amount = v.clamp(0.0, 1.0),
            pid::LFO_RATE => self.lfo_rate = v.clamp(0.01, 20.0),
            pid::MIX => self.mix = v.clamp(0.0, 1.0),
            _ => {}
        }
        self.design_stages(self.sample_rate);
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            pid::TYPE => index_from_shape(self.kind) as f32,
            pid::SLOPE => self.slope_index as f32,
            pid::CUTOFF => self.cutoff,
            pid::RESONANCE => self.resonance,
            pid::DRIVE => self.drive_db,
            pid::ENV_AMOUNT => self.env_amount,
            pid::LFO_AMOUNT => self.lfo_amount,
            pid::LFO_RATE => self.lfo_rate,
            pid::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for pair in self.stages.iter_mut() {
            pair[0].reset();
            pair[1].reset();
        }
        self.lfo.reset();
        self.env.reset();
        self.countdown = 0;
        self.design_stages(self.sample_rate);
    }
}

/// Registers the filter, returning how many plugins were added.
pub fn register(registry: &mut Registry) -> usize {
    if registry.register(std::sync::Arc::new(FilterPlugin::new())) {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{measure_gain_db, passthrough_error, run_silent_and_sine};

    const SR: f32 = 48_000.0;

    fn fresh() -> FilterProcessor {
        let mut p = FilterProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn plugin_metadata_is_complete() {
        let p = FilterPlugin::new();
        let info = p.info();
        assert_eq!(info.id, "studio.ferrous.filter");
        assert_eq!(info.category, "Filter");
        assert_eq!(info.params.len(), 9);
        let cutoff = info.param(pid::CUTOFF).expect("cutoff");
        assert!(cutoff.flags & PARAM_LOG != 0);
        assert_eq!(cutoff.unit, "Hz");
        let slope = info.param(pid::SLOPE).expect("slope");
        assert!(slope.is_stepped());
        assert_eq!(slope.steps, 3);
        let ty = info.param(pid::TYPE).expect("type");
        assert!(ty.is_stepped());
        assert_eq!(ty.steps, 4);
    }

    #[test]
    fn full_dry_is_a_passthrough() {
        let mut p = fresh();
        p.set_param(pid::MIX, 0.0);
        p.set_param(pid::CUTOFF, 200.0);
        p.set_param(pid::RESONANCE, 1.0);
        let err = passthrough_error(&mut p, SR);
        assert!(err < 1e-4, "dry error {err}");
    }

    #[test]
    fn lowpass_attenuates_five_kilohertz() {
        for slope in 0..3 {
            let mut p = fresh();
            p.set_param(pid::TYPE, 0.0);
            p.set_param(pid::SLOPE, slope as f32);
            p.set_param(pid::CUTOFF, 500.0);
            p.set_param(pid::RESONANCE, 0.0);
            let gain = measure_gain_db(&mut p, 5_000.0, SR, 0.25);
            assert!(gain < -20.0, "slope {slope} gave {gain} dB");
        }
    }

    #[test]
    fn steeper_slopes_cut_harder() {
        let mut previous = 0.0f32;
        for slope in 0..3 {
            let mut p = fresh();
            p.set_param(pid::TYPE, 0.0);
            p.set_param(pid::SLOPE, slope as f32);
            p.set_param(pid::CUTOFF, 500.0);
            p.set_param(pid::RESONANCE, 0.0);
            let gain = measure_gain_db(&mut p, 4_000.0, SR, 0.25);
            assert!(
                gain < previous,
                "slope {slope} was {gain}, previous {previous}"
            );
            previous = gain;
        }
    }

    #[test]
    fn highpass_attenuates_low_frequencies() {
        let mut p = fresh();
        p.set_param(pid::TYPE, 1.0);
        p.set_param(pid::SLOPE, 1.0);
        p.set_param(pid::CUTOFF, 2_000.0);
        let gain = measure_gain_db(&mut p, 100.0, SR, 0.25);
        assert!(gain < -20.0, "100 Hz gain {gain}");
    }

    #[test]
    fn bandpass_and_notch_are_finite() {
        for ty in [2.0, 3.0] {
            let mut p = fresh();
            p.set_param(pid::TYPE, ty);
            p.set_param(pid::SLOPE, 2.0);
            p.set_param(pid::CUTOFF, 1_000.0);
            p.set_param(pid::RESONANCE, 0.5);
            assert!(run_silent_and_sine(&mut p, SR, 8_192), "type {ty}");
        }
    }

    #[test]
    fn every_slope_uses_the_expected_stage_count() {
        let mut p = fresh();
        for (slope, expect) in [(0.0, 1), (1.0, 2), (2.0, 4)] {
            p.set_param(pid::SLOPE, slope);
            assert_eq!(p.active_stages(), expect, "slope {slope}");
        }
    }

    #[test]
    fn envelope_follower_opens_the_cutoff() {
        let mut p = fresh();
        p.set_param(pid::TYPE, 0.0);
        p.set_param(pid::CUTOFF, 300.0);
        p.set_param(pid::ENV_AMOUNT, 1.0);
        p.prepare(SR, 512);

        let closed = measure_gain_db(&mut p, 2_000.0, SR, 0.05);
        p.reset();
        let open = measure_gain_db(&mut p, 2_000.0, SR, 0.5);
        assert!(open > closed + 3.0, "closed {closed} open {open}");
    }

    #[test]
    fn lfo_modulates_without_destabilising() {
        let mut p = fresh();
        p.set_param(pid::LFO_AMOUNT, 1.0);
        p.set_param(pid::LFO_RATE, 6.0);
        p.set_param(pid::RESONANCE, 0.8);
        assert!(run_silent_and_sine(&mut p, SR, 48_000));
    }

    #[test]
    fn drive_stays_bounded() {
        let mut p = fresh();
        p.set_param(pid::DRIVE, 24.0);
        p.set_param(pid::RESONANCE, 0.9);
        assert!(run_silent_and_sine(&mut p, SR, 48_000));
    }

    #[test]
    fn max_resonance_does_not_self_oscillate() {
        let mut p = fresh();
        p.set_param(pid::RESONANCE, 1.0);
        p.set_param(pid::CUTOFF, 400.0);
        p.set_param(pid::SLOPE, 2.0);
        p.reset();

        assert!(run_silent_and_sine(&mut p, SR, 8_192));
        p.reset();
        assert!(
            crate::testutil::impulse_decays(&mut p, SR, 48_000),
            "filter kept ringing after the impulse"
        );
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let plugin = FilterPlugin::new();
        let info = plugin.info().clone();
        for param in &info.params {
            for value in [param.min, param.max] {
                let mut p = fresh();
                p.set_param(param.id, value);
                assert!(p.get_param(param.id).is_finite(), "{}", param.name);
                assert!(
                    run_silent_and_sine(&mut p, SR, 4_096),
                    "{} = {value}",
                    param.name
                );
            }
        }
    }

    #[test]
    fn register_adds_exactly_one() {
        let mut reg = Registry::new();
        assert_eq!(register(&mut reg), 1);
        assert_eq!(register(&mut reg), 0);
        assert!(reg.find("studio.ferrous.filter").is_some());
    }
}
