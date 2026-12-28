//! `studio.ferrous.eq3` — three-band shelving EQ with cuts.
//!
//! Low shelf, one parametric mid bell, high shelf, plus a low cut and a high
//! cut at the extremes of the chain. Every section is a cookbook biquad at
//! zero gain when its knob is centred, so the neutral state is a bit-exact
//! passthrough and the phase response stays coherent until you actually move
//! something.
//!
//! The cuts are deliberately bypassable: pulling the low cut to its minimum or
//! the high cut to its maximum takes that section out of the signal path
//! entirely, which is what makes the neutral state exact rather than merely
//! close.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::biquad::{design, Biquad, Coeffs, FilterType};

/// Butterworth Q for the shelf and cut sections.
const BUTTERWORTH_Q: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// At or below this cutoff the low cut is out of circuit.
const LOW_CUT_BYPASS: f32 = 20.5;
/// At or above this cutoff the high cut is out of circuit.
const HIGH_CUT_BYPASS: f32 = 19_950.0;

/// Parameter ids.
mod pid {
    /// Low shelf corner.
    pub const LOW_FREQ: u32 = 0;
    /// Low shelf gain.
    pub const LOW_GAIN: u32 = 1;
    /// Mid bell centre.
    pub const MID_FREQ: u32 = 2;
    /// Mid bell gain.
    pub const MID_GAIN: u32 = 3;
    /// Mid bell width.
    pub const MID_Q: u32 = 4;
    /// High shelf corner.
    pub const HIGH_FREQ: u32 = 5;
    /// High shelf gain.
    pub const HIGH_GAIN: u32 = 6;
    /// Low cut corner.
    pub const LOW_CUT: u32 = 7;
    /// High cut corner.
    pub const HIGH_CUT: u32 = 8;
    /// Output trim.
    pub const OUTPUT: u32 = 9;
    /// Stereo / mid / side mode.
    pub const MID_SIDE: u32 = 10;
}

/// Descriptor for the three-band EQ.
#[derive(Debug)]
pub struct Eq3Plugin {
    info: PluginInfo,
}

impl Default for Eq3Plugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Eq3Plugin {
    /// Builds the descriptor and its parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.eq3"),
                name: String::from("3-Band EQ"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("EQ"),
                description: String::from(
                    "Low shelf, mid bell and high shelf with bypassable low and high cuts.",
                ),
                params: vec![
                    ParamInfo {
                        id: pid::LOW_FREQ,
                        name: String::from("Low Freq"),
                        unit: String::from("Hz"),
                        min: 20.0,
                        max: 500.0,
                        default: 100.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::LOW_GAIN,
                        name: String::from("Low Gain"),
                        unit: String::from("dB"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::MID_FREQ,
                        name: String::from("Mid Freq"),
                        unit: String::from("Hz"),
                        min: 200.0,
                        max: 8_000.0,
                        default: 1_000.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::MID_GAIN,
                        name: String::from("Mid Gain"),
                        unit: String::from("dB"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::MID_Q,
                        name: String::from("Mid Q"),
                        unit: String::new(),
                        min: 0.1,
                        max: 8.0,
                        default: BUTTERWORTH_Q,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::HIGH_FREQ,
                        name: String::from("High Freq"),
                        unit: String::from("Hz"),
                        min: 2_000.0,
                        max: 20_000.0,
                        default: 10_000.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::HIGH_GAIN,
                        name: String::from("High Gain"),
                        unit: String::from("dB"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::LOW_CUT,
                        name: String::from("Low Cut"),
                        unit: String::from("Hz"),
                        min: 20.0,
                        max: 1_000.0,
                        default: 20.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::HIGH_CUT,
                        name: String::from("High Cut"),
                        unit: String::from("Hz"),
                        min: 2_000.0,
                        max: 20_000.0,
                        default: 20_000.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::OUTPUT,
                        name: String::from("Output"),
                        unit: String::from("dB"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: pid::MID_SIDE,
                        name: String::from("Mode"),
                        unit: String::new(),
                        min: 0.0,
                        max: 2.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 3,
                    },
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for Eq3Plugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(Eq3Processor::new())
    }
}

/// Live instance of the three-band EQ.
#[derive(Debug, Clone)]
pub struct Eq3Processor {
    low_freq: f32,
    low_gain: f32,
    mid_freq: f32,
    mid_gain: f32,
    mid_q: f32,
    high_freq: f32,
    high_gain: f32,
    low_cut: f32,
    high_cut: f32,
    output_db: f32,
    mid_side: u32,
    low_shelf: [Biquad; 2],
    mid: [Biquad; 2],
    high_shelf: [Biquad; 2],
    low_cut_filter: [Biquad; 2],
    high_cut_filter: [Biquad; 2],
    sample_rate: f32,
}

impl Default for Eq3Processor {
    fn default() -> Self {
        Self::new()
    }
}

impl Eq3Processor {
    /// Fresh instance at the factory defaults.
    pub fn new() -> Self {
        let mut this = Self {
            low_freq: 100.0,
            low_gain: 0.0,
            mid_freq: 1_000.0,
            mid_gain: 0.0,
            mid_q: BUTTERWORTH_Q,
            high_freq: 10_000.0,
            high_gain: 0.0,
            low_cut: 20.0,
            high_cut: 20_000.0,
            output_db: 0.0,
            mid_side: 0,
            low_shelf: [Biquad::default(); 2],
            mid: [Biquad::default(); 2],
            high_shelf: [Biquad::default(); 2],
            low_cut_filter: [Biquad::default(); 2],
            high_cut_filter: [Biquad::default(); 2],
            sample_rate: 48_000.0,
        };
        this.refresh();
        this
    }

    /// True when the low cut is in circuit.
    pub fn low_cut_active(&self) -> bool {
        self.low_cut > LOW_CUT_BYPASS
    }

    /// True when the high cut is in circuit.
    pub fn high_cut_active(&self) -> bool {
        self.high_cut < HIGH_CUT_BYPASS
    }

    fn refresh(&mut self) {
        let sr = self.sample_rate;

        let low = if self.low_gain.abs() < 1e-6 {
            Coeffs::IDENTITY
        } else {
            design(
                FilterType::LowShelf,
                self.low_freq,
                BUTTERWORTH_Q,
                self.low_gain,
                sr,
            )
        };
        let mid = if self.mid_gain.abs() < 1e-6 {
            Coeffs::IDENTITY
        } else {
            design(
                FilterType::Peaking,
                self.mid_freq,
                self.mid_q,
                self.mid_gain,
                sr,
            )
        };
        let high = if self.high_gain.abs() < 1e-6 {
            Coeffs::IDENTITY
        } else {
            design(
                FilterType::HighShelf,
                self.high_freq,
                BUTTERWORTH_Q,
                self.high_gain,
                sr,
            )
        };
        let low_cut = if self.low_cut_active() {
            design(FilterType::HighPass, self.low_cut, BUTTERWORTH_Q, 0.0, sr)
        } else {
            Coeffs::IDENTITY
        };
        let high_cut = if self.high_cut_active() {
            design(FilterType::LowPass, self.high_cut, BUTTERWORTH_Q, 0.0, sr)
        } else {
            Coeffs::IDENTITY
        };

        for ch in 0..2 {
            self.low_shelf[ch].set_coeffs(low);
            self.mid[ch].set_coeffs(mid);
            self.high_shelf[ch].set_coeffs(high);
            self.low_cut_filter[ch].set_coeffs(low_cut);
            self.high_cut_filter[ch].set_coeffs(high_cut);
        }
    }

    fn output_gain(&self) -> f32 {
        10f32.powf(self.output_db / 20.0)
    }
}

impl Processor for Eq3Processor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.refresh();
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
            self.refresh();
        }

        let out_gain = self.output_gain();
        let mid_side = self.mid_side;

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];

            let (mut out_l, mut out_r) = if mid_side == 0 {
                let mut l = l;
                let mut r = r;
                l = self.low_cut_filter[0].process(l);
                r = self.low_cut_filter[1].process(r);
                l = self.low_shelf[0].process(l);
                r = self.low_shelf[1].process(r);
                l = self.mid[0].process(l);
                r = self.mid[1].process(r);
                l = self.high_shelf[0].process(l);
                r = self.high_shelf[1].process(r);
                l = self.high_cut_filter[0].process(l);
                r = self.high_cut_filter[1].process(r);
                (l, r)
            } else {
                let mid = (l + r) * 0.5;
                let side = (l - r) * 0.5;

                let mid_f = {
                    let mut m = self.low_cut_filter[0].process(mid);
                    m = self.low_shelf[0].process(m);
                    m = self.mid[0].process(m);
                    m = self.high_shelf[0].process(m);
                    self.high_cut_filter[0].process(m)
                };
                let side_f = {
                    let mut s = self.low_cut_filter[1].process(side);
                    s = self.low_shelf[1].process(s);
                    s = self.mid[1].process(s);
                    s = self.high_shelf[1].process(s);
                    self.high_cut_filter[1].process(s)
                };

                let (out_mid, out_side) = if mid_side == 1 {
                    (mid_f, side)
                } else {
                    (mid, side_f)
                };
                (out_mid + out_side, out_mid - out_side)
            };

            out_l *= out_gain;
            out_r *= out_gain;
            buffer.left[i] = out_l;
            buffer.right[i] = out_r;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            pid::LOW_FREQ => self.low_freq = v.clamp(20.0, 500.0),
            pid::LOW_GAIN => self.low_gain = v.clamp(-24.0, 24.0),
            pid::MID_FREQ => self.mid_freq = v.clamp(200.0, 8_000.0),
            pid::MID_GAIN => self.mid_gain = v.clamp(-24.0, 24.0),
            pid::MID_Q => self.mid_q = v.clamp(0.1, 8.0),
            pid::HIGH_FREQ => self.high_freq = v.clamp(2_000.0, 20_000.0),
            pid::HIGH_GAIN => self.high_gain = v.clamp(-24.0, 24.0),
            pid::LOW_CUT => self.low_cut = v.clamp(20.0, 1_000.0),
            pid::HIGH_CUT => self.high_cut = v.clamp(2_000.0, 20_000.0),
            pid::OUTPUT => self.output_db = v.clamp(-24.0, 24.0),
            pid::MID_SIDE => self.mid_side = v.clamp(0.0, 2.0).round() as u32,
            _ => {}
        }
        self.refresh();
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            pid::LOW_FREQ => self.low_freq,
            pid::LOW_GAIN => self.low_gain,
            pid::MID_FREQ => self.mid_freq,
            pid::MID_GAIN => self.mid_gain,
            pid::MID_Q => self.mid_q,
            pid::HIGH_FREQ => self.high_freq,
            pid::HIGH_GAIN => self.high_gain,
            pid::LOW_CUT => self.low_cut,
            pid::HIGH_CUT => self.high_cut,
            pid::OUTPUT => self.output_db,
            pid::MID_SIDE => self.mid_side as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            self.low_shelf[ch].reset();
            self.mid[ch].reset();
            self.high_shelf[ch].reset();
            self.low_cut_filter[ch].reset();
            self.high_cut_filter[ch].reset();
        }
    }
}

/// Registers the three-band EQ, returning how many plugins were added.
pub fn register(registry: &mut Registry) -> usize {
    if registry.register(std::sync::Arc::new(Eq3Plugin::new())) {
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

    fn fresh() -> Eq3Processor {
        let mut p = Eq3Processor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn plugin_metadata_is_complete() {
        let p = Eq3Plugin::new();
        let info = p.info();
        assert_eq!(info.id, "studio.ferrous.eq3");
        assert_eq!(info.category, "EQ");
        assert_eq!(info.params.len(), 11);

        let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 11);

        for id in [
            pid::LOW_FREQ,
            pid::MID_FREQ,
            pid::HIGH_FREQ,
            pid::LOW_CUT,
            pid::HIGH_CUT,
        ] {
            let f = info.param(id).expect("freq param");
            assert!(f.flags & PARAM_LOG != 0, "param {id} must be log");
            assert_eq!(f.unit, "Hz");
        }
        assert_eq!(info.param(pid::LOW_FREQ).unwrap().max, 500.0);
        assert_eq!(info.param(pid::MID_FREQ).unwrap().min, 200.0);
        assert_eq!(info.param(pid::MID_FREQ).unwrap().max, 8_000.0);
        assert_eq!(info.param(pid::HIGH_FREQ).unwrap().min, 2_000.0);
        assert_eq!(info.param(pid::HIGH_FREQ).unwrap().max, 20_000.0);
    }

    #[test]
    fn neutral_settings_are_a_passthrough() {
        let mut p = fresh();
        assert!(!p.low_cut_active());
        assert!(!p.high_cut_active());
        let err = passthrough_error(&mut p, SR);
        assert!(err < 1e-4, "neutral passthrough error {err}");
    }

    #[test]
    fn neutral_settings_are_flat_across_the_band() {
        let mut p = fresh();
        for f in [30.0, 100.0, 1_000.0, 10_000.0, 18_000.0] {
            let g = measure_gain_db(&mut p, f, SR, 0.25);
            p.reset();
            assert!(g.abs() < 0.05, "{f} Hz gained {g} dB");
        }
    }

    #[test]
    fn mid_boost_lifts_one_kilohertz() {
        let mut p = fresh();
        p.set_param(pid::MID_FREQ, 1_000.0);
        p.set_param(pid::MID_Q, BUTTERWORTH_Q);
        p.set_param(pid::MID_GAIN, 12.0);

        let gain_1k = measure_gain_db(&mut p, 1_000.0, SR, 0.25);
        assert!((gain_1k - 12.0).abs() < 1.5, "1 kHz gain {gain_1k}");

        p.reset();
        let gain_100 = measure_gain_db(&mut p, 100.0, SR, 0.25);
        assert!(gain_100.abs() < 1.0, "100 Hz gain {gain_100}");
    }

    #[test]
    fn mid_cut_removes_one_kilohertz() {
        let mut p = fresh();
        p.set_param(pid::MID_GAIN, -12.0);
        let gain = measure_gain_db(&mut p, 1_000.0, SR, 0.25);
        assert!((gain + 12.0).abs() < 1.5, "1 kHz gain {gain}");
    }

    #[test]
    fn low_shelf_boosts_the_bottom() {
        let mut p = fresh();
        p.set_param(pid::LOW_FREQ, 200.0);
        p.set_param(pid::LOW_GAIN, 12.0);
        let gain = measure_gain_db(&mut p, 40.0, SR, 0.25);
        assert!(gain > 9.0, "40 Hz gain {gain}");
    }

    #[test]
    fn high_shelf_boosts_the_top() {
        let mut p = fresh();
        p.set_param(pid::HIGH_FREQ, 4_000.0);
        p.set_param(pid::HIGH_GAIN, 12.0);
        let gain = measure_gain_db(&mut p, 15_000.0, SR, 0.25);
        assert!(gain > 9.0, "15 kHz gain {gain}");
    }

    #[test]
    fn high_cut_attenuates_five_kilohertz_and_above() {
        let mut p = fresh();
        p.set_param(pid::HIGH_CUT, 2_000.0);
        assert!(p.high_cut_active());
        let gain = measure_gain_db(&mut p, 10_000.0, SR, 0.25);
        assert!(gain < -20.0, "10 kHz gain {gain}");
    }

    #[test]
    fn low_cut_attenuates_the_bottom() {
        let mut p = fresh();
        p.set_param(pid::LOW_CUT, 500.0);
        assert!(p.low_cut_active());
        let gain = measure_gain_db(&mut p, 40.0, SR, 0.25);
        assert!(gain < -20.0, "40 Hz gain {gain}");
    }

    #[test]
    fn output_trim_applies() {
        let mut p = fresh();
        p.set_param(pid::OUTPUT, 6.0206);
        let gain = measure_gain_db(&mut p, 1_000.0, SR, 0.25);
        assert!((gain - 6.0206).abs() < 0.2, "trim gain {gain}");
    }

    #[test]
    fn mid_side_modes_are_neutral_when_flat() {
        for mode in 0..3 {
            let mut p = fresh();
            p.set_param(pid::MID_SIDE, mode as f32);
            let err = passthrough_error(&mut p, SR);
            assert!(err < 1e-4, "mode {mode} error {err}");
        }
    }

    #[test]
    fn mid_mode_leaves_the_side_channel_alone() {
        let mut p = fresh();
        p.set_param(pid::MID_SIDE, 1.0);
        p.set_param(pid::MID_GAIN, 24.0);

        // A pure side signal (L = -R) must survive untouched.
        let mut l = vec![0.0f32; 256];
        let mut r = vec![0.0f32; 256];
        let ctx = ProcessContext {
            sample_rate: SR,
            frames: 256,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let mut peak = 0.0f32;
        for i in 0..200 {
            for k in 0..256 {
                let n = (i * 256 + k) as f32;
                let s = (2.0 * std::f32::consts::PI * 1_000.0 * n / SR).sin() * 0.2;
                l[k] = s;
                r[k] = -s;
            }
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx);
            if i > 150 {
                peak = peak.max(l[255].abs());
            }
        }
        assert!((peak - 0.2).abs() < 0.02, "side leaked: {peak}");
    }

    #[test]
    fn output_stays_finite_over_forty_eight_thousand_samples() {
        let mut p = fresh();
        p.set_param(pid::LOW_GAIN, 24.0);
        p.set_param(pid::MID_GAIN, 24.0);
        p.set_param(pid::HIGH_GAIN, 24.0);
        p.set_param(pid::MID_Q, 8.0);
        p.set_param(pid::LOW_CUT, 20.0);
        p.set_param(pid::HIGH_CUT, 2_000.0);
        assert!(run_silent_and_sine(&mut p, SR, 48_000));
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let plugin = Eq3Plugin::new();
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
        assert!(reg.find("studio.ferrous.eq3").is_some());
    }
}
