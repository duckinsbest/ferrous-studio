//! `studio.ferrous.overdrive` — asymmetric tanh-family soft clipper.
//!
//! A Blood Overdrive-inspired pedal stage: a drive control that pushes the input
//! deep into a tanh curve, an operating-point bias that unbalances the curve and
//! generates even harmonics, a post-distortion tone low-pass, an output trim and
//! a dry/wet mix. The nonlinearity runs 4x oversampled.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH,
};

use crate::oversample::{Os4, OS4_LATENCY};
use crate::util::{clamp_out, db_to_gain, exp_hz, DryDelay, OnePole};

/// The soft-clipping curve: `tanh` above zero, a slightly softer and hotter
/// `tanh` below, which is what makes the stage asymmetric.
#[inline]
fn soft_asym(x: f32) -> f32 {
    if x >= 0.0 {
        x.tanh()
    } else {
        (x * 0.78).tanh() * 1.06
    }
}

/// Plugin descriptor for the overdrive.
pub struct Overdrive {
    info: PluginInfo,
}

impl Overdrive {
    /// Builds the descriptor with its full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.overdrive"),
                name: String::from("Overdrive"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Distortion"),
                description: String::from(
                    "Asymmetric tanh soft clipper with bias-driven even harmonics, 4x oversampled.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Drive"),
                        unit: String::from("dB"),
                        min: 0.0,
                        max: 60.0,
                        default: 18.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Tone"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 2,
                        name: String::from("Bias"),
                        unit: String::from("%"),
                        min: -1.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 3,
                        name: String::from("Output"),
                        unit: String::from("dB"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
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

impl Default for Overdrive {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for Overdrive {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(OverdriveProcessor::new())
    }
}

/// One live overdrive instance.
pub struct OverdriveProcessor {
    drive_db: f32,
    tone: f32,
    bias: f32,
    out_db: f32,
    mix: f32,

    drive_s: SmoothedParam,
    bias_s: SmoothedParam,
    out_s: SmoothedParam,
    mix_s: SmoothedParam,

    os: Os4,
    tone_a: [OnePole; 2],
    tone_b: [OnePole; 2],
    dry: [DryDelay; 2],
    sr: f32,
}

impl OverdriveProcessor {
    /// Builds a processor at the default 48 kHz rate.
    pub fn new() -> Self {
        let mut p = Self {
            drive_db: 18.0,
            tone: 0.5,
            bias: 0.0,
            out_db: 0.0,
            mix: 1.0,
            drive_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            bias_s: SmoothedParam::new(0.0, 48_000.0, 20.0),
            out_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            os: Os4::new(),
            tone_a: [OnePole::new(); 2],
            tone_b: [OnePole::new(); 2],
            dry: [DryDelay::new(), DryDelay::new()],
            sr: 48_000.0,
        };
        p.retune();
        p
    }

    fn retune(&mut self) {
        let hz = exp_hz(self.tone, 280.0, 14_000.0);
        for c in 0..2 {
            self.tone_a[c].set_cutoff(hz, self.sr);
            self.tone_b[c].set_cutoff(hz, self.sr);
        }
    }
}

impl Default for OverdriveProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for OverdriveProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1.0);
        self.drive_s = SmoothedParam::new(db_to_gain(self.drive_db), self.sr, 15.0);
        self.bias_s = SmoothedParam::new(self.bias, self.sr, 20.0);
        self.out_s = SmoothedParam::new(db_to_gain(self.out_db), self.sr, 15.0);
        self.mix_s = SmoothedParam::new(self.mix.clamp(0.0, 1.0), self.sr, 15.0);
        self.retune();
        self.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();

        for i in 0..frames {
            let mix = self.mix_s.next();
            let out_g = self.out_s.next();
            let g = self.drive_s.next();
            let b = self.bias_s.next();
            let dc = soft_asym(b);

            for ch in 0..2 {
                let dry_in = if ch == 0 {
                    buffer.left[i]
                } else {
                    buffer.right[i]
                };
                let dry = self.dry[ch].process(dry_in);

                let up = self.os.up(ch, dry_in);
                let mut shaped = [0.0f32; 4];
                for k in 0..4 {
                    shaped[k] = soft_asym(up[k] * g + b) - dc;
                }
                let mut w = self.os.down(ch, shaped);

                w = self.tone_a[ch].process(w);
                w = self.tone_b[ch].process(w);
                w *= out_g;

                let y = clamp_out(dry + (w - dry) * mix, 4.0);
                if ch == 0 {
                    buffer.left[i] = y;
                } else {
                    buffer.right[i] = y;
                }
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => {
                self.drive_db = value;
                self.drive_s.set_target(db_to_gain(value));
            }
            1 => {
                self.tone = value;
                self.retune();
            }
            2 => {
                self.bias = value;
                self.bias_s.set_target(value);
            }
            3 => {
                self.out_db = value;
                self.out_s.set_target(db_to_gain(value));
            }
            4 => {
                self.mix = value;
                self.mix_s.set_target(value.clamp(0.0, 1.0));
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.drive_db,
            1 => self.tone,
            2 => self.bias,
            3 => self.out_db,
            4 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.os.reset();
        for c in 0..2 {
            self.tone_a[c].reset();
            self.tone_b[c].reset();
            self.dry[c].reset();
        }
    }

    fn latency_samples(&self) -> usize {
        OS4_LATENCY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn registers() {
        let p = Overdrive::new();
        assert_eq!(p.info().id, "studio.ferrous.overdrive");
        assert_eq!(p.info().name, "Overdrive");
        assert_eq!(p.info().params.len(), 5);
        assert_eq!(p.info().category, "Distortion");
    }

    #[test]
    fn third_harmonic_present_at_high_drive() {
        let p = Overdrive::new();
        let mut proc = p.create();
        proc.set_param(0, 40.0);
        proc.set_param(1, 1.0);
        proc.set_param(4, 1.0);
        let sig = run_sine(&mut *proc, 1_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        let f3 = bin_mag(tail, 3_000.0, SR);
        assert!(f3 > 0.005, "third harmonic too small: {f3}");
        assert!(f3 > 0.01 * f1, "third harmonic {f3} vs fundamental {f1}");
    }

    #[test]
    fn aliasing_stays_low() {
        let p = Overdrive::new();
        let mut proc = p.create();
        proc.set_param(0, 48.0);
        proc.set_param(1, 1.0);
        proc.set_param(4, 1.0);
        let sig = run_sine(&mut *proc, 7_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f0 = bin_mag(tail, 7_000.0, SR);
        let alias = bin_mag(tail, 1_000.0, SR);
        assert!(alias < 0.03 * f0, "alias {alias} vs fundamental {f0}");
    }

    #[test]
    fn output_is_bounded_at_max_drive() {
        let p = Overdrive::new();
        let mut proc = p.create();
        proc.set_param(0, 60.0);
        proc.set_param(2, 1.0);
        proc.set_param(3, 24.0);
        proc.set_param(4, 1.0);
        let sig = run_sine(&mut *proc, 1_000.0, 1.0, 48_000);
        assert!(peak(&sig) <= 4.0 + 1e-5, "peak {}", peak(&sig));
    }

    #[test]
    fn output_is_finite_over_48000_samples() {
        let p = Overdrive::new();
        let mut proc = p.create();
        proc.set_param(0, 60.0);
        proc.set_param(2, -1.0);
        proc.set_param(3, 24.0);
        let sig = run_sine(&mut *proc, 220.0, 1.0, 48_000);
        assert!(all_finite(&sig));
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let p = Overdrive::new();
        let info = p.info().clone();
        sweep_params_finite(&info, || p.create());
    }

    #[test]
    fn bias_adds_even_harmonics() {
        let p = Overdrive::new();
        let mut flat = p.create();
        flat.set_param(0, 30.0);
        flat.set_param(2, 0.0);
        flat.set_param(4, 1.0);
        let a = run_sine(&mut *flat, 1_000.0, 0.4, 56_000);

        let mut bent = p.create();
        bent.set_param(0, 30.0);
        bent.set_param(2, 0.6);
        bent.set_param(4, 1.0);
        let b = run_sine(&mut *bent, 1_000.0, 0.4, 56_000);

        let even_a = bin_mag(&a[SETTLE..], 2_000.0, SR);
        let even_b = bin_mag(&b[SETTLE..], 2_000.0, SR);
        assert!(
            even_b > even_a * 3.0,
            "bias did not add 2nd harmonic: {even_a} -> {even_b}"
        );
    }

    #[test]
    fn latency_is_reported() {
        let p = Overdrive::new();
        let proc = p.create();
        assert_eq!(proc.latency_samples(), OS4_LATENCY);
    }

    #[test]
    fn zero_mix_is_transparent() {
        let p = Overdrive::new();
        let mut proc = p.create();
        proc.set_param(0, 60.0);
        proc.set_param(4, 0.0);
        let sig = run_sine(&mut *proc, 1_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        assert!((f1 - 0.25).abs() < 1e-3, "dry level {f1}");
        let f3 = bin_mag(tail, 3_000.0, SR);
        assert!(f3 < 1e-3, "dry path picked up harmonics: {f3}");
    }
}
