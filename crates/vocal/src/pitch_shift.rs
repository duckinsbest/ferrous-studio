//! `studio.ferrous.pitch_shift` — granular PSOLA-style pitch shifter.
//!
//! Grains are windowed, resampled at the target ratio and overlap-added, which
//! moves pitch while preserving the output length. The dry path is delayed by
//! the reported latency so parallel mixes stay phase aligned.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{BiquadCoeffs, BiquadState, DelayLine, GrainShifter};

const P_SEMI: u32 = 0;
const P_CENTS: u32 = 1;
const P_FORMANT: u32 = 2;
const P_WINDOW: u32 = 3;
const P_QUALITY: u32 = 4;
const P_MIX: u32 = 5;

const MAX_LATENCY: usize = 8_192;
const FORMANTS: [f32; 3] = [500.0, 1_500.0, 2_500.0];

/// Factory for the pitch shifter.
pub struct PitchShiftPlugin {
    info: PluginInfo,
}

impl PitchShiftPlugin {
    /// Builds the plugin descriptor and parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.pitch_shift"),
                name: String::from("Pitch Shift"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Vocal"),
                description: String::from(
                    "Granular pitch transposer with formant tilt and three quality modes.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_SEMI,
                        name: String::from("Semitones"),
                        unit: String::from("st"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_CENTS,
                        name: String::from("Cents"),
                        unit: String::from("ct"),
                        min: -100.0,
                        max: 100.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_FORMANT,
                        name: String::from("Formant"),
                        unit: String::from("st"),
                        min: -12.0,
                        max: 12.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_WINDOW,
                        name: String::from("Window"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                    ParamInfo {
                        id: P_QUALITY,
                        name: String::from("Quality"),
                        unit: String::new(),
                        min: 0.0,
                        max: 2.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 3,
                    },
                    ParamInfo {
                        id: P_MIX,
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

impl Default for PitchShiftPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for PitchShiftPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(PitchShiftProcessor::new())
    }
}

/// Live pitch-shift instance.
pub struct PitchShiftProcessor {
    sample_rate: f32,
    semitones: f32,
    cents: f32,
    formant: f32,
    window_sel: usize,
    quality: usize,
    grain: usize,
    overlap: usize,
    mix: SmoothedParam,
    mix_target: f32,
    shifter_l: GrainShifter,
    shifter_r: GrainShifter,
    dry_l: DelayLine,
    dry_r: DelayLine,
    fmt_coeffs: [BiquadCoeffs; 3],
    fmt_state_l: [BiquadState; 3],
    fmt_state_r: [BiquadState; 3],
}

impl PitchShiftProcessor {
    /// Builds a processor with the default parameter values.
    pub fn new() -> Self {
        let mut p = Self {
            sample_rate: 48_000.0,
            semitones: 0.0,
            cents: 0.0,
            formant: 0.0,
            window_sel: 0,
            quality: 1,
            grain: 1_024,
            overlap: 3,
            mix: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_target: 1.0,
            shifter_l: GrainShifter::new(),
            shifter_r: GrainShifter::new(),
            dry_l: DelayLine::with_capacity(MAX_LATENCY),
            dry_r: DelayLine::with_capacity(MAX_LATENCY),
            fmt_coeffs: [BiquadCoeffs::default(); 3],
            fmt_state_l: [BiquadState::default(); 3],
            fmt_state_r: [BiquadState::default(); 3],
        };
        p.configure_grain();
        p.update_formant();
        p
    }

    fn configure_grain(&mut self) {
        self.grain = if self.window_sel >= 1 { 2_048 } else { 1_024 };
        self.overlap = match self.quality {
            0 => 2,
            1 => 3,
            _ => 4,
        };
        self.shifter_l.configure(self.grain, self.overlap);
        self.shifter_r.configure(self.grain, self.overlap);
        self.shifter_l.reset();
        self.shifter_r.reset();
        self.dry_l.reset();
        self.dry_r.reset();
    }

    fn update_formant(&mut self) {
        let amount = (self.formant.abs() / 12.0).clamp(0.0, 1.0);
        let shift = 2.0f32.powf(self.formant / 12.0);
        for (k, base) in FORMANTS.iter().enumerate() {
            let f = (base * shift).clamp(30.0, self.sample_rate * 0.45);
            self.fmt_coeffs[k] = BiquadCoeffs::peaking(self.sample_rate, f, 1.1, 6.0 * amount);
        }
    }

    fn ratio(&self) -> f32 {
        let semis = self.semitones + self.cents / 100.0;
        2.0f32.powf(semis / 12.0)
    }
}

impl Default for PitchShiftProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for PitchShiftProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 1.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.mix = SmoothedParam::new(self.mix_target, self.sample_rate, 15.0);
        self.dry_l.prepare(MAX_LATENCY);
        self.dry_r.prepare(MAX_LATENCY);
        self.configure_grain();
        self.update_formant();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let ratio = self.ratio();
        let latency = self.latency_samples();
        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            let dl = self.dry_l.process(l, latency);
            let dr = self.dry_r.process(r, latency);
            let mut wl = self.shifter_l.process_sample(l, ratio);
            let mut wr = self.shifter_r.process_sample(r, ratio);
            for k in 0..3 {
                wl = self.fmt_state_l[k].process(&self.fmt_coeffs[k], wl);
                wr = self.fmt_state_r[k].process(&self.fmt_coeffs[k], wr);
            }
            let mix = self.mix.next();
            buffer.left[i] = dl * (1.0 - mix) + wl * mix;
            buffer.right[i] = dr * (1.0 - mix) + wr * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_SEMI => self.semitones = value.clamp(-24.0, 24.0),
            P_CENTS => self.cents = value.clamp(-100.0, 100.0),
            P_FORMANT => {
                self.formant = value.clamp(-12.0, 12.0);
                self.update_formant();
            }
            P_WINDOW => {
                self.window_sel = if value >= 0.5 { 1 } else { 0 };
                self.configure_grain();
            }
            P_QUALITY => {
                self.quality = value.round().clamp(0.0, 2.0) as usize;
                self.configure_grain();
            }
            P_MIX => {
                self.mix_target = value.clamp(0.0, 1.0);
                self.mix.set_target(self.mix_target);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_SEMI => self.semitones,
            P_CENTS => self.cents,
            P_FORMANT => self.formant,
            P_WINDOW => self.window_sel as f32,
            P_QUALITY => self.quality as f32,
            P_MIX => self.mix_target,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.shifter_l.reset();
        self.shifter_r.reset();
        self.dry_l.reset();
        self.dry_r.reset();
        for k in 0..3 {
            self.fmt_state_l[k].reset();
            self.fmt_state_r[k].reset();
        }
    }

    fn latency_samples(&self) -> usize {
        4 * self.grain
    }

    fn tail_seconds(&self) -> f32 {
        (4 * self.grain) as f32 / self.sample_rate.max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{finite, probe_signal, run, sine, sweep_params, zcr_freq};

    #[test]
    fn octave_up_measures_880() {
        let mut p = PitchShiftProcessor::new();
        p.prepare(48_000.0, 512);
        p.set_param(P_SEMI, 12.0);
        let input = sine(440.0, 0.5, 48_000);
        let out = run(&mut p, &input, 512);
        assert!(p.latency_samples() > 0);
        let tail = &out[12_000..];
        let f = zcr_freq(tail);
        assert!((f - 880.0).abs() < 880.0 * 0.15, "shifted to {f} Hz");
        assert!(finite(&out));
    }

    #[test]
    fn nan_free_and_param_extremes() {
        let info = PitchShiftPlugin::new().info().clone();
        let mut p = PitchShiftProcessor::new();
        p.prepare(48_000.0, 512);
        let input = probe_signal(48_000);
        let out = run(&mut p, &input, 512);
        assert!(finite(&out), "non-finite sample in 48k block");
        sweep_params(&mut p, &info);
    }
}
