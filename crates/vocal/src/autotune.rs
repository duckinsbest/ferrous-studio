//! `studio.ferrous.autotune` — autocorrelation pitch correction.
//!
//! A 40 ms autocorrelation detector estimates the fundamental, snaps it to the
//! nearest degree of the selected scale and drives the granular shifter so the
//! output moves toward the target note.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{
    hz_to_midi, midi_to_hz, snap_to_scale, BiquadCoeffs, BiquadState, DelayLine, GrainShifter,
    SCALE_NAMES,
};

const P_SPEED: u32 = 0;
const P_STRENGTH: u32 = 1;
const P_ROOT: u32 = 2;
const P_SCALE: u32 = 3;
const P_FORMANT: u32 = 4;
const P_MIX: u32 = 5;

const GRAIN: usize = 1_024;
const OVERLAP: usize = 3;
const MAX_LATENCY: usize = 8_192;
const ANALYSIS_HOP: usize = 512;
const FORMANTS: [f32; 3] = [500.0, 1_500.0, 2_500.0];

/// Factory for the auto-tune effect.
pub struct AutoTunePlugin {
    info: PluginInfo,
}

impl AutoTunePlugin {
    /// Builds the plugin descriptor and parameter table.
    pub fn new() -> Self {
        let mut params = vec![
            ParamInfo {
                id: P_SPEED,
                name: String::from("Speed"),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default: 0.6,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
            ParamInfo {
                id: P_STRENGTH,
                name: String::from("Strength"),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default: 1.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
            ParamInfo {
                id: P_ROOT,
                name: String::from("Root"),
                unit: String::new(),
                min: 0.0,
                max: 11.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: 12,
            },
            ParamInfo {
                id: P_SCALE,
                name: String::from("Scale"),
                unit: String::new(),
                min: 0.0,
                max: 6.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: 7,
            },
            ParamInfo {
                id: P_FORMANT,
                name: String::from("Formant"),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default: 0.5,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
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
        ];
        let _ = SCALE_NAMES;
        params.shrink_to_fit();
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.autotune"),
                name: String::from("Auto Tune"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Vocal"),
                description: String::from(
                    "Autocorrelation pitch detector with scale snapping and formant compensation.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for AutoTunePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for AutoTunePlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(AutoTuneProcessor::new())
    }
}

/// Live auto-tune instance.
pub struct AutoTuneProcessor {
    sample_rate: f32,
    speed: f32,
    strength: f32,
    root: i32,
    scale: usize,
    formant_preserve: f32,
    mix: SmoothedParam,
    mix_target: f32,
    ring: Vec<f32>,
    ring_len: usize,
    ring_write: usize,
    ring_filled: usize,
    scratch: Vec<f32>,
    corr: Vec<f32>,
    decim_acc: f32,
    decim_phase: usize,
    analysis_count: usize,
    detected: f32,
    ratio_current: f32,
    ratio_target: f32,
    shifter_l: GrainShifter,
    shifter_r: GrainShifter,
    dry_l: DelayLine,
    dry_r: DelayLine,
    fmt_coeffs: [BiquadCoeffs; 3],
    fmt_state_l: [BiquadState; 3],
    fmt_state_r: [BiquadState; 3],
}

impl AutoTuneProcessor {
    /// Builds a processor with the default parameter values.
    pub fn new() -> Self {
        let mut p = Self {
            sample_rate: 48_000.0,
            speed: 0.6,
            strength: 1.0,
            root: 0,
            scale: 0,
            formant_preserve: 0.5,
            mix: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_target: 1.0,
            ring: vec![0.0; 512],
            ring_len: 512,
            ring_write: 0,
            ring_filled: 0,
            scratch: vec![0.0; 512],
            corr: vec![0.0; 512],
            decim_acc: 0.0,
            decim_phase: 0,
            analysis_count: 0,
            detected: 0.0,
            ratio_current: 1.0,
            ratio_target: 1.0,
            shifter_l: GrainShifter::new(),
            shifter_r: GrainShifter::new(),
            dry_l: DelayLine::with_capacity(MAX_LATENCY),
            dry_r: DelayLine::with_capacity(MAX_LATENCY),
            fmt_coeffs: [BiquadCoeffs::default(); 3],
            fmt_state_l: [BiquadState::default(); 3],
            fmt_state_r: [BiquadState::default(); 3],
        };
        p.shifter_l.configure(GRAIN, OVERLAP);
        p.shifter_r.configure(GRAIN, OVERLAP);
        p.update_formant();
        p
    }

    /// Last fundamental estimate in hertz, or `0.0` before a detection.
    pub fn detected_pitch_hz(&self) -> f32 {
        self.detected
    }

    fn decimated_len(&self) -> usize {
        ((0.04 * self.sample_rate / 4.0) as usize).max(64)
    }

    fn update_formant(&mut self) {
        let ratio = self.ratio_current.max(1.0e-3);
        let shift = -12.0 * ratio.log2() * self.formant_preserve;
        let gain = 4.0 * self.formant_preserve;
        let scale = 2.0f32.powf(shift / 12.0);
        for (k, base) in FORMANTS.iter().enumerate() {
            let f = (base * scale).clamp(30.0, self.sample_rate * 0.45);
            self.fmt_coeffs[k] = BiquadCoeffs::peaking(self.sample_rate, f, 1.2, gain);
        }
    }

    fn analyze(&mut self) {
        let n = self.ring_len;
        if n < 8 || self.ring_filled < n {
            return;
        }
        let start = self.ring_write;
        for (k, slot) in self.scratch.iter_mut().take(n).enumerate() {
            *slot = self.ring[(start + k) % n];
        }
        let sr_eff = self.sample_rate * 0.25;
        let min_lag = ((sr_eff / 1_100.0) as usize).max(2);
        let max_lag = ((sr_eff / 70.0) as usize).min(n - 2);
        if max_lag <= min_lag + 1 {
            return;
        }
        let mut r0 = 0.0;
        for &v in self.scratch.iter().take(n) {
            r0 += v * v;
        }
        if r0 < 1.0e-10 {
            self.detected = 0.0;
            self.ratio_target = 1.0;
            return;
        }
        let mut best_lag = min_lag;
        let mut best = f32::MIN;
        for lag in min_lag..=max_lag {
            let mut sum = 0.0;
            for i in 0..(n - lag) {
                sum += self.scratch[i] * self.scratch[i + lag];
            }
            self.corr[lag] = sum;
            if sum > best {
                best = sum;
                best_lag = lag;
            }
        }
        if best <= 0.25 * r0 {
            self.detected = 0.0;
            self.ratio_target = 1.0;
            return;
        }
        if best_lag / 2 >= min_lag && self.corr[best_lag / 2] > 0.85 * best {
            best_lag /= 2;
        }
        let l = best_lag;
        let (y0, y1, y2) = if l > min_lag && l < max_lag {
            (self.corr[l - 1], self.corr[l], self.corr[l + 1])
        } else {
            (self.corr[l], self.corr[l], self.corr[l])
        };
        let denom = y0 - 2.0 * y1 + y2;
        let delta = if denom.abs() > 1.0e-9 {
            (0.5 * (y0 - y2) / denom).clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let lag = (l as f32 + delta).max(1.0);
        let hz = sr_eff / lag;
        if !hz.is_finite() || hz < 20.0 {
            self.detected = 0.0;
            self.ratio_target = 1.0;
            return;
        }
        self.detected = hz;
        let midi = hz_to_midi(hz);
        let target_midi = snap_to_scale(midi, self.root, self.scale);
        let target_hz = midi_to_hz(target_midi);
        let raw = target_hz / hz;
        self.ratio_target = 1.0 + (raw - 1.0) * self.strength;
    }
}

impl Default for AutoTuneProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for AutoTuneProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 1.0 {
            sample_rate
        } else {
            48_000.0
        };
        let len = self.decimated_len();
        self.ring_len = len;
        self.ring = vec![0.0; len];
        self.scratch = vec![0.0; len];
        self.corr = vec![0.0; len];
        self.ring_write = 0;
        self.ring_filled = 0;
        self.decim_acc = 0.0;
        self.decim_phase = 0;
        self.analysis_count = 0;
        self.detected = 0.0;
        self.ratio_current = 1.0;
        self.ratio_target = 1.0;
        self.mix = SmoothedParam::new(self.mix_target, self.sample_rate, 15.0);
        self.shifter_l.configure(GRAIN, OVERLAP);
        self.shifter_r.configure(GRAIN, OVERLAP);
        self.shifter_l.reset();
        self.shifter_r.reset();
        self.dry_l.prepare(MAX_LATENCY);
        self.dry_r.prepare(MAX_LATENCY);
        self.update_formant();
        for k in 0..3 {
            self.fmt_state_l[k].reset();
            self.fmt_state_r[k].reset();
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let latency = self.latency_samples();
        let speed = self.speed.clamp(0.0, 1.0);
        let coeff = 0.0005 + speed * speed * 0.05;
        self.update_formant();
        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            let mono = 0.5 * (l + r);
            self.decim_acc += mono;
            self.decim_phase += 1;
            if self.decim_phase >= 4 {
                let s = self.decim_acc * 0.25;
                self.decim_acc = 0.0;
                self.decim_phase = 0;
                self.ring[self.ring_write] = s;
                self.ring_write = (self.ring_write + 1) % self.ring_len;
                if self.ring_filled < self.ring_len {
                    self.ring_filled += 1;
                }
            }
            self.analysis_count += 1;
            if self.analysis_count >= ANALYSIS_HOP {
                self.analysis_count = 0;
                self.analyze();
            }
            self.ratio_current += (self.ratio_target - self.ratio_current) * coeff;
            let ratio = self.ratio_current.clamp(0.25, 4.0);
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
            P_SPEED => self.speed = value.clamp(0.0, 1.0),
            P_STRENGTH => self.strength = value.clamp(0.0, 1.0),
            P_ROOT => self.root = value.round().clamp(0.0, 11.0) as i32,
            P_SCALE => self.scale = value.round().clamp(0.0, 6.0) as usize,
            P_FORMANT => {
                self.formant_preserve = value.clamp(0.0, 1.0);
                self.update_formant();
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
            P_SPEED => self.speed,
            P_STRENGTH => self.strength,
            P_ROOT => self.root as f32,
            P_SCALE => self.scale as f32,
            P_FORMANT => self.formant_preserve,
            P_MIX => self.mix_target,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.ring_write = 0;
        self.ring_filled = 0;
        self.decim_acc = 0.0;
        self.decim_phase = 0;
        self.analysis_count = 0;
        self.detected = 0.0;
        self.ratio_current = 1.0;
        self.ratio_target = 1.0;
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
        4 * GRAIN + (0.04 * self.sample_rate) as usize
    }

    fn tail_seconds(&self) -> f32 {
        self.latency_samples() as f32 / self.sample_rate.max(1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{finite, probe_signal, run, sine, sweep_params};

    #[test]
    fn detects_445_hz() {
        let mut p = AutoTuneProcessor::new();
        p.prepare(48_000.0, 512);
        let input = sine(445.0, 0.5, 9_600);
        let _ = run(&mut p, &input, 512);
        let f = p.detected_pitch_hz();
        assert!((f - 445.0).abs() < 3.0, "detected {f} Hz");
    }

    #[test]
    fn corrects_toward_440() {
        let mut p = AutoTuneProcessor::new();
        p.prepare(48_000.0, 512);
        p.set_param(P_SPEED, 1.0);
        let input = sine(445.0, 0.5, 48_000);
        let out = run(&mut p, &input, 512);
        let tail = &out[24_000..];
        let mut crossings = 0usize;
        for w in tail.windows(2) {
            if (w[0] < 0.0) != (w[1] < 0.0) {
                crossings += 1;
            }
        }
        let f = crossings as f32 * 48_000.0 / (2.0 * tail.len() as f32);
        assert!((f - 440.0).abs() < 8.0, "corrected to {f} Hz");
        assert!(finite(&out));
    }

    #[test]
    fn nan_free_and_param_extremes() {
        let info = AutoTunePlugin::new().info().clone();
        let mut p = AutoTuneProcessor::new();
        p.prepare(48_000.0, 512);
        let input = probe_signal(48_000);
        let out = run(&mut p, &input, 512);
        assert!(finite(&out), "non-finite sample in 48k block");
        assert!(p.latency_samples() > 0);
        sweep_params(&mut p, &info);
    }
}
