//! `studio.ferrous.saturate` — six saturation models with memory.
//!
//! Distructor-inspired. Each model has its own transfer function *and* its own
//! small amount of state: the tube model tracks an operating point, the tape
//! model runs a real feedback hysteresis loop, the console model lags through a
//! transformer pole, and so on. That memory is what separates a saturation from
//! a plain waveshaper — the curve depends on where the signal has just been.
//!
//! All models run 4x oversampled.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::oversample::{Os4, OS4_LATENCY};
use crate::util::{clamp_out, db_to_gain, exp_hz, DcBlocker, DryDelay, OnePole};

/// Number of selectable saturation models.
pub const MODEL_COUNT: usize = 6;

/// Display names of the models, in parameter order.
pub const MODEL_NAMES: [&str; MODEL_COUNT] =
    ["tube", "tape", "transistor", "diode", "console", "digital"];

/// Per-model running state.
#[derive(Clone, Copy)]
struct Mem {
    a: f32,
    b: f32,
}

impl Mem {
    fn new() -> Self {
        Self { a: 0.0, b: 0.0 }
    }
}

/// Applies one saturation model, advancing its state.
#[inline]
fn saturate(model: u32, x: f32, m: &mut Mem) -> f32 {
    match model {
        // Tube: asymmetric soft clip with a drifting operating point and a slow
        // thermal memory that softens the knee as the valve heats up.
        0 => {
            m.a += (x * 0.05 - m.a) * 0.002;
            m.b += (x.abs() - m.b) * 0.0005;
            let d = x - m.a * 0.4;
            let k = (1.0 - m.b * 0.15).clamp(0.5, 1.2);
            if d >= 0.0 {
                (d * k).tanh()
            } else {
                (d * 0.74 * k).tanh() * 1.08
            }
        }
        // Tape: feedback hysteresis. The output lags the input, so the curve
        // traced on the way up differs from the one traced on the way down.
        1 => {
            let d = x - 0.55 * m.a;
            let y = d.tanh() * 0.98 + 0.02 * m.a;
            m.a = y;
            y
        }
        // Transistor: symmetric, gentler knee than tanh, mostly odd harmonics.
        2 => {
            let y = x / (1.0 + 0.35 * x * x).sqrt();
            m.a += (y - m.a) * 0.01;
            y
        }
        // Diode: hard conduction one way, soft the other, with a charge tail.
        3 => {
            let y = if x >= 0.0 {
                1.0 - (-1.2 * x).exp()
            } else {
                -(1.0 - (0.55 * x).exp())
            };
            m.a += (y - m.a) * 0.02;
            y - m.a * 0.05
        }
        // Console: transformer-ish, lagged through a one-pole then softened.
        4 => {
            m.a += (x - m.a) * 0.35;
            let t = (m.a * 0.85).tanh();
            t * 1.05 + 0.08 * t * t * t
        }
        // Digital: soft-knee clipper with a nearly hard corner.
        _ => {
            let a = x.abs();
            let s = if a < 0.75 {
                a
            } else {
                0.75 + 0.25 * (1.0 - (-(a - 0.75) * 6.0).exp())
            };
            m.a = s;
            if x < 0.0 {
                -s
            } else {
                s
            }
        }
    }
}

/// Plugin descriptor for the saturator.
pub struct Saturate {
    info: PluginInfo,
}

impl Saturate {
    /// Builds the descriptor with its full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.saturate"),
                name: String::from("Saturate"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Distortion"),
                description: String::from(
                    "Six saturation models — tube, tape, transistor, diode, console and digital — each with its own memory.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Model"),
                        unit: String::new(),
                        min: 0.0,
                        max: (MODEL_COUNT - 1) as f32,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: MODEL_COUNT as u32,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Drive"),
                        unit: String::from("dB"),
                        min: 0.0,
                        max: 48.0,
                        default: 12.0,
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
                        name: String::from("Tone"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
                        name: String::from("Output"),
                        unit: String::from("dB"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 5,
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

impl Default for Saturate {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for Saturate {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SaturateProcessor::new())
    }
}

/// One live saturator instance.
pub struct SaturateProcessor {
    model: u32,
    drive_db: f32,
    bias: f32,
    tone: f32,
    out_db: f32,
    mix: f32,

    drive_s: SmoothedParam,
    bias_s: SmoothedParam,
    out_s: SmoothedParam,
    mix_s: SmoothedParam,

    os: Os4,
    mem: [Mem; 2],
    tone_f: [OnePole; 2],
    tone_f2: [OnePole; 2],
    dc: [DcBlocker; 2],
    dry: [DryDelay; 2],
    sr: f32,
}

impl SaturateProcessor {
    /// Builds a processor at the default 48 kHz rate.
    pub fn new() -> Self {
        let mut p = Self {
            model: 0,
            drive_db: 12.0,
            bias: 0.0,
            tone: 0.5,
            out_db: 0.0,
            mix: 1.0,
            drive_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            bias_s: SmoothedParam::new(0.0, 48_000.0, 20.0),
            out_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            os: Os4::new(),
            mem: [Mem::new(), Mem::new()],
            tone_f: [OnePole::new(); 2],
            tone_f2: [OnePole::new(); 2],
            dc: [DcBlocker::new(); 2],
            dry: [DryDelay::new(), DryDelay::new()],
            sr: 48_000.0,
        };
        p.retune();
        p
    }

    fn retune(&mut self) {
        let hz = exp_hz(self.tone, 250.0, 15_000.0);
        for c in 0..2 {
            self.tone_f[c].set_cutoff(hz, self.sr);
            self.tone_f2[c].set_cutoff(hz, self.sr);
            self.dc[c].set_rate(self.sr);
        }
    }
}

impl Default for SaturateProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for SaturateProcessor {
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
                    shaped[k] = saturate(self.model, up[k] * g + b, &mut self.mem[ch]);
                }
                let mut w = self.os.down(ch, shaped);

                w = self.dc[ch].process(w);
                w = self.tone_f[ch].process(w);
                w = self.tone_f2[ch].process(w);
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
                let m = (value.round().clamp(0.0, (MODEL_COUNT - 1) as f32)) as u32;
                if m != self.model {
                    self.model = m;
                    self.mem = [Mem::new(), Mem::new()];
                }
            }
            1 => {
                self.drive_db = value;
                self.drive_s.set_target(db_to_gain(value));
            }
            2 => {
                self.bias = value;
                self.bias_s.set_target(value);
            }
            3 => {
                self.tone = value;
                self.retune();
            }
            4 => {
                self.out_db = value;
                self.out_s.set_target(db_to_gain(value));
            }
            5 => {
                self.mix = value;
                self.mix_s.set_target(value.clamp(0.0, 1.0));
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.model as f32,
            1 => self.drive_db,
            2 => self.bias,
            3 => self.tone,
            4 => self.out_db,
            5 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.os.reset();
        self.mem = [Mem::new(), Mem::new()];
        for c in 0..2 {
            self.tone_f[c].reset();
            self.tone_f2[c].reset();
            self.dc[c].reset();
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

    fn render(model: u32, drive: f32) -> Vec<f32> {
        let p = Saturate::new();
        let mut proc = p.create();
        proc.set_param(0, model as f32);
        proc.set_param(1, drive);
        proc.set_param(3, 1.0);
        proc.set_param(5, 1.0);
        run_sine(&mut *proc, 1_000.0, 0.5, 56_000)
    }

    #[test]
    fn registers() {
        let p = Saturate::new();
        assert_eq!(p.info().id, "studio.ferrous.saturate");
        assert_eq!(p.info().params.len(), 6);
        assert_eq!(p.info().category, "Distortion");
        assert_eq!(p.info().param(0).unwrap().steps, 6);
    }

    #[test]
    fn third_harmonic_present_at_high_drive() {
        let sig = render(0, 40.0);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        let f3 = bin_mag(tail, 3_000.0, SR);
        assert!(f3 > 0.005, "third harmonic too small: {f3}");
        assert!(f3 > 0.01 * f1, "third harmonic {f3} vs fundamental {f1}");
    }

    #[test]
    fn every_model_is_distinct() {
        let probes = [
            2_000.0f32, 3_000.0, 4_000.0, 5_000.0, 6_000.0, 7_000.0, 9_000.0,
        ];
        let mut feats: Vec<[f32; 7]> = Vec::new();
        for model in 0..MODEL_COUNT {
            let sig = render(model as u32, 24.0);
            let tail = &sig[SETTLE..];
            let mut f = [0.0f32; 7];
            for (i, &hz) in probes.iter().enumerate() {
                f[i] = bin_mag(tail, hz, SR);
            }
            feats.push(f);
        }
        for a in 0..MODEL_COUNT {
            for b in (a + 1)..MODEL_COUNT {
                let diff: f32 = (0..7)
                    .map(|i| (feats[a][i] - feats[b][i]).abs())
                    .fold(0.0, f32::max);
                assert!(
                    diff > 1e-3,
                    "models {} ({}) and {} ({}) are too similar: {diff}",
                    a,
                    MODEL_NAMES[a],
                    b,
                    MODEL_NAMES[b]
                );
            }
        }
    }

    #[test]
    fn tape_model_has_hysteresis() {
        // Rising and falling input at the same instantaneous value must produce
        // different output: that is the definition of the loop.
        let mut up = Mem::new();
        let mut down = Mem::new();
        let mut y_up = 0.0;
        for i in 0..2000 {
            let x = i as f32 / 2000.0 * 0.8;
            y_up = saturate(1, x, &mut up);
        }
        let mut y_down = 0.0;
        for i in 0..2000 {
            let x = 0.8 - i as f32 / 2000.0 * 0.8;
            y_down = saturate(1, x, &mut down);
        }
        // Both end at x = 0.8 / 0.0 respectively; compare at a common point.
        let mut a = Mem::new();
        let mut b = Mem::new();
        for _ in 0..500 {
            saturate(1, 0.6, &mut a);
        }
        let on_the_way_up = saturate(1, 0.6, &mut a);
        for _ in 0..500 {
            saturate(1, 0.1, &mut b);
        }
        let on_the_way_down = saturate(1, 0.6, &mut b);
        assert!(
            (on_the_way_up - on_the_way_down).abs() > 1e-3,
            "tape model has no hysteresis: {on_the_way_up} vs {on_the_way_down}"
        );
        let _ = (y_up, y_down);
    }

    #[test]
    fn aliasing_stays_low() {
        // Tone fully open so the post-saturation low-pass does not reweight the
        // alias against the fundamental.
        let p = Saturate::new();
        let mut proc = p.create();
        proc.set_param(0, 0.0);
        proc.set_param(1, 42.0);
        proc.set_param(3, 1.0);
        proc.set_param(5, 1.0);
        let sig = run_sine(&mut *proc, 7_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f0 = bin_mag(tail, 7_000.0, SR);
        let alias = bin_mag(tail, 1_000.0, SR);
        assert!(alias < 0.03 * f0, "alias {alias} vs fundamental {f0}");
    }

    #[test]
    fn output_is_bounded_at_max_drive() {
        for model in 0..MODEL_COUNT {
            let p = Saturate::new();
            let mut proc = p.create();
            proc.set_param(0, model as f32);
            proc.set_param(1, 48.0);
            proc.set_param(2, 1.0);
            proc.set_param(4, 24.0);
            proc.set_param(5, 1.0);
            let sig = run_sine(&mut *proc, 1_000.0, 1.0, 48_000);
            assert!(
                peak(&sig) <= 4.0 + 1e-5,
                "model {model} peak {}",
                peak(&sig)
            );
        }
    }

    #[test]
    fn output_is_finite_over_48000_samples() {
        for model in 0..MODEL_COUNT {
            let p = Saturate::new();
            let mut proc = p.create();
            proc.set_param(0, model as f32);
            proc.set_param(1, 48.0);
            proc.set_param(2, -1.0);
            let sig = run_sine(&mut *proc, 220.0, 1.0, 48_000);
            assert!(all_finite(&sig), "model {model} went non-finite");
        }
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let p = Saturate::new();
        let info = p.info().clone();
        sweep_params_finite(&info, || p.create());
    }
}
