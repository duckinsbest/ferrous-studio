//! Phaser: a cascade of first-order allpass stages swept by one LFO.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{sanitize_sample, Lfo, Shape};
use std::f32::consts::PI;

/// Maximum number of allpass stages the cascade can hold.
pub const MAX_STAGES: usize = 12;

/// First-order allpass section with a single coefficient.
#[derive(Debug, Clone, Copy)]
struct Allpass {
    a: f32,
    x1: f32,
    y1: f32,
}

impl Allpass {
    fn new() -> Self {
        Self {
            a: 0.0,
            x1: 0.0,
            y1: 0.0,
        }
    }

    fn set_frequency(&mut self, sample_rate: f32, freq: f32) {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let nyquist = sr * 0.45;
        let f = if freq.is_finite() {
            freq.clamp(20.0, nyquist)
        } else {
            1_000.0
        };
        let t = (PI * f / sr).tan();
        let a = (t - 1.0) / (t + 1.0);
        self.a = if a.is_finite() {
            a.clamp(-0.9999, 0.9999)
        } else {
            0.0
        };
    }

    fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.a * x + self.x1 - self.a * self.y1;
        self.x1 = x;
        self.y1 = if y.is_finite() { y } else { 0.0 };
        self.y1
    }
}

/// Metadata and factory for [`PhaserProcessor`].
pub struct Phaser {
    info: PluginInfo,
}

impl Default for Phaser {
    fn default() -> Self {
        Self::new()
    }
}

impl Phaser {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.phaser"),
                name: String::from("Phaser"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Four to twelve allpass stages swept around a movable centre frequency.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Stages"),
                        unit: String::new(),
                        min: 4.0,
                        max: MAX_STAGES as f32,
                        default: 6.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: (MAX_STAGES - 4 + 1) as u32,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.01,
                        max: 10.0,
                        default: 0.4,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 2,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.8,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 3,
                        name: String::from("Feedback"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 0.9,
                        default: 0.35,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
                        name: String::from("Center"),
                        unit: String::from("Hz"),
                        min: 100.0,
                        max: 5_000.0,
                        default: 800.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 5,
                        name: String::from("Spread"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.4,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 6,
                        name: String::from("Mix"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.5,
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

impl Plugin for Phaser {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(PhaserProcessor::new())
    }
}

/// Live phaser instance.
pub struct PhaserProcessor {
    sample_rate: f32,
    stages: usize,
    rate: f32,
    depth: f32,
    feedback: f32,
    center: f32,
    spread: f32,
    mix: f32,
    lfo: Lfo,
    cascade: [[Allpass; MAX_STAGES]; 2],
    last_out: [f32; 2],
}

impl Default for PhaserProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl PhaserProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            stages: 6,
            rate: 0.4,
            depth: 0.8,
            feedback: 0.35,
            center: 800.0,
            spread: 0.4,
            mix: 0.5,
            lfo: Lfo::new(0x9A5E),
            cascade: [[Allpass::new(); MAX_STAGES]; 2],
            last_out: [0.0; 2],
        }
    }

    /// Current LFO phase, for meters and tests.
    pub fn lfo_phase(&self) -> f32 {
        self.lfo.phase()
    }

    /// Active number of allpass stages.
    pub fn stage_count(&self) -> usize {
        self.stages
    }
}

impl Processor for PhaserProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.lfo.set_rate(self.rate, self.sample_rate);
        for ch in 0..2 {
            for stage in self.cascade[ch].iter_mut() {
                stage.set_frequency(self.sample_rate, self.center);
                stage.reset();
            }
        }
        self.last_out = [0.0; 2];
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let depth = self.depth.clamp(0.0, 1.0);
        let fb = self.feedback.clamp(0.0, 0.9);
        let mix = self.mix.clamp(0.0, 1.0);
        let centre = self.center.clamp(100.0, 5_000.0);
        let phase_step = self.spread.clamp(0.0, 1.0) * 0.5;
        let stages = self.stages.clamp(4, MAX_STAGES);

        for i in 0..frames {
            let dry = [buffer.left[i], buffer.right[i]];
            let phase = self.lfo.advance();

            for ch in 0..2 {
                let offset = if ch == 0 { 0.0 } else { phase_step };
                let lfo_v = self.lfo.value_at(Shape::Sine, phase + offset);
                // Depth of 1 sweeps two octaves either side of the centre.
                let fc = centre * 2f32.powf(depth * 2.0 * lfo_v);

                for stage in self.cascade[ch].iter_mut().take(stages) {
                    stage.set_frequency(self.sample_rate, fc);
                }

                let ap_in = sanitize_sample(dry[ch] + self.last_out[ch] * fb);
                let mut y = ap_in;
                for stage in self.cascade[ch].iter_mut().take(stages) {
                    y = stage.process(y);
                }
                self.last_out[ch] = sanitize_sample(y);

                let wet = sanitize_sample(0.5 * (dry[ch] + y));
                let out = sanitize_sample(dry[ch] * (1.0 - mix) + wet * mix);
                if ch == 0 {
                    buffer.left[i] = out;
                } else {
                    buffer.right[i] = out;
                }
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => self.stages = (value.round() as i32).clamp(4, MAX_STAGES as i32) as usize,
            1 => {
                self.rate = value;
                self.lfo.set_rate(value, self.sample_rate);
            }
            2 => self.depth = value.clamp(0.0, 1.0),
            3 => self.feedback = value.clamp(0.0, 0.9),
            4 => self.center = value.clamp(100.0, 5_000.0),
            5 => self.spread = value.clamp(0.0, 1.0),
            6 => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.stages as f32,
            1 => self.rate,
            2 => self.depth,
            3 => self.feedback,
            4 => self.center,
            5 => self.spread,
            6 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            for stage in self.cascade[ch].iter_mut() {
                stage.reset();
            }
        }
        self.last_out = [0.0; 2];
        self.lfo.set_phase(0.0);
    }

    fn tail_seconds(&self) -> f32 {
        0.05
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{block_rms, run_blocks, sine, STEREO_SR};

    fn prepared() -> PhaserProcessor {
        let mut p = PhaserProcessor::new();
        p.prepare(STEREO_SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = Phaser::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.phaser");
        assert_eq!(info.category, "Modulation");
        assert_eq!(info.params.len(), 7);
        let stages = info.param(0).unwrap();
        assert!(stages.is_stepped());
        assert_eq!(stages.steps, 9);
        assert_eq!(stages.min, 4.0);
        assert_eq!(stages.max, 12.0);
        assert!(info.param(1).unwrap().flags & PARAM_LOG != 0);
        assert!(info.param(4).unwrap().flags & PARAM_LOG != 0);
    }

    #[test]
    fn stage_param_quantises_between_four_and_twelve() {
        let mut p = prepared();
        p.set_param(0, 4.0);
        assert_eq!(p.stage_count(), 4);
        p.set_param(0, 12.0);
        assert_eq!(p.stage_count(), 12);
        p.set_param(0, 7.0);
        assert_eq!(p.stage_count(), 7);
        p.set_param(0, 99.0);
        assert_eq!(p.stage_count(), 12);
    }

    #[test]
    fn output_is_non_silent() {
        let mut p = prepared();
        let input = sine(STEREO_SR, 220.0, 4_000);
        let (l, _r) = run_blocks(&mut p, &input, &input, 128);
        let rms = block_rms(&l, 128).into_iter().fold(0.0f32, f32::max);
        assert!(rms > 1e-3, "rms {rms}");
    }

    #[test]
    fn differs_from_dry() {
        let mut p = prepared();
        let input = sine(STEREO_SR, 600.0, 4_000);
        let (l, _r) = run_blocks(&mut p, &input, &input, 128);
        let diff: f32 = l.iter().zip(input.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1.0, "output is a passthrough, diff {diff}");
    }

    #[test]
    fn notches_sweep_over_time() {
        let mut p = prepared();
        p.set_param(0, 12.0);
        p.set_param(1, 1.0);
        p.set_param(2, 1.0);
        p.set_param(4, 1_000.0);
        p.set_param(6, 1.0);
        let input = sine(STEREO_SR, 1_000.0, 96_000);
        let (l, _r) = run_blocks(&mut p, &input, &input, 256);
        let rms = block_rms(&l, 512);
        let steady: Vec<f32> = rms.iter().skip(4).copied().collect();
        let max = steady.iter().copied().fold(0.0f32, f32::max);
        let min = steady.iter().copied().fold(f32::MAX, f32::min);
        assert!(max > 1e-3, "max {max}");
        assert!(
            max / min.max(1e-6) > 1.5,
            "notches did not move: min {min} max {max}"
        );
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(3, 0.9);
        let input = sine(STEREO_SR, 900.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "non-finite: {a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = Phaser::new().info().clone();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = prepared();
                p.set_param(param.id, v);
                let input = sine(STEREO_SR, 500.0, 8_000);
                let (l, r) = run_blocks(&mut p, &input, &input, 128);
                for (a, b) in l.iter().zip(r.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "param {} = {v}", param.id);
                }
            }
        }
    }

    #[test]
    fn lfo_stays_in_range_over_long_run() {
        let mut p = prepared();
        p.set_param(1, 10.0);
        let input = sine(STEREO_SR, 200.0, 48_000);
        let _ = run_blocks(&mut p, &input, &input, 512);
        let ph = p.lfo_phase();
        assert!((0.0..1.0).contains(&ph), "phase {ph}");
    }

    #[test]
    fn max_feedback_stays_bounded() {
        let mut p = prepared();
        p.set_param(0, 12.0);
        p.set_param(3, 0.9);
        p.set_param(2, 1.0);
        p.set_param(6, 1.0);
        let input = sine(STEREO_SR, 200.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 128);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 32.0, "peak {peak}");
    }

    #[test]
    fn allpass_coefficient_stays_stable() {
        for freq in [20.0f32, 100.0, 5_000.0, 20_000.0, f32::NAN] {
            let mut ap = Allpass::new();
            ap.set_frequency(48_000.0, freq);
            assert!(ap.a.abs() < 1.0, "freq {freq} gave a {}", ap.a);
            for _ in 0..1_000 {
                assert!(ap.process(0.5).is_finite());
            }
        }
    }
}
