//! Flanger: a single swept delay with feedback and an optional through-zero mode.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{ms_to_samples, sanitize_sample, DelayLine, Lfo, Shape};

/// Largest base delay the delay lines are sized for, in milliseconds.
const MAX_DELAY_MS: f32 = 10.0;

/// Metadata and factory for [`FlangerProcessor`].
pub struct Flanger {
    info: PluginInfo,
}

impl Default for Flanger {
    fn default() -> Self {
        Self::new()
    }
}

impl Flanger {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.flanger"),
                name: String::from("Flanger"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Swept short delay with feedback, stereo offset and a through-zero comb mode.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Delay"),
                        unit: String::from("ms"),
                        min: 0.1,
                        max: MAX_DELAY_MS,
                        default: 1.2,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.01,
                        max: 10.0,
                        default: 0.25,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 2,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.7,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 3,
                        name: String::from("Feedback"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 0.95,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
                        name: String::from("Stereo"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.25,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 5,
                        name: String::from("Through Zero"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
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

impl Plugin for Flanger {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FlangerProcessor::new())
    }
}

/// Live flanger instance.
pub struct FlangerProcessor {
    sample_rate: f32,
    delay_ms: f32,
    rate: f32,
    depth: f32,
    feedback: f32,
    stereo: f32,
    through_zero: bool,
    mix: f32,
    lfo: Lfo,
    lines: [DelayLine; 2],
    last_wet: [f32; 2],
}

impl Default for FlangerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl FlangerProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            delay_ms: 1.2,
            rate: 0.25,
            depth: 0.7,
            feedback: 0.5,
            stereo: 0.25,
            through_zero: false,
            mix: 0.5,
            lfo: Lfo::new(0xF1A6),
            lines: [DelayLine::new(), DelayLine::new()],
            last_wet: [0.0; 2],
        }
    }

    /// Current LFO phase, for meters and tests.
    pub fn lfo_phase(&self) -> f32 {
        self.lfo.phase()
    }

    /// True when the through-zero comb is engaged.
    pub fn through_zero(&self) -> bool {
        self.through_zero
    }
}

impl Processor for FlangerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let capacity = ms_to_samples(MAX_DELAY_MS * 2.0, self.sample_rate) as usize + 8;
        for line in self.lines.iter_mut() {
            line.prepare(capacity);
        }
        self.lfo.set_rate(self.rate, self.sample_rate);
        self.last_wet = [0.0; 2];
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let fb = self.feedback.clamp(0.0, 0.95);
        let depth = self.depth.clamp(0.0, 1.0);
        let mix = self.mix.clamp(0.0, 1.0);
        let base_ms = self.delay_ms.clamp(0.1, MAX_DELAY_MS);
        let phase_step = self.stereo.clamp(0.0, 1.0) * 0.5;

        for i in 0..frames {
            let dry = [buffer.left[i], buffer.right[i]];
            let phase = self.lfo.advance();

            for ch in 0..2 {
                let offset = if ch == 0 { 0.0 } else { phase_step };
                let lfo_v = self.lfo.value_at(Shape::Sine, phase + offset);
                let swept_ms = base_ms * (1.0 + depth * 0.9 * lfo_v);
                let delay = ms_to_samples(swept_ms.max(0.02), self.sample_rate);

                let line_in = dry[ch] + self.last_wet[ch] * fb;
                self.lines[ch].push(sanitize_sample(line_in));
                let delayed = self.lines[ch].read(delay);

                let wet = if self.through_zero {
                    (dry[ch] - delayed) * 0.5
                } else {
                    delayed
                };
                self.last_wet[ch] = sanitize_sample(wet);
                let out = dry[ch] * (1.0 - mix) + wet * mix;
                let out = sanitize_sample(out);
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
            0 => self.delay_ms = value.clamp(0.1, MAX_DELAY_MS),
            1 => {
                self.rate = value;
                self.lfo.set_rate(value, self.sample_rate);
            }
            2 => self.depth = value.clamp(0.0, 1.0),
            3 => self.feedback = value.clamp(0.0, 0.95),
            4 => self.stereo = value.clamp(0.0, 1.0),
            5 => self.through_zero = value >= 0.5,
            6 => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.delay_ms,
            1 => self.rate,
            2 => self.depth,
            3 => self.feedback,
            4 => self.stereo,
            5 => {
                if self.through_zero {
                    1.0
                } else {
                    0.0
                }
            }
            6 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for line in self.lines.iter_mut() {
            line.clear();
        }
        self.last_wet = [0.0; 2];
        self.lfo.set_phase(0.0);
    }

    fn tail_seconds(&self) -> f32 {
        0.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{block_rms, run_blocks, sine, STEREO_SR};

    fn prepared() -> FlangerProcessor {
        let mut p = FlangerProcessor::new();
        p.prepare(STEREO_SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = Flanger::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.flanger");
        assert_eq!(info.category, "Modulation");
        assert_eq!(info.params.len(), 7);
        let tz = info.param(5).unwrap();
        assert!(tz.is_stepped());
        assert_eq!(tz.steps, 2);
        assert!(info.param(0).unwrap().flags & PARAM_LOG != 0);
        assert!(info.param(1).unwrap().flags & PARAM_LOG != 0);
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
        let input = sine(STEREO_SR, 330.0, 4_000);
        let (l, _r) = run_blocks(&mut p, &input, &input, 128);
        let diff: f32 = l.iter().zip(input.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1.0, "output is a passthrough, diff {diff}");
    }

    #[test]
    fn comb_magnitude_moves_over_time() {
        let mut p = prepared();
        p.set_param(0, 2.0);
        p.set_param(1, 1.0);
        p.set_param(2, 1.0);
        p.set_param(3, 0.6);
        p.set_param(4, 0.0);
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
            "comb did not sweep: min {min} max {max}"
        );
    }

    #[test]
    fn through_zero_mode_changes_output() {
        let input = sine(STEREO_SR, 700.0, 4_000);
        let mut a = prepared();
        a.set_param(6, 1.0);
        let (la, _) = run_blocks(&mut a, &input, &input, 128);

        let mut b = prepared();
        b.set_param(5, 1.0);
        b.set_param(6, 1.0);
        let (lb, _) = run_blocks(&mut b, &input, &input, 128);
        assert!(b.through_zero());

        let diff: f32 = la.iter().zip(lb.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(
            diff > 1.0,
            "through-zero produced the same signal, diff {diff}"
        );
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(3, 0.95);
        let input = sine(STEREO_SR, 900.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "non-finite: {a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = Flanger::new().info().clone();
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
    fn feedback_extremes_stay_bounded() {
        let mut p = prepared();
        p.set_param(3, 0.95);
        p.set_param(2, 1.0);
        p.set_param(6, 1.0);
        let input = sine(STEREO_SR, 100.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 128);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 32.0, "peak {peak}");
    }
}
