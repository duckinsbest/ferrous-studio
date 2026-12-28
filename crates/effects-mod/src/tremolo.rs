//! Tremolo: pure amplitude modulation with selectable shapes and stereo phase.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{sanitize_sample, Lfo, Shape, Slew, SHAPE_COUNT};

/// Metadata and factory for [`TremoloProcessor`].
pub struct Tremolo {
    info: PluginInfo,
}

impl Default for Tremolo {
    fn default() -> Self {
        Self::new()
    }
}

impl Tremolo {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.tremolo"),
                name: String::from("Tremolo"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Gain-only tremolo with sine, triangle, square and sample-and-hold shapes.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.05,
                        max: 20.0,
                        default: 4.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.6,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 2,
                        name: String::from("Shape"),
                        unit: String::new(),
                        min: 0.0,
                        max: (SHAPE_COUNT - 1) as f32,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: SHAPE_COUNT,
                    },
                    ParamInfo {
                        id: 3,
                        name: String::from("Stereo"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
                        name: String::from("Smoothness"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.2,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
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

impl Plugin for Tremolo {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(TremoloProcessor::new())
    }
}

/// Live tremolo instance. Holds no delay line: the effect is gain only.
pub struct TremoloProcessor {
    sample_rate: f32,
    rate: f32,
    depth: f32,
    shape: Shape,
    stereo: f32,
    smoothness: f32,
    mix: f32,
    lfo: Lfo,
    slew: [Slew; 2],
    mix_slew: Slew,
}

impl Default for TremoloProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl TremoloProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            rate: 4.0,
            depth: 0.6,
            shape: Shape::Sine,
            stereo: 0.0,
            smoothness: 0.2,
            mix: 1.0,
            lfo: Lfo::new(0x7E30),
            slew: [Slew::new(1.0), Slew::new(1.0)],
            mix_slew: Slew::new(1.0),
        }
    }

    /// Current LFO phase, for meters and tests.
    pub fn lfo_phase(&self) -> f32 {
        self.lfo.phase()
    }

    /// Active modulation shape.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Current smoothed gain of the left channel, for meters.
    pub fn gain_left(&self) -> f32 {
        self.slew[0].value()
    }

    fn update_smoothing(&mut self) {
        let ms = self.smoothness.clamp(0.0, 1.0) * 25.0;
        for s in self.slew.iter_mut() {
            s.set_time_ms(ms, self.sample_rate);
        }
        self.mix_slew.set_time_ms(ms.max(5.0), self.sample_rate);
    }
}

impl Processor for TremoloProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.lfo.set_rate(self.rate, self.sample_rate);
        self.update_smoothing();
        for s in self.slew.iter_mut() {
            s.set_immediate(1.0);
        }
        self.mix_slew.set_immediate(self.mix);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let depth = self.depth.clamp(0.0, 1.0);
        let target_mix = self.mix.clamp(0.0, 1.0);
        let phase_step = self.stereo.clamp(0.0, 1.0) * 0.5;
        let shape = self.shape;

        for i in 0..frames {
            let phase = self.lfo.advance();
            let mix = self.mix_slew.process(target_mix).clamp(0.0, 1.0);

            for ch in 0..2 {
                let offset = if ch == 0 { 0.0 } else { phase_step };
                let lfo_v = self.lfo.value_at(shape, phase + offset);
                // Unipolar 0..1 so full depth can reach silence.
                let m = 0.5 * (1.0 + lfo_v);
                let target = (1.0 - depth * (1.0 - m)).clamp(0.0, 1.0);
                let g = self.slew[ch].process(target).clamp(0.0, 1.0);
                let dry = if ch == 0 {
                    buffer.left[i]
                } else {
                    buffer.right[i]
                };
                let out = sanitize_sample(dry * ((1.0 - mix) + g * mix));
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
            0 => {
                self.rate = value.clamp(0.05, 20.0);
                self.lfo.set_rate(self.rate, self.sample_rate);
            }
            1 => self.depth = value.clamp(0.0, 1.0),
            2 => self.shape = Shape::from_index(value.max(0.0).round() as u32),
            3 => self.stereo = value.clamp(0.0, 1.0),
            4 => {
                self.smoothness = value.clamp(0.0, 1.0);
                self.update_smoothing();
            }
            5 => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.rate,
            1 => self.depth,
            2 => Shape::ALL
                .iter()
                .position(|s| *s == self.shape)
                .unwrap_or(0) as f32,
            3 => self.stereo,
            4 => self.smoothness,
            5 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.lfo.set_phase(0.0);
        for s in self.slew.iter_mut() {
            s.set_immediate(1.0);
        }
        self.mix_slew.set_immediate(self.mix);
    }

    fn latency_samples(&self) -> usize {
        0
    }

    fn tail_seconds(&self) -> f32 {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{block_rms, run_blocks, sine, STEREO_SR};

    fn prepared() -> TremoloProcessor {
        let mut p = TremoloProcessor::new();
        p.prepare(STEREO_SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = Tremolo::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.tremolo");
        assert_eq!(info.category, "Modulation");
        assert_eq!(info.params.len(), 6);
        let shape = info.param(2).unwrap();
        assert!(shape.is_stepped());
        assert_eq!(shape.steps, SHAPE_COUNT);
        assert!(info.param(0).unwrap().flags & PARAM_LOG != 0);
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
    fn rms_varies_at_lfo_rate() {
        let mut p = prepared();
        p.set_param(0, 4.0);
        p.set_param(1, 1.0);
        p.set_param(2, 0.0);
        p.set_param(4, 0.0);
        p.set_param(5, 1.0);
        let input = sine(STEREO_SR, 440.0, 96_000);
        let (l, _r) = run_blocks(&mut p, &input, &input, 128);
        let rms = block_rms(&l, 128);
        let steady: Vec<f32> = rms.iter().skip(8).copied().collect();
        let max = steady.iter().copied().fold(0.0f32, f32::max);
        let min = steady.iter().copied().fold(f32::MAX, f32::min);
        assert!(max > 0.1, "max {max}");
        assert!(min / max < 0.25, "gain barely moved: min {min} max {max}");
    }

    #[test]
    fn is_gain_only() {
        let mut p = prepared();
        p.set_param(0, 0.05);
        p.set_param(1, 0.0);
        p.set_param(5, 1.0);
        let input = sine(STEREO_SR, 500.0, 4_000);
        let (l, _r) = run_blocks(&mut p, &input, &input, 128);
        let diff: f32 = l.iter().zip(input.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff < 1e-3, "zero depth should be transparent, diff {diff}");
        assert_eq!(p.latency_samples(), 0);
    }

    #[test]
    fn shapes_produce_different_output() {
        let input = sine(STEREO_SR, 440.0, 8_000);
        let mut outs = Vec::new();
        for idx in 0..SHAPE_COUNT {
            let mut p = prepared();
            p.set_param(0, 3.0);
            p.set_param(1, 1.0);
            p.set_param(2, idx as f32);
            p.set_param(4, 0.0);
            p.set_param(5, 1.0);
            let (l, _r) = run_blocks(&mut p, &input, &input, 128);
            outs.push(l);
        }
        for a in 0..outs.len() {
            for b in (a + 1)..outs.len() {
                let diff: f32 = outs[a]
                    .iter()
                    .zip(outs[b].iter())
                    .map(|(x, y)| (x - y).abs())
                    .sum();
                assert!(diff > 1.0, "shapes {a} and {b} identical, diff {diff}");
            }
        }
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(2, 3.0);
        p.set_param(4, 1.0);
        let input = sine(STEREO_SR, 1_000.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "non-finite: {a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = Tremolo::new().info().clone();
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
        p.set_param(0, 20.0);
        let input = sine(STEREO_SR, 200.0, 48_000);
        let _ = run_blocks(&mut p, &input, &input, 512);
        let ph = p.lfo_phase();
        assert!((0.0..1.0).contains(&ph), "phase {ph}");
    }

    #[test]
    fn gain_never_leaves_unit_range() {
        let mut p = prepared();
        p.set_param(0, 20.0);
        p.set_param(1, 1.0);
        p.set_param(2, 3.0);
        p.set_param(4, 0.0);
        p.set_param(5, 1.0);
        let input = sine(STEREO_SR, 300.0, 24_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 64);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.abs() <= 1.0001 && b.abs() <= 1.0001, "gain leak: {a} {b}");
        }
    }
}
