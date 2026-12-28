//! Auto Pan: constant-power stereo movement with selectable shapes.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{constant_power_pan, sanitize_sample, Lfo, Shape, Slew, SHAPE_COUNT};

/// Metadata and factory for [`AutoPanProcessor`].
pub struct AutoPan {
    info: PluginInfo,
}

impl Default for AutoPan {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoPan {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.autopan"),
                name: String::from("Auto Pan"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Constant-power automatic panning with four shapes and adjustable width.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.05,
                        max: 20.0,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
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
                        name: String::from("Phase"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
                        name: String::from("Width"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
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

impl Plugin for AutoPan {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(AutoPanProcessor::new())
    }
}

/// Live auto-pan instance.
pub struct AutoPanProcessor {
    sample_rate: f32,
    rate: f32,
    depth: f32,
    shape: Shape,
    phase_offset: f32,
    width: f32,
    mix: f32,
    lfo: Lfo,
    gain_slew: [Slew; 2],
    mix_slew: Slew,
}

impl Default for AutoPanProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoPanProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            rate: 0.5,
            depth: 1.0,
            shape: Shape::Sine,
            phase_offset: 0.0,
            width: 1.0,
            mix: 1.0,
            lfo: Lfo::new(0x2C0A),
            gain_slew: [Slew::new(1.0), Slew::new(1.0)],
            mix_slew: Slew::new(1.0),
        }
    }

    /// Current LFO phase, for meters and tests.
    pub fn lfo_phase(&self) -> f32 {
        self.lfo.phase()
    }

    /// Active panning shape.
    pub fn shape(&self) -> Shape {
        self.shape
    }

    /// Current left-channel pan gain, for meters.
    pub fn gain_left(&self) -> f32 {
        self.gain_slew[0].value()
    }
}

impl Processor for AutoPanProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.lfo.set_rate(self.rate, self.sample_rate);
        for s in self.gain_slew.iter_mut() {
            s.set_time_ms(3.0, self.sample_rate);
            s.set_immediate(1.0);
        }
        self.mix_slew.set_time_ms(5.0, self.sample_rate);
        self.mix_slew.set_immediate(self.mix);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let depth = self.depth.clamp(0.0, 1.0);
        let width = self.width.clamp(0.0, 1.0);
        let target_mix = self.mix.clamp(0.0, 1.0);
        let shape = self.shape;
        let offset = self.phase_offset.clamp(0.0, 1.0);

        for i in 0..frames {
            let phase = self.lfo.advance() + offset;
            let lfo_v = self.lfo.value_at(shape, phase);
            let position = (lfo_v * depth).clamp(-1.0, 1.0);
            let (l, r) = constant_power_pan(position);
            // Width pulls the law back toward unity gain at 0.
            let target_l = (1.0 + width * (l - 1.0)).clamp(0.0, 1.0);
            let target_r = (1.0 + width * (r - 1.0)).clamp(0.0, 1.0);

            let gl = self.gain_slew[0].process(target_l).clamp(0.0, 1.0);
            let gr = self.gain_slew[1].process(target_r).clamp(0.0, 1.0);
            let mix = self.mix_slew.process(target_mix).clamp(0.0, 1.0);

            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];
            buffer.left[i] = sanitize_sample(dry_l * ((1.0 - mix) + gl * mix));
            buffer.right[i] = sanitize_sample(dry_r * ((1.0 - mix) + gr * mix));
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
            3 => self.phase_offset = value.clamp(0.0, 1.0),
            4 => self.width = value.clamp(0.0, 1.0),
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
            3 => self.phase_offset,
            4 => self.width,
            5 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.lfo.set_phase(0.0);
        for s in self.gain_slew.iter_mut() {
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

    fn prepared() -> AutoPanProcessor {
        let mut p = AutoPanProcessor::new();
        p.prepare(STEREO_SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = AutoPan::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.autopan");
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
    fn channel_rms_varies_at_lfo_rate() {
        let mut p = prepared();
        p.set_param(0, 2.0);
        p.set_param(1, 1.0);
        p.set_param(2, 0.0);
        p.set_param(4, 1.0);
        p.set_param(5, 1.0);
        let input = sine(STEREO_SR, 440.0, 96_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 128);
        let rms_l = block_rms(&l, 128);
        let rms_r = block_rms(&r, 128);
        let steady_l: Vec<f32> = rms_l.iter().skip(8).copied().collect();
        let steady_r: Vec<f32> = rms_r.iter().skip(8).copied().collect();
        let max_l = steady_l.iter().copied().fold(0.0f32, f32::max);
        let min_l = steady_l.iter().copied().fold(f32::MAX, f32::min);
        let max_r = steady_r.iter().copied().fold(0.0f32, f32::max);
        let min_r = steady_r.iter().copied().fold(f32::MAX, f32::min);
        assert!(max_l > 0.1 && max_r > 0.1, "left {max_l} right {max_r}");
        assert!(min_l / max_l < 0.25, "left barely moved: {min_l} / {max_l}");
        assert!(
            min_r / max_r < 0.25,
            "right barely moved: {min_r} / {max_r}"
        );
    }

    #[test]
    fn panning_is_constant_power() {
        let mut p = prepared();
        p.set_param(0, 1.0);
        p.set_param(1, 1.0);
        p.set_param(4, 1.0);
        p.set_param(5, 1.0);
        let input = sine(STEREO_SR, 300.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 128);
        let mut worst: f32 = 0.0;
        for (i, (a, b)) in l.iter().zip(r.iter()).enumerate().take(40_000).skip(2_000) {
            let power = a * a + b * b;
            let reference = input[i] * input[i];
            if reference > 1e-6 {
                worst = worst.max((power - reference).abs() / reference);
            }
        }
        assert!(worst < 0.02, "power law drifted by {worst}");
    }

    #[test]
    fn zero_width_is_transparent() {
        let mut p = prepared();
        p.set_param(1, 1.0);
        p.set_param(4, 0.0);
        p.set_param(5, 1.0);
        let input = sine(STEREO_SR, 500.0, 8_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 128);
        for (i, (a, b)) in l.iter().zip(r.iter()).enumerate().skip(4_000) {
            assert!(
                (a - input[i]).abs() < 1e-3,
                "left at {i}: {a} vs {}",
                input[i]
            );
            assert!(
                (b - input[i]).abs() < 1e-3,
                "right at {i}: {b} vs {}",
                input[i]
            );
        }
    }

    #[test]
    fn shapes_produce_different_output() {
        let input = sine(STEREO_SR, 440.0, 8_000);
        let mut outs = Vec::new();
        for idx in 0..SHAPE_COUNT {
            let mut p = prepared();
            p.set_param(0, 2.0);
            p.set_param(2, idx as f32);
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
        p.set_param(0, 20.0);
        let input = sine(STEREO_SR, 1_000.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "non-finite: {a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = AutoPan::new().info().clone();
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
    fn gain_never_exceeds_unity() {
        let mut p = prepared();
        p.set_param(0, 20.0);
        p.set_param(2, 3.0);
        p.set_param(4, 1.0);
        p.set_param(5, 1.0);
        let input = sine(STEREO_SR, 300.0, 24_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 64);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.abs() <= 1.0001 && b.abs() <= 1.0001, "gain leak: {a} {b}");
        }
    }
}
