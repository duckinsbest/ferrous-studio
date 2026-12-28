//! Vintage Phaser: an optical allpass phaser with component mismatch and drift.
//!
//! Four to twelve first-order allpass sections are swept together, each one
//! detuned by a fixed "component tolerance" table so the notches never line up
//! perfectly — the reason an analogue phaser sounds thick where a digital one
//! sounds thin. Feedback runs through a soft saturator before returning to the
//! chain, and the [`P_DRIFT`] control adds slow, per-stage wobble on top of the
//! LFO sweep.
//!
//! Coefficients are recomputed at a 16-sample control rate; the audio path only
//! ever evaluates the one-pole allpass, so the cost stays flat.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{flush, safe_sr, sanitize, soft_clip, Allpass1, Lfo, Shape, Smooth};

/// Maximum number of allpass sections.
pub const MAX_STAGES: usize = 12;

/// Minimum number of allpass sections.
pub const MIN_STAGES: usize = 4;

/// Samples between coefficient updates.
const CONTROL_RATE: usize = 16;

/// Parameter id of the stage count.
pub const P_STAGES: u32 = 0;
/// Parameter id of the sweep rate.
pub const P_RATE: u32 = 1;
/// Parameter id of the sweep depth.
pub const P_DEPTH: u32 = 2;
/// Parameter id of the feedback amount.
pub const P_FEEDBACK: u32 = 3;
/// Parameter id of the sweep centre frequency.
pub const P_CENTRE: u32 = 4;
/// Parameter id of the component-drift amount.
pub const P_DRIFT: u32 = 5;
/// Parameter id of the feedback saturator.
pub const P_SATURATION: u32 = 6;
/// Parameter id of the stereo LFO offset.
pub const P_STEREO: u32 = 7;
/// Parameter id of the dry/wet mix.
pub const P_MIX: u32 = 8;

/// Number of parameters the plugin exposes.
pub const PARAM_COUNT: usize = 9;

/// Fixed per-stage detune table, emulating resistor tolerance around the op-amps.
const MISMATCH: [f32; MAX_STAGES] = [
    1.0, 1.084, 0.918, 1.152, 0.862, 1.041, 0.947, 1.203, 0.895, 1.061, 0.972, 1.128,
];

/// Metadata and factory for [`VintagePhaserProcessor`].
pub struct VintagePhaser {
    info: PluginInfo,
}

impl Default for VintagePhaser {
    fn default() -> Self {
        Self::new()
    }
}

impl VintagePhaser {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vintage_phaser"),
                name: String::from("Vintage Phaser"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Optical allpass phaser with mismatched stages, a saturated feedback \
                     path and slow component drift.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_STAGES,
                        name: String::from("Stages"),
                        unit: String::new(),
                        min: MIN_STAGES as f32,
                        max: MAX_STAGES as f32,
                        default: 6.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: (MAX_STAGES - MIN_STAGES + 1) as u32,
                    },
                    ParamInfo {
                        id: P_RATE,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.02,
                        max: 10.0,
                        default: 0.45,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_DEPTH,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.7,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_FEEDBACK,
                        name: String::from("Feedback"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 0.95,
                        default: 0.35,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_CENTRE,
                        name: String::from("Centre"),
                        unit: String::from("Hz"),
                        min: 100.0,
                        max: 5_000.0,
                        default: 700.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_DRIFT,
                        name: String::from("Vintage Drift"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.3,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_SATURATION,
                        name: String::from("Saturation"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.25,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_STEREO,
                        name: String::from("Stereo"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.4,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_MIX,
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

impl Plugin for VintagePhaser {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(VintagePhaserProcessor::new())
    }
}

/// Live vintage-phaser instance.
pub struct VintagePhaserProcessor {
    sample_rate: f32,
    stages: usize,
    rate: f32,
    depth: f32,
    feedback: f32,
    centre: f32,
    drift: f32,
    saturation: f32,
    stereo: f32,
    mix: f32,
    mix_smooth: Smooth,
    lfo: Lfo,
    drift_a: Lfo,
    drift_b: Lfo,
    sections: [[Allpass1; MAX_STAGES]; 2],
    last: [f32; 2],
    counter: usize,
}

impl Default for VintagePhaserProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl VintagePhaserProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            stages: 6,
            rate: 0.45,
            depth: 0.7,
            feedback: 0.35,
            centre: 700.0,
            drift: 0.3,
            saturation: 0.25,
            stereo: 0.4,
            mix: 0.5,
            mix_smooth: Smooth::new(0.5, 48_000.0, 20.0),
            lfo: Lfo::new(0.0),
            drift_a: Lfo::new(0.13),
            drift_b: Lfo::new(0.61),
            sections: [[Allpass1::new(); MAX_STAGES]; 2],
            last: [0.0; 2],
            counter: 0,
        }
    }

    /// Number of sections currently in circuit.
    pub fn stage_count(&self) -> usize {
        self.stages.clamp(MIN_STAGES, MAX_STAGES)
    }

    /// Sine-ish LFO shape: a sinusoid with a slightly flattened top.
    fn shape(v: f32) -> f32 {
        (v + 0.18 * v * v * v) / 1.18
    }

    /// Recomputes every section's corner for one channel.
    fn retune(&mut self, ch: usize, sweep: f32, drift: f32) {
        let stages = self.stage_count();
        let sr = self.sample_rate;
        // The sweep spans roughly ±2 octaves around the centre.
        let factor = 2f32.powf(self.depth.clamp(0.0, 1.0) * 2.0 * sweep);
        for s in 0..stages {
            let phase_off = s as f32 * 0.37;
            let wobble =
                1.0 + drift * 0.22 * ((phase_off * std::f32::consts::TAU).sin() * 0.6 + 0.4);
            let f = self.centre * factor * MISMATCH[s] * wobble;
            self.sections[ch][s].set_freq(sr, f);
        }
    }
}

impl Processor for VintagePhaserProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = safe_sr(sample_rate);
        self.lfo.set_rate(self.rate, self.sample_rate);
        self.drift_a.set_rate(0.037, self.sample_rate);
        self.drift_b.set_rate(0.081, self.sample_rate);
        for ch in 0..2 {
            for s in 0..MAX_STAGES {
                self.sections[ch][s].reset();
            }
        }
        self.last = [0.0; 2];
        self.counter = 0;
        self.mix_smooth = Smooth::new(self.mix, self.sample_rate, 20.0);
        self.retune(0, 0.0, 0.0);
        self.retune(1, 0.0, 0.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let target_mix = self.mix.clamp(0.0, 1.0);
        let fb = self.feedback.clamp(0.0, 0.95);
        let drive = 1.0 + self.saturation.clamp(0.0, 1.0) * 4.0;
        let phase_off = self.stereo.clamp(0.0, 1.0) * 0.25;
        let drift = self.drift.clamp(0.0, 1.0);
        let stages = self.stage_count();

        for i in 0..frames {
            let dry = [buffer.left[i], buffer.right[i]];
            let phase = self.lfo.advance();
            let da = self.drift_a.advance();
            let db = self.drift_b.advance();

            if self.counter == 0 {
                for ch in 0..2 {
                    let off = if ch == 0 { 0.0 } else { phase_off };
                    let sweep = Self::shape(Shape::Sine.value(phase + off));
                    let wob =
                        Shape::Sine.value(da + off) * 0.7 + Shape::Sine.value(db + off * 0.5) * 0.3;
                    self.retune(ch, sweep, drift * wob);
                }
            }
            self.counter = (self.counter + 1) % CONTROL_RATE;

            let mut wet = [0.0f32; 2];
            for ch in 0..2 {
                let fed = dry[ch] + self.last[ch] * fb;
                let mut x = fed;
                for s in 0..stages {
                    x = self.sections[ch][s].process(x);
                }
                self.last[ch] = sanitize(soft_clip(x * drive) / drive);
                wet[ch] = flush(x);
            }

            let m = self.mix_smooth.process(target_mix).clamp(0.0, 1.0);
            buffer.left[i] = sanitize(dry[0] * (1.0 - m) + wet[0] * m);
            buffer.right[i] = sanitize(dry[1] * (1.0 - m) + wet[1] * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_STAGES => {
                self.stages =
                    (value.round() as i32).clamp(MIN_STAGES as i32, MAX_STAGES as i32) as usize
            }
            P_RATE => {
                self.rate = value.clamp(0.02, 10.0);
                self.lfo.set_rate(self.rate, self.sample_rate);
            }
            P_DEPTH => self.depth = value.clamp(0.0, 1.0),
            P_FEEDBACK => self.feedback = value.clamp(0.0, 0.95),
            P_CENTRE => self.centre = value.clamp(100.0, 5_000.0),
            P_DRIFT => self.drift = value.clamp(0.0, 1.0),
            P_SATURATION => self.saturation = value.clamp(0.0, 1.0),
            P_STEREO => self.stereo = value.clamp(0.0, 1.0),
            P_MIX => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_STAGES => self.stages as f32,
            P_RATE => self.rate,
            P_DEPTH => self.depth,
            P_FEEDBACK => self.feedback,
            P_CENTRE => self.centre,
            P_DRIFT => self.drift,
            P_SATURATION => self.saturation,
            P_STEREO => self.stereo,
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            for s in 0..MAX_STAGES {
                self.sections[ch][s].reset();
            }
        }
        self.last = [0.0; 2];
        self.lfo.set_phase(0.0);
        self.drift_a.set_phase(0.13);
        self.drift_b.set_phase(0.61);
        self.counter = 0;
    }

    fn latency_samples(&self) -> usize {
        0
    }

    fn tail_seconds(&self) -> f32 {
        0.2
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{rms, run_blocks, sine, SR};

    fn prepared() -> VintagePhaserProcessor {
        let mut p = VintagePhaserProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = VintagePhaser::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.vintage_phaser");
        assert_eq!(info.category, "Modulation");
        assert_eq!(info.params.len(), PARAM_COUNT);
        assert!(info.param(P_RATE).unwrap().flags & PARAM_LOG != 0);
        let st = info.param(P_STAGES).unwrap();
        assert!(st.flags & PARAM_STEPPED != 0);
        assert_eq!(st.steps, 9);
    }

    #[test]
    fn stage_count_is_clamped() {
        let mut p = prepared();
        p.set_param(P_STAGES, 2.0);
        assert_eq!(p.stage_count(), MIN_STAGES);
        p.set_param(P_STAGES, 99.0);
        assert_eq!(p.stage_count(), MAX_STAGES);
    }

    #[test]
    fn sweep_modulates_the_output() {
        let mut p = prepared();
        p.set_param(P_MIX, 0.5);
        p.set_param(P_RATE, 0.5);
        p.set_param(P_DEPTH, 1.0);
        p.set_param(P_FEEDBACK, 0.2);
        let input = sine(SR, 900.0, 48_000);
        let (l, _) = run_blocks(&mut p, &input, &input, 256);
        // A swept phaser drags its notches through the tone: the windowed level
        // must move over a full sweep.
        let mut min = f32::MAX;
        let mut max = 0.0f32;
        for w in l[8_000..].chunks(2_000) {
            let r = rms(w);
            min = min.min(r);
            max = max.max(r);
        }
        assert!(
            max > 0.0 && (max - min) / max > 0.05,
            "no sweep movement: {min}..{max}"
        );
    }

    #[test]
    fn notches_cut_energy_versus_dry() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        p.set_param(P_RATE, 0.02);
        p.set_param(P_DEPTH, 0.0);
        p.set_param(P_FEEDBACK, 0.9);
        p.set_param(P_SATURATION, 0.0);
        p.set_param(P_CENTRE, 700.0);
        p.set_param(P_STAGES, 8.0);
        let input = sine(SR, 700.0, 16_000);
        let (l, _) = run_blocks(&mut p, &input, &input, 256);
        // Allpass sum with feedback cannot be a plain passthrough.
        let diff: f32 = l.iter().zip(input.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 10.0, "diff {diff}");
    }

    #[test]
    fn stereo_channels_differ() {
        let mut p = prepared();
        p.set_param(P_STEREO, 1.0);
        p.set_param(P_RATE, 1.5);
        p.set_param(P_DEPTH, 0.9);
        let input = sine(SR, 600.0, 12_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let diff: f32 = l.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 0.5, "channels identical, diff {diff}");
    }

    #[test]
    fn maximum_feedback_stays_finite_for_ten_seconds() {
        let mut p = prepared();
        p.set_param(P_FEEDBACK, 0.95);
        p.set_param(P_SATURATION, 0.0);
        p.set_param(P_MIX, 1.0);
        let frames = (SR * 10.0) as usize;
        let input = sine(SR, 220.0, frames);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak.is_finite() && peak < 32.0, "peak {peak}");
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(P_DRIFT, 1.0);
        p.set_param(P_RATE, 10.0);
        let input = sine(SR, 1_200.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 512);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "{a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = VintagePhaser::new().info().clone();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = prepared();
                p.set_param(param.id, v);
                let input = sine(SR, 900.0, 6_000);
                let (l, r) = run_blocks(&mut p, &input, &input, 128);
                for (a, b) in l.iter().zip(r.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "param {} = {v}", param.id);
                }
            }
        }
    }

    #[test]
    fn reset_clears_state() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        let input = sine(SR, 400.0, 4_000);
        let _ = run_blocks(&mut p, &input, &input, 128);
        p.reset();
        let silence = vec![0.0f32; 1_000];
        let (l, r) = run_blocks(&mut p, &silence, &silence, 128);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-5, "peak {peak}");
    }
}
