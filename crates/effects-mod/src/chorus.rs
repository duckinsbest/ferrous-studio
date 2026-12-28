//! Chorus: three modulated delay taps with tone shaping on the wet path.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH,
};

use crate::common::{ms_to_samples, sanitize_sample, Biquad, DelayLine, Lfo, Shape};

/// Base delay of the first tap, in milliseconds.
const TAP_A_MS: f32 = 5.0;
/// Base delay of the middle tap, in milliseconds.
const TAP_B_MS: f32 = 22.5;
/// Base delay of the last tap, in milliseconds.
const TAP_C_MS: f32 = 40.0;

/// Phase offset between adjacent taps, in cycles.
const TAP_PHASE: f32 = 0.33;

/// Metadata and factory for [`ChorusProcessor`].
pub struct Chorus {
    info: PluginInfo,
}

impl Default for Chorus {
    fn default() -> Self {
        Self::new()
    }
}

impl Chorus {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.chorus"),
                name: String::from("Chorus"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Three-tap chorus with per-tap LFO phase, wet-path tone controls and feedback.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.01,
                        max: 10.0,
                        default: 0.6,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.45,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 2,
                        name: String::from("Feedback"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 0.9,
                        default: 0.15,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 3,
                        name: String::from("Spread"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
                        name: String::from("Stereo"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.35,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 5,
                        name: String::from("Low Cut"),
                        unit: String::from("Hz"),
                        min: 20.0,
                        max: 2_000.0,
                        default: 120.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 6,
                        name: String::from("High Cut"),
                        unit: String::from("Hz"),
                        min: 1_000.0,
                        max: 18_000.0,
                        default: 9_000.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 7,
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

impl Plugin for Chorus {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(ChorusProcessor::new())
    }
}

/// Live chorus instance.
pub struct ChorusProcessor {
    sample_rate: f32,
    rate: f32,
    depth: f32,
    feedback: f32,
    spread: f32,
    stereo: f32,
    low_cut: f32,
    high_cut: f32,
    mix: f32,
    lfo: Lfo,
    lines: [DelayLine; 2],
    low: [Biquad; 2],
    high: [Biquad; 2],
    last_wet: [f32; 2],
    taps_ms: [f32; 3],
    mix_slew: f32,
}

impl Default for ChorusProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl ChorusProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            rate: 0.6,
            depth: 0.45,
            feedback: 0.15,
            spread: 1.0,
            stereo: 0.35,
            low_cut: 120.0,
            high_cut: 9_000.0,
            mix: 0.5,
            lfo: Lfo::new(0x51F0),
            lines: [DelayLine::new(), DelayLine::new()],
            low: [Biquad::new(), Biquad::new()],
            high: [Biquad::new(), Biquad::new()],
            last_wet: [0.0; 2],
            taps_ms: [TAP_A_MS, TAP_B_MS, TAP_C_MS],
            mix_slew: 0.5,
        }
    }

    /// Current LFO phase, for meters and tests.
    pub fn lfo_phase(&self) -> f32 {
        self.lfo.phase()
    }

    /// Recomputes the tap times from the spread control.
    fn update_taps(&mut self) {
        let centre = TAP_B_MS;
        let s = self.spread.clamp(0.0, 1.0);
        self.taps_ms = [
            centre + (TAP_A_MS - centre) * s,
            centre,
            centre + (TAP_C_MS - centre) * s,
        ];
    }

    /// Recomputes the wet-path filters for the current sample rate.
    fn update_filters(&mut self) {
        for ch in 0..2 {
            self.low[ch].set_highpass(self.sample_rate, self.low_cut, 0.707);
            self.high[ch].set_lowpass(self.sample_rate, self.high_cut, 0.707);
        }
    }
}

impl Processor for ChorusProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        // 40 ms base + 45 % modulation headroom, rounded up.
        let max_ms = TAP_C_MS * 1.5;
        let capacity = ms_to_samples(max_ms, self.sample_rate) as usize + 8;
        for line in self.lines.iter_mut() {
            line.prepare(capacity);
        }
        self.lfo.set_rate(self.rate, self.sample_rate);
        self.update_taps();
        self.update_filters();
        for b in self.low.iter_mut().chain(self.high.iter_mut()) {
            b.reset();
        }
        self.last_wet = [0.0; 2];
        self.mix_slew = self.mix;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let fb = self.feedback.clamp(0.0, 0.9);
        let depth = self.depth.clamp(0.0, 1.0);
        let target_mix = self.mix.clamp(0.0, 1.0);
        let phase_step = self.stereo.clamp(0.0, 1.0) * 0.5;

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];
            let phase = self.lfo.advance();
            let mut wet = [0.0f32; 2];
            let dry = [dry_l, dry_r];

            for ch in 0..2 {
                let ch_phase = if ch == 0 { 0.0 } else { phase_step };
                let line_in = dry[ch] + self.last_wet[ch] * fb;
                self.lines[ch].push(sanitize_sample(line_in));

                let mut sum = 0.0f32;
                for (t, base_ms) in self.taps_ms.iter().enumerate() {
                    let offset = ch_phase + TAP_PHASE * t as f32;
                    let mod_lfo = self.lfo.value_at(Shape::Sine, phase + offset);
                    let tap_ms = base_ms * (1.0 + depth * 0.35 * mod_lfo);
                    let delay = ms_to_samples(tap_ms, self.sample_rate);
                    sum += self.lines[ch].read(delay);
                }
                let taps = self.taps_ms.len() as f32;
                let mut w = sum / taps;
                w = self.low[ch].process(w);
                w = self.high[ch].process(w);
                self.last_wet[ch] = sanitize_sample(w);
                wet[ch] = w;
            }

            self.mix_slew += (target_mix - self.mix_slew) * 0.002;
            let m = self.mix_slew.clamp(0.0, 1.0);
            buffer.left[i] = sanitize_sample(dry_l * (1.0 - m) + wet[0] * m);
            buffer.right[i] = sanitize_sample(dry_r * (1.0 - m) + wet[1] * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => {
                self.rate = value;
                self.lfo.set_rate(value, self.sample_rate);
            }
            1 => self.depth = value,
            2 => self.feedback = value.clamp(0.0, 0.9),
            3 => {
                self.spread = value.clamp(0.0, 1.0);
                self.update_taps();
            }
            4 => self.stereo = value.clamp(0.0, 1.0),
            5 => {
                self.low_cut = value;
                self.update_filters();
            }
            6 => {
                self.high_cut = value;
                self.update_filters();
            }
            7 => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.rate,
            1 => self.depth,
            2 => self.feedback,
            3 => self.spread,
            4 => self.stereo,
            5 => self.low_cut,
            6 => self.high_cut,
            7 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for line in self.lines.iter_mut() {
            line.clear();
        }
        for b in self.low.iter_mut().chain(self.high.iter_mut()) {
            b.reset();
        }
        self.last_wet = [0.0; 2];
        self.lfo.set_phase(0.0);
    }

    fn latency_samples(&self) -> usize {
        0
    }

    fn tail_seconds(&self) -> f32 {
        0.25
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{block_rms, run_blocks, sine, STEREO_SR};

    fn prepared() -> ChorusProcessor {
        let mut p = ChorusProcessor::new();
        p.prepare(STEREO_SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = Chorus::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.chorus");
        assert_eq!(info.category, "Modulation");
        assert_eq!(info.params.len(), 8);
        assert!(info.param(0).unwrap().flags & PARAM_LOG != 0);
        assert_eq!(info.version_string(), "1.0.0");
        let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
        ids.sort();
        ids.dedup();
        assert_eq!(ids.len(), info.params.len());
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
    fn stereo_channels_differ() {
        let mut p = prepared();
        let input = sine(STEREO_SR, 440.0, 4_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 128);
        let diff: f32 = l.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 0.5, "channels identical, diff {diff}");
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(2, 0.9);
        let input = sine(STEREO_SR, 1_000.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        assert_eq!(l.len(), 48_000);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "non-finite: {a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = Chorus::new().info().clone();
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
        p.set_param(0, 10.0);
        let input = sine(STEREO_SR, 200.0, 48_000);
        let _ = run_blocks(&mut p, &input, &input, 512);
        let ph = p.lfo_phase();
        assert!((0.0..1.0).contains(&ph), "phase {ph}");
    }

    #[test]
    fn reset_clears_tail() {
        let mut p = prepared();
        let input = sine(STEREO_SR, 300.0, 2_000);
        let _ = run_blocks(&mut p, &input, &input, 128);
        p.reset();
        let silence = vec![0.0f32; 1_000];
        let (l, r) = run_blocks(&mut p, &silence, &silence, 128);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-6, "peak after reset {peak}");
    }
}
