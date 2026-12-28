//! Hyper Chorus: eight detuned voices spread across the stereo field.
//!
//! Every voice owns its own LFO — a slightly different rate, a different
//! starting phase — and its own pan position. Because no two voices share a
//! phase, the left and right sums never coincide: the effect stays wide even on
//! a mono source, and it deliberately does *not* collapse to mono when the
//! width control is up.
//!
//! The wet path is finished with a low cut and a high shelf, so the chorus can be
//! pushed bright without taking the low end with it.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{
    flush, ms_to_samples, pan_gains, safe_sr, sanitize, soft_clip, Biquad, DelayLine, FilterKind,
    Lfo, Shape, Smooth,
};

/// Largest number of voices.
pub const MAX_VOICES: usize = 8;

/// Nominal delay in milliseconds.
pub const BASE_MS: f32 = 14.0;

/// Peak modulation depth in milliseconds.
pub const MAX_MOD_MS: f32 = 10.0;

/// Parameter id of the voice count.
pub const P_VOICES: u32 = 0;
/// Parameter id of the modulation rate.
pub const P_RATE: u32 = 1;
/// Parameter id of the modulation depth.
pub const P_DEPTH: u32 = 2;
/// Parameter id of the stereo spread.
pub const P_SPREAD: u32 = 3;
/// Parameter id of the stereo width.
pub const P_WIDTH: u32 = 4;
/// Parameter id of the wet high-shelf gain.
pub const P_TONE: u32 = 5;
/// Parameter id of the wet low cut.
pub const P_LOW_CUT: u32 = 6;
/// Parameter id of the feedback amount.
pub const P_FEEDBACK: u32 = 7;
/// Parameter id of the dry/wet mix.
pub const P_MIX: u32 = 8;

/// Number of parameters the plugin exposes.
pub const PARAM_COUNT: usize = 9;

/// Metadata and factory for [`HyperChorusProcessor`].
pub struct HyperChorus {
    info: PluginInfo,
}

impl Default for HyperChorus {
    fn default() -> Self {
        Self::new()
    }
}

impl HyperChorus {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.hyper_chorus"),
                name: String::from("Hyper Chorus"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Eight-voice chorus with independent LFO rates and phases, stereo \
                     spreading, and a shelved, low-cut wet path.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_VOICES,
                        name: String::from("Voices"),
                        unit: String::new(),
                        min: 1.0,
                        max: MAX_VOICES as f32,
                        default: 6.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: MAX_VOICES as u32,
                    },
                    ParamInfo {
                        id: P_RATE,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.02,
                        max: 8.0,
                        default: 0.35,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_DEPTH,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.55,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_SPREAD,
                        name: String::from("Spread"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.8,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_WIDTH,
                        name: String::from("Width"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.7,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_TONE,
                        name: String::from("Tone"),
                        unit: String::from("dB"),
                        min: -12.0,
                        max: 12.0,
                        default: 2.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_LOW_CUT,
                        name: String::from("Low Cut"),
                        unit: String::from("Hz"),
                        min: 30.0,
                        max: 1_000.0,
                        default: 120.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_FEEDBACK,
                        name: String::from("Feedback"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 0.9,
                        default: 0.15,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_MIX,
                        name: String::from("Mix"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.45,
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

impl Plugin for HyperChorus {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(HyperChorusProcessor::new())
    }
}

/// Live hyper-chorus instance.
pub struct HyperChorusProcessor {
    sample_rate: f32,
    voices: usize,
    rate: f32,
    depth: f32,
    spread: f32,
    width: f32,
    tone: f32,
    low_cut: f32,
    feedback: f32,
    mix: f32,
    mix_smooth: Smooth,
    lfos: [Lfo; MAX_VOICES],
    lines: [DelayLine; 2],
    shelf: [Biquad; 2],
    low: [Biquad; 2],
    last: [f32; 2],
}

impl Default for HyperChorusProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl HyperChorusProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        let lfos: [Lfo; MAX_VOICES] =
            std::array::from_fn(|v| Lfo::new(v as f32 / MAX_VOICES as f32));
        Self {
            sample_rate: 48_000.0,
            voices: 6,
            rate: 0.35,
            depth: 0.55,
            spread: 0.8,
            width: 0.7,
            tone: 2.0,
            low_cut: 120.0,
            feedback: 0.15,
            mix: 0.45,
            mix_smooth: Smooth::new(0.45, 48_000.0, 20.0),
            lfos,
            lines: [DelayLine::new(), DelayLine::new()],
            shelf: [Biquad::new(); 2],
            low: [Biquad::new(); 2],
            last: [0.0; 2],
        }
    }

    /// Number of voices currently running.
    pub fn voice_count(&self) -> usize {
        self.voices.clamp(1, MAX_VOICES)
    }

    /// Per-voice LFO rate multiplier, detuning the voices against each other.
    fn rate_multiplier(&self, v: usize) -> f32 {
        let n = self.voice_count() as f32;
        let centre = (n - 1.0) * 0.5;
        1.0 + 0.16 * (v as f32 - centre) / n.max(1.0)
    }

    /// Applies the current rate to every voice.
    fn update_rates(&mut self) {
        let sr = self.sample_rate;
        for v in 0..MAX_VOICES {
            let hz = self.rate * self.rate_multiplier(v);
            self.lfos[v].set_rate(hz, sr);
        }
    }

    /// Recomputes the wet-path shelf and low cut.
    fn refresh_filters(&mut self) {
        let sr = self.sample_rate;
        for ch in 0..2 {
            self.shelf[ch].set(FilterKind::HighShelf, sr, 5_000.0, 0.707, self.tone);
            self.low[ch].set(FilterKind::HighPass, sr, self.low_cut, 0.707, 0.0);
        }
    }
}

impl Processor for HyperChorusProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = safe_sr(sample_rate);
        let capacity = ms_to_samples(BASE_MS + MAX_MOD_MS + 4.0, self.sample_rate) as usize + 16;
        for line in self.lines.iter_mut() {
            line.prepare(capacity);
        }
        self.update_rates();
        self.refresh_filters();
        self.last = [0.0; 2];
        self.mix_smooth = Smooth::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 || !self.lines[0].is_ready() {
            return;
        }
        let voices = self.voice_count();
        let target_mix = self.mix.clamp(0.0, 1.0);
        let depth = self.depth.clamp(0.0, 1.0);
        let spread = self.spread.clamp(0.0, 1.0);
        let width_off = self.width.clamp(0.0, 1.0) * 0.37;
        let fb = self.feedback.clamp(0.0, 0.9);
        let norm = 1.0 / (voices as f32).sqrt();

        let mut pans = [(0.0f32, 0.0f32); MAX_VOICES];
        for v in 0..voices {
            let pos = if voices > 1 {
                spread * (-1.0 + 2.0 * v as f32 / (voices as f32 - 1.0))
            } else {
                0.0
            };
            pans[v] = pan_gains(pos);
        }

        for i in 0..frames {
            let dry = [buffer.left[i], buffer.right[i]];
            let mut phases = [0.0f32; MAX_VOICES];
            for v in 0..MAX_VOICES {
                phases[v] = self.lfos[v].advance();
            }

            let mut wet = [0.0f32; 2];
            for ch in 0..2 {
                let ch_off = if ch == 0 { 0.0 } else { width_off };
                let fed = dry[ch] + self.last[ch] * fb;
                self.lines[ch].push(sanitize(fed));
                let mut sum_l = 0.0f32;
                let mut sum_r = 0.0f32;
                for v in 0..voices {
                    let modv = Shape::Sine.value(phases[v] + ch_off + v as f32 * 0.125);
                    let ms = (BASE_MS + depth * MAX_MOD_MS * modv).clamp(1.0, BASE_MS + MAX_MOD_MS);
                    let s = self.lines[ch].read(ms_to_samples(ms, self.sample_rate)) * norm;
                    let (pl, pr) = pans[v];
                    sum_l += s * pl;
                    sum_r += s * pr;
                }
                // Keep the voice-panned image: left pan feeds left, right feeds right.
                let mono = (sum_l + sum_r) * 0.5;
                let s = match ch {
                    0 => sum_l * 0.75 + mono * 0.25,
                    _ => sum_r * 0.75 + mono * 0.25,
                };
                let mut w = self.low[ch].process(s);
                w = self.shelf[ch].process(w);
                self.last[ch] = sanitize(soft_clip(w));
                wet[ch] = flush(w);
            }

            let m = self.mix_smooth.process(target_mix).clamp(0.0, 1.0);
            buffer.left[i] = sanitize(dry[0] * (1.0 - m) + wet[0] * m);
            buffer.right[i] = sanitize(dry[1] * (1.0 - m) + wet[1] * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_VOICES => self.voices = (value.round() as i32).clamp(1, MAX_VOICES as i32) as usize,
            P_RATE => {
                self.rate = value.clamp(0.02, 8.0);
                self.update_rates();
            }
            P_DEPTH => self.depth = value.clamp(0.0, 1.0),
            P_SPREAD => self.spread = value.clamp(0.0, 1.0),
            P_WIDTH => self.width = value.clamp(0.0, 1.0),
            P_TONE => {
                self.tone = value.clamp(-12.0, 12.0);
                self.refresh_filters();
            }
            P_LOW_CUT => {
                self.low_cut = value.clamp(30.0, 1_000.0);
                self.refresh_filters();
            }
            P_FEEDBACK => self.feedback = value.clamp(0.0, 0.9),
            P_MIX => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_VOICES => self.voices as f32,
            P_RATE => self.rate,
            P_DEPTH => self.depth,
            P_SPREAD => self.spread,
            P_WIDTH => self.width,
            P_TONE => self.tone,
            P_LOW_CUT => self.low_cut,
            P_FEEDBACK => self.feedback,
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for line in self.lines.iter_mut() {
            line.clear();
        }
        for f in self.shelf.iter_mut().chain(self.low.iter_mut()) {
            f.reset();
        }
        for (v, lfo) in self.lfos.iter_mut().enumerate() {
            lfo.set_phase(v as f32 / MAX_VOICES as f32);
        }
        self.last = [0.0; 2];
    }

    fn latency_samples(&self) -> usize {
        0
    }

    fn tail_seconds(&self) -> f32 {
        (BASE_MS + MAX_MOD_MS) * 0.001 * 1.5
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{rms, run_blocks, sine, SR};

    fn prepared() -> HyperChorusProcessor {
        let mut p = HyperChorusProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = HyperChorus::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.hyper_chorus");
        assert_eq!(info.category, "Modulation");
        assert_eq!(info.params.len(), PARAM_COUNT);
        assert!(info.param(P_RATE).unwrap().flags & PARAM_LOG != 0);
        let v = info.param(P_VOICES).unwrap();
        assert!(v.flags & PARAM_STEPPED != 0);
        assert_eq!(v.steps, MAX_VOICES as u32);
        assert!(info.param(P_TONE).unwrap().flags & PARAM_BIPOLAR != 0);
    }

    #[test]
    fn left_and_right_differ_measurably() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        p.set_param(P_VOICES, 8.0);
        p.set_param(P_WIDTH, 1.0);
        p.set_param(P_SPREAD, 1.0);
        let input = sine(SR, 330.0, 24_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let diff: f32 = l.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).sum();
        let energy: f32 = l.iter().map(|a| a.abs()).sum();
        assert!(diff > energy * 0.05, "channels too similar: diff {diff} energy {energy}");
        assert!(rms(&l[4_000..]) > 1e-3);
    }

    #[test]
    fn does_not_collapse_to_mono_on_a_mono_source() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        p.set_param(P_WIDTH, 1.0);
        let input = sine(SR, 220.0, 24_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let corr: f32 = l
            .iter()
            .zip(r.iter())
            .map(|(a, b)| a * b)
            .sum::<f32>()
            / (l.iter().map(|a| a * a).sum::<f32>().sqrt()
                * r.iter().map(|b| b * b).sum::<f32>().sqrt())
                .max(1e-9);
        assert!(corr < 0.999, "channels fully correlated: {corr}");
    }

    #[test]
    fn voice_count_changes_the_density() {
        let input = sine(SR, 500.0, 12_000);
        let mut one = prepared();
        one.set_param(P_MIX, 1.0);
        one.set_param(P_VOICES, 1.0);
        let (a, _) = run_blocks(&mut one, &input, &input, 256);

        let mut many = prepared();
        many.set_param(P_MIX, 1.0);
        many.set_param(P_VOICES, 8.0);
        let (b, _) = run_blocks(&mut many, &input, &input, 256);

        let diff: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
        assert!(diff > 1.0, "voice count had no effect, diff {diff}");
    }

    #[test]
    fn maximum_feedback_stays_finite() {
        let mut p = prepared();
        p.set_param(P_FEEDBACK, 0.9);
        p.set_param(P_MIX, 1.0);
        let frames = (SR * 10.0) as usize;
        let input = sine(SR, 180.0, frames);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak.is_finite() && peak < 32.0, "peak {peak}");
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(P_VOICES, 8.0);
        p.set_param(P_DEPTH, 1.0);
        p.set_param(P_RATE, 8.0);
        let input = sine(SR, 800.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 512);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "{a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = HyperChorus::new().info().clone();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = prepared();
                p.set_param(param.id, v);
                let input = sine(SR, 550.0, 6_000);
                let (l, r) = run_blocks(&mut p, &input, &input, 128);
                for (a, b) in l.iter().zip(r.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "param {} = {v}", param.id);
                }
            }
        }
    }

    #[test]
    fn reset_silences_the_wet_path() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        let input = sine(SR, 300.0, 4_000);
        let _ = run_blocks(&mut p, &input, &input, 128);
        p.reset();
        let silence = vec![0.0f32; 2_000];
        let (l, r) = run_blocks(&mut p, &silence, &silence, 128);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-5, "peak {peak}");
    }
}
