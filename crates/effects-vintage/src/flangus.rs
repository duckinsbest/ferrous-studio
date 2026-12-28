//! Flangus: a flanger with a six-voice unison simulation.
//!
//! Each channel runs six short modulated delays whose base times are staggered
//! and whose LFO phases are offset from one another. The voices are summed with
//! alternating polarity, which turns the usual single comb into a stack of
//! interleaved combs — the "unison" thickening that gives the effect its name.
//! The right channel carries an extra phase offset, so the two comb patterns
//! never line up and the image stays wide.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{
    flush, ms_to_samples, safe_sr, sanitize, soft_clip, DelayLine, Lfo, Shape, Smooth,
};

/// Largest number of unison voices.
pub const MAX_VOICES: usize = 6;

/// Longest base delay in milliseconds.
pub const MAX_BASE_MS: f32 = 12.0;

/// Parameter id of the base delay.
pub const P_BASE: u32 = 0;
/// Parameter id of the modulation depth.
pub const P_DEPTH: u32 = 1;
/// Parameter id of the modulation rate.
pub const P_RATE: u32 = 2;
/// Parameter id of the feedback amount.
pub const P_FEEDBACK: u32 = 3;
/// Parameter id of the unison voice count.
pub const P_VOICES: u32 = 4;
/// Parameter id of the stereo spread.
pub const P_SPREAD: u32 = 5;
/// Parameter id of the dry/wet mix.
pub const P_MIX: u32 = 6;

/// Number of parameters the plugin exposes.
pub const PARAM_COUNT: usize = 7;

/// Metadata and factory for [`FlangusProcessor`].
pub struct Flangus {
    info: PluginInfo,
}

impl Default for Flangus {
    fn default() -> Self {
        Self::new()
    }
}

impl Flangus {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.flangus"),
                name: String::from("Flangus"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Stereo flanger with six detuned unison voices summed on alternating \
                     polarity for a deep, wide comb.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_BASE,
                        name: String::from("Base Delay"),
                        unit: String::from("ms"),
                        min: 0.2,
                        max: MAX_BASE_MS,
                        default: 2.2,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_DEPTH,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.6,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_RATE,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.01,
                        max: 5.0,
                        default: 0.25,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_FEEDBACK,
                        name: String::from("Feedback"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 0.95,
                        default: 0.45,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_VOICES,
                        name: String::from("Unison Voices"),
                        unit: String::new(),
                        min: 1.0,
                        max: MAX_VOICES as f32,
                        default: 4.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: MAX_VOICES as u32,
                    },
                    ParamInfo {
                        id: P_SPREAD,
                        name: String::from("Stereo Spread"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.55,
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

impl Plugin for Flangus {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FlangusProcessor::new())
    }
}

/// Live flangus instance.
pub struct FlangusProcessor {
    sample_rate: f32,
    base_ms: f32,
    depth: f32,
    rate: f32,
    feedback: f32,
    voices: usize,
    spread: f32,
    mix: f32,
    mix_smooth: Smooth,
    lfos: [Lfo; MAX_VOICES],
    lines: [DelayLine; 2],
    last: [f32; 2],
}

impl Default for FlangusProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl FlangusProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        let lfos: [Lfo; MAX_VOICES] =
            std::array::from_fn(|v| Lfo::new(v as f32 / MAX_VOICES as f32));
        Self {
            sample_rate: 48_000.0,
            base_ms: 2.2,
            depth: 0.6,
            rate: 0.25,
            feedback: 0.45,
            voices: 4,
            spread: 0.55,
            mix: 0.5,
            mix_smooth: Smooth::new(0.5, 48_000.0, 20.0),
            lfos,
            lines: [DelayLine::new(), DelayLine::new()],
            last: [0.0; 2],
        }
    }

    /// Number of voices currently in circuit.
    pub fn voice_count(&self) -> usize {
        self.voices.clamp(1, MAX_VOICES)
    }

    /// Base time of voice `v`, staggered so the combs interleave.
    fn voice_base_ms(&self, v: usize) -> f32 {
        self.base_ms * (1.0 + 0.17 * v as f32)
    }

    /// Applies the current rate to every voice, with a small detune per voice.
    fn update_rates(&mut self) {
        let sr = self.sample_rate;
        for v in 0..MAX_VOICES {
            let detune = 1.0 + 0.09 * v as f32;
            self.lfos[v].set_rate(self.rate * detune, sr);
        }
    }
}

impl Processor for FlangusProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = safe_sr(sample_rate);
        let max_ms = self.voice_base_ms(MAX_VOICES - 1) * 2.0 + 4.0;
        let capacity = ms_to_samples(max_ms.max(MAX_BASE_MS * 3.0), self.sample_rate) as usize + 16;
        for line in self.lines.iter_mut() {
            line.prepare(capacity);
        }
        self.update_rates();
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
        let fb = self.feedback.clamp(0.0, 0.95);
        let phase_off = self.spread.clamp(0.0, 1.0) * 0.5;
        let norm = 1.0 / (voices as f32).sqrt();

        let mut bases = [0.0f32; MAX_VOICES];
        let mut mod_scale = [0.0f32; MAX_VOICES];
        for v in 0..voices {
            bases[v] = self.voice_base_ms(v);
            mod_scale[v] = bases[v] * 0.85;
        }

        for i in 0..frames {
            let dry = [buffer.left[i], buffer.right[i]];
            let mut phases = [0.0f32; MAX_VOICES];
            for v in 0..MAX_VOICES {
                phases[v] = self.lfos[v].advance();
            }

            let mut wet = [0.0f32; 2];
            for ch in 0..2 {
                let off = if ch == 0 { 0.0 } else { phase_off };
                let fed = dry[ch] + self.last[ch] * fb;
                self.lines[ch].push(sanitize(fed));
                let mut sum = 0.0f32;
                for v in 0..voices {
                    let modv = Shape::Sine.value(phases[v] + off + v as f32 * 0.11);
                    let ms = (bases[v] + depth * mod_scale[v] * modv)
                        .clamp(0.1, bases[v] + mod_scale[v]);
                    let s = self.lines[ch].read(ms_to_samples(ms, self.sample_rate));
                    let sign = if v % 2 == 0 { 1.0 } else { -1.0 };
                    sum += s * sign;
                }
                let w = soft_clip(sum * norm);
                self.last[ch] = sanitize(w);
                wet[ch] = flush(w);
            }

            let m = self.mix_smooth.process(target_mix).clamp(0.0, 1.0);
            buffer.left[i] = sanitize(dry[0] * (1.0 - m) + wet[0] * m);
            buffer.right[i] = sanitize(dry[1] * (1.0 - m) + wet[1] * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_BASE => self.base_ms = value.clamp(0.2, MAX_BASE_MS),
            P_DEPTH => self.depth = value.clamp(0.0, 1.0),
            P_RATE => {
                self.rate = value.clamp(0.01, 5.0);
                self.update_rates();
            }
            P_FEEDBACK => self.feedback = value.clamp(0.0, 0.95),
            P_VOICES => self.voices = (value.round() as i32).clamp(1, MAX_VOICES as i32) as usize,
            P_SPREAD => self.spread = value.clamp(0.0, 1.0),
            P_MIX => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_BASE => self.base_ms,
            P_DEPTH => self.depth,
            P_RATE => self.rate,
            P_FEEDBACK => self.feedback,
            P_VOICES => self.voices as f32,
            P_SPREAD => self.spread,
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for line in self.lines.iter_mut() {
            line.clear();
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
        (self.voice_base_ms(MAX_VOICES - 1) * 2.0 * 0.001).max(0.05)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{rms, run_blocks, sine, SR};

    fn prepared() -> FlangusProcessor {
        let mut p = FlangusProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = Flangus::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.flangus");
        assert_eq!(info.category, "Modulation");
        assert_eq!(info.params.len(), PARAM_COUNT);
        assert!(info.param(P_BASE).unwrap().flags & PARAM_LOG != 0);
        let v = info.param(P_VOICES).unwrap();
        assert!(v.flags & PARAM_STEPPED != 0);
        assert_eq!(v.steps, MAX_VOICES as u32);
    }

    #[test]
    fn comb_pattern_differs_between_channels() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        p.set_param(P_SPREAD, 1.0);
        p.set_param(P_VOICES, 6.0);
        p.set_param(P_DEPTH, 0.8);
        let input = sine(SR, 900.0, 24_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let diff: f32 = l.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).sum();
        let energy: f32 = l.iter().map(|a| a.abs()).sum();
        assert!(
            diff > energy * 0.05,
            "combs identical: diff {diff} energy {energy}"
        );
    }

    #[test]
    fn comb_notches_are_present() {
        // Sweep a tone slowly and confirm the output level is not constant.
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        p.set_param(P_RATE, 0.5);
        p.set_param(P_DEPTH, 1.0);
        let input = sine(SR, 1_000.0, 48_000);
        let (l, _) = run_blocks(&mut p, &input, &input, 256);
        let a = rms(&l[4_000..12_000]);
        let b = rms(&l[30_000..38_000]);
        let change = (a - b).abs() / a.max(1e-9);
        assert!(change > 0.1, "no comb movement: {a} vs {b}");
    }

    #[test]
    fn alternating_polarity_voices_cancel_at_zero_delay() {
        // With depth at zero every voice reads its own base time, and the
        // alternating signs must produce a comb, not a plain sum.
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        p.set_param(P_DEPTH, 0.0);
        p.set_param(P_FEEDBACK, 0.0);
        p.set_param(P_VOICES, 6.0);
        let input = sine(SR, 440.0, 12_000);
        let (l, _) = run_blocks(&mut p, &input, &input, 256);
        let ratio = rms(&l[4_000..]) / rms(&input[4_000..]);
        assert!(ratio < 0.98, "no comb attenuation: ratio {ratio}");
    }

    #[test]
    fn maximum_feedback_stays_finite_for_ten_seconds() {
        let mut p = prepared();
        p.set_param(P_FEEDBACK, 0.95);
        p.set_param(P_MIX, 1.0);
        let frames = (SR * 10.0) as usize;
        let input = sine(SR, 160.0, frames);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak.is_finite() && peak < 32.0, "peak {peak}");
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(P_DEPTH, 1.0);
        p.set_param(P_RATE, 5.0);
        let input = sine(SR, 700.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 512);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "{a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = Flangus::new().info().clone();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = prepared();
                p.set_param(param.id, v);
                let input = sine(SR, 480.0, 6_000);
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
