//! Vintage Chorus: a bucket-brigade delay with companding and clock noise.
//!
//! The signal path copies the inside of a classic BBD pedal:
//!
//! 1. a gentle input saturation,
//! 2. the compander encoder, which lifts quiet detail before the noisy line,
//! 3. the delay line itself, clocked at the rate implied by the stage count and
//!    the delay time, with clock noise injected inside the loop,
//! 4. the compander decoder, which expands the wanted signal back and pushes
//!    everything the line picked up back down,
//! 5. the band-limiting that the finite clock rate imposes, and one last soft
//!    saturation.
//!
//! Because the noise is added *between* the encoder and the decoder, switching
//! companding on measurably lowers the noise floor at the output — that is the
//! whole point of the original circuit, and the test suite checks it.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{
    flush, ms_to_samples, safe_sr, sanitize, soft_clip, Biquad, Compander, DelayLine, Lfo, Shape,
    Smooth, WhiteNoise,
};

/// Nominal delay of the BBD line in milliseconds.
pub const BASE_MS: f32 = 6.5;

/// Peak modulation depth in milliseconds at `Depth = 1`.
pub const MAX_MOD_MS: f32 = 4.5;

/// Parameter id of the modulation rate.
pub const P_RATE: u32 = 0;
/// Parameter id of the modulation depth.
pub const P_DEPTH: u32 = 1;
/// Parameter id of the bucket-brigade stage count.
pub const P_STAGES: u32 = 2;
/// Parameter id of the wet-path tone control.
pub const P_TONE: u32 = 3;
/// Parameter id of the clock-noise amount.
pub const P_NOISE: u32 = 4;
/// Parameter id of the companding switch.
pub const P_COMPAND: u32 = 5;
/// Parameter id of the stereo phase offset.
pub const P_STEREO: u32 = 6;
/// Parameter id of the dry/wet mix.
pub const P_MIX: u32 = 7;

/// Number of parameters the plugin exposes.
pub const PARAM_COUNT: usize = 8;

/// Stage counts the stepped selector snaps to.
///
/// These are exactly the values [`fs_plugin_api::ParamInfo::sanitize`] produces
/// for a five-step 64..1024 control, so a host that quantises the knob and a
/// plugin that snaps it always agree.
const STAGE_TABLE: [f32; 5] = [64.0, 304.0, 544.0, 784.0, 1024.0];

/// Metadata and factory for [`VintageChorusProcessor`].
pub struct VintageChorus {
    info: PluginInfo,
}

impl Default for VintageChorus {
    fn default() -> Self {
        Self::new()
    }
}

impl VintageChorus {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vintage_chorus"),
                name: String::from("Vintage Chorus"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Modulation"),
                description: String::from(
                    "Bucket-brigade chorus with clock-rate band limiting, companding, \
                     clock noise and a soft saturation stage.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_RATE,
                        name: String::from("Rate"),
                        unit: String::from("Hz"),
                        min: 0.05,
                        max: 8.0,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_DEPTH,
                        name: String::from("Depth"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.4,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_STAGES,
                        name: String::from("BBD Stages"),
                        unit: String::from("stages"),
                        min: 64.0,
                        max: 1024.0,
                        default: 304.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: STAGE_TABLE.len() as u32,
                    },
                    ParamInfo {
                        id: P_TONE,
                        name: String::from("Tone"),
                        unit: String::from("Hz"),
                        min: 500.0,
                        max: 14_000.0,
                        default: 7_000.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_NOISE,
                        name: String::from("Clock Noise"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.2,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_COMPAND,
                        name: String::from("Companding"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                    ParamInfo {
                        id: P_STEREO,
                        name: String::from("Stereo"),
                        unit: String::from("%"),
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

impl Plugin for VintageChorus {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(VintageChorusProcessor::new())
    }
}

/// Live vintage-chorus instance.
pub struct VintageChorusProcessor {
    sample_rate: f32,
    rate: f32,
    depth: f32,
    stages: f32,
    tone: f32,
    noise: f32,
    companding: bool,
    stereo: f32,
    mix: f32,
    mix_smooth: Smooth,
    lfo: Lfo,
    lines: [DelayLine; 2],
    tone_filter: [Biquad; 2],
    rumble_filter: [Biquad; 2],
    noise_filter: [Biquad; 2],
    compander: Compander,
    noise_gen: WhiteNoise,
    hold_len: usize,
    hold_counter: usize,
    held: [f32; 2],
}

impl Default for VintageChorusProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl VintageChorusProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            rate: 0.5,
            depth: 0.4,
            stages: 304.0,
            tone: 7_000.0,
            noise: 0.2,
            companding: true,
            stereo: 0.5,
            mix: 0.5,
            mix_smooth: Smooth::new(0.5, 48_000.0, 20.0),
            lfo: Lfo::new(0.0),
            lines: [DelayLine::new(), DelayLine::new()],
            tone_filter: [Biquad::new(); 2],
            rumble_filter: [Biquad::new(); 2],
            noise_filter: [Biquad::new(); 2],
            compander: Compander::new(0.5),
            noise_gen: WhiteNoise::new(0x5EED_1234),
            hold_len: 1,
            hold_counter: 0,
            held: [0.0; 2],
        }
    }

    /// Snaps the raw stage count onto the nearest entry of the selector table.
    fn stage_count(&self) -> f32 {
        let mut best = STAGE_TABLE[0];
        let mut best_err = f32::MAX;
        for s in STAGE_TABLE {
            let e = (s - self.stages).abs();
            if e < best_err {
                best_err = e;
                best = s;
            }
        }
        best
    }

    /// Clock frequency of the line: one full bucket transfer per clock period.
    fn clock_hz(&self, delay_ms: f32) -> f32 {
        let seconds = (delay_ms * 0.001).max(1e-5);
        self.stage_count() / (2.0 * seconds)
    }

    /// Usable bandwidth of the line: half the clock, capped at the tone control.
    fn bandwidth_hz(&self, delay_ms: f32) -> f32 {
        (self.clock_hz(delay_ms) * 0.5)
            .min(self.tone)
            .clamp(200.0, self.sample_rate * 0.45)
    }

    /// Recomputes the tone, rumble and noise filters for the current settings.
    fn refresh_filters(&mut self) {
        let sr = self.sample_rate;
        let bw = self.bandwidth_hz(BASE_MS);
        for ch in 0..2 {
            self.tone_filter[ch].set(crate::common::FilterKind::LowPass, sr, bw, 0.6, 0.0);
            self.rumble_filter[ch].set(crate::common::FilterKind::HighPass, sr, 90.0, 0.707, 0.0);
            self.noise_filter[ch].set(
                crate::common::FilterKind::BandPass,
                sr,
                bw.clamp(800.0, 12_000.0),
                0.9,
                0.0,
            );
        }
    }

    /// Current modulated delay in milliseconds.
    fn modulated_ms(&self, lfo: f32) -> f32 {
        let depth = self.depth.clamp(0.0, 1.0);
        (BASE_MS + depth * MAX_MOD_MS * lfo).clamp(1.0, BASE_MS + MAX_MOD_MS)
    }
}

impl Processor for VintageChorusProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = safe_sr(sample_rate);
        let capacity = ms_to_samples(BASE_MS + MAX_MOD_MS + 2.0, self.sample_rate) as usize + 16;
        for line in self.lines.iter_mut() {
            line.prepare(capacity);
        }
        self.lfo.set_rate(self.rate, self.sample_rate);
        self.refresh_filters();
        self.hold_len = 1;
        self.hold_counter = 0;
        self.held = [0.0; 2];
        self.mix_smooth = Smooth::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 || !self.lines[0].is_ready() {
            return;
        }
        let target_mix = self.mix.clamp(0.0, 1.0);
        let phase_off = self.stereo.clamp(0.0, 1.0) * 0.5;
        let noise_amt = self.noise.clamp(0.0, 1.0) * 0.02;
        let companding = self.companding;
        let stage_scale = (256.0 / self.stage_count()).powf(0.25);

        // The line is clocked once per `hold` samples; recompute it per block
        // from the nominal delay so the grit tracks the stage count.
        let clock = self.clock_hz(BASE_MS);
        self.hold_len = if clock > 1.0 {
            (self.sample_rate / clock).round().clamp(1.0, 8.0) as usize
        } else {
            8
        };

        for i in 0..frames {
            let dry = [buffer.left[i], buffer.right[i]];
            let phase = self.lfo.advance();
            let lfo_l = Shape::Sine.value(phase);
            let lfo_r = Shape::Sine.value(phase + phase_off);
            let delay_l = ms_to_samples(self.modulated_ms(lfo_l), self.sample_rate);
            let delay_r = ms_to_samples(self.modulated_ms(lfo_r), self.sample_rate);

            let mut wet = [0.0f32; 2];
            self.hold_counter = self.hold_counter.wrapping_add(1);
            let refresh = self.hold_counter >= self.hold_len;
            if refresh {
                self.hold_counter = 0;
            }

            for ch in 0..2 {
                let shaped = soft_clip(dry[ch] * 1.2) * 0.9;
                let encoded = if companding {
                    self.compander.encode(shaped)
                } else {
                    shaped
                };

                let hiss =
                    self.noise_filter[ch].process(self.noise_gen.next()) * noise_amt * stage_scale;
                let injected = sanitize(encoded + hiss);
                self.lines[ch].push(injected);

                let delay = if ch == 0 { delay_l } else { delay_r };
                let read = self.lines[ch].read(delay);

                let decoded = if companding {
                    self.compander.decode(read)
                } else {
                    read
                };
                let mut w = self.rumble_filter[ch].process(decoded);
                w = self.tone_filter[ch].process(w);
                // The bucket hold runs on the already band-limited signal, so a
                // low stage count darkens the tone instead of aliasing it back.
                if refresh {
                    self.held[ch] = w;
                }
                let held = self.held[ch];
                wet[ch] = flush(soft_clip(held * 1.1) * 0.95);
            }

            let m = self.mix_smooth.process(target_mix).clamp(0.0, 1.0);
            buffer.left[i] = sanitize(dry[0] * (1.0 - m) + wet[0] * m);
            buffer.right[i] = sanitize(dry[1] * (1.0 - m) + wet[1] * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_RATE => {
                self.rate = value.clamp(0.05, 8.0);
                self.lfo.set_rate(self.rate, self.sample_rate);
            }
            P_DEPTH => self.depth = value.clamp(0.0, 1.0),
            P_STAGES => {
                self.stages = value.clamp(64.0, 1024.0);
                self.refresh_filters();
            }
            P_TONE => {
                self.tone = value.clamp(500.0, 14_000.0);
                self.refresh_filters();
            }
            P_NOISE => self.noise = value.clamp(0.0, 1.0),
            P_COMPAND => self.companding = value >= 0.5,
            P_STEREO => self.stereo = value.clamp(0.0, 1.0),
            P_MIX => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_RATE => self.rate,
            P_DEPTH => self.depth,
            P_STAGES => self.stages,
            P_TONE => self.tone,
            P_NOISE => self.noise,
            P_COMPAND => {
                if self.companding {
                    1.0
                } else {
                    0.0
                }
            }
            P_STEREO => self.stereo,
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for line in self.lines.iter_mut() {
            line.clear();
        }
        for f in self
            .tone_filter
            .iter_mut()
            .chain(self.rumble_filter.iter_mut())
        {
            f.reset();
        }
        for f in self.noise_filter.iter_mut() {
            f.reset();
        }
        self.lfo.set_phase(0.0);
        self.held = [0.0; 2];
        self.hold_counter = 0;
    }

    fn latency_samples(&self) -> usize {
        0
    }

    fn tail_seconds(&self) -> f32 {
        ((BASE_MS + MAX_MOD_MS) * 0.001) * 2.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{rms, run_blocks, sine, SR};

    fn prepared() -> VintageChorusProcessor {
        let mut p = VintageChorusProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = VintageChorus::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.vintage_chorus");
        assert_eq!(info.category, "Modulation");
        assert_eq!(info.params.len(), PARAM_COUNT);
        assert!(info.param(P_RATE).unwrap().flags & PARAM_LOG != 0);
        let stages = info.param(P_STAGES).unwrap();
        assert!(stages.flags & PARAM_STEPPED != 0);
        assert_eq!(stages.steps, STAGE_TABLE.len() as u32);
        assert_eq!(info.param(P_COMPAND).unwrap().steps, 2);
    }

    #[test]
    fn stage_selector_snaps_to_the_table() {
        let mut p = prepared();
        p.set_param(P_STAGES, 300.0);
        assert_eq!(p.stage_count(), 304.0);
        p.set_param(P_STAGES, 1_000.0);
        assert_eq!(p.stage_count(), 1024.0);
        p.set_param(P_STAGES, 64.0);
        assert_eq!(p.stage_count(), 64.0);
    }

    #[test]
    fn companding_reduces_the_noise_floor() {
        let silence = vec![0.0f32; 24_000];
        let mut on = prepared();
        on.set_param(P_NOISE, 1.0);
        on.set_param(P_MIX, 1.0);
        on.set_param(P_COMPAND, 1.0);
        let (on_l, _) = run_blocks(&mut on, &silence, &silence, 256);

        let mut off = prepared();
        off.set_param(P_NOISE, 1.0);
        off.set_param(P_MIX, 1.0);
        off.set_param(P_COMPAND, 0.0);
        let (off_l, _) = run_blocks(&mut off, &silence, &silence, 256);

        let on_floor = rms(&on_l[4_000..]);
        let off_floor = rms(&off_l[4_000..]);
        assert!(
            on_floor * 5.0 < off_floor,
            "companding did not lower the floor: on {on_floor} off {off_floor}"
        );
    }

    #[test]
    fn noise_control_moves_the_floor() {
        let silence = vec![0.0f32; 8_000];
        let mut quiet = prepared();
        quiet.set_param(P_NOISE, 0.0);
        quiet.set_param(P_MIX, 1.0);
        quiet.set_param(P_COMPAND, 0.0);
        let (q, _) = run_blocks(&mut quiet, &silence, &silence, 256);

        let mut loud = prepared();
        loud.set_param(P_NOISE, 1.0);
        loud.set_param(P_MIX, 1.0);
        loud.set_param(P_COMPAND, 0.0);
        let (l, _) = run_blocks(&mut loud, &silence, &silence, 256);

        assert!(rms(&l[1_000..]) > rms(&q[1_000..]) * 10.0);
    }

    #[test]
    fn output_is_modulated_and_stereo() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        p.set_param(P_DEPTH, 0.8);
        p.set_param(P_RATE, 2.0);
        let input = sine(SR, 440.0, 12_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let diff: f32 = l.iter().zip(r.iter()).map(|(a, b)| (a - b).abs()).sum();
        assert!(diff > 1.0, "channels identical, diff {diff}");
        assert!(rms(&l[4_000..]) > 1e-3);
    }

    #[test]
    fn higher_stage_counts_are_brighter() {
        let input = sine(SR, 4_000.0, 12_000);
        let mut dark = prepared();
        dark.set_param(P_STAGES, 64.0);
        dark.set_param(P_TONE, 14_000.0);
        dark.set_param(P_MIX, 1.0);
        dark.set_param(P_DEPTH, 0.0);
        dark.set_param(P_NOISE, 0.0);
        let (d, _) = run_blocks(&mut dark, &input, &input, 256);

        let mut bright = prepared();
        bright.set_param(P_STAGES, 1024.0);
        bright.set_param(P_TONE, 14_000.0);
        bright.set_param(P_MIX, 1.0);
        bright.set_param(P_DEPTH, 0.0);
        bright.set_param(P_NOISE, 0.0);
        let (b, _) = run_blocks(&mut bright, &input, &input, 256);

        assert!(rms(&b[4_000..]) > rms(&d[4_000..]) * 2.0);
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(P_NOISE, 1.0);
        p.set_param(P_DEPTH, 1.0);
        let input = sine(SR, 1_000.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 512);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "{a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = VintageChorus::new().info().clone();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = prepared();
                p.set_param(param.id, v);
                let input = sine(SR, 600.0, 6_000);
                let (l, r) = run_blocks(&mut p, &input, &input, 128);
                for (a, b) in l.iter().zip(r.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "param {} = {v}", param.id);
                }
            }
        }
    }

    #[test]
    fn reset_silences_the_line() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        p.set_param(P_NOISE, 0.0);
        let input = sine(SR, 300.0, 4_000);
        let _ = run_blocks(&mut p, &input, &input, 128);
        p.reset();
        let silence = vec![0.0f32; 2_000];
        let (l, r) = run_blocks(&mut p, &silence, &silence, 128);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-5, "peak {peak}");
    }
}
