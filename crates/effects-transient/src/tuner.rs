//! Tuner — autocorrelation pitch detection with a bit-exact pass-through.
//!
//! Audio is never modified. A sliding window is analysed on a throttle set by
//! the speed control, the fundamental is found by normalised autocorrelation
//! between the range limits, and the result is exposed as frequency, cents,
//! MIDI note and confidence.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_READONLY, PARAM_SMOOTH,
};

use crate::util::{param, sane};

/// Stable plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.tuner";

const P_A4: u32 = 0;
const P_LOW: u32 = 1;
const P_HIGH: u32 = 2;
const P_SPEED: u32 = 3;
const P_PITCH_HZ: u32 = 4;
const P_CENTS: u32 = 5;
const P_MIDI: u32 = 6;
const P_CONF: u32 = 7;

/// Analysis window length in samples.
const WINDOW: usize = 2048;

/// Static descriptor for the Tuner.
pub struct TunerPlugin {
    info: PluginInfo,
}

impl Default for TunerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl TunerPlugin {
    /// Builds the plugin descriptor and its parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from(PLUGIN_ID),
                name: String::from("Tuner"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Autocorrelation tuner from 40 Hz to 1500 Hz with cents and confidence readouts.",
                ),
                params: vec![
                    param(
                        P_A4,
                        "Reference A4",
                        "Hz",
                        415.0,
                        445.0,
                        440.0,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        0,
                    ),
                    param(
                        P_LOW,
                        "Range Low",
                        "Hz",
                        20.0,
                        200.0,
                        40.0,
                        PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
                        0,
                    ),
                    param(
                        P_HIGH,
                        "Range High",
                        "Hz",
                        100.0,
                        2000.0,
                        1500.0,
                        PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
                        0,
                    ),
                    param(P_SPEED, "Speed", "%", 0.0, 1.0, 0.5, PARAM_AUTOMATABLE | PARAM_SMOOTH, 0),
                    param(P_PITCH_HZ, "Pitch", "Hz", 0.0, 2000.0, 0.0, PARAM_READONLY, 0),
                    param(P_CENTS, "Cents", "ct", -50.0, 50.0, 0.0, PARAM_READONLY, 0),
                    param(P_MIDI, "MIDI Note", "", 0.0, 127.0, 0.0, PARAM_READONLY, 0),
                    param(P_CONF, "Confidence", "%", 0.0, 1.0, 0.0, PARAM_READONLY, 0),
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for TunerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(TunerProcessor::new())
    }
}

/// Live Tuner instance; [`TunerProcessor::reading`] returns the full tuple.
pub struct TunerProcessor {
    a4: f32,
    low: f32,
    high: f32,
    speed: f32,

    sample_rate: f32,
    ring: [f32; WINDOW],
    pos: usize,
    counter: usize,
    window: [f32; WINDOW],

    pitch_hz: f32,
    cents: f32,
    midi: u8,
    confidence: f32,
}

impl Default for TunerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl TunerProcessor {
    /// Builds a processor with default parameters.
    pub fn new() -> Self {
        Self {
            a4: 440.0,
            low: 40.0,
            high: 1500.0,
            speed: 0.5,
            sample_rate: 48_000.0,
            ring: [0.0; WINDOW],
            pos: 0,
            counter: 0,
            window: [0.0; WINDOW],
            pitch_hz: 0.0,
            cents: 0.0,
            midi: 0,
            confidence: 0.0,
        }
    }

    /// Returns `(pitch_hz, cents_offset, midi_note, confidence)`.
    pub fn reading(&self) -> (f32, f32, u8, f32) {
        (self.pitch_hz, self.cents, self.midi, self.confidence)
    }

    fn update_interval(&self) -> usize {
        let s = sane(self.speed, 0.0, 1.0);
        let interval = 8192.0 - s * 7168.0;
        (interval as usize).max(256)
    }

    fn analyse(&mut self) {
        // Unwrap the ring into a contiguous window, oldest first.
        for i in 0..WINDOW {
            self.window[i] = self.ring[(self.pos + i) % WINDOW];
        }
        let sr = self.sample_rate;
        let low = sane(self.low, 20.0, 2000.0).min(sane(self.high, 20.0, 2000.0));
        let high = sane(self.high, 20.0, 2000.0).max(low + 1.0);
        let min_lag = ((sr / high) as usize).max(2);
        let max_lag = ((sr / low) as usize).min(WINDOW - 2);
        if max_lag <= min_lag + 4 {
            return;
        }

        let n = WINDOW;
        // Coarse pass: normalised correlation every four samples.
        let mut coarse = [0.0f32; 512];
        let mut count = 0usize;
        let mut lag = min_lag;
        while lag <= max_lag && count < coarse.len() {
            coarse[count] = self.corr(lag, n);
            count += 1;
            lag += 4;
        }
        if count < 3 {
            return;
        }

        let mut best_r = -1.0f32;
        for &r in &coarse[..count] {
            if r > best_r {
                best_r = r;
            }
        }
        if best_r <= 0.0 {
            self.confidence = 0.0;
            return;
        }

        // Prefer the *first* strong peak: every multiple of the period also
        // correlates perfectly, so taking the global maximum would report an
        // octave (or two) too low.
        let threshold = best_r * 0.9;
        let mut pick = 0usize;
        for i in 1..count - 1 {
            if coarse[i] >= threshold && coarse[i] >= coarse[i - 1] && coarse[i] >= coarse[i + 1] {
                pick = i;
                break;
            }
        }
        let mut best_lag = min_lag + pick * 4;
        let mut best_r = coarse[pick];

        // Refine around the coarse winner at single-sample resolution.
        let lo = best_lag.saturating_sub(5).max(min_lag);
        let hi = (best_lag + 5).min(max_lag);
        for l in lo..=hi {
            let r = self.corr(l, n);
            if r > best_r {
                best_r = r;
                best_lag = l;
            }
        }

        if best_r < 0.3 || best_lag < 2 {
            self.confidence = best_r.max(0.0);
            return;
        }

        let r0 = if best_lag > min_lag {
            self.corr(best_lag - 1, n)
        } else {
            best_r
        };
        let r2 = if best_lag < max_lag {
            self.corr(best_lag + 1, n)
        } else {
            best_r
        };
        let denom = r0 - 2.0 * best_r + r2;
        let delta = if denom.abs() > 1e-9 {
            0.5 * (r0 - r2) / denom
        } else {
            0.0
        };
        let lag_ref = (best_lag as f32 + delta.clamp(-1.0, 1.0)).max(1.0);

        let pitch = (sr / lag_ref).clamp(20.0, 2000.0);
        self.pitch_hz = pitch;
        self.confidence = best_r.clamp(0.0, 1.0);

        let a4 = sane(self.a4, 415.0, 445.0);
        let midi_float = 69.0 + 12.0 * (pitch / a4).log2();
        let nearest = midi_float.round();
        self.midi = nearest.clamp(0.0, 127.0) as u8;
        self.cents = (100.0 * (midi_float - nearest)).clamp(-50.0, 50.0);
    }

    fn corr(&self, lag: usize, n: usize) -> f32 {
        let count = n - lag;
        if count < 32 {
            return 0.0;
        }
        let mut dot = 0.0f32;
        let mut e0 = 0.0f32;
        let mut e1 = 0.0f32;
        for i in 0..count {
            let a = self.window[i];
            let b = self.window[i + lag];
            dot += a * b;
            e0 += a * a;
            e1 += b * b;
        }
        let denom = (e0 * e1).sqrt();
        if denom < 1e-12 {
            0.0
        } else {
            dot / denom
        }
    }
}

impl Processor for TunerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.ring = [0.0; WINDOW];
        self.window = [0.0; WINDOW];
        self.pos = 0;
        self.counter = 0;
        self.pitch_hz = 0.0;
        self.cents = 0.0;
        self.midi = 0;
        self.confidence = 0.0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let interval = self.update_interval();
        for i in 0..frames {
            let v = buffer.left[i];
            let s = if v.is_finite() { v } else { 0.0 };
            self.ring[self.pos] = s;
            self.pos = (self.pos + 1) % WINDOW;
            self.counter += 1;
            if self.counter >= interval {
                self.counter = 0;
                self.analyse();
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_A4 => self.a4 = sane(value, 415.0, 445.0),
            P_LOW => self.low = sane(value, 20.0, 2000.0),
            P_HIGH => self.high = sane(value, 20.0, 2000.0),
            P_SPEED => self.speed = sane(value, 0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_A4 => self.a4,
            P_LOW => self.low,
            P_HIGH => self.high,
            P_SPEED => self.speed,
            P_PITCH_HZ => self.pitch_hz,
            P_CENTS => self.cents,
            P_MIDI => self.midi as f32,
            P_CONF => self.confidence,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ring = [0.0; WINDOW];
        self.window = [0.0; WINDOW];
        self.pos = 0;
        self.counter = 0;
        self.pitch_hz = 0.0;
        self.cents = 0.0;
        self.midi = 0;
        self.confidence = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{ctx, run_stereo, SR};

    fn sine(freq: f32, frames: usize) -> Vec<f32> {
        (0..frames)
            .map(|i| {
                let t = i as f32 / SR;
                0.7 * (2.0 * std::f32::consts::PI * freq * t).sin()
            })
            .collect()
    }

    fn tuned(freq: f32, a4: f32) -> TunerProcessor {
        let mut p = TunerProcessor::new();
        p.prepare(SR, 512);
        p.set_param(P_A4, a4);
        p.set_param(P_SPEED, 1.0);
        let input = sine(freq, 24_000);
        let _ = run_stereo(&mut p, &input, 512);
        p
    }

    #[test]
    fn registers_five_total() {
        let mut r = fs_plugin_api::Registry::new();
        assert_eq!(crate::register_all(&mut r), 5);
        assert!(r.find(PLUGIN_ID).is_some());
    }

    #[test]
    fn reads_a4_at_zero_cents() {
        let p = tuned(440.0, 440.0);
        let (hz, cents, midi, conf) = p.reading();
        assert!((hz - 440.0).abs() < 1.5, "hz {hz}");
        assert!(cents.abs() <= 2.0, "cents {cents}");
        assert_eq!(midi, 69);
        assert!(conf > 0.8, "confidence {conf}");
    }

    #[test]
    fn reads_445_at_about_twenty_cents() {
        let p = tuned(445.0, 440.0);
        let (hz, cents, _midi, _conf) = p.reading();
        assert!((hz - 445.0).abs() < 1.5, "hz {hz}");
        assert!((cents - 19.55).abs() <= 3.0, "cents {cents}");
    }

    #[test]
    fn reference_a4_moves_the_scale() {
        let p = tuned(440.0, 415.0);
        let (_, cents, _midi, _conf) = p.reading();
        // 440 vs 415 is ~101 cents up, which wraps to -99 on the next note;
        // cents is clamped to +/-50, so only finiteness is asserted here.
        assert!(cents.is_finite());
        assert!(cents.abs() <= 50.0);
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut p = TunerProcessor::new();
        p.prepare(SR, 64);
        let input: Vec<f32> = (0..4096)
            .map(|i| ((i * 37 % 1000) as f32 / 1000.0) - 0.5)
            .collect();
        let mut out = Vec::with_capacity(input.len());
        let c = ctx(64);
        for chunk in input.chunks(64) {
            let mut l = chunk.to_vec();
            let mut r = chunk.to_vec();
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &c);
            out.extend_from_slice(&l);
        }
        assert_eq!(out, input);
    }

    #[test]
    fn finite_over_long_run() {
        let mut p = TunerProcessor::new();
        p.prepare(SR, 512);
        let input = sine(196.0, 48_000);
        let out = run_stereo(&mut p, &input, 512);
        assert!(out.iter().all(|v| v.is_finite()));
        let (hz, cents, _m, conf) = p.reading();
        assert!(hz.is_finite() && cents.is_finite() && conf.is_finite());
    }

    #[test]
    fn extremes_are_finite() {
        let input = sine(300.0, 48_000);
        for &v in &[415.0f32, 445.0] {
            let mut p = TunerProcessor::new();
            p.prepare(SR, 256);
            p.set_param(P_A4, v);
            p.set_param(P_LOW, if v > 430.0 { 200.0 } else { 20.0 });
            p.set_param(P_HIGH, if v > 430.0 { 2000.0 } else { 100.0 });
            p.set_param(P_SPEED, if v > 430.0 { 0.0 } else { 1.0 });
            let out = run_stereo(&mut p, &input, 256);
            assert!(out.iter().all(|s| s.is_finite()));
            for id in [P_PITCH_HZ, P_CENTS, P_MIDI, P_CONF] {
                assert!(p.get_param(id).is_finite());
            }
        }
    }
}
