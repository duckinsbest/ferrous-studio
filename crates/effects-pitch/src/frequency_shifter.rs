//! `studio.ferrous.frequency_shifter` — single-sideband frequency shifter.
//!
//! This is *not* a pitch shifter. A pitch shifter multiplies every partial by
//! the same ratio and keeps the harmonic series intact; a frequency shifter
//! adds the same number of hertz to every partial, so a 440/660 pair becomes
//! 540/760 and the 3:2 ratio is gone. The result is metallic, bell-like and
//! deliberately inharmonic — the classic Bode-style sideband sound.
//!
//! Signal path: a 61-tap Hilbert FIR forms the quadrature component, the pair
//! becomes an analytic signal, and it is heterodyned by `e^(jωt)`. The real
//! part of that product is the shifted output.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH,
};

use crate::dsp::{DelayLine, Hilbert, HILBERT_TAPS};

/// Parameter ids.
pub mod ids {
    /// Coarse shift in hertz.
    pub const SHIFT: u32 = 0;
    /// Fine shift in hertz.
    pub const FINE: u32 = 1;
    /// Right-channel offset in hertz, for width.
    pub const STEREO_OFFSET: u32 = 2;
    /// Output-to-input feedback amount.
    pub const FEEDBACK: u32 = 3;
    /// Dry/wet.
    pub const MIX: u32 = 4;
}

/// Builds the parameter table.
fn params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: ids::SHIFT,
            name: String::from("Shift"),
            unit: String::from("Hz"),
            min: -1000.0,
            max: 1000.0,
            default: 100.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::FINE,
            name: String::from("Fine"),
            unit: String::from("Hz"),
            min: -10.0,
            max: 10.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::STEREO_OFFSET,
            name: String::from("Stereo Offset"),
            unit: String::from("Hz"),
            min: -100.0,
            max: 100.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::FEEDBACK,
            name: String::from("Feedback"),
            unit: String::from("%"),
            min: 0.0,
            max: 0.9,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::MIX,
            name: String::from("Mix"),
            unit: String::from("%"),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
    ]
}

/// Descriptor for `studio.ferrous.frequency_shifter`.
#[derive(Debug, Clone)]
pub struct FrequencyShifterPlugin {
    info: PluginInfo,
}

impl FrequencyShifterPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.frequency_shifter"),
                name: String::from("Frequency Shifter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Time"),
                description: String::from(
                    "Single-sideband hertz shifter — every partial moves by the same amount, so harmonics go inharmonic.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for FrequencyShifterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for FrequencyShifterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FrequencyShifterProcessor::new())
    }
}

/// Live instance of `studio.ferrous.frequency_shifter`.
pub struct FrequencyShifterProcessor {
    sample_rate: f32,
    shift: f32,
    fine: f32,
    stereo_offset: f32,
    feedback: f32,
    mix: f32,

    hilbert_l: Hilbert,
    hilbert_r: Hilbert,
    align_l: DelayLine,
    align_r: DelayLine,
    phase_l: f32,
    phase_r: f32,
    fb_l: f32,
    fb_r: f32,
    mix_smooth: SmoothedParam,
}

impl FrequencyShifterProcessor {
    /// Builds a processor with default parameters; call `prepare` next.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            shift: 100.0,
            fine: 0.0,
            stereo_offset: 0.0,
            feedback: 0.0,
            mix: 1.0,
            hilbert_l: Hilbert::new(48_000.0),
            hilbert_r: Hilbert::new(48_000.0),
            align_l: DelayLine::new(HILBERT_TAPS),
            align_r: DelayLine::new(HILBERT_TAPS),
            phase_l: 0.0,
            phase_r: 0.0,
            fb_l: 0.0,
            fb_r: 0.0,
            mix_smooth: SmoothedParam::new(1.0, 48_000.0, 20.0),
        }
    }

    /// Total shift applied to the left channel, in hertz.
    pub fn shift_hz(&self) -> f32 {
        (self.shift + self.fine).clamp(-2000.0, 2000.0)
    }
}

impl Default for FrequencyShifterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for FrequencyShifterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.hilbert_l = Hilbert::new(self.sample_rate);
        self.hilbert_r = Hilbert::new(self.sample_rate);
        self.hilbert_l.resize(self.sample_rate);
        self.hilbert_r.resize(self.sample_rate);
        self.align_l.resize(HILBERT_TAPS);
        self.align_r.resize(HILBERT_TAPS);
        self.phase_l = 0.0;
        self.phase_r = 0.0;
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.mix_smooth = SmoothedParam::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let base = self.shift_hz();
        let right_hz = (base + self.stereo_offset).clamp(-2000.0, 2000.0);
        let inc_l = std::f32::consts::TAU * base / self.sample_rate;
        let inc_r = std::f32::consts::TAU * right_hz / self.sample_rate;
        let fb = self.feedback.clamp(0.0, 0.9);

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];

            let in_l = dry_l + self.fb_l * fb;
            let in_r = dry_r + self.fb_r * fb;

            let q_l = self.hilbert_l.tick(in_l);
            let q_r = self.hilbert_r.tick(in_r);
            // The quadrature path is `group_delay` samples late; delay the
            // in-phase path to match, or the analytic signal is skewed and the
            // sideband rejection collapses.
            let gd = self.hilbert_l.latency();
            let i_l = self.align_l.tick(in_l, gd);
            let i_r = self.align_r.tick(in_r, gd);

            let c_l = self.phase_l.cos();
            let s_l = self.phase_l.sin();
            let c_r = self.phase_r.cos();
            let s_r = self.phase_r.sin();

            let wet_l = i_l * c_l - q_l * s_l;
            let wet_r = i_r * c_r - q_r * s_r;

            self.phase_l += inc_l;
            self.phase_r += inc_r;
            if self.phase_l > std::f32::consts::TAU || self.phase_l < -std::f32::consts::TAU {
                self.phase_l = self.phase_l.rem_euclid(std::f32::consts::TAU);
            }
            if self.phase_r > std::f32::consts::TAU || self.phase_r < -std::f32::consts::TAU {
                self.phase_r = self.phase_r.rem_euclid(std::f32::consts::TAU);
            }

            self.fb_l = if wet_l.is_finite() {
                wet_l.clamp(-2.0, 2.0)
            } else {
                0.0
            };
            self.fb_r = if wet_r.is_finite() {
                wet_r.clamp(-2.0, 2.0)
            } else {
                0.0
            };

            let m = self.mix_smooth.next();
            buffer.left[i] = clamp_out(dry_l * (1.0 - m) + wet_l * m);
            buffer.right[i] = clamp_out(dry_r * (1.0 - m) + wet_r * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            ids::SHIFT => self.shift = v.clamp(-1000.0, 1000.0),
            ids::FINE => self.fine = v.clamp(-10.0, 10.0),
            ids::STEREO_OFFSET => self.stereo_offset = v.clamp(-100.0, 100.0),
            ids::FEEDBACK => self.feedback = v.clamp(0.0, 0.9),
            ids::MIX => {
                self.mix = v.clamp(0.0, 1.0);
                self.mix_smooth.set_target(self.mix);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::SHIFT => self.shift,
            ids::FINE => self.fine,
            ids::STEREO_OFFSET => self.stereo_offset,
            ids::FEEDBACK => self.feedback,
            ids::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.hilbert_l.reset();
        self.hilbert_r.reset();
        self.align_l.reset();
        self.align_r.reset();
        self.phase_l = 0.0;
        self.phase_r = 0.0;
        self.fb_l = 0.0;
        self.fb_r = 0.0;
    }

    fn latency_samples(&self) -> usize {
        self.hilbert_l.latency()
    }

    fn tail_seconds(&self) -> f32 {
        0.02
    }

    fn save_state(&self) -> Vec<u8> {
        let values = [
            self.shift,
            self.fine,
            self.stereo_offset,
            self.feedback,
            self.mix,
        ];
        let mut out = Vec::with_capacity(values.len() * 4);
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        if data.len() < 5 * 4 {
            return;
        }
        for (i, chunk) in data.chunks_exact(4).take(5).enumerate() {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            self.set_param(i as u32, v);
        }
    }
}

#[inline]
fn clamp_out(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-4.0, 4.0)
    } else {
        0.0
    }
}

/* ────────────────────────────── tests ──────────────────────────────── */

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn ctx(frames: usize, sr: f32) -> ProcessContext {
        ProcessContext {
            sample_rate: sr,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn goertzel(samples: &[f32], sr: f32, freq: f32) -> f32 {
        let w = 2.0 * PI * freq / sr;
        let c = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0f32, 0.0f32);
        for &x in samples {
            let s0 = x + c * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        (s1 * s1 + s2 * s2 - c * s1 * s2).max(0.0).sqrt() / samples.len() as f32
    }

    fn dominant(samples: &[f32], sr: f32, lo: f32, hi: f32, step: f32) -> f32 {
        let mut best = lo;
        let mut best_mag = -1.0f32;
        let mut f = lo;
        while f <= hi {
            let m = goertzel(samples, sr, f);
            if m > best_mag {
                best_mag = m;
                best = f;
            }
            f += step;
        }
        best
    }

    fn render_two(
        proc: &mut FrequencyShifterProcessor,
        f0: f32,
        f1: f32,
        sr: f32,
        frames: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames);
        let mut l = vec![0.0f32; 256];
        let mut r = vec![0.0f32; 256];
        let mut n = 0usize;
        while n < frames {
            let block = 256.min(frames - n);
            for i in 0..block {
                let t = (n + i) as f32 / sr;
                let mut v = 0.4 * (2.0 * PI * f0 * t).sin();
                if f1 > 0.0 {
                    v += 0.4 * (2.0 * PI * f1 * t).sin();
                }
                l[i] = v;
                r[i] = v;
            }
            let buf = AudioBuffer {
                left: &mut l[..block],
                right: &mut r[..block],
            };
            proc.process(buf, &ctx(block, sr));
            out.extend_from_slice(&l[..block]);
            n += block;
        }
        out
    }

    #[test]
    fn shifts_440_up_by_100() {
        let mut p = FrequencyShifterProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::SHIFT, 100.0);
        p.set_param(ids::FINE, 0.0);
        p.set_param(ids::STEREO_OFFSET, 0.0);
        p.set_param(ids::FEEDBACK, 0.0);
        p.set_param(ids::MIX, 1.0);
        let out = render_two(&mut p, 440.0, 0.0, 48_000.0, 48_000);
        let f = dominant(&out[24_000..], 48_000.0, 450.0, 650.0, 0.5);
        assert!((f - 540.0).abs() <= 5.0, "dominant {f} Hz");
        // The original partial must be gone.
        let at_440 = goertzel(&out[24_000..], 48_000.0, 440.0);
        let at_540 = goertzel(&out[24_000..], 48_000.0, 540.0);
        assert!(
            at_540 > at_440 * 5.0,
            "440 still strong: {at_440} vs {at_540}"
        );
    }

    #[test]
    fn down_shift_moves_below() {
        let mut p = FrequencyShifterProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::SHIFT, -100.0);
        p.set_param(ids::MIX, 1.0);
        let out = render_two(&mut p, 440.0, 0.0, 48_000.0, 48_000);
        let f = dominant(&out[24_000..], 48_000.0, 300.0, 400.0, 0.5);
        assert!((f - 340.0).abs() <= 5.0, "dominant {f} Hz");
    }

    #[test]
    fn two_partials_become_inharmonic() {
        let mut p = FrequencyShifterProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::SHIFT, 100.0);
        p.set_param(ids::MIX, 1.0);
        let out = render_two(&mut p, 440.0, 660.0, 48_000.0, 48_000);
        let tail = &out[24_000..];
        let low = dominant(tail, 48_000.0, 500.0, 580.0, 0.5);
        let high = dominant(tail, 48_000.0, 720.0, 800.0, 0.5);
        assert!((low - 540.0).abs() <= 6.0, "low partial {low}");
        assert!((high - 760.0).abs() <= 6.0, "high partial {high}");
        let ratio = high / low;
        assert!((ratio - 1.5).abs() > 0.05, "ratio preserved at {ratio}");
    }

    #[test]
    fn no_nan_and_bounded() {
        let mut p = FrequencyShifterProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::SHIFT, 1000.0);
        p.set_param(ids::FINE, 10.0);
        p.set_param(ids::STEREO_OFFSET, 100.0);
        p.set_param(ids::FEEDBACK, 0.9);
        let out = render_two(&mut p, 440.0, 660.0, 48_000.0, 48_000);
        for v in &out {
            assert!(v.is_finite(), "non-finite sample");
            assert!(v.abs() <= 4.0, "out of range {v}");
        }
    }

    #[test]
    fn every_param_extreme_is_finite() {
        let p = FrequencyShifterPlugin::new();
        for param in &p.info().params {
            for value in [param.min, param.max, param.default] {
                let mut proc = p.create();
                proc.prepare(48_000.0, 256);
                proc.set_param(param.id, value);
                let mut l = vec![0.1f32; 512];
                let mut r = vec![-0.1f32; 512];
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &ctx(512, 48_000.0));
                for v in l.iter().chain(r.iter()) {
                    assert!(
                        v.is_finite(),
                        "param {} value {value} produced {v}",
                        param.id
                    );
                }
            }
        }
    }

    #[test]
    fn latency_is_positive() {
        let mut proc = FrequencyShifterProcessor::new();
        proc.prepare(48_000.0, 256);
        assert!(proc.latency_samples() > 0);
    }
}
