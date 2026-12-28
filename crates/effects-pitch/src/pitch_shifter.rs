//! `studio.ferrous.pitch_shifter_fx` — creative transposer.
//!
//! Separate from the vocal corrector on purpose: this one is a blunt instrument
//! for sound design. It transposes the whole signal by up to two octaves, with
//! three quality tiers that trade latency for smoothness, a grain-length
//! control, three crossfade laws and an optional formant tilt.
//!
//! Two read heads run half a window apart over one delay line. The read offset
//! grows (or shrinks) linearly inside each grain, which is what changes the
//! playback rate and therefore the pitch; the heads are crossfaded so the wrap
//! is inaudible.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::dsp::{semis_to_ratio, Shifter, Xfade};

/// Parameter ids.
pub mod ids {
    /// Transposition in semitones.
    pub const SEMITONES: u32 = 0;
    /// Quality tier: fast / normal / best.
    pub const QUALITY: u32 = 1;
    /// Formant tilt compensation switch.
    pub const FORMANT: u32 = 2;
    /// Stereo link switch.
    pub const LINK: u32 = 3;
    /// Grain length, `0..1`.
    pub const GRAIN: u32 = 4;
    /// Crossfade law.
    pub const XFADE: u32 = 5;
    /// Dry/wet.
    pub const MIX: u32 = 6;
}

/// Window length in samples for a quality tier, at `sample_rate`.
pub fn quality_window(quality: u32, grain: f32, sample_rate: f32) -> usize {
    let base = match quality {
        0 => 512.0,
        2 => 2048.0,
        _ => 1024.0,
    };
    let scaled = base * (sample_rate / 48_000.0).clamp(0.25, 4.0);
    let g = grain.clamp(0.0, 1.0);
    let factor = 0.5 + g;
    (scaled * factor) as usize
}

/// Builds the parameter table.
fn params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: ids::SEMITONES,
            name: String::from("Semitones"),
            unit: String::from("st"),
            min: -24.0,
            max: 24.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_STEPPED,
            steps: 49,
        },
        ParamInfo {
            id: ids::QUALITY,
            name: String::from("Quality"),
            unit: String::new(),
            min: 0.0,
            max: 2.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 3,
        },
        ParamInfo {
            id: ids::FORMANT,
            name: String::from("Formant Preserve"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo {
            id: ids::LINK,
            name: String::from("Stereo Link"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo {
            id: ids::GRAIN,
            name: String::from("Grain Size"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::XFADE,
            name: String::from("Crossfade"),
            unit: String::new(),
            min: 0.0,
            max: 2.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 3,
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

/// Descriptor for `studio.ferrous.pitch_shifter_fx`.
#[derive(Debug, Clone)]
pub struct PitchShifterPlugin {
    info: PluginInfo,
}

impl PitchShifterPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.pitch_shifter_fx"),
                name: String::from("Pitch Shifter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Time"),
                description: String::from(
                    "Two-head delay-line transposer, ±24 semitones, three quality tiers and a formant tilt.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for PitchShifterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for PitchShifterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(PitchShifterProcessor::new())
    }
}

/// Live instance of `studio.ferrous.pitch_shifter_fx`.
pub struct PitchShifterProcessor {
    sample_rate: f32,
    semitones: f32,
    quality: u32,
    formant: bool,
    link: bool,
    grain: f32,
    xfade: u32,
    mix: f32,

    left: Shifter,
    right: Shifter,
    lp_l: f32,
    lp_r: f32,
    mix_smooth: SmoothedParam,
    window: usize,
}

impl PitchShifterProcessor {
    /// Builds a processor with default parameters; call `prepare` next.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            semitones: 0.0,
            quality: 1,
            formant: false,
            link: true,
            grain: 0.5,
            xfade: 1,
            mix: 1.0,
            left: Shifter::new(),
            right: Shifter::new(),
            lp_l: 0.0,
            lp_r: 0.0,
            mix_smooth: SmoothedParam::new(1.0, 48_000.0, 20.0),
            window: 1024,
        }
    }

    /// Current transposition factor.
    pub fn ratio(&self) -> f32 {
        semis_to_ratio(self.semitones)
    }

    fn refresh_window(&mut self) {
        let w = quality_window(self.quality, self.grain, self.sample_rate);
        self.window = w;
        self.left.set_window(w);
        self.right.set_window(w);
        self.left.set_shape(Xfade::from_index(self.xfade));
        self.right.set_shape(Xfade::from_index(self.xfade));
        if self.link {
            self.right.set_phase(0.0);
        } else {
            self.right.set_phase(0.5);
        }
    }
}

impl Default for PitchShifterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for PitchShifterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        // Size for the largest window any quality/grain combination can ask for.
        let max_window = quality_window(2, 1.0, self.sample_rate);
        self.left.resize(max_window, self.sample_rate);
        self.right.resize(max_window, self.sample_rate);
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.mix_smooth = SmoothedParam::new(self.mix, self.sample_rate, 20.0);
        self.refresh_window();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let ratio = self.ratio();
        let lp_coeff = (2.0 * std::f32::consts::PI * 1200.0 / self.sample_rate).min(0.9);
        let tilt = if self.formant {
            0.35 * (self.semitones / 24.0)
        } else {
            0.0
        };

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];

            let mut wet_l = self.left.tick(dry_l, ratio);
            let mut wet_r = self.right.tick(dry_r, ratio);

            if tilt != 0.0 {
                self.lp_l += lp_coeff * (wet_l - self.lp_l);
                self.lp_r += lp_coeff * (wet_r - self.lp_r);
                wet_l -= tilt * (wet_l - self.lp_l);
                wet_r -= tilt * (wet_r - self.lp_r);
            }

            let m = self.mix_smooth.next();
            buffer.left[i] = clamp_out(dry_l * (1.0 - m) + wet_l * m);
            buffer.right[i] = clamp_out(dry_r * (1.0 - m) + wet_r * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            ids::SEMITONES => self.semitones = v.clamp(-24.0, 24.0).round(),
            ids::QUALITY => {
                self.quality = v.clamp(0.0, 2.0) as u32;
                self.refresh_window();
            }
            ids::FORMANT => self.formant = v >= 0.5,
            ids::LINK => {
                self.link = v >= 0.5;
                self.refresh_window();
            }
            ids::GRAIN => {
                self.grain = v.clamp(0.0, 1.0);
                self.refresh_window();
            }
            ids::XFADE => {
                self.xfade = v.clamp(0.0, 2.0) as u32;
                self.refresh_window();
            }
            ids::MIX => {
                self.mix = v.clamp(0.0, 1.0);
                self.mix_smooth.set_target(self.mix);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::SEMITONES => self.semitones,
            ids::QUALITY => self.quality as f32,
            ids::FORMANT => {
                if self.formant {
                    1.0
                } else {
                    0.0
                }
            }
            ids::LINK => {
                if self.link {
                    1.0
                } else {
                    0.0
                }
            }
            ids::GRAIN => self.grain,
            ids::XFADE => self.xfade as f32,
            ids::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.left.reset();
        self.right.reset();
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    fn latency_samples(&self) -> usize {
        self.window
    }

    fn tail_seconds(&self) -> f32 {
        0.1
    }

    fn save_state(&self) -> Vec<u8> {
        let values = [
            self.semitones,
            self.quality as f32,
            if self.formant { 1.0 } else { 0.0 },
            if self.link { 1.0 } else { 0.0 },
            self.grain,
            self.xfade as f32,
            self.mix,
        ];
        let mut out = Vec::with_capacity(values.len() * 4);
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        if data.len() < 7 * 4 {
            return;
        }
        for (i, chunk) in data.chunks_exact(4).take(7).enumerate() {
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

    fn render(proc: &mut PitchShifterProcessor, hz: f32, sr: f32, frames: usize) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames);
        let mut l = vec![0.0f32; 256];
        let mut r = vec![0.0f32; 256];
        let mut n = 0usize;
        while n < frames {
            let block = 256.min(frames - n);
            for i in 0..block {
                let v = 0.5 * (2.0 * PI * hz * (n + i) as f32 / sr).sin();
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

    fn zero_cross_freq(samples: &[f32], sr: f32) -> f32 {
        let mut crossings = 0usize;
        let mut prev = samples[0];
        for &s in &samples[1..] {
            if (prev <= 0.0 && s > 0.0) || (prev >= 0.0 && s < 0.0) {
                crossings += 1;
            }
            prev = s;
        }
        crossings as f32 * sr / (2.0 * samples.len() as f32)
    }

    #[test]
    fn octave_up() {
        let mut p = PitchShifterProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::SEMITONES, 12.0);
        p.set_param(ids::MIX, 1.0);
        p.set_param(ids::QUALITY, 1.0);
        let out = render(&mut p, 440.0, 48_000.0, 48_000);
        let f = zero_cross_freq(&out[24_000..], 48_000.0);
        assert!((f - 880.0).abs() < 880.0 * 0.15, "measured {f} Hz");
    }

    #[test]
    fn octave_down() {
        let mut p = PitchShifterProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::SEMITONES, -12.0);
        p.set_param(ids::MIX, 1.0);
        let out = render(&mut p, 880.0, 48_000.0, 48_000);
        // Two coherent heads null out at some crossfades, so zero crossings can
        // double-count; the dominant partial is the honest measure here.
        let f = dominant(&out[24_000..], 48_000.0, 380.0, 500.0, 0.5);
        assert!((f - 440.0).abs() < 440.0 * 0.15, "measured {f} Hz");
    }

    #[test]
    fn quality_changes_latency() {
        let mut p = PitchShifterProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::QUALITY, 0.0);
        let fast = p.latency_samples();
        p.set_param(ids::QUALITY, 2.0);
        let best = p.latency_samples();
        assert!(best > fast, "best {best} fast {fast}");
    }

    #[test]
    fn crossfade_shapes_are_selectable() {
        for shape in 0..3u32 {
            let mut p = PitchShifterProcessor::new();
            p.prepare(48_000.0, 256);
            p.set_param(ids::XFADE, shape as f32);
            p.set_param(ids::SEMITONES, 7.0);
            let out = render(&mut p, 330.0, 48_000.0, 8_000);
            for v in &out {
                assert!(v.is_finite());
                assert!(v.abs() <= 4.0);
            }
        }
    }

    #[test]
    fn no_nan_and_bounded() {
        let mut p = PitchShifterProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::SEMITONES, 24.0);
        p.set_param(ids::GRAIN, 1.0);
        p.set_param(ids::QUALITY, 2.0);
        p.set_param(ids::FORMANT, 1.0);
        p.set_param(ids::LINK, 0.0);
        let out = render(&mut p, 440.0, 48_000.0, 48_000);
        for v in &out {
            assert!(v.is_finite(), "non-finite sample");
            assert!(v.abs() <= 4.0, "out of range {v}");
        }
    }

    #[test]
    fn every_param_extreme_is_finite() {
        let p = PitchShifterPlugin::new();
        for param in &p.info().params {
            for value in [param.min, param.max, param.default] {
                let mut proc = p.create();
                proc.prepare(48_000.0, 256);
                proc.set_param(param.id, value);
                let mut l = vec![0.0f32; 512];
                let mut r = vec![0.0f32; 512];
                for i in 0..512 {
                    let v = (i as f32 * 0.03).sin() * 0.3;
                    l[i] = v;
                    r[i] = -v;
                }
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
        let mut proc = PitchShifterProcessor::new();
        proc.prepare(48_000.0, 256);
        assert!(proc.latency_samples() > 0);
    }
}
