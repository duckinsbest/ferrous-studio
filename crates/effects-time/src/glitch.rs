//! `studio.ferrous.glitch` — beat-synced buffer-replay effect.
//!
//! A four-second stereo ring records the incoming signal continuously. On every
//! tempo division the effect grabs the most recent slice and replays it through
//! one of six transforms until the next division arrives: plain repetition,
//! reversed playback, stutter, gate, a tape-stop ramp or a scratch sweep.
//!
//! All state is preallocated in [`Processor::prepare`]; the per-sample path is
//! index arithmetic only.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{lerp, wrap_index};

/// Ring length in seconds.
pub const BUFFER_SECONDS: f32 = 4.0;

/// Replay transforms.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// Play the captured slice again, looping.
    Repeat,
    /// Play the captured slice backwards.
    Reverse,
    /// Chop the slice into fast repeated chunks.
    Stutter,
    /// Sample-and-hold the slice behind a square gate.
    Gate,
    /// Ramp the playback rate down to zero.
    TapeStop,
    /// Sweep the read head back and forth.
    Scratch,
}

impl Mode {
    /// Maps the stepped parameter value onto a mode.
    pub fn from_value(v: f32) -> Self {
        match v.round().clamp(0.0, 5.0) as u32 {
            0 => Mode::Repeat,
            1 => Mode::Reverse,
            2 => Mode::Stutter,
            3 => Mode::Gate,
            4 => Mode::TapeStop,
            _ => Mode::Scratch,
        }
    }
}

/// Division lengths in beats, indexed by the stepped `rate` parameter.
const DIVISION_BEATS: [f32; 6] = [4.0, 2.0, 1.0, 0.5, 0.25, 0.125];

/// Parameter ids.
pub mod ids {
    /// Replay mode selector.
    pub const MODE: u32 = 0;
    /// Beat division for the capture window.
    pub const RATE: u32 = 1;
    /// Intensity of the transform.
    pub const DEPTH: u32 = 2;
    /// Shape of the transform.
    pub const CURVE: u32 = 3;
    /// Dry/wet.
    pub const MIX: u32 = 4;
}

/// Builds the parameter table.
fn params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: ids::MODE,
            name: String::from("Mode"),
            unit: String::new(),
            min: 0.0,
            max: 5.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 6,
        },
        ParamInfo {
            id: ids::RATE,
            name: String::from("Rate"),
            unit: String::new(),
            min: 0.0,
            max: 5.0,
            default: 2.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 6,
        },
        ParamInfo {
            id: ids::DEPTH,
            name: String::from("Depth"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.6,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::CURVE,
            name: String::from("Curve"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::MIX,
            name: String::from("Mix"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
    ]
}

/// Descriptor for the glitch effect.
pub struct GlitchPlugin {
    info: PluginInfo,
}

impl Default for GlitchPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl GlitchPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.glitch"),
                name: String::from("Glitch"),
                vendor: String::from("Ferrous Studio"),
                version: (0, 1, 0),
                kind: PluginKind::Effect,
                category: String::from("Time"),
                description: String::from(
                    "Beat-synced buffer replay: repeat, reverse, stutter, gate, \
                     tape-stop and scratch, captured on tempo divisions.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for GlitchPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(GlitchProcessor::new())
    }
}

/// Live glitch instance.
pub struct GlitchProcessor {
    mode: f32,
    rate: f32,
    depth: f32,
    curve: f32,
    mix: f32,

    s_depth: SmoothedParam,
    s_curve: SmoothedParam,
    s_mix: SmoothedParam,

    ring_l: Vec<f32>,
    ring_r: Vec<f32>,
    write: usize,

    /// Sample index where the captured slice begins (absolute, wrapped on read).
    slice_start: f32,
    /// Slice length in samples.
    slice_len: f32,
    /// Division index of the last capture.
    last_div: f64,
    /// True once at least one slice has been captured.
    have_slice: bool,

    /// Beat counter used when the transport is stopped.
    free_beats: f64,
    sample_rate: f32,
    started: bool,
}

impl GlitchProcessor {
    /// Fresh instance; the ring is allocated in `prepare`.
    pub fn new() -> Self {
        Self {
            mode: 0.0,
            rate: 2.0,
            depth: 0.6,
            curve: 0.5,
            mix: 1.0,
            s_depth: SmoothedParam::new(0.6, 48_000.0, 20.0),
            s_curve: SmoothedParam::new(0.5, 48_000.0, 20.0),
            s_mix: SmoothedParam::new(1.0, 48_000.0, 20.0),
            ring_l: Vec::new(),
            ring_r: Vec::new(),
            write: 0,
            slice_start: 0.0,
            slice_len: 1.0,
            last_div: f64::MIN,
            have_slice: false,
            free_beats: 0.0,
            sample_rate: 48_000.0,
            started: false,
        }
    }

    /// Copies the most recent `len` samples ending at the write head.
    fn capture(&mut self, len: f32) {
        let n = self.ring_l.len();
        if n < 8 {
            return;
        }
        let l = len.clamp(8.0, (n / 2) as f32);
        self.slice_len = l;
        self.slice_start = self.write as f32 - l;
        self.have_slice = true;
    }

    /// Fractional read from one ring at an absolute position.
    fn read_ring(ring: &[f32], pos: f32) -> f32 {
        let n = ring.len();
        if n < 4 {
            return 0.0;
        }
        let i = wrap_index(pos, n);
        let j = wrap_index(pos + 1.0, n);
        let frac = if pos.is_finite() {
            pos - pos.floor()
        } else {
            0.0
        };
        lerp(ring[i], ring[j], frac)
    }
}

impl Default for GlitchProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for GlitchProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        let sr = if sample_rate.is_finite() && sample_rate > 1_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.sample_rate = sr;
        let n = (sr * BUFFER_SECONDS) as usize + 8;
        self.ring_l = vec![0.0; n];
        self.ring_r = vec![0.0; n];
        self.write = 0;
        self.slice_start = 0.0;
        self.slice_len = 1.0;
        self.last_div = f64::MIN;
        self.have_slice = false;
        self.free_beats = 0.0;
        self.s_depth = SmoothedParam::new(self.depth, sr, 20.0);
        self.s_curve = SmoothedParam::new(self.curve, sr, 20.0);
        self.s_mix = SmoothedParam::new(self.mix, sr, 20.0);
        self.started = false;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 || self.ring_l.len() < 16 {
            return;
        }
        let sr = self.sample_rate;
        let bpm = if ctx.bpm.is_finite() && ctx.bpm > 1.0 {
            ctx.bpm
        } else {
            120.0
        };
        let beats_per_second = bpm as f64 / 60.0;

        let div_idx = self.rate.round().clamp(0.0, 5.0) as usize;
        let bpd = DIVISION_BEATS[div_idx];
        let div_samples = (bpd as f64 * 60.0 / bpm as f64 * sr as f64).max(16.0);
        let mode = Mode::from_value(self.mode);

        let mut beat = if ctx.position_beats >= 0.0 && ctx.playing {
            ctx.position_beats
        } else {
            self.free_beats
        };

        for i in 0..frames {
            let depth = self.s_depth.next().clamp(0.0, 1.0);
            let curve = self.s_curve.next().clamp(0.0, 1.0);
            let mix = self.s_mix.next().clamp(0.0, 1.0);

            // Capture on division boundaries.
            let div = (beat / bpd as f64).floor();
            if div != self.last_div {
                self.last_div = div;
                let target = (div_samples * (0.15 + 0.55 * depth as f64)) as f32;
                self.capture(target);
            }
            if !self.have_slice {
                self.capture((div_samples * 0.25) as f32);
            }

            let t = ((beat / bpd as f64) - div) as f32; // 0..1 through the division
            let n = (t * div_samples as f32).max(0.0); // samples into the division
            let sl = self.slice_len.max(8.0);

            let (r, amp) = match mode {
                Mode::Repeat => (self.slice_start + n % sl, 1.0),
                Mode::Reverse => (self.slice_start + (sl - 1.0) - (n % sl), 1.0),
                Mode::Stutter => {
                    let chunks = 1.0 + (depth * 7.0).floor();
                    let chunk = (sl / chunks).max(8.0);
                    (self.slice_start + n % chunk, 1.0)
                }
                Mode::Gate => {
                    let hold = (sl * (0.02 + 0.20 * curve)).max(8.0);
                    let idx = (n / hold).floor();
                    let on = (idx as i64) % 2 == 0;
                    (
                        self.slice_start + (idx * hold) % sl,
                        if on { 1.0 } else { 0.0 },
                    )
                }
                Mode::TapeStop => {
                    let k = depth.clamp(0.0, 1.0);
                    let u = (t * (1.0 - 0.15 * curve)).clamp(0.0, 1.0);
                    let pos = sl * (u - 0.5 * k * u * u);
                    (
                        self.slice_start + pos.clamp(0.0, sl - 2.0),
                        1.0 - 0.85 * u * u * k,
                    )
                }
                Mode::Scratch => {
                    let f = 1.0 + 6.0 * depth;
                    let ph = core::f32::consts::TAU * f * t * (0.5 + curve);
                    let pos = sl * (0.5 + 0.45 * ph.sin());
                    (self.slice_start + pos, 1.0)
                }
            };

            let wet_l = Self::read_ring(&self.ring_l, r) * amp;
            let wet_r = Self::read_ring(&self.ring_r, r) * amp;

            let in_l = buffer.left[i];
            let in_r = buffer.right[i];

            self.ring_l[self.write] = if in_l.is_finite() { in_l } else { 0.0 };
            self.ring_r[self.write] = if in_r.is_finite() { in_r } else { 0.0 };
            self.write += 1;
            if self.write >= self.ring_l.len() {
                self.write = 0;
            }

            let out_l = in_l * (1.0 - mix) + wet_l * mix;
            let out_r = in_r * (1.0 - mix) + wet_r * mix;
            buffer.left[i] = if out_l.is_finite() {
                out_l.clamp(-8.0, 8.0)
            } else {
                0.0
            };
            buffer.right[i] = if out_r.is_finite() {
                out_r.clamp(-8.0, 8.0)
            } else {
                0.0
            };

            beat += 1.0 / (beats_per_second * sr as f64);
        }

        self.free_beats = beat;
        self.started = true;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            ids::MODE => self.mode = v.clamp(0.0, 5.0).round(),
            ids::RATE => {
                let new = v.clamp(0.0, 5.0).round();
                if new != self.rate {
                    self.rate = new;
                    self.last_div = f64::MIN;
                }
            }
            ids::DEPTH => {
                self.depth = v.clamp(0.0, 1.0);
                if self.started {
                    self.s_depth.set_target(self.depth);
                } else {
                    self.s_depth.set_immediate(self.depth);
                }
            }
            ids::CURVE => {
                self.curve = v.clamp(0.0, 1.0);
                if self.started {
                    self.s_curve.set_target(self.curve);
                } else {
                    self.s_curve.set_immediate(self.curve);
                }
            }
            ids::MIX => {
                self.mix = v.clamp(0.0, 1.0);
                if self.started {
                    self.s_mix.set_target(self.mix);
                } else {
                    self.s_mix.set_immediate(self.mix);
                }
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::MODE => self.mode,
            ids::RATE => self.rate,
            ids::DEPTH => self.depth,
            ids::CURVE => self.curve,
            ids::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.write = 0;
        self.slice_start = 0.0;
        self.slice_len = 1.0;
        self.last_div = f64::MIN;
        self.have_slice = false;
        self.free_beats = 0.0;
    }

    fn latency_samples(&self) -> usize {
        0
    }

    /// One full ring of audio can still be replayed.
    fn tail_seconds(&self) -> f32 {
        BUFFER_SECONDS
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(frames: usize, beats: f64, playing: bool) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: beats,
            playing,
        }
    }

    fn run(proc: &mut dyn Processor, l: &mut [f32], r: &mut [f32], beats: f64) {
        let frames = l.len();
        let ctx = c(frames, beats, true);
        let buf = AudioBuffer { left: l, right: r };
        proc.process(buf, &ctx);
    }

    #[test]
    fn info_is_well_formed() {
        let p = GlitchPlugin::new();
        let info = p.info();
        assert_eq!(info.id, "studio.ferrous.glitch");
        assert_eq!(info.category, "Time");
        assert_eq!(info.params.len(), 5);
        assert!(info.param(ids::MODE).unwrap().is_stepped());
        assert_eq!(info.param(ids::MODE).unwrap().steps, 6);
        assert_eq!(info.param(ids::RATE).unwrap().steps, 6);
    }

    #[test]
    fn every_mode_is_non_silent_and_finite() {
        for m in 0..6 {
            let p = GlitchPlugin::new();
            let mut proc = p.create();
            proc.prepare(48_000.0, 256);
            proc.set_param(ids::MODE, m as f32);
            proc.set_param(ids::RATE, 2.0);
            proc.set_param(ids::MIX, 1.0);
            proc.set_param(ids::DEPTH, 0.7);
            proc.set_param(ids::CURVE, 0.5);

            let total = 48_000 * 3;
            let block = 256;
            let mut l = vec![0.0f32; block];
            let mut r = vec![0.0f32; block];
            let mut energy = 0.0f64;
            let mut n = 0usize;
            let mut beat = 0.0f64;
            while n < total {
                for i in 0..block {
                    let t = (n + i) as f32 / 48_000.0;
                    let s = (core::f32::consts::TAU * 330.0 * t).sin() * 0.7;
                    l[i] = s;
                    r[i] = s;
                }
                run(proc.as_mut(), &mut l, &mut r, beat);
                for v in l.iter().chain(r.iter()) {
                    assert!(v.is_finite(), "mode {m} produced non-finite output");
                    energy += (*v as f64) * (*v as f64);
                }
                beat += block as f64 / 48_000.0 * 2.0; // 120 bpm = 2 beats/s
                n += block;
            }
            let rms = (energy / (total as f64 * 2.0)).sqrt();
            assert!(rms > 0.01, "mode {m} went silent, rms {rms}");
        }
    }

    #[test]
    fn glitch_survives_stopped_transport() {
        let p = GlitchPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 128);
        proc.set_param(ids::MODE, 5.0);
        proc.set_param(ids::MIX, 1.0);
        let mut l = vec![0.3f32; 128];
        let mut r = vec![0.3f32; 128];
        let ctx = c(128, -1.0, false);
        for _ in 0..100 {
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &ctx);
            assert!(l.iter().chain(r.iter()).all(|v| v.is_finite()));
        }
    }

    #[test]
    fn all_params_extremes_are_finite() {
        let p = GlitchPlugin::new();
        let info = p.info().clone();
        for prm in &info.params {
            for v in [prm.min, prm.max] {
                let mut proc = p.create();
                proc.prepare(48_000.0, 64);
                proc.set_param(prm.id, v);
                let mut l = vec![0.4f32; 64];
                let mut r = vec![0.4f32; 64];
                run(proc.as_mut(), &mut l, &mut r, 4.0);
                assert!(l.iter().chain(r.iter()).all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn tail_is_positive() {
        let p = GlitchPlugin::new();
        let proc = p.create();
        assert!(proc.tail_seconds() > 0.0);
    }

    #[test]
    fn mode_mapping_covers_table() {
        assert_eq!(Mode::from_value(0.0), Mode::Repeat);
        assert_eq!(Mode::from_value(1.0), Mode::Reverse);
        assert_eq!(Mode::from_value(2.0), Mode::Stutter);
        assert_eq!(Mode::from_value(3.0), Mode::Gate);
        assert_eq!(Mode::from_value(4.0), Mode::TapeStop);
        assert_eq!(Mode::from_value(5.0), Mode::Scratch);
        assert_eq!(Mode::from_value(99.0), Mode::Scratch);
    }
}
