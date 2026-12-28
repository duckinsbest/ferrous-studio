//! `studio.ferrous.sampler` — a 32-voice polyphonic sample player.
//!
//! The device holds one mono buffer. Voices are preallocated in [`Plugin::create`]
//! and stolen oldest-first when the pool is full.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{soft_clip, Svf};

/// Number of preallocated voices.
pub const POLYPHONY: usize = 32;

/// Parameter id of the root note.
pub const PARAM_ROOT: u32 = 0;
/// Parameter id of the output gain.
pub const PARAM_GAIN: u32 = 1;
/// Parameter id of the playback start offset.
pub const PARAM_START: u32 = 2;
/// Parameter id of the playback end offset.
pub const PARAM_END: u32 = 3;
/// Parameter id of the reverse switch.
pub const PARAM_REVERSE: u32 = 4;
/// Parameter id of the loop mode selector.
pub const PARAM_LOOP_MODE: u32 = 5;
/// Parameter id of the loop start offset.
pub const PARAM_LOOP_START: u32 = 6;
/// Parameter id of the loop end offset.
pub const PARAM_LOOP_END: u32 = 7;
/// Parameter id of the pitch-tracking switch.
pub const PARAM_TRACK: u32 = 8;
/// Parameter id of the amplitude attack.
pub const PARAM_ATTACK: u32 = 9;
/// Parameter id of the amplitude decay.
pub const PARAM_DECAY: u32 = 10;
/// Parameter id of the amplitude sustain.
pub const PARAM_SUSTAIN: u32 = 11;
/// Parameter id of the amplitude release.
pub const PARAM_RELEASE: u32 = 12;
/// Parameter id of the filter cutoff.
pub const PARAM_CUTOFF: u32 = 13;
/// Parameter id of the filter resonance.
pub const PARAM_RESONANCE: u32 = 14;
/// Parameter id of the playback-rate multiplier.
pub const PARAM_RATE: u32 = 15;

const PARAM_COUNT: usize = 16;

fn build_params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: PARAM_ROOT,
            name: String::from("Root Note"),
            unit: String::new(),
            min: 0.0,
            max: 127.0,
            default: 60.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 128,
        },
        ParamInfo {
            id: PARAM_GAIN,
            name: String::from("Gain"),
            unit: String::new(),
            min: 0.0,
            max: 1.5,
            default: 0.9,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_START,
            name: String::from("Start"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_END,
            name: String::from("End"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_REVERSE,
            name: String::from("Reverse"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo {
            id: PARAM_LOOP_MODE,
            name: String::from("Loop Mode"),
            unit: String::new(),
            min: 0.0,
            max: 2.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 3,
        },
        ParamInfo {
            id: PARAM_LOOP_START,
            name: String::from("Loop Start"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_LOOP_END,
            name: String::from("Loop End"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_TRACK,
            name: String::from("Pitch Track"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo {
            id: PARAM_ATTACK,
            name: String::from("Attack"),
            unit: String::from("s"),
            min: 0.0005,
            max: 2.0,
            default: 0.002,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_DECAY,
            name: String::from("Decay"),
            unit: String::from("s"),
            min: 0.001,
            max: 2.0,
            default: 0.15,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_SUSTAIN,
            name: String::from("Sustain"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.8,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_RELEASE,
            name: String::from("Release"),
            unit: String::from("s"),
            min: 0.001,
            max: 4.0,
            default: 0.25,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_CUTOFF,
            name: String::from("Cutoff"),
            unit: String::from("Hz"),
            min: 20.0,
            max: 20_000.0,
            default: 18_000.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_RESONANCE,
            name: String::from("Resonance"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.1,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_RATE,
            name: String::from("Rate"),
            unit: String::from("x"),
            min: 0.25,
            max: 4.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
    ]
}

const STAGE_IDLE: u8 = 0;
const STAGE_ATTACK: u8 = 1;
const STAGE_DECAY: u8 = 2;
const STAGE_SUSTAIN: u8 = 3;
const STAGE_RELEASE: u8 = 4;

#[derive(Clone, Copy)]
struct Voice {
    active: bool,
    note: u8,
    pos: f64,
    dir: f32,
    env: f32,
    stage: u8,
    vel: f32,
    age: u64,
    base_rate: f32,
    rel_inc: f32,
    filter: Svf,
}

impl Voice {
    fn idle() -> Self {
        Self {
            active: false,
            note: 0,
            pos: 0.0,
            dir: 1.0,
            env: 0.0,
            stage: STAGE_IDLE,
            vel: 0.0,
            age: 0,
            base_rate: 1.0,
            rel_inc: 0.0,
            filter: Svf::default(),
        }
    }
}

#[derive(Clone, Copy)]
struct BlockCfg {
    start: f64,
    end: f64,
    loop_start: f64,
    loop_end: f64,
    loop_mode: u8,
    rate: f32,
    rate_scale: f32,
    gain: f32,
    attack_inc: f32,
    decay_inc: f32,
    sustain: f32,
}

/// Plugin descriptor for the polyphonic sampler.
pub struct Sampler {
    info: PluginInfo,
}

impl Default for Sampler {
    fn default() -> Self {
        Self::new()
    }
}

impl Sampler {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.sampler"),
                name: String::from("Sampler"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Sampler"),
                description: String::from(
                    "32-voice mono sampler with loop modes, pitch tracking and a state-variable filter.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for Sampler {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SamplerProcessor::new())
    }
}

/// Live sampler instance.
pub struct SamplerProcessor {
    sample_rate: f32,
    params: [f32; PARAM_COUNT],
    data: Vec<f32>,
    data_rate: f32,
    loaded: bool,
    voices: Vec<Voice>,
    age: u64,
}

impl Default for SamplerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SamplerProcessor {
    /// Builds a processor with an empty buffer and a full voice pool.
    pub fn new() -> Self {
        let mut params = [0.0f32; PARAM_COUNT];
        for info in build_params() {
            params[info.id as usize] = info.default;
        }
        Self {
            sample_rate: 48_000.0,
            params,
            data: Vec::new(),
            data_rate: 48_000.0,
            loaded: false,
            voices: vec![Voice::idle(); POLYPHONY],
            age: 0,
        }
    }

    /// Installs a mono buffer. The buffer is copied, so the caller keeps ownership.
    pub fn load_sample(&mut self, data: Vec<f32>, sample_rate: f32) {
        self.data = data;
        self.data_rate = sample_rate.max(1.0);
        self.loaded = !self.data.is_empty();
        for v in self.voices.iter_mut() {
            *v = Voice::idle();
        }
    }

    /// True when a buffer is installed and non-empty.
    pub fn is_loaded(&self) -> bool {
        self.loaded && !self.data.is_empty()
    }

    /// Number of samples in the installed buffer.
    pub fn sample_length(&self) -> usize {
        self.data.len()
    }

    fn bounds(&self) -> (f64, f64, f64, f64) {
        let len = self.data.len();
        if len < 2 {
            return (0.0, 0.0, 0.0, 0.0);
        }
        let last = (len - 1) as f64;
        let a = (self.params[PARAM_START as usize].clamp(0.0, 1.0) as f64) * last;
        let b = (self.params[PARAM_END as usize].clamp(0.0, 1.0) as f64) * last;
        let (start, end) = if b > a + 1.0 { (a, b) } else { (0.0, last) };
        let ls =
            start + (self.params[PARAM_LOOP_START as usize].clamp(0.0, 1.0) as f64) * (end - start);
        let le =
            start + (self.params[PARAM_LOOP_END as usize].clamp(0.0, 1.0) as f64) * (end - start);
        if le > ls + 2.0 {
            (start, end, ls, le)
        } else {
            (start, end, start, end)
        }
    }

    /// Starts a voice for `note`.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if !self.is_loaded() {
            return;
        }
        let (start, end, _, _) = self.bounds();
        let root = self.params[PARAM_ROOT as usize];
        let track = self.params[PARAM_TRACK as usize] >= 0.5;
        let reverse = self.params[PARAM_REVERSE as usize] >= 0.5;
        let base_rate = if track {
            (2.0f32)
                .powf((note as f32 - root) / 12.0)
                .clamp(0.015625, 64.0)
        } else {
            1.0
        };
        let slot = self.pick_slot();
        self.age = self.age.wrapping_add(1);
        let v = &mut self.voices[slot];
        v.active = true;
        v.note = note;
        v.pos = if reverse { end } else { start };
        v.dir = if reverse { -1.0 } else { 1.0 };
        v.env = 0.0;
        v.stage = STAGE_ATTACK;
        v.vel = (velocity.max(1) as f32) / 127.0;
        v.age = self.age;
        v.base_rate = base_rate;
        v.rel_inc = 0.0;
        v.filter.reset();
    }

    /// Releases every voice holding `note`.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.note == note && v.stage != STAGE_RELEASE {
                v.stage = STAGE_RELEASE;
                let release = self.params[PARAM_RELEASE as usize].max(0.001);
                v.rel_inc = v.env / (release * self.sample_rate).max(1.0);
            }
        }
    }

    /// Releases every sounding voice.
    pub fn all_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.stage = STAGE_RELEASE;
            let release = self.params[PARAM_RELEASE as usize].max(0.001);
            v.rel_inc = v.env / (release * self.sample_rate).max(1.0);
        }
    }

    fn pick_slot(&self) -> usize {
        if let Some(i) = self.voices.iter().position(|v| !v.active) {
            return i;
        }
        let mut best = 0usize;
        let mut best_env = f32::MAX;
        for (i, v) in self.voices.iter().enumerate() {
            if v.env < best_env {
                best_env = v.env;
                best = i;
            }
        }
        best
    }

    fn cfg(&self) -> BlockCfg {
        let (start, end, loop_start, loop_end) = self.bounds();
        let attack = self.params[PARAM_ATTACK as usize].max(0.0005);
        let decay = self.params[PARAM_DECAY as usize].max(0.001);
        let sustain = self.params[PARAM_SUSTAIN as usize].clamp(0.0, 1.0);
        BlockCfg {
            start,
            end,
            loop_start,
            loop_end,
            loop_mode: self.params[PARAM_LOOP_MODE as usize]
                .round()
                .clamp(0.0, 2.0) as u8,
            rate: self.params[PARAM_RATE as usize].clamp(0.25, 4.0),
            rate_scale: self.data_rate / self.sample_rate.max(1.0),
            gain: self.params[PARAM_GAIN as usize].clamp(0.0, 1.5),
            attack_inc: 1.0 / (attack * self.sample_rate).max(1.0),
            decay_inc: (1.0 - sustain) / (decay * self.sample_rate).max(1.0),
            sustain,
        }
    }
}

fn voice_render(v: &mut Voice, data: &[f32], cfg: &BlockCfg, f: f32, q: f32, sr: f32) -> f32 {
    if !v.active {
        return 0.0;
    }

    let step = (v.base_rate * cfg.rate * cfg.rate_scale) as f64 * v.dir as f64;
    v.pos += step;

    if v.pos > cfg.end || v.pos < cfg.start {
        match cfg.loop_mode {
            0 => {
                v.stage = STAGE_RELEASE;
                v.rel_inc = v.env / (0.002 * sr).max(1.0);
                v.pos = v.pos.clamp(cfg.start, cfg.end);
            }
            1 => {
                let span = (cfg.loop_end - cfg.loop_start).max(1.0);
                if v.pos > cfg.loop_end {
                    v.pos = cfg.loop_start + (v.pos - cfg.loop_end) % span;
                } else if v.pos < cfg.loop_start {
                    v.pos = cfg.loop_end - (cfg.loop_start - v.pos) % span;
                } else if v.pos > cfg.end {
                    v.pos = cfg.end;
                }
            }
            _ => {
                v.dir = -v.dir;
                v.pos = v.pos.clamp(cfg.loop_start, cfg.loop_end);
            }
        }
    }

    let idx = v.pos.floor();
    let i0 = idx.max(0.0) as usize;
    let frac = (v.pos - idx) as f32;
    let len = data.len();
    let a = data[i0.min(len - 1)];
    let b = data[(i0 + 1).min(len - 1)];
    let raw = a + (b - a) * frac.clamp(0.0, 1.0);
    let filtered = v.filter.process(raw, f, q);

    match v.stage {
        STAGE_ATTACK => {
            v.env += cfg.attack_inc;
            if v.env >= 1.0 {
                v.env = 1.0;
                v.stage = STAGE_DECAY;
            }
        }
        STAGE_DECAY => {
            v.env -= cfg.decay_inc;
            if v.env <= cfg.sustain {
                v.env = cfg.sustain;
                v.stage = STAGE_SUSTAIN;
            }
        }
        STAGE_SUSTAIN => {
            v.env = cfg.sustain;
        }
        STAGE_RELEASE => {
            v.env -= v.rel_inc;
            if v.env <= 0.0 {
                v.env = 0.0;
                v.stage = STAGE_IDLE;
                v.active = false;
            }
        }
        _ => {
            v.active = false;
            v.env = 0.0;
        }
    }

    filtered * v.env * v.vel * cfg.gain
}

impl Processor for SamplerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        for v in self.voices.iter_mut() {
            *v = Voice::idle();
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if !self.is_loaded() {
            buffer.left[..frames].fill(0.0);
            buffer.right[..frames].fill(0.0);
            return;
        }
        let cfg = self.cfg();
        let cutoff = self.params[PARAM_CUTOFF as usize].clamp(20.0, 20_000.0);
        let f = Svf::coefficient(cutoff, self.sample_rate);
        let q = (1.0 - self.params[PARAM_RESONANCE as usize].clamp(0.0, 0.98) * 0.9).max(0.05);
        let sr = self.sample_rate;
        let data: &[f32] = &self.data;

        for i in 0..frames {
            let mut mix = 0.0f32;
            for v in self.voices.iter_mut() {
                mix += voice_render(v, data, &cfg, f, q, sr);
            }
            let out = soft_clip(mix);
            buffer.left[i] = out;
            buffer.right[i] = out;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (id as usize) < PARAM_COUNT {
            self.params[id as usize] = value;
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (id as usize) < PARAM_COUNT {
            self.params[id as usize]
        } else {
            0.0
        }
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            *v = Voice::idle();
        }
    }

    fn tail_seconds(&self) -> f32 {
        4.0
    }

    fn save_state(&self) -> Vec<u8> {
        crate::util::encode_params(b"SMP1", &self.params)
    }

    fn load_state(&mut self, data: &[u8]) {
        let _ = crate::util::decode_params(b"SMP1", &mut self.params, data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::MAX_BLOCK;

    fn ctx() -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames: MAX_BLOCK,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn sine(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 / 48_000.0 * 440.0 * std::f32::consts::TAU).sin() * 0.5)
            .collect()
    }

    fn render(proc: &mut SamplerProcessor, frames: usize) -> Vec<f32> {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let c = ctx();
        let mut buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &c);
        l
    }

    #[test]
    fn descriptor_is_complete() {
        let p = Sampler::new();
        assert_eq!(p.info().params.len(), 16);
        assert_eq!(p.info().category, "Sampler");
        assert!(p.info().param(PARAM_RATE).unwrap().is_stepped() == false);
    }

    #[test]
    fn unloaded_is_silent() {
        let mut proc = SamplerProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        assert!(!proc.is_loaded());
        let out = render(&mut proc, 256);
        assert!(out.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn loaded_buffer_plays_and_stops() {
        let mut proc = SamplerProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.load_sample(sine(4800), 48_000.0);
        assert!(proc.is_loaded());
        proc.note_on(60, 110);
        let out = render(&mut proc, 512);
        assert!(out.iter().any(|v| v.abs() > 1.0e-4), "no audio");
        proc.note_off(60);
        let mut peak = 1.0f32;
        for _ in 0..200 {
            let block = render(&mut proc, 512);
            peak = block.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        }
        assert!(peak < 1.0e-4, "still ringing: {peak}");
    }

    #[test]
    fn loop_mode_keeps_ringing() {
        let mut proc = SamplerProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.load_sample(sine(2000), 48_000.0);
        proc.set_param(PARAM_LOOP_MODE, 1.0);
        proc.set_param(PARAM_SUSTAIN, 1.0);
        proc.note_on(60, 120);
        for _ in 0..20 {
            let out = render(&mut proc, 512);
            assert!(out.iter().any(|v| v.abs() > 1.0e-4));
        }
    }

    #[test]
    fn finite_and_bounded_over_a_second() {
        let mut proc = SamplerProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.load_sample(sine(48_000), 48_000.0);
        for note in [36u8, 48, 60, 72, 84, 96] {
            proc.note_on(note, 100);
        }
        for block in 0..94 {
            if block == 40 {
                for note in [36u8, 48, 60, 72, 84, 96] {
                    proc.note_off(note);
                }
            }
            let out = render(&mut proc, 512);
            for v in out {
                assert!(v.is_finite());
                assert!(v.abs() <= 4.0);
            }
        }
    }

    #[test]
    fn every_param_at_extremes_is_safe() {
        let p = Sampler::new();
        for info in p.info().params.iter() {
            for value in [info.min, info.max] {
                let mut proc = SamplerProcessor::new();
                proc.prepare(48_000.0, MAX_BLOCK);
                proc.load_sample(sine(4096), 48_000.0);
                proc.set_param(info.id, value);
                proc.note_on(60, 127);
                let out = render(&mut proc, 512);
                for v in out {
                    assert!(v.is_finite(), "param {} value {value} -> {v}", info.id);
                }
            }
        }
    }

    #[test]
    fn state_roundtrip() {
        let mut a = SamplerProcessor::new();
        a.set_param(PARAM_ROOT, 48.0);
        a.set_param(PARAM_RATE, 2.0);
        let blob = a.save_state();
        let mut b = SamplerProcessor::new();
        b.load_state(&blob);
        assert!((b.get_param(PARAM_ROOT) - 48.0).abs() < 1.0e-6);
        assert!((b.get_param(PARAM_RATE) - 2.0).abs() < 1.0e-6);
    }
}
