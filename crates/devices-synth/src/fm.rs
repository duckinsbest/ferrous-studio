//! `studio.ferrous.fm` — four-operator FM synthesiser with a 4×4 matrix.
//!
//! Each operator has its own ratio, level, waveform, feedback and envelope
//! depth. Off-diagonal matrix cells route one operator's output into another
//! operator's phase; the diagonal cells are the carrier taps that decide how
//! much of each operator reaches the output sum.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 42;

const P: [ParamDef; N] = [
    (
        0,
        "Op 1 Ratio",
        "x",
        0.5,
        16.0,
        1.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (1, "Op 1 Level", "", 0.0, 1.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (2, "Op 1 Wave", "", 0.0, 3.0, 0.0, F_AUTO | F_STEP, 4),
    (3, "Op 1 Feedback", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (4, "Op 1 Env Depth", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (
        5,
        "Op 2 Ratio",
        "x",
        0.5,
        16.0,
        2.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (6, "Op 2 Level", "", 0.0, 1.0, 0.6, F_AUTO | F_SMOOTH, 0),
    (7, "Op 2 Wave", "", 0.0, 3.0, 0.0, F_AUTO | F_STEP, 4),
    (8, "Op 2 Feedback", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (9, "Op 2 Env Depth", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (
        10,
        "Op 3 Ratio",
        "x",
        0.5,
        16.0,
        3.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (11, "Op 3 Level", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (12, "Op 3 Wave", "", 0.0, 3.0, 0.0, F_AUTO | F_STEP, 4),
    (13, "Op 3 Feedback", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (
        14,
        "Op 3 Env Depth",
        "",
        0.0,
        1.0,
        0.5,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (
        15,
        "Op 4 Ratio",
        "x",
        0.5,
        16.0,
        4.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (16, "Op 4 Level", "", 0.0, 1.0, 0.4, F_AUTO | F_SMOOTH, 0),
    (17, "Op 4 Wave", "", 0.0, 3.0, 0.0, F_AUTO | F_STEP, 4),
    (18, "Op 4 Feedback", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (
        19,
        "Op 4 Env Depth",
        "",
        0.0,
        1.0,
        0.5,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (20, "Mtx 1←1", "", 0.0, 1.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (21, "Mtx 1←2", "", 0.0, 1.0, 0.35, F_AUTO | F_SMOOTH, 0),
    (22, "Mtx 1←3", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (23, "Mtx 1←4", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (24, "Mtx 2←1", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (25, "Mtx 2←2", "", 0.0, 1.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (26, "Mtx 2←3", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    (27, "Mtx 2←4", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (28, "Mtx 3←1", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (29, "Mtx 3←2", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (30, "Mtx 3←3", "", 0.0, 1.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (31, "Mtx 3←4", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (32, "Mtx 4←1", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (33, "Mtx 4←2", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (34, "Mtx 4←3", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (35, "Mtx 4←4", "", 0.0, 1.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (
        36,
        "Filter Cutoff",
        "Hz",
        20.0,
        20_000.0,
        8_000.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (37, "Filter Res", "", 0.0, 1.0, 0.1, F_AUTO | F_SMOOTH, 0),
    (
        38,
        "Amp Attack",
        "s",
        0.001,
        10.0,
        0.01,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        39,
        "Amp Decay",
        "s",
        0.001,
        10.0,
        0.3,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (40, "Amp Sustain", "", 0.0, 1.0, 0.7, F_AUTO | F_SMOOTH, 0),
    (
        41,
        "Amp Release",
        "s",
        0.001,
        20.0,
        0.4,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
];

/// Parameter id used as a note trigger when the host has no event queue.
pub const NOTE_TRIGGER_PARAM: u32 = 100;
/// Parameter id that releases every sounding note.
pub const ALL_NOTES_OFF_PARAM: u32 = 101;

const VOICES: usize = 8;

#[derive(Clone)]
struct FmVoice {
    active: bool,
    note: u8,
    vel: f32,
    freq: f32,
    phase: [f32; 4],
    prev: [f32; 4],
    env: Env,
    filt: Svf,
    rng: Rng,
}

impl FmVoice {
    fn new(sr: f32) -> Self {
        Self {
            active: false,
            note: 60,
            vel: 0.0,
            freq: 440.0,
            phase: [0.0; 4],
            prev: [0.0; 4],
            env: Env::new(sr),
            filt: Svf::new(),
            rng: Rng::new(0x51ED_2701),
        }
    }

    fn start(&mut self, note: u8, vel: u8) {
        self.note = note;
        self.vel = (vel as f32 / 127.0).clamp(0.0, 1.0);
        self.freq = note_to_hz(note as f32);
        self.phase = [0.0; 4];
        self.prev = [0.0; 4];
        self.env.gate_on();
        self.filt.reset();
        self.active = true;
    }

    fn render(&mut self, l: &mut [f32], r: &mut [f32], p: &[f32], sr: f32) {
        let frames = l.len().min(r.len());
        let mut inc = [0.0f32; 4];
        let mut level = [0.0f32; 4];
        let mut wave = [0u32; 4];
        let mut fb = [0.0f32; 4];
        let mut depth = [0.0f32; 4];
        for o in 0..4 {
            let b = o * 5;
            inc[o] = clampf(p[b] * self.freq / sr, 0.0, 0.45);
            level[o] = p[b + 1];
            wave[o] = p[b + 2] as u32;
            fb[o] = p[b + 3];
            depth[o] = p[b + 4];
        }
        let mut mtx = [[0.0f32; 4]; 4];
        for i in 0..4 {
            for j in 0..4 {
                mtx[i][j] = p[20 + i * 4 + j];
            }
        }
        let cut = p[36];
        let res = p[37];
        self.filt.set(sr, cut, res);
        let vel_gain = 0.4 + 0.6 * self.vel;

        for i in 0..frames {
            let a = self.env.next();
            if !self.env.is_active() {
                self.active = false;
                break;
            }
            let mut out = [0.0f32; 4];
            let mut sum = 0.0f32;
            for o in 0..4 {
                let mut m = 0.0f32;
                for j in 0..4 {
                    if j != o {
                        m += mtx[o][j] * self.prev[j];
                    }
                }
                m += fb[o] * self.prev[o];
                let ph = self.phase[o] + m * 4.0;
                let ph = ph - ph.floor();
                let s = waveform(wave[o], ph, inc[o], &mut self.rng);
                out[o] = s;
                let lvl = level[o] * (1.0 - depth[o] + depth[o] * a);
                sum += s * lvl * mtx[o][o];
                let mut np = self.phase[o] + inc[o];
                if np >= 1.0 {
                    np -= 1.0;
                }
                self.phase[o] = np;
            }
            self.prev = out;
            let y = self.filt.process(sum * vel_gain, 0) * 0.25;
            l[i] += y;
            r[i] += y;
        }
    }
}

/// The Ferrous FM plugin descriptor.
pub struct FmPlugin {
    info: PluginInfo,
}

impl FmPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.fm"),
                name: String::from("Ferrous FM"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Four-operator FM engine with a full 4×4 modulation matrix and ladder-free LP filter.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for FmPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for FmPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FmProcessor::new())
    }
}

/// Live four-operator FM engine with an eight-voice pool.
///
/// Notes arrive through [`FmProcessor::note_on`] / [`FmProcessor::note_off`],
/// or through [`NOTE_TRIGGER_PARAM`] / [`ALL_NOTES_OFF_PARAM`] when the host
/// only speaks the [`Processor`] trait.
pub struct FmProcessor {
    sr: f32,
    values: [f32; N],
    voices: Vec<FmVoice>,
    rr: usize,
}

impl FmProcessor {
    /// Creates a processor with the default patch.
    pub fn new() -> Self {
        let values = default_values(&P);
        let mut voices = Vec::with_capacity(VOICES);
        for _ in 0..VOICES {
            voices.push(FmVoice::new(48_000.0));
        }
        Self {
            sr: 48_000.0,
            values,
            voices,
            rr: 0,
        }
    }

    /// Starts a note with the given MIDI velocity.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let n = self.voices.len();
        if n == 0 {
            return;
        }
        for i in 0..n {
            if !self.voices[i].active {
                self.voices[i].start(note, velocity);
                self.rr = (i + 1) % n;
                return;
            }
        }
        let i = self.rr % n;
        self.rr = (i + 1) % n;
        self.voices[i].start(note, velocity);
    }

    /// Releases every voice holding `note`.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.note == note {
                v.env.gate_off();
            }
        }
    }

    /// Releases every sounding voice.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.env.gate_off();
        }
    }
}

impl Default for FmProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for FmProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1_000.0);
        for v in self.voices.iter_mut() {
            v.env.set_sample_rate(self.sr);
        }
    }

    fn process(&mut self, mut buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        let sr = if ctx.sample_rate > 0.0 {
            ctx.sample_rate
        } else {
            self.sr
        };
        buffer.clear();
        let (a, d, s, r) = (
            self.values[38],
            self.values[39],
            self.values[40],
            self.values[41],
        );
        for v in self.voices.iter_mut() {
            v.env.set(a, d, s, r);
        }
        for v in self.voices.iter_mut() {
            if v.active {
                v.render(buffer.left, buffer.right, &self.values, sr);
            }
        }
        for i in 0..frames {
            buffer.left[i] = sanitize_sample(buffer.left[i], 4.0);
            buffer.right[i] = sanitize_sample(buffer.right[i], 4.0);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id < N as u32 {
            self.values[id as usize] = value;
        } else if id == NOTE_TRIGGER_PARAM {
            let (n, v) = crate::triple_osc::decode_trigger(value);
            self.note_on(n, v);
        } else if id == ALL_NOTES_OFF_PARAM {
            self.all_notes_off();
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if id < N as u32 {
            self.values[id as usize]
        } else {
            0.0
        }
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            v.env.reset();
            v.filt.reset();
            v.active = false;
            v.prev = [0.0; 4];
        }
    }

    fn tail_seconds(&self) -> f32 {
        self.values[41] + 0.1
    }

    fn save_state(&self) -> Vec<u8> {
        pack_values(&self.values)
    }

    fn load_state(&mut self, data: &[u8]) {
        for (i, v) in unpack_values(data, N) {
            self.set_param(i as u32, v);
        }
    }
}
