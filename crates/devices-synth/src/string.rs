//! `studio.ferrous.string` — Karplus-Strong plucked string.
//!
//! A noise or impulse burst excites a delay line tuned to the note. The loop
//! carries a one-pole damping filter and a first-order allpass for fractional
//! delay, so tuning stays accurate across the keyboard. Maximum delay is
//! `sample_rate / 20 Hz`, i.e. about 2400 samples at 48 kHz.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 8;

const P: [ParamDef; N] = [
    (0, "Brightness", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (1, "Decay", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (2, "Pick Position", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    (3, "Excitation", "", 0.0, 1.0, 0.0, F_AUTO | F_STEP, 2),
    (
        4,
        "Amp Attack",
        "s",
        0.001,
        10.0,
        0.001,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        5,
        "Amp Decay",
        "s",
        0.001,
        10.0,
        0.5,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (6, "Amp Sustain", "", 0.0, 1.0, 0.6, F_AUTO | F_SMOOTH, 0),
    (
        7,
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
/// Lowest supported pitch in Hz.
const MIN_HZ: f32 = 20.0;

#[derive(Clone)]
struct StringVoice {
    active: bool,
    note: u8,
    vel: f32,
    line: Vec<f32>,
    write: usize,
    len: usize,
    delay: f32,
    ap_x1: f32,
    ap_y1: f32,
    last: f32,
    env: Env,
    rng: Rng,
}

impl StringVoice {
    fn new(sr: f32, seed: u32) -> Self {
        let max = (sr / MIN_HZ) as usize + 8;
        Self {
            active: false,
            note: 60,
            vel: 0.0,
            line: vec![0.0; max],
            write: 0,
            len: 2,
            delay: 2.0,
            ap_x1: 0.0,
            ap_y1: 0.0,
            last: 0.0,
            env: Env::new(sr),
            rng: Rng::new(seed),
        }
    }

    fn ensure_capacity(&mut self, sr: f32) {
        let max = (sr / MIN_HZ) as usize + 8;
        if self.line.len() < max {
            self.line.resize(max, 0.0);
        }
    }

    fn start(&mut self, note: u8, vel: u8, sr: f32, pick: f32, impulse: bool) {
        let f = note_to_hz(note as f32).max(MIN_HZ);
        let d = clampf(sr / f, 2.0, (self.line.len() - 3) as f32);
        let len = (d.floor() as usize).max(2);
        self.note = note;
        self.vel = (vel as f32 / 127.0).clamp(0.0, 1.0);
        self.len = len;
        self.delay = d;
        self.write = 0;
        self.ap_x1 = 0.0;
        self.ap_y1 = 0.0;
        self.last = 0.0;
        let pick_idx = (clampf(pick, 0.0, 1.0) * len as f32) as usize % len;
        for i in 0..len {
            let v = if impulse {
                if i == pick_idx {
                    1.0
                } else {
                    0.0
                }
            } else {
                let t = i as f32 / len as f32;
                let shape = if (i as f32) < pick_idx as f32 {
                    1.0
                } else {
                    0.75
                };
                self.rng.bipolar() * shape * (1.0 - 0.3 * t)
            };
            self.line[i] = v;
        }
        for i in len..self.line.len() {
            self.line[i] = 0.0;
        }
        self.env.gate_on();
        self.active = true;
    }

    fn render(&mut self, l: &mut [f32], r: &mut [f32], p: &[f32], sr: f32) {
        let frames = l.len().min(r.len());
        if self.len < 2 || self.len >= self.line.len() {
            self.active = false;
            return;
        }
        let brightness = clampf(p[0], 0.0, 1.0);
        let decay_s = 0.05 * 160.0f32.powf(clampf(p[1], 0.0, 1.0));
        let feedback = (-1.0 / (decay_s * sr).max(1.0)).exp();
        let int_d = self.len;
        let frac = clampf(self.delay - int_d as f32, 0.0, 0.99);
        let ap_a = (1.0 - frac) / (1.0 + frac);
        let gain = 0.45 * (0.3 + 0.7 * self.vel);
        let len = self.len;

        for i in 0..frames {
            let a = self.env.next();
            if !self.env.is_active() {
                self.active = false;
                break;
            }
            let read = (self.write + len - int_d) % len;
            let x = self.line[read];
            let y = ap_a * x + self.ap_x1 - ap_a * self.ap_y1;
            self.ap_x1 = x;
            self.ap_y1 = y;
            let avg = 0.5 * (y + self.last);
            self.last = y;
            let filtered = y * brightness + avg * (1.0 - brightness);
            self.line[self.write] = sanitize_sample(filtered * feedback, 8.0);
            self.write += 1;
            if self.write >= len {
                self.write = 0;
            }
            let out = y * a * gain;
            l[i] += out;
            r[i] += out;
        }
    }
}

/// The String plugin descriptor.
pub struct StringPlugin {
    info: PluginInfo,
}

impl StringPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.string"),
                name: String::from("String"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Karplus-Strong plucked string with allpass fractional delay, damping and pick position.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for StringPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for StringPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(StringProcessor::new())
    }
}

/// Live Karplus-Strong engine with an eight-voice pool.
///
/// Notes arrive through [`StringProcessor::note_on`] / [`StringProcessor::note_off`]
/// or through [`NOTE_TRIGGER_PARAM`] / [`ALL_NOTES_OFF_PARAM`] on the trait path.
pub struct StringProcessor {
    sr: f32,
    values: [f32; N],
    voices: Vec<StringVoice>,
    rr: usize,
}

impl StringProcessor {
    /// Creates a processor with the default patch.
    pub fn new() -> Self {
        let values = default_values(&P);
        let mut voices = Vec::with_capacity(VOICES);
        for i in 0..VOICES {
            voices.push(StringVoice::new(48_000.0, 0x5712_0001 + i as u32 * 6151));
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
        let mut target = n;
        for i in 0..n {
            if !self.voices[i].active {
                target = i;
                break;
            }
        }
        if target == n {
            target = self.rr % n;
        }
        self.rr = (target + 1) % n;
        let (pk, ex) = (self.values[2], self.values[3]);
        self.voices[target].ensure_capacity(self.sr);
        self.voices[target].start(note, velocity, self.sr, pk, ex >= 0.5);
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

impl Default for StringProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for StringProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1_000.0);
        for v in self.voices.iter_mut() {
            v.env.set_sample_rate(self.sr);
            v.ensure_capacity(self.sr);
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
            self.values[4],
            self.values[5],
            self.values[6],
            self.values[7],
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
            v.active = false;
            v.line.fill(0.0);
            v.ap_x1 = 0.0;
            v.ap_y1 = 0.0;
            v.last = 0.0;
        }
    }

    fn tail_seconds(&self) -> f32 {
        0.05 * 160.0f32.powf(self.values[1]) + self.values[7]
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
