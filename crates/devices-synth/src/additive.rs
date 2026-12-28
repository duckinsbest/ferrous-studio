//! `studio.ferrous.additive` — 64-partial additive synthesiser.
//!
//! A single-cycle wavetable (2048 samples) is rebuilt from the 64 partial
//! amplitudes whenever a shaping parameter changes, at most once per block and
//! only for voices that are sounding. Playback is a linearly interpolated
//! table read, so the inner loop stays a handful of arithmetic ops.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 9;

const P: [ParamDef; N] = [
    (
        0,
        "Tilt",
        "",
        -1.0,
        1.0,
        0.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (1, "Odd / Even", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (2, "Phase Random", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (3, "Inharmonicity", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (4, "Formant Shift", "", 0.0, 1.0, 0.35, F_AUTO | F_SMOOTH, 0),
    (
        5,
        "Amp Attack",
        "s",
        0.001,
        10.0,
        0.005,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        6,
        "Amp Decay",
        "s",
        0.001,
        10.0,
        0.3,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (7, "Amp Sustain", "", 0.0, 1.0, 0.8, F_AUTO | F_SMOOTH, 0),
    (
        8,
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
/// Wavetable length in samples.
const TABLE: usize = 2048;
/// Number of partials summed into each table.
const PARTIALS: usize = 64;

/// Rebuilds one wavetable from the shaping parameters and the voice frequency.
fn build_table(
    table: &mut [f32],
    f0: f32,
    tilt: f32,
    odd_even: f32,
    phase_rand: f32,
    inharm: f32,
    formant: f32,
    rng: &mut Rng,
) {
    let n = table.len();
    if n == 0 {
        return;
    }
    table.fill(0.0);
    let slope = 1.0 - clampf(tilt, -1.0, 1.0) * 1.5;
    let fmul = 0.25 + clampf(formant, 0.0, 1.0) * 3.75;
    let centers = [500.0 * fmul, 1500.0 * fmul, 2500.0 * fmul];
    let widths = [1.1f32, 0.9, 0.8];
    let oe = clampf(odd_even, 0.0, 1.0);
    let pr = clampf(phase_rand, 0.0, 1.0);
    let ih = clampf(inharm, 0.0, 1.0);
    let f0 = f0.max(1.0);
    let inv_n = 1.0 / n as f32;

    for k in 1..=PARTIALS {
        let kf = k as f32;
        let mut amp = kf.powf(-slope);
        if !amp.is_finite() {
            amp = 0.0;
        }
        amp = amp.min(8.0);
        amp *= if k % 2 == 1 {
            1.0 - oe * 0.95
        } else {
            0.05 + oe * 0.95
        };
        let fk = (kf * f0 * (1.0 + ih * 0.02 * kf)).max(1.0);
        let mut fg = 0.0f32;
        for c in 0..3 {
            let d = (fk.ln() - centers[c].max(1.0).ln()) / widths[c];
            fg += (-d * d).exp();
        }
        amp *= 0.25 + fg * 0.75;
        let phase = rng.unipolar() * pr * core::f32::consts::TAU;
        let step = core::f32::consts::TAU * kf * inv_n;
        for (i, slot) in table.iter_mut().enumerate() {
            *slot += amp * (step * i as f32 + phase).sin();
        }
    }

    let mut peak = 0.0f32;
    for &s in table.iter() {
        let a = s.abs();
        if a > peak {
            peak = a;
        }
    }
    if peak > 1e-6 {
        let g = 1.0 / peak;
        for s in table.iter_mut() {
            *s *= g;
        }
    }
}

#[derive(Clone)]
struct AddVoice {
    active: bool,
    note: u8,
    vel: f32,
    freq: f32,
    phase: f32,
    table: Vec<f32>,
    env: Env,
    rng: Rng,
}

impl AddVoice {
    fn new(sr: f32, seed: u32) -> Self {
        Self {
            active: false,
            note: 60,
            vel: 0.0,
            freq: 440.0,
            phase: 0.0,
            table: vec![0.0; TABLE],
            env: Env::new(sr),
            rng: Rng::new(seed),
        }
    }

    fn start(&mut self, note: u8, vel: u8) {
        self.note = note;
        self.vel = (vel as f32 / 127.0).clamp(0.0, 1.0);
        self.freq = note_to_hz(note as f32);
        self.phase = 0.0;
        self.env.gate_on();
        self.active = true;
    }

    fn render(&mut self, l: &mut [f32], r: &mut [f32], sr: f32) {
        let frames = l.len().min(r.len());
        let inc = clampf(self.freq / sr, 0.0, 0.45);
        let gain = 0.35 * (0.4 + 0.6 * self.vel);
        let tbl = &self.table;
        for i in 0..frames {
            let a = self.env.next();
            if !self.env.is_active() {
                self.active = false;
                break;
            }
            let pos = self.phase * (TABLE - 1) as f32;
            let i0 = pos as usize;
            let frac = pos - i0 as f32;
            let s0 = tbl[i0];
            let s1 = tbl[if i0 + 1 >= TABLE { 0 } else { i0 + 1 }];
            let s = s0 + (s1 - s0) * frac;
            self.phase += inc;
            if self.phase >= 1.0 {
                self.phase -= 1.0;
            }
            let y = s * a * gain;
            l[i] += y;
            r[i] += y;
        }
    }
}

/// The Additive plugin descriptor.
pub struct AdditivePlugin {
    info: PluginInfo,
}

impl AdditivePlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.additive"),
                name: String::from("Additive"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "64-partial additive engine with tilt, odd/even balance, inharmonicity and a three-peak formant bank.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for AdditivePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for AdditivePlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(AdditiveProcessor::new())
    }
}

/// Live additive engine with an eight-voice pool.
///
/// Wavetables are rebuilt lazily: any parameter write sets a dirty flag, and
/// the next block rebuilds the table once per sounding voice, never per sample.
pub struct AdditiveProcessor {
    sr: f32,
    values: [f32; N],
    voices: Vec<AddVoice>,
    rr: usize,
    dirty: bool,
}

impl AdditiveProcessor {
    /// Creates a processor with the default patch.
    pub fn new() -> Self {
        let values = default_values(&P);
        let mut voices = Vec::with_capacity(VOICES);
        for i in 0..VOICES {
            voices.push(AddVoice::new(48_000.0, 0xADD1_0001 + i as u32 * 7919));
        }
        Self {
            sr: 48_000.0,
            values,
            voices,
            rr: 0,
            dirty: true,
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
        self.voices[target].start(note, velocity);
        self.dirty = true;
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

    fn rebuild(&mut self) {
        let tilt = self.values[0];
        let oe = self.values[1];
        let pr = self.values[2];
        let ih = self.values[3];
        let form = self.values[4];
        for v in self.voices.iter_mut() {
            if v.active {
                build_table(&mut v.table, v.freq, tilt, oe, pr, ih, form, &mut v.rng);
            }
        }
    }
}

impl Default for AdditiveProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for AdditiveProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1_000.0);
        for v in self.voices.iter_mut() {
            v.env.set_sample_rate(self.sr);
        }
        self.dirty = true;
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
            self.values[5],
            self.values[6],
            self.values[7],
            self.values[8],
        );
        for v in self.voices.iter_mut() {
            v.env.set(a, d, s, r);
        }
        if self.dirty {
            self.rebuild();
            self.dirty = false;
        }
        for v in self.voices.iter_mut() {
            if v.active {
                v.render(buffer.left, buffer.right, sr);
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
            if id <= 4 {
                self.dirty = true;
            }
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
            v.phase = 0.0;
        }
    }

    fn tail_seconds(&self) -> f32 {
        self.values[8] + 0.1
    }

    fn save_state(&self) -> Vec<u8> {
        pack_values(&self.values)
    }

    fn load_state(&mut self, data: &[u8]) {
        for (i, v) in unpack_values(data, N) {
            self.set_param(i as u32, v);
        }
        self.dirty = true;
    }
}
