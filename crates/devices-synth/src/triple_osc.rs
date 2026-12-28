//! `studio.ferrous.triple_osc` — three-oscillator subtractive synthesiser.
//!
//! Three independent oscillators (each with up to eight unison voices and
//! per-voice stereo spread) feed a resonant multimode filter and an amp
//! envelope. Up to 32 voices are kept in a fixed pool; stealing uses a short
//! 64-sample fade so the outgoing note never clicks.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 36;

const P: [ParamDef; N] = [
    (0, "Osc 1 Wave", "", 0.0, 4.0, 2.0, F_AUTO | F_STEP, 5),
    (
        1,
        "Osc 1 Coarse",
        "st",
        -48.0,
        48.0,
        0.0,
        F_AUTO | F_STEP | F_BIPOLAR,
        97,
    ),
    (
        2,
        "Osc 1 Fine",
        "ct",
        -100.0,
        100.0,
        0.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (3, "Osc 1 Level", "", 0.0, 1.0, 0.7, F_AUTO | F_SMOOTH, 0),
    (4, "Osc 1 Unison", "", 1.0, 8.0, 1.0, F_AUTO | F_STEP, 8),
    (5, "Osc 1 Detune", "", 0.0, 1.0, 0.3, F_AUTO | F_SMOOTH, 0),
    (6, "Osc 1 Spread", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (7, "Osc 2 Wave", "", 0.0, 4.0, 1.0, F_AUTO | F_STEP, 5),
    (
        8,
        "Osc 2 Coarse",
        "st",
        -48.0,
        48.0,
        -12.0,
        F_AUTO | F_STEP | F_BIPOLAR,
        97,
    ),
    (
        9,
        "Osc 2 Fine",
        "ct",
        -100.0,
        100.0,
        7.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (10, "Osc 2 Level", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (11, "Osc 2 Unison", "", 1.0, 8.0, 2.0, F_AUTO | F_STEP, 8),
    (12, "Osc 2 Detune", "", 0.0, 1.0, 0.25, F_AUTO | F_SMOOTH, 0),
    (13, "Osc 2 Spread", "", 0.0, 1.0, 0.6, F_AUTO | F_SMOOTH, 0),
    (14, "Osc 3 Wave", "", 0.0, 4.0, 3.0, F_AUTO | F_STEP, 5),
    (
        15,
        "Osc 3 Coarse",
        "st",
        -48.0,
        48.0,
        0.0,
        F_AUTO | F_STEP | F_BIPOLAR,
        97,
    ),
    (
        16,
        "Osc 3 Fine",
        "ct",
        -100.0,
        100.0,
        -5.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (17, "Osc 3 Level", "", 0.0, 1.0, 0.4, F_AUTO | F_SMOOTH, 0),
    (18, "Osc 3 Unison", "", 1.0, 8.0, 1.0, F_AUTO | F_STEP, 8),
    (19, "Osc 3 Detune", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    (20, "Osc 3 Spread", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (
        21,
        "Amp Attack",
        "s",
        0.001,
        10.0,
        0.005,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        22,
        "Amp Decay",
        "s",
        0.001,
        10.0,
        0.3,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (23, "Amp Sustain", "", 0.0, 1.0, 0.75, F_AUTO | F_SMOOTH, 0),
    (
        24,
        "Amp Release",
        "s",
        0.001,
        20.0,
        0.35,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (25, "Filter Type", "", 0.0, 3.0, 0.0, F_AUTO | F_STEP, 4),
    (
        26,
        "Cutoff",
        "Hz",
        20.0,
        20_000.0,
        2_000.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (27, "Resonance", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    (
        28,
        "Filter Env",
        "",
        -1.0,
        1.0,
        0.3,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (
        29,
        "Filter Attack",
        "s",
        0.001,
        10.0,
        0.01,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        30,
        "Filter Decay",
        "s",
        0.001,
        10.0,
        0.4,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        31,
        "Filter Sustain",
        "",
        0.0,
        1.0,
        0.4,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (
        32,
        "Filter Release",
        "s",
        0.001,
        20.0,
        0.3,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (33, "Glide", "ms", 0.0, 500.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (34, "Velocity", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (35, "Polyphony", "", 1.0, 32.0, 16.0, F_AUTO | F_STEP, 32),
];

/// Parameter id used as a note trigger when the host has no event queue.
///
/// The value encodes `note + velocity * 0.001`; see [`TripleOscProcessor::note_on`].
pub const NOTE_TRIGGER_PARAM: u32 = 100;
/// Parameter id that releases every sounding note.
pub const ALL_NOTES_OFF_PARAM: u32 = 101;

/// Decodes the packed trigger value into `(note, velocity)`.
pub(crate) fn decode_trigger(value: f32) -> (u8, u8) {
    let v = clampf(value, 0.0, 127.999);
    let note = v.floor();
    let vel = ((v - note) * 1000.0).round();
    (note as u8, clampf(vel, 1.0, 127.0) as u8)
}

/// Oscillator phase slots per voice (`3 oscillators × 8 unison`).
const PHASES: usize = 24;

/// One polyphonic voice of the Triple Osc.
#[derive(Clone)]
pub(crate) struct TripleVoice {
    active: bool,
    dying: bool,
    kill: f32,
    pending: Option<(u8, u8)>,
    note: u8,
    vel: f32,
    freq: f32,
    target: f32,
    phases: [f32; PHASES],
    amp: Env,
    fenv: Env,
    fl: Svf,
    fr: Svf,
    rng: Rng,
    ctl: u32,
}

impl TripleVoice {
    fn new(sr: f32, seed: u32) -> Self {
        Self {
            active: false,
            dying: false,
            kill: 1.0,
            pending: None,
            note: 60,
            vel: 0.0,
            freq: 440.0,
            target: 440.0,
            phases: [0.0; PHASES],
            amp: Env::new(sr),
            fenv: Env::new(sr),
            fl: Svf::new(),
            fr: Svf::new(),
            rng: Rng::new(seed),
            ctl: 0,
        }
    }

    fn start(&mut self, note: u8, vel: u8, glide: bool) {
        self.note = note;
        self.vel = (vel as f32 / 127.0).clamp(0.0, 1.0);
        self.target = note_to_hz(note as f32);
        if !glide || self.freq <= 0.0 || !self.freq.is_finite() {
            self.freq = self.target;
        }
        for p in self.phases.iter_mut() {
            *p = 0.0;
        }
        self.amp.gate_on();
        self.fenv.gate_on();
        self.fl.reset();
        self.fr.reset();
        self.active = true;
        self.dying = false;
        self.kill = 1.0;
        self.pending = None;
        self.ctl = 0;
    }

    fn render(&mut self, l: &mut [f32], r: &mut [f32], p: &[f32], sr: f32) {
        let frames = l.len().min(r.len());
        let glide_ms = p[33];
        let gcoef = if glide_ms <= 0.01 {
            1.0
        } else {
            1.0 - (-1.0 / (glide_ms * 0.001 * sr)).exp()
        };

        let mut inc = [[0.0f32; 8]; 3];
        let mut gl = [[0.0f32; 8]; 3];
        let mut gr = [[0.0f32; 8]; 3];
        let mut count = [0usize; 3];
        let mut level = [0.0f32; 3];
        let mut wave = [0u32; 3];

        for o in 0..3 {
            let b = o * 7;
            wave[o] = p[b] as u32;
            let semis = p[b + 1] + p[b + 2] * 0.01;
            level[o] = p[b + 3];
            let n = (p[b + 4].round() as usize).clamp(1, 8);
            let det = p[b + 5] * 50.0;
            let spread = p[b + 6];
            count[o] = n;
            for u in 0..n {
                let pos = if n > 1 {
                    u as f32 / (n - 1) as f32
                } else {
                    0.5
                };
                let off = (pos * 2.0 - 1.0) * det;
                let f = self.freq * cents_ratio(semis * 100.0 + off);
                inc[o][u] = clampf(f / sr, 0.0, 0.45);
                let pan = (pos * 2.0 - 1.0) * spread;
                let norm = 1.0 / (n as f32).sqrt();
                gl[o][u] = ((1.0 - pan) * 0.5).sqrt() * norm;
                gr[o][u] = ((1.0 + pan) * 0.5).sqrt() * norm;
            }
        }

        let mode = p[25] as u8;
        let base_cut = p[26];
        let res = p[27];
        let env_amt = p[28];
        let vel_amt = p[34];
        let vel_gain = 1.0 - vel_amt + vel_amt * self.vel;

        for i in 0..frames {
            if self.dying {
                self.kill -= 1.0 / 64.0;
                if self.kill <= 0.0 {
                    if let Some((n, v)) = self.pending.take() {
                        self.start(n, v, glide_ms > 0.01);
                    } else {
                        self.dying = false;
                        self.kill = 0.0;
                    }
                }
            }
            let kill = clampf(self.kill, 0.0, 1.0);
            self.freq += (self.target - self.freq) * gcoef;

            let a = self.amp.next();
            let fe = self.fenv.next();
            if !self.amp.is_active() && !self.dying {
                self.active = false;
                break;
            }

            let mut sl = 0.0f32;
            let mut sr_s = 0.0f32;
            for o in 0..3 {
                let n = count[o];
                if n == 0 || level[o] <= 0.0 {
                    continue;
                }
                for u in 0..n {
                    let idx = o * 8 + u;
                    let ph = self.phases[idx];
                    let s = waveform(wave[o], ph, inc[o][u], &mut self.rng);
                    let mut np = ph + inc[o][u];
                    if np >= 1.0 {
                        np -= 1.0;
                    }
                    self.phases[idx] = np;
                    let g = s * level[o];
                    sl += g * gl[o][u];
                    sr_s += g * gr[o][u];
                }
            }

            if self.ctl & 15 == 0 {
                let cut = base_cut * (env_amt * 4.0 * fe).exp2();
                self.fl.set(sr, cut, res);
                self.fr.set(sr, cut, res);
            }
            self.ctl = self.ctl.wrapping_add(1);

            let out_l = self.fl.process(sl, mode) * a * vel_gain * kill * 0.33;
            let out_r = self.fr.process(sr_s, mode) * a * vel_gain * kill * 0.33;
            l[i] += out_l;
            r[i] += out_r;
        }
    }
}

/// The Triple Osc plugin descriptor.
pub struct TripleOscPlugin {
    info: PluginInfo,
}

impl TripleOscPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.triple_osc"),
                name: String::from("Triple Osc"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Three oscillators with unison, spread, multimode filter and dual ADSR.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for TripleOscPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for TripleOscPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(TripleOscProcessor::new())
    }
}

/// Live Triple Osc voice engine.
///
/// The engine drives notes through [`TripleOscProcessor::note_on`] /
/// [`TripleOscProcessor::note_off`]. Because [`Processor`] carries no event
/// queue, the same two actions are reachable through the trait as
/// [`NOTE_TRIGGER_PARAM`] and [`ALL_NOTES_OFF_PARAM`]; the host encodes
/// `note + velocity * 0.001` into the value. A downcast-free host can hold the
/// concrete type returned by [`TripleOscPlugin::create`] through its own
/// factory table and call the inherent methods directly.
pub struct TripleOscProcessor {
    sr: f32,
    values: [f32; N],
    voices: Vec<TripleVoice>,
    rr: usize,
}

impl TripleOscProcessor {
    /// Creates a processor with the default patch.
    pub fn new() -> Self {
        let values = default_values(&P);
        let mut voices = Vec::with_capacity(32);
        for i in 0..values[35] as usize {
            voices.push(TripleVoice::new(
                48_000.0,
                0x1234_5678u32.wrapping_add((i as u32).wrapping_mul(2_654_435_761)),
            ));
        }
        Self {
            sr: 48_000.0,
            values,
            voices,
            rr: 0,
        }
    }

    /// Starts a note with the given MIDI velocity (`1..127`).
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let glide = self.values[33] > 0.01;
        let n = self.voices.len();
        if n == 0 {
            return;
        }
        for i in 0..n {
            if !self.voices[i].active && !self.voices[i].dying {
                self.voices[i].start(note, velocity, false);
                self.rr = (i + 1) % n;
                return;
            }
        }
        let i = self.rr % n;
        self.rr = (i + 1) % n;
        self.voices[i].dying = true;
        self.voices[i].pending = Some((note, velocity));
        self.voices[i].kill = 1.0;
        let _ = glide;
    }

    /// Releases every voice holding `note`.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.note == note {
                v.amp.gate_off();
                v.fenv.gate_off();
            }
        }
    }

    /// Releases every sounding voice.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.amp.gate_off();
            v.fenv.gate_off();
        }
    }

    fn set_polyphony(&mut self, n: usize) {
        let n = n.clamp(1, 32);
        let mut seed = self.voices.len() as u32 + 17;
        self.voices.resize_with(n, || {
            seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            TripleVoice::new(self.sr, seed)
        });
        if self.rr >= n {
            self.rr = 0;
        }
    }
}

impl Default for TripleOscProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for TripleOscProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1_000.0);
        for v in self.voices.iter_mut() {
            v.amp.set_sample_rate(self.sr);
            v.fenv.set_sample_rate(self.sr);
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
            self.values[21],
            self.values[22],
            self.values[23],
            self.values[24],
        );
        let (fa, fd, fs, fr) = (
            self.values[29],
            self.values[30],
            self.values[31],
            self.values[32],
        );
        for v in self.voices.iter_mut() {
            v.amp.set(a, d, s, r);
            v.fenv.set(fa, fd, fs, fr);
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
            let idx = id as usize;
            self.values[idx] = value;
            if idx == 35 {
                let n = value.round() as usize;
                self.set_polyphony(n);
            }
        } else if id == NOTE_TRIGGER_PARAM {
            let (n, v) = decode_trigger(value);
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
            v.amp.reset();
            v.fenv.reset();
            v.fl.reset();
            v.fr.reset();
            v.active = false;
            v.dying = false;
            v.kill = 1.0;
            v.pending = None;
        }
    }

    fn tail_seconds(&self) -> f32 {
        self.values[24] + 0.1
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
