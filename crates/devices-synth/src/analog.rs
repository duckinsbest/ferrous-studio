//! `studio.ferrous.analog` — two-oscillator subtractive workhorse.
//!
//! PolyBLEP saw/square oscillators, a square sub an octave down, a saturating
//! four-pole ladder low-pass that self-oscillates at full resonance, filter and
//! amp envelopes, a routable LFO and portamento. Runs polyphonic (8 voices) or
//! monophonic with last-note priority.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 24;

const P: [ParamDef; N] = [
    (0, "Osc 1 Wave", "", 0.0, 1.0, 0.0, F_AUTO | F_STEP, 2),
    (
        1,
        "Osc 1 Detune",
        "ct",
        -50.0,
        50.0,
        0.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (2, "Osc 2 Wave", "", 0.0, 1.0, 0.0, F_AUTO | F_STEP, 2),
    (
        3,
        "Osc 2 Detune",
        "ct",
        -50.0,
        50.0,
        7.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (4, "Osc Mix", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (5, "Sub Level", "", 0.0, 1.0, 0.25, F_AUTO | F_SMOOTH, 0),
    (
        6,
        "Cutoff",
        "Hz",
        20.0,
        20_000.0,
        1_200.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (7, "Resonance", "", 0.0, 1.0, 0.25, F_AUTO | F_SMOOTH, 0),
    (8, "Drive", "", 0.0, 1.0, 0.3, F_AUTO | F_SMOOTH, 0),
    (
        9,
        "Filter Env",
        "",
        -1.0,
        1.0,
        0.5,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (
        10,
        "Filter Attack",
        "s",
        0.001,
        10.0,
        0.005,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        11,
        "Filter Decay",
        "s",
        0.001,
        10.0,
        0.35,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        12,
        "Filter Sustain",
        "",
        0.0,
        1.0,
        0.3,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (
        13,
        "Filter Release",
        "s",
        0.001,
        20.0,
        0.3,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        14,
        "Amp Attack",
        "s",
        0.001,
        10.0,
        0.005,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        15,
        "Amp Decay",
        "s",
        0.001,
        10.0,
        0.25,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (16, "Amp Sustain", "", 0.0, 1.0, 0.8, F_AUTO | F_SMOOTH, 0),
    (
        17,
        "Amp Release",
        "s",
        0.001,
        20.0,
        0.3,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        18,
        "LFO Rate",
        "Hz",
        0.05,
        20.0,
        5.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (19, "LFO Wave", "", 0.0, 3.0, 0.0, F_AUTO | F_STEP, 4),
    (20, "LFO Target", "", 0.0, 2.0, 1.0, F_AUTO | F_STEP, 3),
    (21, "LFO Depth", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (22, "Glide", "ms", 0.0, 500.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (23, "Poly Mode", "", 0.0, 1.0, 1.0, F_AUTO | F_STEP, 2),
];

/// Parameter id used as a note trigger when the host has no event queue.
pub const NOTE_TRIGGER_PARAM: u32 = 100;
/// Parameter id that releases every sounding note.
pub const ALL_NOTES_OFF_PARAM: u32 = 101;

const VOICES: usize = 8;

#[derive(Clone)]
struct AnalogVoice {
    active: bool,
    note: u8,
    vel: f32,
    freq: f32,
    target: f32,
    ph1: f32,
    ph2: f32,
    ph_sub: f32,
    filt: Ladder,
    amp: Env,
    fenv: Env,
    ctl: u32,
}

impl AnalogVoice {
    fn new(sr: f32) -> Self {
        Self {
            active: false,
            note: 60,
            vel: 0.0,
            freq: 440.0,
            target: 440.0,
            ph1: 0.0,
            ph2: 0.0,
            ph_sub: 0.0,
            filt: Ladder::new(),
            amp: Env::new(sr),
            fenv: Env::new(sr),
            ctl: 0,
        }
    }

    fn start(&mut self, note: u8, vel: u8, glide: bool) {
        self.note = note;
        self.vel = (vel as f32 / 127.0).clamp(0.0, 1.0);
        self.target = note_to_hz(note as f32);
        if !glide || !self.freq.is_finite() || self.freq <= 0.0 {
            self.freq = self.target;
        }
        self.amp.gate_on();
        self.fenv.gate_on();
        self.filt.reset();
        self.active = true;
        self.ctl = 0;
    }

    fn render(&mut self, l: &mut [f32], r: &mut [f32], p: &[f32], lfo: &[f32], sr: f32) {
        let frames = l.len().min(r.len()).min(lfo.len());
        if frames == 0 {
            return;
        }
        let glide_ms = p[22];
        let gcoef = if glide_ms <= 0.01 {
            1.0
        } else {
            1.0 - (-1.0 / (glide_ms * 0.001 * sr)).exp()
        };
        let w1 = p[0] as u32;
        let w2 = p[2] as u32;
        let mix = clampf(p[4], 0.0, 1.0);
        let sub_lvl = clampf(p[5], 0.0, 1.0);
        let res = p[7];
        let drive = p[8];
        let env_amt = p[9];
        let lfo_target = p[20] as u32;
        let lfo_depth = clampf(p[21], 0.0, 1.0);
        let base_cut = p[6];
        let vel_gain = 0.5 + 0.5 * self.vel;

        for i in 0..frames {
            let a = self.amp.next();
            let fe = self.fenv.next();
            if !self.amp.is_active() {
                self.active = false;
                break;
            }
            self.freq += (self.target - self.freq) * gcoef;
            let lf = lfo[i];

            let pitch_mul = if lfo_target == 0 {
                (lf * lfo_depth * 2.0 / 12.0).exp2()
            } else {
                1.0
            };
            let f1 = self.freq * pitch_mul * cents_ratio(p[1]);
            let f2 = self.freq * pitch_mul * cents_ratio(p[3]);
            let inc1 = clampf(f1 / sr, 0.0, 0.45);
            let inc2 = clampf(f2 / sr, 0.0, 0.45);

            let s1 = if w1 == 0 {
                saw(self.ph1, inc1)
            } else {
                square(self.ph1, inc1)
            };
            let s2 = if w2 == 0 {
                saw(self.ph2, inc2)
            } else {
                square(self.ph2, inc2)
            };
            let sub_inc = inc1 * 0.5;
            let sub = square(self.ph_sub, sub_inc);

            self.ph1 += inc1;
            if self.ph1 >= 1.0 {
                self.ph1 -= 1.0;
            }
            self.ph2 += inc2;
            if self.ph2 >= 1.0 {
                self.ph2 -= 1.0;
            }
            self.ph_sub += sub_inc;
            if self.ph_sub >= 1.0 {
                self.ph_sub -= 1.0;
            }

            let osc = s1 * (1.0 - mix) + s2 * mix + sub * sub_lvl;

            if self.ctl & 15 == 0 {
                let mut cut = base_cut * (env_amt * 5.0 * fe).exp2();
                if lfo_target == 1 {
                    cut *= (lf * lfo_depth * 4.0).exp2();
                }
                self.filt.set(sr, cut, res, drive);
            }
            self.ctl = self.ctl.wrapping_add(1);

            let amp_lfo = if lfo_target == 2 {
                1.0 - lfo_depth * 0.5 + lf * lfo_depth * 0.5
            } else {
                1.0
            };
            let y = self.filt.process(osc * 0.5) * a * vel_gain * amp_lfo * 0.35;
            l[i] += y;
            r[i] += y;
        }
    }
}

/// The Analog plugin descriptor.
pub struct AnalogPlugin {
    info: PluginInfo,
}

impl AnalogPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.analog"),
                name: String::from("Analog"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Dual polyBLEP oscillator subtractive synth with sub, driven ladder filter, LFO and glide.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for AnalogPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for AnalogPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(AnalogProcessor::new())
    }
}

/// Live analog engine: eight voices in poly mode, one in mono mode.
///
/// Notes arrive through [`AnalogProcessor::note_on`] / [`AnalogProcessor::note_off`]
/// or through [`NOTE_TRIGGER_PARAM`] / [`ALL_NOTES_OFF_PARAM`] on the trait path.
pub struct AnalogProcessor {
    sr: f32,
    values: [f32; N],
    voices: Vec<AnalogVoice>,
    rr: usize,
    held: [bool; 128],
    lfo_phase: f32,
    lfo_buf: Vec<f32>,
}

impl AnalogProcessor {
    /// Creates a processor with the default patch.
    pub fn new() -> Self {
        let values = default_values(&P);
        let mut voices = Vec::with_capacity(VOICES);
        for _ in 0..VOICES {
            voices.push(AnalogVoice::new(48_000.0));
        }
        Self {
            sr: 48_000.0,
            values,
            voices,
            rr: 0,
            held: [false; 128],
            lfo_phase: 0.0,
            lfo_buf: vec![0.0; 4096],
        }
    }

    /// Starts a note with the given MIDI velocity.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if note < 128 {
            self.held[note as usize] = true;
        }
        let mono = self.values[23] < 0.5;
        let glide = self.values[22] > 0.01;
        if mono {
            self.voices[0].start(note, velocity, glide);
            return;
        }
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
        self.voices[target].start(note, velocity, glide);
    }

    /// Releases every voice holding `note`.
    pub fn note_off(&mut self, note: u8) {
        if note < 128 {
            self.held[note as usize] = false;
        }
        for v in self.voices.iter_mut() {
            if v.active && v.note == note {
                v.amp.gate_off();
                v.fenv.gate_off();
            }
        }
    }

    /// Releases every sounding voice.
    pub fn all_notes_off(&mut self) {
        self.held = [false; 128];
        for v in self.voices.iter_mut() {
            v.amp.gate_off();
            v.fenv.gate_off();
        }
    }
}

impl Default for AnalogProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for AnalogProcessor {
    fn prepare(&mut self, sample_rate: f32, max_block: usize) {
        self.sr = sample_rate.max(1_000.0);
        for v in self.voices.iter_mut() {
            v.amp.set_sample_rate(self.sr);
            v.fenv.set_sample_rate(self.sr);
        }
        if self.lfo_buf.len() < max_block.max(1) {
            self.lfo_buf.resize(max_block.max(1), 0.0);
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
            self.values[14],
            self.values[15],
            self.values[16],
            self.values[17],
        );
        let (fa, fd, fs, fr) = (
            self.values[10],
            self.values[11],
            self.values[12],
            self.values[13],
        );
        for v in self.voices.iter_mut() {
            v.amp.set(a, d, s, r);
            v.fenv.set(fa, fd, fs, fr);
        }

        if self.lfo_buf.len() < frames {
            self.lfo_buf.resize(frames, 0.0);
        }
        let rate = self.values[18];
        let lwave = self.values[19] as u32;
        let linc = clampf(rate / sr, 0.0, 0.45);
        let mut ph = self.lfo_phase;
        for i in 0..frames {
            let v = match lwave {
                0 => (ph * core::f32::consts::TAU).sin(),
                1 => triangle(ph),
                2 => saw(ph, linc),
                _ => square(ph, linc),
            };
            self.lfo_buf[i] = v;
            ph += linc;
            if ph >= 1.0 {
                ph -= 1.0;
            }
        }
        self.lfo_phase = ph;

        let mono = self.values[23] < 0.5;
        let limit = if mono { 1 } else { self.voices.len() };
        for i in 0..limit {
            let v = &mut self.voices[i];
            if v.active {
                v.render(buffer.left, buffer.right, &self.values, &self.lfo_buf, sr);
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
            v.amp.reset();
            v.fenv.reset();
            v.filt.reset();
            v.active = false;
            v.ph1 = 0.0;
            v.ph2 = 0.0;
            v.ph_sub = 0.0;
        }
        self.lfo_phase = 0.0;
        self.held = [false; 128];
    }

    fn tail_seconds(&self) -> f32 {
        self.values[17] + 0.1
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
