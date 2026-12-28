//! `studio.ferrous.kepler_exo` — Kepler Exo, the expanded Kepler.
//!
//! Three VCOs plus a sub-oscillator and a ring modulator, hard sync between
//! oscillator one and two, two independent filters (series or parallel), three
//! envelopes, an LFO, a four-by-six modulation matrix and a four-stage phaser.
//! Sixty-four parameters cover the whole surface.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 64;
/// Unison copies per note.
pub const UNISON: usize = 4;
/// Maximum notes.
pub const MAX_VOICES: usize = 8;

macro_rules! p {
    ($id:expr, $name:expr, $unit:expr, $min:expr, $max:expr, $def:expr, $flags:expr, $steps:expr) => {
        ($id, $name, $unit, $min, $max, $def, $flags, $steps)
    };
}

const P: [ParamDef; N] = [
    p!(0, "Osc 1 Wave", "", 0.0, 3.0, 2.0, F_AUTO | F_STEP, 4),
    p!(1, "Osc 2 Wave", "", 0.0, 3.0, 3.0, F_AUTO | F_STEP, 4),
    p!(2, "Osc 3 Wave", "", 0.0, 3.0, 1.0, F_AUTO | F_STEP, 4),
    p!(3, "Osc 1 Level", "", 0.0, 1.0, 0.7, F_AUTO | F_SMOOTH, 0),
    p!(4, "Osc 2 Level", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    p!(5, "Osc 3 Level", "", 0.0, 1.0, 0.3, F_AUTO | F_SMOOTH, 0),
    p!(6, "Sub Level", "", 0.0, 1.0, 0.25, F_AUTO | F_SMOOTH, 0),
    p!(7, "Ring Level", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(8, "Sync", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(9, "Detune", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    p!(10, "Drift", "", 0.0, 1.0, 0.15, F_AUTO | F_SMOOTH, 0),
    p!(11, "Pulse Width", "", 0.05, 0.95, 0.5, F_AUTO | F_SMOOTH, 0),
    p!(12, "Noise", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(
        13,
        "F1 Cutoff",
        "Hz",
        30.0,
        18000.0,
        1800.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(14, "F1 Res", "", 0.0, 1.0, 0.3, F_AUTO | F_SMOOTH, 0),
    p!(15, "F1 Env", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    p!(16, "F1 Keytrack", "", 0.0, 1.0, 0.3, F_AUTO | F_SMOOTH, 0),
    p!(
        17,
        "F2 Cutoff",
        "Hz",
        30.0,
        18000.0,
        4200.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(18, "F2 Res", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    p!(19, "F2 Env", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(20, "F2 Keytrack", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(21, "F1 Mode", "", 0.0, 2.0, 0.0, F_AUTO | F_STEP, 3),
    p!(22, "F2 Mode", "", 0.0, 2.0, 0.0, F_AUTO | F_STEP, 3),
    p!(23, "Filter Routing", "", 0.0, 1.0, 0.0, F_AUTO | F_STEP, 2),
    p!(
        24,
        "Amp Attack",
        "s",
        0.001,
        5.0,
        0.01,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(
        25,
        "Amp Decay",
        "s",
        0.001,
        8.0,
        0.5,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(26, "Amp Sustain", "", 0.0, 1.0, 0.7, F_AUTO | F_SMOOTH, 0),
    p!(
        27,
        "Amp Release",
        "s",
        0.001,
        10.0,
        0.4,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(
        28,
        "Filt Attack",
        "s",
        0.001,
        5.0,
        0.005,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(
        29,
        "Filt Decay",
        "s",
        0.001,
        8.0,
        0.6,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(30, "Filt Sustain", "", 0.0, 1.0, 0.3, F_AUTO | F_SMOOTH, 0),
    p!(
        31,
        "Filt Release",
        "s",
        0.001,
        10.0,
        0.3,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(
        32,
        "Mod Attack",
        "s",
        0.001,
        5.0,
        0.2,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(
        33,
        "Mod Decay",
        "s",
        0.001,
        8.0,
        1.2,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(34, "Mod Sustain", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(
        35,
        "Mod Release",
        "s",
        0.001,
        10.0,
        0.5,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(
        36,
        "Mod Env Amount",
        "",
        -1.0,
        1.0,
        0.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0
    ),
    p!(
        37,
        "LFO Rate",
        "Hz",
        0.05,
        30.0,
        4.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(38, "LFO Depth", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(39, "LFO Shape", "", 0.0, 3.0, 0.0, F_AUTO | F_STEP, 4),
    p!(40, "Mod 1 Source", "", 0.0, 5.0, 1.0, F_AUTO | F_STEP, 6),
    p!(41, "Mod 1 Dest", "", 0.0, 9.0, 4.0, F_AUTO | F_STEP, 10),
    p!(
        42,
        "Mod 1 Amount",
        "",
        -1.0,
        1.0,
        0.25,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0
    ),
    p!(43, "Mod 2 Source", "", 0.0, 5.0, 2.0, F_AUTO | F_STEP, 6),
    p!(44, "Mod 2 Dest", "", 0.0, 9.0, 5.0, F_AUTO | F_STEP, 10),
    p!(
        45,
        "Mod 2 Amount",
        "",
        -1.0,
        1.0,
        0.2,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0
    ),
    p!(46, "Mod 3 Source", "", 0.0, 5.0, 4.0, F_AUTO | F_STEP, 6),
    p!(47, "Mod 3 Dest", "", 0.0, 9.0, 1.0, F_AUTO | F_STEP, 10),
    p!(
        48,
        "Mod 3 Amount",
        "",
        -1.0,
        1.0,
        0.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0
    ),
    p!(49, "Mod 4 Source", "", 0.0, 5.0, 5.0, F_AUTO | F_STEP, 6),
    p!(50, "Mod 4 Dest", "", 0.0, 9.0, 4.0, F_AUTO | F_STEP, 10),
    p!(
        51,
        "Mod 4 Amount",
        "",
        -1.0,
        1.0,
        0.0,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0
    ),
    p!(
        52,
        "Phaser Rate",
        "Hz",
        0.02,
        10.0,
        0.4,
        F_AUTO | F_SMOOTH | F_LOG,
        0
    ),
    p!(53, "Phaser Depth", "", 0.0, 1.0, 0.4, F_AUTO | F_SMOOTH, 0),
    p!(
        54,
        "Phaser Feedback",
        "",
        0.0,
        0.95,
        0.3,
        F_AUTO | F_SMOOTH,
        0
    ),
    p!(55, "Phaser Mix", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(56, "Drive", "", 0.0, 1.0, 0.15, F_AUTO | F_SMOOTH, 0),
    p!(57, "Polyphony", "", 1.0, 8.0, 8.0, F_AUTO | F_STEP, 8),
    p!(58, "Volume", "dB", -60.0, 12.0, -6.0, F_AUTO | F_SMOOTH, 0),
    p!(59, "Glide", "s", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    p!(60, "Unison", "", 1.0, 4.0, 1.0, F_AUTO | F_STEP, 4),
    p!(
        61,
        "Osc 2 Coarse",
        "st",
        -24.0,
        24.0,
        0.0,
        F_AUTO | F_STEP | F_BIPOLAR,
        49
    ),
    p!(
        62,
        "Osc 3 Coarse",
        "st",
        -24.0,
        24.0,
        0.0,
        F_AUTO | F_STEP | F_BIPOLAR,
        49
    ),
    p!(63, "Sub Octave", "", 0.0, 2.0, 1.0, F_AUTO | F_STEP, 3),
];

/// Four first-order allpass stages making the phaser.
#[derive(Clone, Copy, Default)]
struct Phaser {
    z: [f32; 4],
    feedback: f32,
}

impl Phaser {
    fn process(&mut self, x: f32, sr: f32, freq: f32, depth: f32, fb: f32) -> f32 {
        let fc = clampf(freq * (0.4 + 0.6 * depth), 80.0, sr * 0.4);
        let g = (core::f32::consts::PI * fc / sr).tan();
        let a = (g - 1.0) / (g + 1.0);
        let mut s = x + self.feedback * fb;
        for stage in 0..4 {
            let y = a * s + self.z[stage];
            self.z[stage] = s - a * y;
            s = y;
        }
        self.feedback = s.clamp(-4.0, 4.0);
        s
    }
}

#[derive(Clone)]
struct ExoVoice {
    active: bool,
    gate: bool,
    note: u8,
    vel: f32,
    freq: f32,
    target_freq: f32,
    phase: [f32; 3],
    inc: [f32; 3],
    sub_phase: f32,
    drift_phase: [f32; UNISON],
    drift_inc: [f32; UNISON],
    amp_env: Env,
    filt_env: Env,
    mod_env: Env,
    f1: Ladder,
    f2: Svf,
    phaser: Phaser,
    age: u32,
}

impl ExoVoice {
    fn new(sr: f32) -> Self {
        Self {
            active: false,
            gate: false,
            note: 60,
            vel: 0.0,
            freq: 110.0,
            target_freq: 110.0,
            phase: [0.0; 3],
            inc: [0.0; 3],
            sub_phase: 0.0,
            drift_phase: [0.0; UNISON],
            drift_inc: [0.0; UNISON],
            amp_env: Env::new(sr),
            filt_env: Env::new(sr),
            mod_env: Env::new(sr),
            f1: Ladder::new(),
            f2: Svf::new(),
            phaser: Phaser::default(),
            age: 0,
        }
    }
}

/// Kepler Exo plugin descriptor.
pub struct KeplerExoPlugin {
    info: PluginInfo,
}

impl Default for KeplerExoPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl KeplerExoPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.kepler_exo"),
                name: String::from("Kepler Exo"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Three VCOs, sub, ring mod, sync, dual filters, three envelopes, mod matrix and phaser.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for KeplerExoPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(KeplerExoProcessor::new())
    }
}

/// Live Kepler Exo instance.
pub struct KeplerExoProcessor {
    params: [f32; N],
    sr: f32,
    voices: Vec<ExoVoice>,
    lfo_phase: f32,
    phaser_phase: f32,
    rng: Rng,
}

impl Default for KeplerExoProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl KeplerExoProcessor {
    /// Creates an instance at 48 kHz.
    pub fn new() -> Self {
        let mut voices = Vec::with_capacity(MAX_VOICES);
        for _ in 0..MAX_VOICES {
            voices.push(ExoVoice::new(48_000.0));
        }
        Self {
            params: default_values(&P),
            sr: 48_000.0,
            voices,
            lfo_phase: 0.0,
            phaser_phase: 0.0,
            rng: Rng::new(0x4b45_5045),
        }
    }

    fn poly_limit(&self) -> usize {
        (clampf(self.params[57], 1.0, MAX_VOICES as f32).round() as usize).clamp(1, MAX_VOICES)
    }

    fn unison_count(&self) -> usize {
        (clampf(self.params[60], 1.0, UNISON as f32).round() as usize).clamp(1, UNISON)
    }

    fn wave(kind: u32, phase: f32, inc: f32, pw: f32) -> f32 {
        match kind {
            0 => (phase * core::f32::consts::TAU).sin(),
            1 => triangle(phase),
            2 => saw(phase, inc),
            _ => pulse(phase, inc, pw),
        }
    }

    /// Starts a note.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let note = note.clamp(0, 127);
        let limit = self.poly_limit();
        let mut idx = None;
        for (i, v) in self.voices.iter().enumerate().take(limit) {
            if !v.active {
                idx = Some(i);
                break;
            }
        }
        if idx.is_none() {
            let mut oldest = 0usize;
            let mut age = 0u32;
            for (i, v) in self.voices.iter().enumerate().take(limit) {
                if v.age >= age {
                    age = v.age;
                    oldest = i;
                }
            }
            idx = Some(oldest);
        }
        let i = idx.unwrap_or(0);
        let unison = self.unison_count();
        let detune = clampf(self.params[9], 0.0, 1.0) * 30.0;
        let f = note_to_hz(note as f32).max(20.0);
        let c2 = clampf(self.params[61], -24.0, 24.0).round();
        let c3 = clampf(self.params[62], -24.0, 24.0).round();
        let v = &mut self.voices[i];
        v.note = note;
        v.vel = (velocity as f32 / 127.0).clamp(0.0, 1.0);
        v.target_freq = f;
        if !v.active {
            v.freq = f;
        }
        for u in 0..UNISON {
            let spread = if unison > 1 {
                (u as f32 / (unison - 1) as f32 - 0.5) * 2.0
            } else {
                0.0
            };
            let r = (spread * detune / 1200.0).exp2();
            v.phase[0] = (u as f32 * 0.13).fract();
            v.phase[1] = (u as f32 * 0.29).fract();
            v.phase[2] = (u as f32 * 0.47).fract();
            v.inc[0] = (f * r / self.sr).clamp(0.0, 0.45);
            v.inc[1] = (f * r * (c2 / 12.0).exp2() / self.sr).clamp(0.0, 0.45);
            v.inc[2] = (f * r * (c3 / 12.0).exp2() / self.sr).clamp(0.0, 0.45);
            v.drift_phase[u] = (u as f32 * 0.31).fract();
            v.drift_inc[u] = (0.07 + 0.3 * (u as f32 * 0.17).fract()) / self.sr;
        }
        v.sub_phase = 0.0;
        v.f1.reset();
        v.f2.reset();
        v.phaser = Phaser::default();
        update_envs(&self.params, v);
        v.amp_env.gate_on();
        v.filt_env.gate_on();
        v.mod_env.gate_on();
        v.gate = true;
        v.active = true;
        v.age = 0;
    }

    /// Releases a note.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.gate && v.note == note {
                v.gate = false;
                v.amp_env.gate_off();
                v.filt_env.gate_off();
                v.mod_env.gate_off();
            }
        }
    }

    /// Releases every note.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.gate = false;
            v.amp_env.gate_off();
            v.filt_env.gate_off();
            v.mod_env.gate_off();
        }
    }
}

fn update_envs(p: &[f32; N], v: &mut ExoVoice) {
    v.amp_env.set(
        clampf(p[24], 0.001, 5.0),
        clampf(p[25], 0.001, 8.0),
        clampf(p[26], 0.0, 1.0),
        clampf(p[27], 0.001, 10.0),
    );
    v.filt_env.set(
        clampf(p[28], 0.001, 5.0),
        clampf(p[29], 0.001, 8.0),
        clampf(p[30], 0.0, 1.0),
        clampf(p[31], 0.001, 10.0),
    );
    v.mod_env.set(
        clampf(p[32], 0.001, 5.0),
        clampf(p[33], 0.001, 8.0),
        clampf(p[34], 0.0, 1.0),
        clampf(p[35], 0.001, 10.0),
    );
}

fn mod_source(src: f32, lfo: f32, fenv: f32, menv: f32, vel: f32, key: f32) -> f32 {
    match src.round() as u32 {
        1 => lfo,
        2 => fenv,
        3 => menv,
        4 => vel,
        5 => key,
        _ => 0.0,
    }
}

impl Processor for KeplerExoProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1000.0);
        for v in self.voices.iter_mut() {
            v.amp_env.set_sample_rate(self.sr);
            v.filt_env.set_sample_rate(self.sr);
            v.mod_env.set_sample_rate(self.sr);
        }
    }

    fn process(&mut self, mut buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = if ctx.sample_rate > 0.0 {
            ctx.sample_rate
        } else {
            self.sr
        };
        let p = &self.params;
        let unison = self.unison_count();
        let limit = self.poly_limit();
        let pw = clampf(p[11], 0.05, 0.95);
        let drift = clampf(p[10], 0.0, 1.0);
        let sync_amt = clampf(p[8], 0.0, 1.0);
        let lfo_rate = clampf(p[37], 0.05, 30.0);
        let lfo_depth = clampf(p[38], 0.0, 1.0);
        let lfo_shape = clampf(p[39], 0.0, 3.0).round() as u32;
        let f1_cut = clampf(p[13], 30.0, 18000.0);
        let f1_res = clampf(p[14], 0.0, 1.0);
        let f1_env = clampf(p[15], 0.0, 1.0);
        let f1_key = clampf(p[16], 0.0, 1.0);
        let f2_cut = clampf(p[17], 30.0, 18000.0);
        let f2_res = clampf(p[18], 0.0, 1.0);
        let f2_env = clampf(p[19], 0.0, 1.0);
        let f2_key = clampf(p[20], 0.0, 1.0);
        let f1_mode = clampf(p[21], 0.0, 2.0).round() as u8;
        let f2_mode = clampf(p[22], 0.0, 2.0).round() as u8;
        let series = p[23] >= 0.5;
        let drive = clampf(p[56], 0.0, 1.0);
        let vol = 10f32.powf(clampf(p[58], -60.0, 12.0) / 20.0);
        let glide = clampf(p[59], 0.0, 1.0);
        let glide_coef = if glide < 0.0005 {
            1.0
        } else {
            1.0 - (-1.0 / (glide * sr)).exp()
        };
        let ph_rate = clampf(p[52], 0.02, 10.0);
        let ph_depth = clampf(p[53], 0.0, 1.0);
        let ph_fb = clampf(p[54], 0.0, 0.95);
        let ph_mix = clampf(p[55], 0.0, 1.0);
        let sub_oct = clampf(p[63], 0.0, 2.0).round() as u32;
        let drive_gain = 1.0 + drive * 7.0;

        let mut any = false;
        for v in self.voices.iter().take(limit) {
            if v.active {
                any = true;
                break;
            }
        }
        if !any {
            buffer.clear();
            return;
        }

        for i in 0..frames {
            self.lfo_phase += lfo_rate / sr;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo_raw = match lfo_shape {
                0 => (self.lfo_phase * core::f32::consts::TAU).sin(),
                1 => triangle(self.lfo_phase),
                2 => saw(self.lfo_phase, lfo_rate / sr),
                _ => pulse(self.lfo_phase, lfo_rate / sr, 0.5),
            } * lfo_depth;
            self.phaser_phase += ph_rate / sr;
            if self.phaser_phase >= 1.0 {
                self.phaser_phase -= 1.0;
            }
            let ph_lfo = (self.phaser_phase * core::f32::consts::TAU).sin() * 0.5 + 0.5;

            let mut sum = 0.0f32;
            for v in self.voices.iter_mut().take(limit) {
                if !v.active {
                    continue;
                }
                v.freq += (v.target_freq - v.freq) * glide_coef;
                let fenv = v.filt_env.next();
                let menv = v.mod_env.next();
                let key = (v.note as f32 - 60.0) / 60.0;
                let vel = v.vel;

                // modulation matrix
                let mut m_osc = [0.0f32; 3];
                let mut m_f1 = 0.0f32;
                let mut m_f2 = 0.0f32;
                let mut m_pw = 0.0f32;
                let mut m_amp = 0.0f32;
                let mut m_ring = 0.0f32;
                for slot in 0..4 {
                    let src = p[40 + slot * 3];
                    let dst = p[41 + slot * 3];
                    let amt = clampf(p[42 + slot * 3], -1.0, 1.0);
                    let val = mod_source(src, lfo_raw, fenv, menv, vel, key) * amt;
                    match dst.round() as u32 {
                        1 => m_osc[0] += val,
                        2 => m_osc[1] += val,
                        3 => m_osc[2] += val,
                        4 => m_f1 += val,
                        5 => m_f2 += val,
                        6 => m_pw += val,
                        7 => m_amp += val,
                        9 => m_ring += val,
                        _ => {}
                    }
                }
                let menv_amt = clampf(p[36], -1.0, 1.0) * menv;
                m_f1 += menv_amt * 0.5;
                m_f2 += menv_amt * 0.5;

                let base_f = v.freq.max(20.0);
                let mut acc = 0.0f32;
                let unison_gain = 1.0 / unison as f32;
                for u in 0..unison {
                    let drift_val = if drift > 0.0 {
                        v.drift_phase[u] += v.drift_inc[u];
                        if v.drift_phase[u] >= 1.0 {
                            v.drift_phase[u] -= 1.0;
                        }
                        (v.drift_phase[u] * core::f32::consts::TAU).sin() * drift * 0.004
                    } else {
                        0.0
                    };
                    let pitch_mul = |m: f32| (m * 2.0 / 12.0).exp2();
                    let i0 =
                        (base_f * (1.0 + drift_val) * pitch_mul(m_osc[0]) / sr).clamp(0.0, 0.45);
                    let i1 =
                        (base_f * (1.0 - drift_val) * pitch_mul(m_osc[1]) / sr).clamp(0.0, 0.45);
                    let i2 = (base_f * (1.0 + drift_val * 0.5) * pitch_mul(m_osc[2]) / sr)
                        .clamp(0.0, 0.45);
                    let s0 = Self::wave(p[0].round() as u32, v.phase[0], i0, pw);
                    v.phase[0] += i0;
                    let wrapped = v.phase[0] >= 1.0;
                    if wrapped {
                        v.phase[0] -= 1.0;
                    }
                    let s1 = Self::wave(p[1].round() as u32, v.phase[1], i1, pw);
                    v.phase[1] += i1;
                    if v.phase[1] >= 1.0 {
                        v.phase[1] -= 1.0;
                    }
                    if wrapped && sync_amt > 0.0 {
                        let old = s1;
                        v.phase[1] = v.phase[0] * 0.5;
                        let reset = Self::wave(p[1].round() as u32, v.phase[1], i1, pw);
                        let s1b = old * (1.0 - sync_amt) + reset * sync_amt;
                        let s2 = Self::wave(p[2].round() as u32, v.phase[2], i2, pw + m_pw * 0.3);
                        v.phase[2] += i2;
                        if v.phase[2] >= 1.0 {
                            v.phase[2] -= 1.0;
                        }
                        acc += s0 * p[3] + s1b * p[4] + s2 * p[5];
                        let ring = s0 * s2 * (p[7] + m_ring * 0.5);
                        acc += ring;
                    } else {
                        let s2 = Self::wave(p[2].round() as u32, v.phase[2], i2, pw + m_pw * 0.3);
                        v.phase[2] += i2;
                        if v.phase[2] >= 1.0 {
                            v.phase[2] -= 1.0;
                        }
                        acc += s0 * p[3] + s1 * p[4] + s2 * p[5];
                        acc += s0 * s2 * (p[7] + m_ring * 0.5);
                    }
                    let sub_inc = i0
                        * match sub_oct {
                            0 => 2.0,
                            1 => 1.0,
                            _ => 0.5,
                        };
                    v.sub_phase += sub_inc;
                    if v.sub_phase >= 1.0 {
                        v.sub_phase -= 1.0;
                    }
                    acc += (v.sub_phase * core::f32::consts::TAU).sin() * p[6] * 0.7;
                }
                acc *= unison_gain;
                acc += self.rng.bipolar() * p[12] * 0.5;

                let key_mul = (key * f1_key * 24.0 / 12.0).exp2();
                let f1_now = clampf(
                    f1_cut * key_mul * (1.0 + f1_env * 4.0 * fenv) * (m_f1 * 3.0 + 1.0),
                    30.0,
                    sr * 0.45,
                );
                v.f1.set(sr, f1_now, f1_res, drive);
                let key_mul2 = (key * f2_key * 24.0 / 12.0).exp2();
                let f2_now = clampf(
                    f2_cut * key_mul2 * (1.0 + f2_env * 4.0 * fenv) * (m_f2 * 3.0 + 1.0),
                    30.0,
                    sr * 0.45,
                );
                v.f2.set(sr, f2_now, f2_res);
                let mode_map = |m: u8| match m {
                    0 => 0u8,
                    1 => 1u8,
                    _ => 2u8,
                };
                let a = v.f1.process(acc);
                let a = match f1_mode {
                    1 => acc - a,
                    2 => a * 1.4,
                    _ => a,
                };
                let filtered = if series {
                    let b = v.f2.process(a, mode_map(f2_mode));
                    match f2_mode {
                        1 => a - b,
                        2 => b * 1.4,
                        _ => b,
                    }
                } else {
                    let b = v.f2.process(acc, mode_map(f2_mode));
                    let b = match f2_mode {
                        1 => acc - b,
                        2 => b * 1.4,
                        _ => b,
                    };
                    (a + b) * 0.5
                };
                let ph = v
                    .phaser
                    .process(filtered, sr, 400.0 + 2200.0 * ph_lfo, ph_depth, ph_fb);
                let post = filtered * (1.0 - ph_mix) + ph * ph_mix;
                let env = v.amp_env.next();
                let amp = clampf(env * vel * (1.0 + m_amp), 0.0, 4.0);
                sum += post * amp;
                v.age = v.age.saturating_add(1);
                if !v.amp_env.is_active() {
                    v.active = false;
                    v.gate = false;
                }
            }
            sum *= 0.3;
            sum = (sum * drive_gain).tanh() / (1.0 + 0.3 * drive);
            let out = sanitize_sample(sum * vol, 4.0);
            buffer.left[i] = out;
            buffer.right[i] = out;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            NOTE_TRIGGER_PARAM => {
                let note = value.floor().clamp(0.0, 127.0) as u8;
                let frac = value - value.floor();
                let vel = (frac * 1000.0).round().clamp(1.0, 127.0) as u8;
                self.note_on(note, vel);
                return;
            }
            ALL_NOTES_OFF_PARAM => {
                self.all_notes_off();
                return;
            }
            _ => {}
        }
        if let Some(idx) = P.iter().position(|d| d.0 == id) {
            self.params[idx] = value;
            if (24..=35).contains(&idx) {
                for v in self.voices.iter_mut() {
                    update_envs(&self.params, v);
                }
            }
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        P.iter()
            .position(|d| d.0 == id)
            .map(|i| self.params[i])
            .unwrap_or(0.0)
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            v.active = false;
            v.gate = false;
            v.amp_env.reset();
            v.filt_env.reset();
            v.mod_env.reset();
            v.f1.reset();
            v.f2.reset();
            v.phaser = Phaser::default();
        }
        self.lfo_phase = 0.0;
        self.phaser_phase = 0.0;
    }

    fn tail_seconds(&self) -> f32 {
        clampf(self.params[27], 0.001, 10.0) + 0.5
    }

    fn save_state(&self) -> Vec<u8> {
        pack_values(&self.params)
    }

    fn load_state(&mut self, data: &[u8]) {
        for (i, v) in unpack_values(data, N) {
            self.params[i] = v;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sixty_four_params() {
        assert_eq!(P.len(), 64);
        let p = KeplerExoPlugin::new();
        assert_eq!(p.info().params.len(), 64);
        assert_eq!(p.info().params.len(), N);
    }

    #[test]
    fn mod_matrix_and_filters_survive_extremes() {
        let mut p = KeplerExoProcessor::new();
        p.prepare(48_000.0, 128);
        for id in [0u32, 1, 2, 21, 22, 23, 39] {
            p.set_param(id, 3.0);
        }
        p.set_param(8, 1.0);
        p.set_param(7, 1.0);
        p.set_param(55, 1.0);
        p.set_param(56, 1.0);
        p.note_on(60, 127);
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        let c = ProcessContext {
            sample_rate: 48_000.0,
            frames: 512,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        p.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert!(l.iter().all(|s| s.is_finite() && s.abs() <= 4.0));
    }
}
