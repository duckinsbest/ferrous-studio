//! `studio.ferrous.flkeys` — FL Keys, an electric/acoustic piano.
//!
//! Three detuned string partials per note, each with its own decay rate so the
//! upper partials die first the way real strings do. A hammer transient (a
//! short filtered noise burst plus a click) excites the attack, and a short
//! shared feedback tail provides sympathetic resonance between notes. The
//! release stage adds a small mechanical noise so key-up is audible.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 10;
/// Maximum simultaneous notes.
pub const POLYPHONY: usize = 32;

const P: [ParamDef; N] = [
    (
        0,
        "Tone",
        "Hz",
        300.0,
        16000.0,
        6000.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (1, "Brightness", "", 0.0, 1.0, 0.55, F_AUTO | F_SMOOTH, 0),
    (2, "Vel Curve", "", 0.2, 2.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (3, "Hammer", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (4, "Release Noise", "", 0.0, 1.0, 0.3, F_AUTO | F_SMOOTH, 0),
    (
        5,
        "Decay",
        "s",
        0.3,
        12.0,
        3.2,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (6, "Sustain", "", 0.0, 1.0, 0.25, F_AUTO | F_SMOOTH, 0),
    (
        7,
        "Release",
        "s",
        0.02,
        3.0,
        0.4,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (8, "Resonance", "", 0.0, 1.0, 0.35, F_AUTO | F_SMOOTH, 0),
    (9, "Volume", "dB", -60.0, 12.0, -4.0, F_AUTO | F_SMOOTH, 0),
];

/// Detune in cents for the three string partials.
const PARTIAL_CENTS: [f32; 3] = [-4.0, 0.7, 5.5];
/// Relative amplitude of the three partials.
const PARTIAL_GAIN: [f32; 3] = [0.62, 0.28, 0.10];
/// Inharmonicity coefficient (partial frequency stretch).
const INHARMONICITY: f32 = 0.00035;

#[derive(Clone)]
struct KeyVoice {
    active: bool,
    gate: bool,
    note: u8,
    vel: f32,
    phase: [f32; 3],
    inc: [f32; 3],
    amp: [f32; 3],
    decay: [f32; 3],
    env: Env,
    hammer_env: f32,
    hammer_decay: f32,
    release_noise: f32,
    rng: Rng,
    age: u32,
}

impl KeyVoice {
    fn new(seed: u32) -> Self {
        Self {
            active: false,
            gate: false,
            note: 60,
            vel: 0.0,
            phase: [0.0; 3],
            inc: [0.0; 3],
            amp: [0.0; 3],
            decay: [0.0; 3],
            env: Env::new(48_000.0),
            hammer_env: 0.0,
            hammer_decay: 0.0,
            release_noise: 0.0,
            rng: Rng::new(seed),
            age: 0,
        }
    }

    fn start(&mut self, note: u8, vel: u8, sr: f32, decay_s: f32) {
        let f0 = note_to_hz(note as f32).max(20.0);
        self.note = note;
        let v = (vel as f32 / 127.0).clamp(0.0, 1.0);
        self.vel = v;
        for i in 0..3 {
            let ratio = (i as f32 + 1.0) * (1.0 + INHARMONICITY * (i as f32 + 1.0).powi(2));
            let f = f0 * ratio * (PARTIAL_CENTS[i] / 1200.0).exp2();
            self.inc[i] = (f / sr).clamp(0.0, 0.49);
            self.phase[i] = 0.0;
            self.amp[i] = PARTIAL_GAIN[i] * (0.4 + 0.6 * v);
            // higher partials decay faster
            self.decay[i] = (-1.0 / (decay_s / (1.0 + 0.9 * i as f32)).max(0.05) * 1.0).exp();
        }
        self.hammer_env = 1.0;
        self.hammer_decay = (-1.0 / (0.012 * sr).max(1.0)).exp();
        self.release_noise = 0.0;
        self.age = 0;
        self.env.gate_on();
        self.gate = true;
        self.active = true;
    }

    fn render(
        &mut self,
        l: &mut [f32],
        r: &mut [f32],
        p: &[f32],
        sr: f32,
        tone_z: &mut f32,
        tone_g: f32,
        hammer_gain: f32,
        release_gain: f32,
    ) {
        let frames = l.len().min(r.len());
        let bright = clampf(p[1], 0.0, 1.0);
        let mut peak = 0.0f32;
        let partial_tilt = 0.5 + bright * 1.5;
        for i in 0..frames {
            let env = self.env.next();
            let mut x = 0.0f32;
            for k in 0..3 {
                let s = (self.phase[k] * core::f32::consts::TAU).sin();
                self.phase[k] += self.inc[k];
                if self.phase[k] >= 1.0 {
                    self.phase[k] -= 1.0;
                }
                let tilt = if k == 0 { 1.0 } else { partial_tilt };
                x += s * self.amp[k] * tilt;
                self.amp[k] *= self.decay[k];
            }
            let hammer = self.hammer_env * self.rng.bipolar();
            self.hammer_env *= self.hammer_decay;
            x += hammer * hammer_gain * (0.4 + 0.6 * self.vel);

            self.release_noise *= 0.9985;
            if self.release_noise > 1e-4 {
                x += self.rng.bipolar() * self.release_noise * release_gain;
            }

            *tone_z += (x - *tone_z) * tone_g;
            let out = sanitize_sample(*tone_z * env * self.vel * 0.9, 4.0);
            l[i] = out;
            r[i] = out;
            if out.abs() > peak {
                peak = out.abs();
            }
        }
        self.age = self.age.saturating_add(frames as u32);
        let alive = self.amp[0] > 1e-5 || self.env.is_active();
        if !alive {
            self.active = false;
            self.gate = false;
        }
        let _ = (peak, sr);
    }
}

/// FL Keys plugin descriptor.
pub struct FlKeysPlugin {
    info: PluginInfo,
}

impl Default for FlKeysPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl FlKeysPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.flkeys"),
                name: String::from("FL Keys"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Piano with three inharmonic string partials, hammer transient and sympathetic tail.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for FlKeysPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FlKeysProcessor::new())
    }
}

/// Live FL Keys instance.
pub struct FlKeysProcessor {
    params: [f32; N],
    sr: f32,
    voices: Vec<KeyVoice>,
    order: [usize; POLYPHONY],
    order_len: usize,
    tail_line: Vec<f32>,
    tail_write: usize,
    tail_damp: f32,
    tone_z: f32,
}

impl Default for FlKeysProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl FlKeysProcessor {
    /// Creates an instance with 32 voices at 48 kHz.
    pub fn new() -> Self {
        let params = default_values(&P);
        let mut voices = Vec::with_capacity(POLYPHONY);
        for i in 0..POLYPHONY {
            voices.push(KeyVoice::new(0x1234_5678 + i as u32 * 7919));
        }
        Self {
            params,
            sr: 48_000.0,
            voices,
            order: [0; POLYPHONY],
            order_len: 0,
            tail_line: vec![0.0; 4096],
            tail_write: 0,
            tail_damp: 0.6,
            tone_z: 0.0,
        }
    }

    /// Starts a note.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let note = note.clamp(21, 108);
        let mut idx = None;
        for (i, v) in self.voices.iter().enumerate() {
            if v.active && v.note == note {
                idx = Some(i);
                break;
            }
        }
        if idx.is_none() {
            for (i, v) in self.voices.iter().enumerate() {
                if !v.active {
                    idx = Some(i);
                    break;
                }
            }
        }
        if idx.is_none() {
            // steal the oldest voice
            let mut best = 0usize;
            let mut best_age = 0u32;
            for (i, v) in self.voices.iter().enumerate() {
                if v.age >= best_age {
                    best_age = v.age;
                    best = i;
                }
            }
            idx = Some(best);
        }
        let i = idx.unwrap_or(0);
        let decay_s = clampf(self.params[5], 0.3, 12.0);
        self.voices[i].start(note, velocity, self.sr, decay_s);
        let env = &mut self.voices[i].env;
        env.set(
            0.002,
            decay_s,
            clampf(self.params[6], 0.0, 1.0),
            clampf(self.params[7], 0.02, 3.0),
        );
        if self.order_len < POLYPHONY {
            self.order[self.order_len] = i;
            self.order_len += 1;
        }
    }

    /// Releases a note.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.note == note && v.gate {
                v.gate = false;
                v.env.gate_off();
                v.release_noise = 0.5;
            }
        }
    }

    /// Releases every note.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.gate = false;
            v.env.gate_off();
        }
    }
}

impl Processor for FlKeysProcessor {
    fn prepare(&mut self, sample_rate: f32, max_block: usize) {
        self.sr = sample_rate.max(1000.0);
        let need = (self.sr * 0.08) as usize + 8;
        if self.tail_line.len() < need {
            self.tail_line.resize(need, 0.0);
        } else {
            for s in self.tail_line.iter_mut() {
                *s = 0.0;
            }
        }
        self.tail_write = 0;
        self.tail_damp = (-1.0 / (0.05 * self.sr).max(1.0)).exp();
        let _ = max_block;
        for v in self.voices.iter_mut() {
            v.env.set_sample_rate(self.sr);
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
        let tone_hz = clampf(self.params[0], 300.0, 16000.0);
        let tone_g = 1.0 - (-2.0 * core::f32::consts::PI * tone_hz / sr).exp();
        let hammer_gain = clampf(self.params[3], 0.0, 1.0) * 0.35;
        let release_gain = clampf(self.params[4], 0.0, 1.0) * 0.12;
        let res = clampf(self.params[8], 0.0, 1.0);
        let vol = 10f32.powf(clampf(self.params[9], -60.0, 12.0) / 20.0);
        let tl = self.tail_line.len();
        let tail_fb = 0.55 + 0.35 * res;
        let mut any = false;
        for v in self.voices.iter_mut() {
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
            let mut sum = 0.0f32;
            for v in self.voices.iter_mut() {
                if !v.active {
                    continue;
                }
                let mut tmp_l = [0.0f32];
                let mut tmp_r = [0.0f32];
                v.render(
                    &mut tmp_l,
                    &mut tmp_r,
                    &self.params,
                    sr,
                    &mut self.tone_z,
                    tone_g,
                    hammer_gain,
                    release_gain,
                );
                sum += tmp_l[0];
            }
            // shared sympathetic tail
            let t = self.tail_line[self.tail_write];
            let damped = t * self.tail_damp;
            self.tail_line[self.tail_write] = (sum * 0.22 + damped * tail_fb).clamp(-4.0, 4.0);
            self.tail_write = if self.tail_write + 1 >= tl {
                0
            } else {
                self.tail_write + 1
            };
            let out = sanitize_sample((sum + t * res * 0.5) * vol, 4.0);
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
            v.env.reset();
            v.amp = [0.0; 3];
            v.hammer_env = 0.0;
            v.release_noise = 0.0;
        }
        for s in self.tail_line.iter_mut() {
            *s = 0.0;
        }
        self.tone_z = 0.0;
        self.order_len = 0;
    }

    fn tail_seconds(&self) -> f32 {
        clampf(self.params[7], 0.02, 3.0) + 0.4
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
    fn polyphony_voices_exist() {
        let p = FlKeysProcessor::new();
        assert_eq!(p.voices.len(), POLYPHONY);
        assert_eq!(POLYPHONY, 32);
    }

    #[test]
    fn thirty_two_notes_do_not_overflow() {
        let mut p = FlKeysProcessor::new();
        p.prepare(48_000.0, 256);
        for n in 0..40u8 {
            p.note_on(30 + n, 100);
        }
        assert_eq!(p.voices.len(), 32);
        let mut l = vec![0.0f32; 128];
        let mut r = vec![0.0f32; 128];
        let c = ProcessContext {
            sample_rate: 48_000.0,
            frames: 128,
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
        assert!(l.iter().all(|s| s.is_finite()));
    }
}
