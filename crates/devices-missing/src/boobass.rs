//! `studio.ferrous.boobass` — BooBass, a monophonic bass-guitar emulator.
//!
//! Karplus-Strong string model driven by a shaped pluck excitation. The loop
//! carries a damping one-pole, the read head sits at a fractional delay so the
//! pitch tracks glide smoothly, and the result passes through three fixed body
//! formants, a tone low-pass and a drive stage. Pick position and hardness
//! shape the excitation; fret noise adds a short transient when the pitch
//! changes under a held note.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 11;

const P: [ParamDef; N] = [
    (0, "Damping", "", 0.0, 1.0, 0.45, F_AUTO | F_SMOOTH, 0),
    (1, "Pick Position", "", 0.0, 1.0, 0.22, F_AUTO | F_SMOOTH, 0),
    (2, "Pick Hardness", "", 0.0, 1.0, 0.7, F_AUTO | F_SMOOTH, 0),
    (3, "Body", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (4, "Fret Noise", "", 0.0, 1.0, 0.15, F_AUTO | F_SMOOTH, 0),
    (5, "Mute", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (
        6,
        "Tone",
        "Hz",
        200.0,
        12000.0,
        4200.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (7, "Drive", "", 0.0, 1.0, 0.15, F_AUTO | F_SMOOTH, 0),
    (
        8,
        "Decay",
        "s",
        0.2,
        12.0,
        2.4,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (9, "Glide", "s", 0.0, 0.5, 0.035, F_AUTO | F_SMOOTH, 0),
    (10, "Volume", "dB", -60.0, 12.0, -3.0, F_AUTO | F_SMOOTH, 0),
];

/// Lowest note of the modelled instrument, E1.
pub const LOW_NOTE: u8 = 28;
/// Highest note of the modelled instrument, G4.
pub const HIGH_NOTE: u8 = 67;

/// Fixed body resonances in Hz (neck, top plate, bridge).
const BODY_HZ: [f32; 3] = [98.0, 232.0, 610.0];

#[derive(Clone)]
struct BassCore {
    line: Vec<f32>,
    write: usize,
    len: usize,
    delay: f32,
    freq: f32,
    target_freq: f32,
    damp: f32,
    last: f32,
    env: Env,
    active: bool,
    gate: bool,
    note: u8,
    vel: f32,
    fret_env: f32,
    fret_rng: Rng,
    tone_z: f32,
    body: [Svf; 3],
    glide_coef: f32,
}

impl BassCore {
    fn new(sr: f32, seed: u32) -> Self {
        let max = (sr / 20.0) as usize + 8;
        let mut body = [Svf::new(); 3];
        for (i, f) in BODY_HZ.iter().enumerate() {
            body[i].set(sr, *f, 0.55);
        }
        let mut env = Env::new(sr);
        env.set(0.002, 1.0, 0.0, 0.08);
        Self {
            line: vec![0.0; max],
            write: 0,
            len: 2,
            delay: 2.0,
            freq: 55.0,
            target_freq: 55.0,
            damp: 0.45,
            last: 0.0,
            env,
            active: false,
            gate: false,
            note: 60,
            vel: 0.8,
            fret_env: 0.0,
            fret_rng: Rng::new(seed),
            tone_z: 0.0,
            body,
            glide_coef: 0.0,
        }
    }

    fn excite(&mut self, pick: f32, hardness: f32, vel: f32, fret: f32) {
        let len = self.len.max(2);
        let pick_idx = (clampf(pick, 0.0, 1.0) * (len as f32 - 1.0)) as usize;
        let hard = clampf(hardness, 0.0, 1.0);
        let mut prev = 0.0f32;
        for i in 0..len {
            let n = self.fret_rng.bipolar();
            let filtered = prev + (n - prev) * (0.08 + 0.8 * hard);
            prev = filtered;
            let shape = if i < pick_idx { 1.0 } else { -0.85 };
            let fret_hit = if i < 3 {
                fret * self.fret_rng.bipolar() * 0.6
            } else {
                0.0
            };
            self.line[i] = (filtered * shape + fret_hit) * vel;
        }
        for i in len..self.line.len() {
            self.line[i] = 0.0;
        }
        self.write = len % self.line.len();
        self.last = 0.0;
        self.ap_reset();
    }

    fn ap_reset(&mut self) {
        // no allpass state in this design; kept as a hook for clarity
    }

    fn retune(&mut self, note: u8, sr: f32) {
        let f = note_to_hz(note as f32).max(20.0);
        self.note = note;
        self.target_freq = f;
        if !self.active || self.gate == false {
            self.freq = f;
        }
        let d = clampf(sr / f, 2.0, (self.line.len() - 3) as f32);
        self.len = (d.floor() as usize).max(2);
        self.delay = d;
    }

    fn render(&mut self, l: &mut [f32], r: &mut [f32], p: &[f32], sr: f32, glide_s: f32) -> f32 {
        let frames = l.len().min(r.len());
        let damp = clampf(p[0], 0.0, 1.0);
        let pick = clampf(p[1], 0.0, 1.0);
        let hardness = clampf(p[2], 0.0, 1.0);
        let body_amt = clampf(p[3], 0.0, 1.0);
        let fret_amt = clampf(p[4], 0.0, 1.0);
        let mute = clampf(p[5], 0.0, 1.0);
        let tone_hz = clampf(p[6], 200.0, 12000.0);
        let drive = clampf(p[7], 0.0, 1.0);
        let decay_s = clampf(p[8], 0.2, 12.0);
        let vol = 10f32.powf(clampf(p[10], -60.0, 12.0) / 20.0);
        let _ = (pick, hardness);
        self.damp = damp;

        let glide = clampf(glide_s, 0.0, 0.5);
        self.glide_coef = if glide <= 0.0001 {
            1.0
        } else {
            1.0 - (-1.0 / (glide * sr)).exp()
        };

        let base_fb = (-1.0 / (decay_s * sr).max(1.0)).exp();
        let loop_gain = base_fb * (1.0 - 0.35 * damp) * (1.0 - 0.9 * mute);
        let tone_g = 1.0 - (-2.0 * core::f32::consts::PI * tone_hz / sr).exp();
        let drive_gain = 1.0 + drive * 8.0;
        let mut peak = 0.0f32;

        for i in 0..frames {
            self.freq += (self.target_freq - self.freq) * self.glide_coef;
            let d = clampf(sr / self.freq.max(20.0), 2.0, (self.line.len() - 3) as f32);
            let n = self.line.len();
            let read = self.write as f32 - d;
            let read = if read < 0.0 { read + n as f32 } else { read };
            let i0 = read as usize % n;
            let i1 = (i0 + 1) % n;
            let frac = read - read.floor();
            let s = self.line[i0] * (1.0 - frac) + self.line[i1] * frac;

            let damped = s * (1.0 - 0.5 * damp) + self.last * (0.5 * damp);
            self.last = damped;
            self.line[self.write] = damped * loop_gain;
            self.write = if self.write + 1 >= n {
                0
            } else {
                self.write + 1
            };

            let env = self.env.next();
            let mut x = s * env * self.vel;

            self.fret_env *= 0.9994;
            if self.fret_env > 1e-4 {
                x += self.fret_rng.bipolar() * self.fret_env * fret_amt * 0.25;
            }

            let mut body_sum = 0.0;
            for f in self.body.iter_mut() {
                body_sum += f.process(x, 2);
            }
            x = x * (1.0 - 0.6 * body_amt) + body_sum * body_amt * 1.6;

            self.tone_z += (x - self.tone_z) * tone_g;
            x = self.tone_z * drive_gain;
            x = x.tanh() / (1.0 + 0.25 * drive);
            x *= vol;

            let out = sanitize_sample(x, 4.0);
            l[i] = out;
            r[i] = out;
            if out.abs() > peak {
                peak = out.abs();
            }
        }
        if self.gate == false && self.env.is_active() == false {
            self.active = false;
        }
        peak
    }
}

/// BooBass plugin descriptor.
pub struct BooBassPlugin {
    info: PluginInfo,
}

impl Default for BooBassPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl BooBassPlugin {
    /// Builds the descriptor with its full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.boobass"),
                name: String::from("BooBass"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Monophonic bass guitar: Karplus-Strong string, pluck shaping, body formants and drive.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for BooBassPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(BooBassProcessor::new())
    }
}

/// Live BooBass instance.
pub struct BooBassProcessor {
    params: [f32; N],
    sr: f32,
    core: BassCore,
    note_stack: [u8; 8],
    stack_len: usize,
}

impl Default for BooBassProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl BooBassProcessor {
    /// Creates an instance at 48 kHz with default parameters.
    pub fn new() -> Self {
        let params = default_values(&P);
        Self {
            params,
            sr: 48_000.0,
            core: BassCore::new(48_000.0, 0x9e37_79b9),
            note_stack: [0; 8],
            stack_len: 0,
        }
    }

    /// Starts a note. The instrument is monophonic, so the newest note wins.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let n = note.clamp(LOW_NOTE, HIGH_NOTE);
        if self.stack_len < self.note_stack.len() {
            self.note_stack[self.stack_len] = n;
            self.stack_len += 1;
        } else {
            self.note_stack[self.note_stack.len() - 1] = n;
        }
        let vel = (velocity as f32 / 127.0).clamp(0.05, 1.0);
        let pick = self.params[1];
        let hardness = self.params[2];
        let fret = self.params[4];
        let glide = self.params[9];
        let was_gated = self.core.gate;
        self.core.retune(n, self.sr);
        if was_gated && glide > 0.0005 {
            // glide: keep the ringing string, add fret noise only
            self.core.fret_env = fret * 0.8;
        } else {
            self.core.excite(pick, hardness, vel, fret);
        }
        self.core.vel = vel;
        self.core.gate = true;
        self.core.active = true;
        self.core.env.gate_on();
    }

    /// Releases a note. Releasing a note that is not the sounding one is ignored.
    pub fn note_off(&mut self, note: u8) {
        let n = note.clamp(LOW_NOTE, HIGH_NOTE);
        if let Some(pos) = self.note_stack[..self.stack_len]
            .iter()
            .position(|&x| x == n)
        {
            for i in pos..self.stack_len - 1 {
                self.note_stack[i] = self.note_stack[i + 1];
            }
            self.stack_len -= 1;
        }
        if self.stack_len == 0 {
            self.core.gate = false;
            self.core.env.gate_off();
        } else {
            let prev = self.note_stack[self.stack_len - 1];
            self.core.retune(prev, self.sr);
        }
    }

    /// Releases every note immediately.
    pub fn all_notes_off(&mut self) {
        self.stack_len = 0;
        self.core.gate = false;
        self.core.env.gate_off();
    }
}

impl Processor for BooBassProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1000.0);
        self.core = BassCore::new(self.sr, 0x9e37_79b9);
        let a = 0.002;
        let d = clampf(self.params[8], 0.2, 12.0);
        let r = 0.08;
        self.core.env.set(a, d, 0.0, r);
        self.core.env.set_sample_rate(self.sr);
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
        if !self.core.active {
            buffer.clear();
            return;
        }
        let glide = self.params[9];
        self.core
            .render(buffer.left, buffer.right, &self.params, sr, glide);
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
            if idx == 8 {
                let a = 0.002;
                let d = clampf(self.params[8], 0.2, 12.0);
                self.core.env.set(a, d, 0.0, 0.08);
            }
            if idx == 6 {
                self.core.tone_z = 0.0;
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
        self.stack_len = 0;
        self.core.all_reset();
    }

    fn tail_seconds(&self) -> f32 {
        clampf(self.params[8], 0.2, 12.0) + 0.5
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

impl BassCore {
    fn all_reset(&mut self) {
        for s in self.line.iter_mut() {
            *s = 0.0;
        }
        self.write = 0;
        self.last = 0.0;
        self.tone_z = 0.0;
        self.fret_env = 0.0;
        self.env.reset();
        self.gate = false;
        self.active = false;
        for f in self.body.iter_mut() {
            f.reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn params_and_metadata() {
        let p = BooBassPlugin::new();
        assert_eq!(p.info().params.len(), N);
        assert_eq!(p.info().params.len(), 11);
        assert!(p.info().param(NOTE_TRIGGER_PARAM).is_none());
    }

    #[test]
    fn mono_range_clamps() {
        let mut p = BooBassProcessor::new();
        p.prepare(48_000.0, 256);
        p.note_on(0, 100);
        assert_eq!(p.core.note, LOW_NOTE);
        p.note_on(127, 100);
        assert_eq!(p.core.note, HIGH_NOTE);
    }

    #[test]
    fn glide_is_safe_at_extremes() {
        let mut p = BooBassProcessor::new();
        p.prepare(48_000.0, 256);
        for &g in &[0.0f32, 0.5] {
            p.set_param(9, g);
            p.note_on(40, 120);
            let mut l = vec![0.0f32; 256];
            let mut r = vec![0.0f32; 256];
            let c = ProcessContext {
                sample_rate: 48_000.0,
                frames: 256,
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
}
