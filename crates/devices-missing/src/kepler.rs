//! `studio.ferrous.kepler` — Kepler, a vintage analog polyphonic synth.
//!
//! Two VCOs per unison voice (saw and pulse, six unison copies per note) with
//! slow random drift on each copy. The mixed signal runs into a saturating
//! 24 dB ladder filter with its own ADSR; the amplifier has a second ADSR.
//! A modulated delay line provides the chorus, and a soft drive stage sits at
//! the output.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 19;
/// Unison copies per note.
pub const UNISON: usize = 6;
/// Maximum notes.
pub const MAX_VOICES: usize = 8;

const P: [ParamDef; N] = [
    (0, "Osc Mix", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (1, "Detune", "", 0.0, 1.0, 0.25, F_AUTO | F_SMOOTH, 0),
    (2, "Drift", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    (3, "Pulse Width", "", 0.05, 0.95, 0.5, F_AUTO | F_SMOOTH, 0),
    (
        4,
        "Cutoff",
        "Hz",
        40.0,
        18000.0,
        2200.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (5, "Resonance", "", 0.0, 1.0, 0.25, F_AUTO | F_SMOOTH, 0),
    (
        6,
        "Filter Env",
        "",
        0.0,
        1.0,
        0.4,
        F_AUTO | F_SMOOTH | F_BIPOLAR,
        0,
    ),
    (
        7,
        "Amp Attack",
        "s",
        0.001,
        5.0,
        0.01,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        8,
        "Amp Decay",
        "s",
        0.001,
        8.0,
        0.6,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (9, "Amp Sustain", "", 0.0, 1.0, 0.7, F_AUTO | F_SMOOTH, 0),
    (
        10,
        "Amp Release",
        "s",
        0.001,
        10.0,
        0.5,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        11,
        "Filter Attack",
        "s",
        0.001,
        5.0,
        0.005,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        12,
        "Filter Decay",
        "s",
        0.001,
        8.0,
        0.7,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (
        13,
        "Filter Sustain",
        "",
        0.0,
        1.0,
        0.35,
        F_AUTO | F_SMOOTH,
        0,
    ),
    (
        14,
        "Filter Release",
        "s",
        0.001,
        10.0,
        0.4,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (15, "Chorus", "", 0.0, 1.0, 0.3, F_AUTO | F_SMOOTH, 0),
    (16, "Drive", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    (17, "Polyphony", "", 1.0, 8.0, 8.0, F_AUTO | F_STEP, 8),
    (18, "Volume", "dB", -60.0, 12.0, -5.0, F_AUTO | F_SMOOTH, 0),
];

#[derive(Clone)]
struct KepVoice {
    active: bool,
    gate: bool,
    note: u8,
    vel: f32,
    phase_a: [f32; UNISON],
    phase_b: [f32; UNISON],
    inc_a: [f32; UNISON],
    inc_b: [f32; UNISON],
    drift_phase: [f32; UNISON],
    drift_inc: [f32; UNISON],
    amp_env: Env,
    filt_env: Env,
    filt: Ladder,
    age: u32,
}

impl KepVoice {
    fn new(sr: f32) -> Self {
        Self {
            active: false,
            gate: false,
            note: 60,
            vel: 0.0,
            phase_a: [0.0; UNISON],
            phase_b: [0.0; UNISON],
            inc_a: [0.0; UNISON],
            inc_b: [0.0; UNISON],
            drift_phase: [0.0; UNISON],
            drift_inc: [0.0; UNISON],
            amp_env: Env::new(sr),
            filt_env: Env::new(sr),
            filt: Ladder::new(),
            age: 0,
        }
    }
}

/// Kepler plugin descriptor.
pub struct KeplerPlugin {
    info: PluginInfo,
}

impl Default for KeplerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl KeplerPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.kepler"),
                name: String::from("Kepler"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Dual-VCO analog with six-voice unison, 24 dB ladder filter, dual ADSR and chorus.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for KeplerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(KeplerProcessor::new())
    }
}

/// Live Kepler instance.
pub struct KeplerProcessor {
    params: [f32; N],
    sr: f32,
    voices: Vec<KepVoice>,
    chorus: Vec<f32>,
    chorus_write: usize,
    chorus_lfo: f32,
}

impl Default for KeplerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl KeplerProcessor {
    /// Creates an instance at 48 kHz.
    pub fn new() -> Self {
        let mut voices = Vec::with_capacity(MAX_VOICES);
        for _ in 0..MAX_VOICES {
            voices.push(KepVoice::new(48_000.0));
        }
        Self {
            params: default_values(&P),
            sr: 48_000.0,
            voices,
            chorus: vec![0.0; 4096],
            chorus_write: 0,
            chorus_lfo: 0.0,
        }
    }

    fn poly_limit(&self) -> usize {
        (clampf(self.params[17], 1.0, MAX_VOICES as f32).round() as usize).clamp(1, MAX_VOICES)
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
        let detune = clampf(self.params[1], 0.0, 1.0) * 35.0;
        let f = note_to_hz(note as f32).max(20.0);
        let v = &mut self.voices[i];
        for u in 0..UNISON {
            let spread = if UNISON > 1 {
                (u as f32 / (UNISON - 1) as f32 - 0.5) * 2.0
            } else {
                0.0
            };
            let ratio = (spread * detune / 1200.0).exp2();
            let ph = (u as f32 / UNISON as f32) * 0.5;
            v.phase_a[u] = ph;
            v.phase_b[u] = (ph + 0.25).fract();
            v.inc_a[u] = (f * ratio / self.sr).clamp(0.0, 0.45);
            v.inc_b[u] =
                (f * (2.0f32).powf(spread * detune * 0.7 / 1200.0) / self.sr).clamp(0.0, 0.45);
            v.drift_phase[u] = (u as f32 * 0.37).fract();
            v.drift_inc[u] = (0.05 + 0.4 * (u as f32 * 0.13).fract()) / self.sr;
        }
        v.note = note;
        v.vel = (velocity as f32 / 127.0).clamp(0.0, 1.0);
        v.filt.reset();
        v.amp_env.set(
            clampf(self.params[7], 0.001, 5.0),
            clampf(self.params[8], 0.001, 8.0),
            clampf(self.params[9], 0.0, 1.0),
            clampf(self.params[10], 0.001, 10.0),
        );
        v.filt_env.set(
            clampf(self.params[11], 0.001, 5.0),
            clampf(self.params[12], 0.001, 8.0),
            clampf(self.params[13], 0.0, 1.0),
            clampf(self.params[14], 0.001, 10.0),
        );
        v.amp_env.gate_on();
        v.filt_env.gate_on();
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
            }
        }
    }

    /// Releases every note.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.gate = false;
            v.amp_env.gate_off();
            v.filt_env.gate_off();
        }
    }
}

impl Processor for KeplerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1000.0);
        let need = (self.sr * 0.04) as usize + 8;
        if self.chorus.len() < need {
            self.chorus.resize(need, 0.0);
        } else {
            for s in self.chorus.iter_mut() {
                *s = 0.0;
            }
        }
        self.chorus_write = 0;
        for v in self.voices.iter_mut() {
            v.amp_env.set_sample_rate(self.sr);
            v.filt_env.set_sample_rate(self.sr);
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
        let mix = clampf(self.params[0], 0.0, 1.0);
        let drift = clampf(self.params[2], 0.0, 1.0);
        let pw = clampf(self.params[3], 0.05, 0.95);
        let cutoff = clampf(self.params[4], 40.0, 18000.0);
        let res = clampf(self.params[5], 0.0, 1.0);
        let fenv_amt = clampf(self.params[6], 0.0, 1.0);
        let chorus_mix = clampf(self.params[15], 0.0, 1.0);
        let drive = clampf(self.params[16], 0.0, 1.0);
        let vol = 10f32.powf(clampf(self.params[18], -60.0, 12.0) / 20.0);
        let limit = self.poly_limit();
        let cl = self.chorus.len();
        let drive_gain = 1.0 + drive * 6.0;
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
        let mut sum;
        for i in 0..frames {
            sum = 0.0;
            for v in self.voices.iter_mut().take(limit) {
                if !v.active {
                    continue;
                }
                let fenv = v.filt_env.next();
                let cutoff_now = clampf(cutoff * (1.0 + fenv_amt * 4.0 * fenv), 40.0, sr * 0.45);
                v.filt.set(sr, cutoff_now, res, drive);
                let mut acc = 0.0f32;
                for u in 0..UNISON {
                    let drift_val = if drift > 0.0 {
                        v.drift_phase[u] += v.drift_inc[u];
                        if v.drift_phase[u] >= 1.0 {
                            v.drift_phase[u] -= 1.0;
                        }
                        (v.drift_phase[u] * core::f32::consts::TAU).sin() * drift * 0.003
                    } else {
                        0.0
                    };
                    let ia = v.inc_a[u] * (1.0 + drift_val);
                    let ib = v.inc_b[u] * (1.0 - drift_val);
                    let sa = saw(v.phase_a[u], ia);
                    v.phase_a[u] += ia;
                    if v.phase_a[u] >= 1.0 {
                        v.phase_a[u] -= 1.0;
                    }
                    let sb = pulse(v.phase_b[u], ib, pw);
                    v.phase_b[u] += ib;
                    if v.phase_b[u] >= 1.0 {
                        v.phase_b[u] -= 1.0;
                    }
                    acc += sa * (1.0 - mix) + sb * mix;
                }
                acc /= UNISON as f32;
                let f = v.filt.process(acc);
                let env = v.amp_env.next();
                sum += f * env * v.vel;
                v.age = v.age.saturating_add(1);
                if !v.amp_env.is_active() {
                    v.active = false;
                    v.gate = false;
                }
            }
            sum *= 0.35;
            sum = (sum * drive_gain).tanh() / (1.0 + 0.3 * drive);

            self.chorus_lfo += 0.35 / sr;
            if self.chorus_lfo >= 1.0 {
                self.chorus_lfo -= 1.0;
            }
            let mod_depth = cl as f32 * 0.004;
            let d = self.chorus_lfo * core::f32::consts::TAU;
            let read = self.chorus_write as f32 - (cl as f32 * 0.012 + mod_depth * d.sin());
            let read = if read < 0.0 { read + cl as f32 } else { read };
            let i0 = read as usize % cl;
            let i1 = (i0 + 1) % cl;
            let frac = read - read.floor();
            let delayed = self.chorus[i0] * (1.0 - frac) + self.chorus[i1] * frac;
            self.chorus[self.chorus_write] = sum.clamp(-4.0, 4.0);
            self.chorus_write = if self.chorus_write + 1 >= cl {
                0
            } else {
                self.chorus_write + 1
            };
            let out = sanitize_sample(
                (sum * (1.0 - 0.4 * chorus_mix) + delayed * chorus_mix) * vol,
                4.0,
            );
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
            if (7..=10).contains(&idx) {
                for v in self.voices.iter_mut() {
                    v.amp_env.set(
                        clampf(self.params[7], 0.001, 5.0),
                        clampf(self.params[8], 0.001, 8.0),
                        clampf(self.params[9], 0.0, 1.0),
                        clampf(self.params[10], 0.001, 10.0),
                    );
                }
            }
            if (11..=14).contains(&idx) {
                for v in self.voices.iter_mut() {
                    v.filt_env.set(
                        clampf(self.params[11], 0.001, 5.0),
                        clampf(self.params[12], 0.001, 8.0),
                        clampf(self.params[13], 0.0, 1.0),
                        clampf(self.params[14], 0.001, 10.0),
                    );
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
            v.filt.reset();
        }
        for s in self.chorus.iter_mut() {
            *s = 0.0;
        }
        self.chorus_write = 0;
        self.chorus_lfo = 0.0;
    }

    fn tail_seconds(&self) -> f32 {
        clampf(self.params[10], 0.001, 10.0) + 0.5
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
    fn unison_and_polyphony_sizes() {
        assert_eq!(UNISON, 6);
        assert_eq!(MAX_VOICES, 8);
        let p = KeplerProcessor::new();
        assert_eq!(p.voices.len(), MAX_VOICES);
    }

    #[test]
    fn polyphony_limits_voice_allocation() {
        let mut p = KeplerProcessor::new();
        p.prepare(48_000.0, 128);
        p.set_param(17, 2.0);
        for n in 0..8u8 {
            p.note_on(48 + n, 100);
        }
        let active = p.voices.iter().filter(|v| v.active).count();
        assert!(active <= 2, "polyphony limit ignored: {active}");
    }

    #[test]
    fn drift_and_drive_extremes_are_finite() {
        let mut p = KeplerProcessor::new();
        p.prepare(48_000.0, 128);
        p.set_param(2, 1.0);
        p.set_param(16, 1.0);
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
