//! `studio.ferrous.drumsynth` — an eight-pad, fully synthesised drum machine.
//!
//! Pads map to MIDI notes `36..=43`. Nothing here is a sample: the kick is a
//! pitch-dropping sine, the snare is filtered noise plus a body oscillator, the
//! hats are high-passed noise with different decays, the clap is a burst train,
//! the tom is a sine, the rim is a high-passed click and the cymbal is an
//! inharmonic FM stack.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{decay_coeff, pan_gains, TAU};

/// Number of pads.
pub const PADS: usize = 8;

/// Parameters exposed per pad.
pub const PAD_PARAMS: usize = 7;

/// Parameter id that fires a pad from a host automation lane.
///
/// Encode the note and velocity as `note + velocity * 0.001`.
pub const PARAM_TRIGGER: u32 = 100;

/// Parameter id that stops every ringing pad.
pub const PARAM_ALL_OFF: u32 = 101;

/// MIDI note of pad one; pads run up to `FIRST_NOTE + 7`.
pub const FIRST_NOTE: u8 = 36;

const PITCH: usize = 0;
const TONE: usize = 1;
const DECAY: usize = 2;
const NOISE: usize = 3;
const DRIVE: usize = 4;
const PAN: usize = 5;
const LEVEL: usize = 6;

const LABELS: [&str; PADS] = [
    "Kick", "Snare", "Hat Cl", "Hat Op", "Clap", "Tom", "Rim", "Cymbal",
];
const PITCH_DEFAULT: [f32; PADS] = [55.0, 190.0, 7800.0, 7200.0, 1400.0, 120.0, 1900.0, 420.0];
const TONE_DEFAULT: [f32; PADS] = [0.5, 0.55, 0.5, 0.45, 0.5, 0.5, 0.6, 0.4];
const DECAY_DEFAULT: [f32; PADS] = [0.42, 0.24, 0.055, 0.42, 0.22, 0.36, 0.045, 1.6];
const NOISE_DEFAULT: [f32; PADS] = [0.15, 0.85, 1.0, 1.0, 0.95, 0.1, 0.8, 0.9];
const DRIVE_DEFAULT: [f32; PADS] = [0.35, 0.25, 0.1, 0.1, 0.2, 0.2, 0.3, 0.15];
const PAN_DEFAULT: [f32; PADS] = [0.0, 0.0, 0.25, -0.25, 0.0, 0.0, -0.15, 0.2];
const LEVEL_DEFAULT: [f32; PADS] = [0.95, 0.8, 0.55, 0.5, 0.65, 0.7, 0.5, 0.45];

fn build_params() -> Vec<ParamInfo> {
    let mut out = Vec::with_capacity(PADS * PAD_PARAMS + 2);
    for (i, label) in LABELS.iter().enumerate() {
        let base = (i * PAD_PARAMS) as u32;
        out.push(ParamInfo {
            id: base,
            name: format!("{label} Pitch"),
            unit: String::from("Hz"),
            min: 20.0,
            max: 12_000.0,
            default: PITCH_DEFAULT[i],
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + 1,
            name: format!("{label} Tone"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: TONE_DEFAULT[i],
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + 2,
            name: format!("{label} Decay"),
            unit: String::from("s"),
            min: 0.005,
            max: 3.0,
            default: DECAY_DEFAULT[i],
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + 3,
            name: format!("{label} Noise"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: NOISE_DEFAULT[i],
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + 4,
            name: format!("{label} Drive"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: DRIVE_DEFAULT[i],
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + 5,
            name: format!("{label} Pan"),
            unit: String::new(),
            min: -1.0,
            max: 1.0,
            default: PAN_DEFAULT[i],
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + 6,
            name: format!("{label} Level"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: LEVEL_DEFAULT[i],
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });
    }
    out.push(ParamInfo {
        id: PARAM_TRIGGER,
        name: String::from("Trigger"),
        unit: String::new(),
        min: 0.0,
        max: 127.999,
        default: 0.0,
        flags: PARAM_AUTOMATABLE,
        steps: 0,
    });
    out.push(ParamInfo {
        id: PARAM_ALL_OFF,
        name: String::from("All Off"),
        unit: String::new(),
        min: 0.0,
        max: 1.0,
        default: 0.0,
        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
        steps: 2,
    });
    out
}

/// Per-pad runtime state. Everything the voice needs is snapshotted on trigger.
#[derive(Clone, Copy)]
struct PadState {
    active: bool,
    env: f32,
    env_coeff: f32,
    phase: f32,
    freq: f32,
    freq_target: f32,
    freq_coeff: f32,
    fm: [f32; 6],
    lp: f32,
    hp: f32,
    burst_left: u8,
    burst_timer: f32,
    burst_gap: f32,
    rng: u32,
    vel: f32,
    amp_l: f32,
    amp_r: f32,
    level: f32,
    noise_amt: f32,
    tone: f32,
    drive: f32,
    base: f32,
}

impl PadState {
    fn idle(seed: u32) -> Self {
        Self {
            active: false,
            env: 0.0,
            env_coeff: 0.0,
            phase: 0.0,
            freq: 0.0,
            freq_target: 0.0,
            freq_coeff: 0.0,
            fm: [0.0; 6],
            lp: 0.0,
            hp: 0.0,
            burst_left: 0,
            burst_timer: 0.0,
            burst_gap: 0.0,
            rng: seed | 1,
            vel: 0.0,
            amp_l: 0.0,
            amp_r: 0.0,
            level: 0.0,
            noise_amt: 0.0,
            tone: 0.0,
            drive: 0.0,
            base: 0.0,
        }
    }

    #[inline]
    fn noise(&mut self) -> f32 {
        self.rng = self.rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (self.rng >> 9) as f32 * (1.0 / 4_194_304.0) - 1.0
    }

    fn reset(&mut self) {
        let seed = self.rng;
        *self = Self::idle(seed);
    }
}

/// Plugin descriptor for the eight-pad drum machine.
pub struct DrumSynth {
    info: PluginInfo,
}

impl Default for DrumSynth {
    fn default() -> Self {
        Self::new()
    }
}

impl DrumSynth {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.drumsynth"),
                name: String::from("DrumSynth"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Drum"),
                description: String::from(
                    "Eight-pad synthesised drum machine: kick, snare, two hats, clap, tom, rim, cymbal.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for DrumSynth {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(DrumProcessor::new())
    }
}

/// Live drum machine instance.
pub struct DrumProcessor {
    sample_rate: f32,
    params: [f32; PADS * PAD_PARAMS],
    pads: [PadState; PADS],
}

impl Default for DrumProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl DrumProcessor {
    /// Builds a processor at the descriptor's default parameter values.
    pub fn new() -> Self {
        let mut params = [0.0f32; PADS * PAD_PARAMS];
        for (i, label) in LABELS.iter().enumerate() {
            let _ = label;
            let base = i * PAD_PARAMS;
            params[base + PITCH] = PITCH_DEFAULT[i];
            params[base + TONE] = TONE_DEFAULT[i];
            params[base + DECAY] = DECAY_DEFAULT[i];
            params[base + NOISE] = NOISE_DEFAULT[i];
            params[base + DRIVE] = DRIVE_DEFAULT[i];
            params[base + PAN] = PAN_DEFAULT[i];
            params[base + LEVEL] = LEVEL_DEFAULT[i];
        }
        Self {
            sample_rate: 48_000.0,
            params,
            pads: std::array::from_fn(|i| {
                PadState::idle(0x1234_5678u32.wrapping_add(i as u32 * 7919))
            }),
        }
    }

    /// Fires a pad from a MIDI note. Notes outside `36..=43` are ignored.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if note < FIRST_NOTE || note > FIRST_NOTE + (PADS as u8 - 1) {
            return;
        }
        let pad = (note - FIRST_NOTE) as usize;
        self.trigger(pad, velocity);
    }

    /// Stops one pad by MIDI note. Drums are one-shot, so this silences it.
    pub fn note_off(&mut self, note: u8) {
        if note < FIRST_NOTE || note > FIRST_NOTE + (PADS as u8 - 1) {
            return;
        }
        self.pads[(note - FIRST_NOTE) as usize].active = false;
    }

    /// Silences every pad immediately.
    pub fn all_off(&mut self) {
        for pad in self.pads.iter_mut() {
            pad.active = false;
            pad.env = 0.0;
        }
    }

    fn trigger(&mut self, idx: usize, velocity: u8) {
        let base = idx * PAD_PARAMS;
        let p = &self.params[base..base + PAD_PARAMS];
        let pitch = p[PITCH].clamp(20.0, 12_000.0);
        let decay = p[DECAY].clamp(0.005, 3.0);
        let vel = (velocity.max(1) as f32) / 127.0;
        let (amp_l, amp_r) = pan_gains(p[PAN]);
        let sr = self.sample_rate;
        let pad = &mut self.pads[idx];

        pad.active = true;
        pad.env = 1.0;
        pad.env_coeff = if idx == 4 {
            decay_coeff(decay.min(0.08), sr)
        } else {
            decay_coeff(decay, sr)
        };
        pad.base = pitch;
        pad.tone = p[TONE].clamp(0.0, 1.0);
        pad.noise_amt = p[NOISE].clamp(0.0, 1.0);
        pad.drive = p[DRIVE].clamp(0.0, 1.0);
        pad.level = p[LEVEL].clamp(0.0, 1.0);
        pad.vel = vel;
        pad.amp_l = amp_l;
        pad.amp_r = amp_r;
        pad.freq = match idx {
            0 => pitch * 4.0,
            5 => pitch * 1.6,
            _ => pitch,
        };
        pad.freq_target = pitch;
        pad.freq_coeff = 1.0 - (-1.0 / (0.035 * sr)).exp();
        pad.phase = 0.0;
        pad.fm = [0.0; 6];
        pad.lp = 0.0;
        pad.hp = 0.0;
        if idx == 4 {
            pad.burst_left = 3;
            pad.burst_timer = 0.0;
            pad.burst_gap = 0.011 * sr;
        } else {
            pad.burst_left = 0;
            pad.burst_timer = 0.0;
            pad.burst_gap = 0.0;
        }
        pad.rng = pad.rng.wrapping_add(0x9E37_79B9) | 1;
    }

    fn render(&mut self, idx: usize, sr: f32) -> (f32, f32) {
        let pad = &mut self.pads[idx];
        if !pad.active {
            return (0.0, 0.0);
        }
        let inv_sr = 1.0 / sr;
        let out: f32;

        match idx {
            0 => {
                pad.freq += (pad.freq_target - pad.freq) * pad.freq_coeff;
                pad.phase += pad.freq * inv_sr;
                if pad.phase >= 1.0 {
                    pad.phase -= 1.0;
                }
                let body = (pad.phase * TAU).sin();
                let harmonic = (pad.phase * 2.0 * TAU).sin() * pad.tone * 0.25;
                let click = pad.noise() * pad.env.powi(3) * 0.5;
                out = body * (0.85 + pad.tone * 0.3) + harmonic + click * pad.noise_amt;
            }
            1 => {
                let n = pad.noise();
                let a = 1.0 - (-TAU * 1800.0 * inv_sr).exp();
                pad.lp += (n - pad.lp) * a;
                let band = n - pad.lp;
                pad.phase += pad.base * 1.7 * inv_sr;
                if pad.phase >= 1.0 {
                    pad.phase -= 1.0;
                }
                let body = (pad.phase * TAU).sin();
                out = band * (0.5 + pad.tone * 0.5) * pad.noise_amt
                    + body * 0.55 * (1.0 - pad.noise_amt * 0.3);
            }
            2 | 3 => {
                let n = pad.noise();
                let fc = pad.base.clamp(2000.0, 15_000.0);
                let a = 1.0 - (-TAU * fc * inv_sr).exp();
                pad.lp += (n - pad.lp) * a;
                let hp = n - pad.lp;
                let metallic = if idx == 3 {
                    pad.phase += pad.base * 1.37 * inv_sr;
                    if pad.phase >= 1.0 {
                        pad.phase -= 1.0;
                    }
                    (pad.phase * TAU).sin() * 0.15 * pad.tone
                } else {
                    0.0
                };
                out = hp * (0.7 + 0.3 * pad.tone) * pad.noise_amt + metallic;
            }
            4 => {
                pad.burst_timer -= 1.0;
                if pad.burst_timer <= 0.0 && pad.burst_left > 0 {
                    pad.env = 1.0;
                    pad.burst_left -= 1;
                    pad.burst_timer = pad.burst_gap;
                }
                let n = pad.noise();
                let a1 = 1.0 - (-TAU * 1200.0 * inv_sr).exp();
                pad.lp += (n - pad.lp) * a1;
                let band = n - pad.lp;
                let a2 = 1.0 - (-TAU * 3500.0 * inv_sr).exp();
                pad.hp += (band - pad.hp) * a2;
                out = pad.hp * 1.6 * pad.noise_amt + band * 0.2;
            }
            5 => {
                pad.freq += (pad.freq_target - pad.freq) * pad.freq_coeff;
                pad.phase += pad.freq * inv_sr;
                if pad.phase >= 1.0 {
                    pad.phase -= 1.0;
                }
                let body = (pad.phase * TAU).sin();
                let attack = pad.noise() * pad.env.powi(5) * pad.noise_amt * 0.4;
                out = body * (0.8 + 0.2 * pad.tone) + attack;
            }
            6 => {
                pad.phase += pad.base * inv_sr;
                if pad.phase >= 1.0 {
                    pad.phase -= 1.0;
                }
                let body = (pad.phase * TAU).sin();
                let n = pad.noise();
                let fc = (pad.base * 2.0).clamp(2000.0, 15_000.0);
                let a = 1.0 - (-TAU * fc * inv_sr).exp();
                pad.lp += (n - pad.lp) * a;
                let hp = n - pad.lp;
                out = (body * 0.4 + hp * 0.9) * (0.5 + 0.5 * pad.tone) * pad.noise_amt.max(0.3);
            }
            _ => {
                // metallic FM cymbal
                pad.phase += pad.base * 1.7 * inv_sr;
                if pad.phase >= 1.0 {
                    pad.phase -= 1.0;
                }
                let modulator = (pad.phase * TAU).sin() * (1.0 + pad.tone * 3.0) * pad.env;
                const RATIOS: [f32; 6] = [1.0, 1.41, 1.93, 2.63, 3.37, 4.21];
                let mut metal = 0.0f32;
                for k in 0..6 {
                    pad.fm[k] += pad.base * RATIOS[k] * inv_sr;
                    if pad.fm[k] >= 1.0 {
                        pad.fm[k] -= 1.0;
                    }
                    metal += ((pad.fm[k] + modulator * 0.1) * TAU).sin() * (1.0 - k as f32 * 0.12);
                }
                metal *= 0.28;
                let n = pad.noise();
                let a = 1.0 - (-TAU * 6000.0 * inv_sr).exp();
                pad.lp += (n - pad.lp) * a;
                let hp = n - pad.lp;
                out = metal * (0.5 + pad.tone * 0.5) * 0.6 + hp * pad.noise_amt * 0.7;
            }
        }

        pad.env *= pad.env_coeff;
        if pad.env < 1.0e-4 && pad.burst_left == 0 {
            pad.active = false;
        }

        let shaped = (out * (1.0 + pad.drive * 5.0)).tanh() * pad.level * pad.vel;
        (shaped * pad.amp_l, shaped * pad.amp_r)
    }
}

impl Processor for DrumProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        for pad in self.pads.iter_mut() {
            pad.reset();
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let sr = self.sample_rate;
        for i in 0..frames {
            let mut left = 0.0f32;
            let mut right = 0.0f32;
            for pad in 0..PADS {
                let (l, r) = self.render(pad, sr);
                left += l;
                right += r;
            }
            buffer.left[i] = crate::util::soft_clip(left);
            buffer.right[i] = crate::util::soft_clip(right);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (id as usize) < self.params.len() {
            self.params[id as usize] = value;
            return;
        }
        match id {
            PARAM_TRIGGER => {
                if value.is_finite() && value >= 0.0 {
                    let note = value.floor() as i32;
                    if (0..=127).contains(&note) {
                        let frac = (value - value.floor()).clamp(0.0, 0.999);
                        let vel = ((frac * 1000.0).round() as i32).clamp(1, 127) as u8;
                        self.note_on(note as u8, vel);
                    }
                }
            }
            PARAM_ALL_OFF => {
                if value >= 0.5 {
                    self.all_off();
                }
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (id as usize) < self.params.len() {
            return self.params[id as usize];
        }
        0.0
    }

    fn reset(&mut self) {
        for pad in self.pads.iter_mut() {
            pad.reset();
        }
    }

    fn tail_seconds(&self) -> f32 {
        3.0
    }

    fn save_state(&self) -> Vec<u8> {
        crate::util::encode_params(b"DRM1", &self.params)
    }

    fn load_state(&mut self, data: &[u8]) {
        let _ = crate::util::decode_params(b"DRM1", &mut self.params, data);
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

    fn run(proc: &mut DrumProcessor, frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let c = ctx();
        let mut buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &c);
        (l, r)
    }

    #[test]
    fn parameter_table_has_56_pad_params() {
        let p = DrumSynth::new();
        let pad_params = p.info().params.iter().filter(|x| x.id < 100).count();
        assert_eq!(pad_params, 56);
        assert!(p.info().param(PARAM_TRIGGER).is_some());
        assert!(p.info().param(PARAM_ALL_OFF).is_some());
        assert_eq!(p.info().params.len(), 58);
        assert_eq!(p.info().category, "Drum");
    }

    #[test]
    fn every_pad_makes_sound() {
        let mut proc = DrumProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        for pad in 0..PADS {
            proc.note_on(FIRST_NOTE + pad as u8, 120);
            let (l, r) = run(&mut proc, 512);
            let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
            assert!(peak > 1.0e-4, "pad {pad} silent");
            proc.all_off();
        }
    }

    #[test]
    fn trigger_param_fires_pad() {
        let mut proc = DrumProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.set_param(PARAM_TRIGGER, 36.0 + 0.1);
        let (l, _) = run(&mut proc, 256);
        assert!(l.iter().any(|v| v.abs() > 1.0e-4));
        proc.set_param(PARAM_ALL_OFF, 1.0);
        let (l, _) = run(&mut proc, 256);
        assert!(l.iter().all(|v| v.abs() < 1.0e-6));
    }

    #[test]
    fn finite_and_bounded_over_a_second() {
        let mut proc = DrumProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        let mut seen = 0usize;
        for block in 0..94 {
            if block % 6 == 0 {
                proc.note_on(FIRST_NOTE + (block % PADS as usize) as u8, 100);
            }
            let (l, r) = run(&mut proc, 512);
            for v in l.iter().chain(r.iter()) {
                assert!(v.is_finite(), "non-finite sample");
                assert!(v.abs() <= 4.0, "out of range: {v}");
                if v.abs() > 1.0e-6 {
                    seen += 1;
                }
            }
        }
        assert!(seen > 0);
    }

    #[test]
    fn every_param_at_extremes_is_safe() {
        let p = DrumSynth::new();
        for info in p.info().params.iter() {
            for value in [info.min, info.max] {
                let mut proc = DrumProcessor::new();
                proc.prepare(48_000.0, MAX_BLOCK);
                proc.set_param(info.id, value);
                proc.note_on(
                    FIRST_NOTE + (info.id as usize / PAD_PARAMS) as u8 % PADS as u8,
                    127,
                );
                let (l, r) = run(&mut proc, 512);
                for v in l.iter().chain(r.iter()) {
                    assert!(
                        v.is_finite(),
                        "param {} value {value} produced {v}",
                        info.id
                    );
                }
            }
        }
    }

    #[test]
    fn state_roundtrip() {
        let mut a = DrumProcessor::new();
        a.set_param(0, 77.0);
        a.set_param(6, 0.33);
        let blob = a.save_state();
        let mut b = DrumProcessor::new();
        b.load_state(&blob);
        assert!((b.get_param(0) - 77.0).abs() < 1.0e-6);
        assert!((b.get_param(6) - 0.33).abs() < 1.0e-6);
        b.load_state(b"junk");
        assert!((b.get_param(0) - 77.0).abs() < 1.0e-6);
    }
}
