//! `studio.ferrous.autogun` — a procedural preset generator.
//!
//! One 32-bit "preset number" addresses 4,294,967,296 possible patches. The
//! seed is expanded by a fixed linear congruential generator into a complete
//! voice: a 2048-sample wavetable built from sixteen harmonics with a
//! character-dependent tilt, an oscillator blend, a detune amount, a filter
//! type/cutoff/resonance, an ADSR and an LFO.
//!
//! Because every derived value comes from the seed alone, two instances with
//! the same preset number and the same note events produce bit-identical
//! audio. That property is asserted in the test suite.
//!
//! # Triggering
//!
//! * Inherent: [`AutogunProcessor::note_on`] / [`AutogunProcessor::note_off`].
//! * Trait-visible fallback: parameter id [`PARAM_TRIGGER`] triggers a note
//!   packed as `note as f32 + velocity as f32 * 0.001`; parameter id
//!   [`PARAM_ALL_OFF`] releases every voice.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{decode_params, encode_params, midi_to_hz, soft_clip, Adsr, Rng, Svf, TAU};

/// Number of preset characters.
pub const CHARACTERS: usize = 8;

/// Wavetable length in samples.
pub const TABLE_LEN: usize = 2048;

/// Simultaneous voices.
pub const VOICES: usize = 8;

/// Parameter id that fires a note from a host automation lane.
///
/// Encode the note and velocity as `note as f32 + velocity as f32 * 0.001`.
pub const PARAM_TRIGGER: u32 = 100;

/// Parameter id that releases every voice.
pub const PARAM_ALL_OFF: u32 = 101;

const P_PRESET: u32 = 0;
const P_BRIGHTNESS: u32 = 1;
const P_MOVEMENT: u32 = 2;
const P_CHARACTER: u32 = 3;
const P_VOLUME: u32 = 4;

/// Character names shown in the browser.
pub const CHARACTER_LABELS: [&str; CHARACTERS] = [
    "Warm", "Bright", "Hollow", "Acid", "Glass", "Dust", "Sub", "Metal",
];

/// Builds the parameter table.
fn build_params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: P_PRESET,
            name: String::from("Preset Number"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.35,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo::unit_norm(P_BRIGHTNESS, "Brightness", 0.5),
        ParamInfo::unit_norm(P_MOVEMENT, "Movement", 0.35),
        ParamInfo {
            id: P_CHARACTER,
            name: String::from("Character"),
            unit: String::new(),
            min: 0.0,
            max: (CHARACTERS - 1) as f32,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: CHARACTERS as u32,
        },
        ParamInfo::unit_norm(P_VOLUME, "Volume", 0.7),
        ParamInfo {
            id: PARAM_TRIGGER,
            name: String::from("Trigger"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_ALL_OFF,
            name: String::from("All Notes Off"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE,
            steps: 0,
        },
    ]
}

/// Everything the seed derives.
#[derive(Clone, Copy, Debug)]
struct Derived {
    blend: f32,
    detune_cents: f32,
    filter_kind: u8,
    cutoff: f32,
    resonance: f32,
    attack: f32,
    decay: f32,
    sustain: f32,
    release: f32,
    lfo_rate: f32,
    lfo_depth: f32,
    lfo_target: u8,
}

impl Default for Derived {
    fn default() -> Self {
        Self {
            blend: 0.4,
            detune_cents: 12.0,
            filter_kind: 0,
            cutoff: 2_400.0,
            resonance: 1.2,
            attack: 0.005,
            decay: 0.2,
            sustain: 0.7,
            release: 0.3,
            lfo_rate: 3.0,
            lfo_depth: 0.2,
            lfo_target: 0,
        }
    }
}

/// Harmonic tilt applied before the table is summed.
fn character_tilt(character: usize, k: usize, random: f32) -> f32 {
    let n = (k + 1) as f32;
    match character {
        0 => 1.0 / n.powf(1.6),
        1 => 1.0 / n.powf(0.6),
        2 => {
            if k % 2 == 0 {
                1.0 / n
            } else {
                0.05 / n
            }
        }
        3 => (-((k as f32 - 5.0).powi(2)) / 6.0).exp(),
        4 => (1.0 / n.powf(0.8)) * (1.0 + 0.5 * (k as f32).sin()),
        5 => random * (0.4 + 0.6 * (k as f32 * 1.7).sin().abs()),
        6 => {
            if k < 4 {
                1.0 / n.powf(2.0)
            } else {
                0.0
            }
        }
        _ => random * (1.0 + (k % 3) as f32),
    }
}

/// One live Autogun instance.
pub struct AutogunProcessor {
    seed: u32,
    brightness: f32,
    movement: f32,
    character: usize,
    volume: f32,
    table: Vec<f32>,
    derived: Derived,
    voices: [Voice; VOICES],
    next_voice: usize,
    sample_rate: f32,
}

#[derive(Clone, Copy, Debug)]
struct Voice {
    note: u8,
    phase_a: f32,
    phase_b: f32,
    env: Adsr,
    filter: Svf,
    lfo_phase: f32,
    active: bool,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            note: 0,
            phase_a: 0.0,
            phase_b: 0.0,
            env: Adsr::default(),
            filter: Svf::default(),
            lfo_phase: 0.0,
            active: false,
        }
    }
}

impl Default for AutogunProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl AutogunProcessor {
    /// Builds an instance at the factory preset number.
    pub fn new() -> Self {
        let mut this = Self {
            seed: 0,
            brightness: 0.5,
            movement: 0.35,
            character: 0,
            volume: 0.7,
            table: vec![0.0; TABLE_LEN],
            derived: Derived::default(),
            voices: [Voice::default(); VOICES],
            next_voice: 0,
            sample_rate: 48_000.0,
        };
        this.set_seed_from_norm(0.35);
        this
    }

    /// Maps the normalised preset knob onto the 32-bit address space.
    fn set_seed_from_norm(&mut self, norm: f32) {
        let n = if norm.is_finite() {
            norm.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.seed = (n * 4_294_967_295.0) as u32;
        self.derive();
    }

    /// The current 32-bit preset number.
    pub fn seed(&self) -> u32 {
        self.seed
    }

    /// Expands the seed into parameters and the wavetable.
    fn derive(&mut self) {
        let mut rng = Rng::new(self.seed ^ 0x9e37_79b9);
        let blend = rng.unipolar();
        let detune = 4.0 + rng.unipolar() * 26.0;
        let kind = (rng.unipolar() * 3.0) as u8;
        let cutoff = 120.0 * (rng.unipolar() * 7.0).exp2();
        let res = 0.7 + rng.unipolar() * 6.0;
        let attack = 0.002 + rng.unipolar() * 0.2;
        let decay = 0.05 + rng.unipolar() * 0.6;
        let sustain = 0.25 + rng.unipolar() * 0.7;
        let release = 0.05 + rng.unipolar() * 1.2;
        let lfo_rate = 0.1 + rng.unipolar() * 8.0;
        let lfo_depth = rng.unipolar();
        let lfo_target = (rng.unipolar() * 3.0) as u8;
        let mut harm = [0.0f32; 16];
        for h in harm.iter_mut() {
            *h = rng.unipolar();
        }

        self.derived = Derived {
            blend,
            detune_cents: detune,
            filter_kind: kind,
            cutoff,
            resonance: res,
            attack,
            decay,
            sustain,
            release,
            lfo_rate,
            lfo_depth,
            lfo_target,
        };

        let mut peak = 0.0f32;
        for i in 0..TABLE_LEN {
            let t = i as f32 / TABLE_LEN as f32;
            let mut s = 0.0f32;
            for (k, h) in harm.iter().enumerate() {
                let amp = h * character_tilt(self.character, k, *h);
                s += amp * (TAU * (k as f32 + 1.0) * t).sin();
            }
            self.table[i] = s;
            peak = peak.max(s.abs());
        }
        if peak > 1.0e-6 {
            for v in self.table.iter_mut() {
                *v /= peak;
            }
        } else {
            self.table.fill(0.0);
        }
    }

    /// Starts a note.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            return;
        }
        let index = self.next_voice % VOICES;
        self.next_voice = (self.next_voice + 1) % VOICES;
        let v = &mut self.voices[index];
        v.note = note;
        v.phase_a = 0.0;
        v.phase_b = 0.0;
        v.lfo_phase = 0.0;
        v.active = true;
        v.env = Adsr::default();
        v.env.a = self.derived.attack;
        v.env.d = self.derived.decay;
        v.env.s = self.derived.sustain;
        v.env.r = self.derived.release;
        v.env.set_sample_rate(self.sample_rate);
        v.env.gate_on();
        v.filter.reset();
        v.filter.set(
            self.derived.cutoff,
            self.derived.resonance,
            self.sample_rate,
        );
    }

    /// Releases the voices holding `note`.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.note == note {
                v.env.gate_off();
            }
        }
    }

    /// Releases everything.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.active = false;
            v.env.hard_off();
        }
    }
}

/// Reads a wavetable with linear interpolation.
fn table_at(table: &[f32], phase: f32) -> f32 {
    if table.len() < 2 {
        return 0.0;
    }
    let p = phase - phase.floor();
    let x = p * table.len() as f32;
    let i0 = (x as usize) % table.len();
    let i1 = (i0 + 1) % table.len();
    let frac = x - x.floor();
    table[i0] + (table[i1] - table[i0]) * frac
}

/// Decodes a packed trigger value into `(note, velocity)`.
fn decode_trigger(value: f32) -> (u8, u8) {
    let v = if value.is_finite() { value } else { 0.0 };
    let note = v.floor().clamp(0.0, 127.0) as u8;
    let vel = ((v - v.floor()) * 1000.0).round().clamp(0.0, 127.0) as u8;
    (note, vel)
}

impl Processor for AutogunProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        for v in self.voices.iter_mut() {
            *v = Voice::default();
            v.env.set_sample_rate(self.sample_rate);
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = self.sample_rate;
        let bright = if self.brightness.is_finite() {
            self.brightness.clamp(0.0, 1.0)
        } else {
            0.5
        };
        let move_amt = if self.movement.is_finite() {
            self.movement.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let d = self.derived;
        let cutoff_base = (d.cutoff * (bright * 4.0 - 2.0).exp2()).clamp(40.0, sr * 0.45);
        let lfo_rate = d.lfo_rate * (0.25 + move_amt * 3.0);
        let lfo_depth = d.lfo_depth * move_amt;
        let lfo_inc = lfo_rate * frames as f32 / sr;

        for i in 0..frames {
            let mut out = 0.0f32;
            for v in self.voices.iter_mut() {
                if !v.active {
                    continue;
                }
                let env = v.env.next();
                if !v.env.is_active() {
                    v.active = false;
                    continue;
                }

                if i == 0 {
                    let lfo = (TAU * v.lfo_phase).sin() * lfo_depth;
                    let cutoff = match d.lfo_target {
                        0 | 2 => (cutoff_base * (lfo * 3.0).exp2()).clamp(40.0, sr * 0.45),
                        _ => cutoff_base,
                    };
                    v.filter.set(cutoff, d.resonance, sr);
                }

                let f0 = midi_to_hz(v.note as f32);
                let detune = (d.detune_cents / 1200.0).exp2();
                let fa = f0 * detune;
                let fb = f0 * 0.5 / detune;
                v.phase_a += fa / sr;
                if v.phase_a >= 1.0 {
                    v.phase_a -= 1.0;
                }
                v.phase_b += fb / sr;
                if v.phase_b >= 1.0 {
                    v.phase_b -= 1.0;
                }

                let table = table_at(&self.table, v.phase_a);
                let sine = (TAU * v.phase_b).sin();
                let blend = d.blend.clamp(0.0, 1.0);
                let osc = table * (1.0 - 0.6 * blend) + sine * 0.6 * blend;

                let (lp, bp, hp) = v.filter.process(osc);
                let filtered = match d.filter_kind {
                    0 => lp,
                    1 => bp,
                    _ => hp,
                };

                out += filtered * env;
                v.lfo_phase += lfo_inc;
                if v.lfo_phase >= 1.0 {
                    v.lfo_phase -= 1.0;
                }
            }
            let gain = if self.volume.is_finite() {
                self.volume.clamp(0.0, 1.0) * 0.5
            } else {
                0.0
            };
            let s = soft_clip(out * gain);
            buffer.left[i] = s;
            buffer.right[i] = s;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_PRESET => self.set_seed_from_norm(value),
            P_BRIGHTNESS => self.brightness = value,
            P_MOVEMENT => self.movement = value,
            P_CHARACTER => {
                let c = value.round().clamp(0.0, (CHARACTERS - 1) as f32) as usize;
                if c != self.character {
                    self.character = c;
                    self.derive();
                }
            }
            P_VOLUME => self.volume = value,
            PARAM_TRIGGER => {
                let (note, vel) = decode_trigger(value);
                if vel > 0 {
                    self.note_on(note, vel);
                }
            }
            PARAM_ALL_OFF => self.all_notes_off(),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_PRESET => self.seed as f32 / 4_294_967_295.0,
            P_BRIGHTNESS => self.brightness,
            P_MOVEMENT => self.movement,
            P_CHARACTER => self.character as f32,
            P_VOLUME => self.volume,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.all_notes_off();
    }

    fn tail_seconds(&self) -> f32 {
        2.0
    }

    fn save_state(&self) -> Vec<u8> {
        encode_params(&[
            self.get_param(P_PRESET),
            self.brightness,
            self.movement,
            self.character as f32,
            self.volume,
        ])
    }

    fn load_state(&mut self, data: &[u8]) {
        let mut flat = [0.0f32; 5];
        if !decode_params(data, &mut flat) {
            return;
        }
        self.set_seed_from_norm(flat[0]);
        self.brightness = flat[1];
        self.movement = flat[2];
        self.character = flat[3].round().clamp(0.0, (CHARACTERS - 1) as f32) as usize;
        self.volume = flat[4];
        self.derive();
    }
}

/// Descriptor for `studio.ferrous.autogun`.
pub struct Autogun {
    info: PluginInfo,
}

impl Default for Autogun {
    fn default() -> Self {
        Self::new()
    }
}

impl Autogun {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.autogun"),
                name: String::from("Autogun"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Procedural preset generator: 4,294,967,296 patches addressed by a 32-bit number.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// Builds a concrete instance, exposing the inherent note methods.
    pub fn create_instance(&self) -> AutogunProcessor {
        AutogunProcessor::new()
    }
}

impl Plugin for Autogun {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(self.create_instance())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::render;

    fn prepared(seed: f32) -> AutogunProcessor {
        let mut p = AutogunProcessor::new();
        p.prepare(48_000.0, 4096);
        p.set_param(P_PRESET, seed);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let a = Autogun::new();
        assert_eq!(a.info().params.len(), 7);
        assert_eq!(a.info().category, "Synth");
        assert_eq!(a.info().kind, PluginKind::Instrument);
    }

    #[test]
    fn seed_maps_full_range() {
        let mut p = AutogunProcessor::new();
        p.set_param(P_PRESET, 0.0);
        assert_eq!(p.seed(), 0);
        p.set_param(P_PRESET, 1.0);
        assert_eq!(p.seed(), u32::MAX);
    }

    #[test]
    fn same_seed_is_bit_identical() {
        let mut a = prepared(0.424_242);
        let mut b = prepared(0.424_242);
        assert_eq!(a.seed(), b.seed());
        a.note_on(60, 100);
        b.note_on(60, 100);
        let (al, ar) = render(&mut a, 48_000.0, 48_000, 120.0, 0.0, true);
        let (bl, br) = render(&mut b, 48_000.0, 48_000, 120.0, 0.0, true);
        for i in 0..al.len() {
            assert_eq!(al[i].to_bits(), bl[i].to_bits(), "left differs at {i}");
            assert_eq!(ar[i].to_bits(), br[i].to_bits(), "right differs at {i}");
        }
    }

    #[test]
    fn different_seed_differs() {
        let mut a = prepared(0.1);
        let mut b = prepared(0.9);
        a.note_on(60, 100);
        b.note_on(60, 100);
        let (al, _) = render(&mut a, 48_000.0, 8_000, 120.0, 0.0, true);
        let (bl, _) = render(&mut b, 48_000.0, 8_000, 120.0, 0.0, true);
        let diff = al
            .iter()
            .zip(bl.iter())
            .fold(0.0f32, |acc, (x, y)| acc.max((x - y).abs()));
        assert!(diff > 1.0e-4, "patches are indistinguishable: {diff}");
    }

    #[test]
    fn sounds_after_note_on() {
        let mut p = prepared(0.35);
        p.note_on(60, 110);
        let (l, r) = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak > 0.02, "peak {peak}");
    }

    #[test]
    fn silent_when_idle() {
        let mut p = prepared(0.35);
        let (l, r) = render(&mut p, 48_000.0, 4_800, 120.0, 0.0, true);
        assert!(l.iter().all(|v| *v == 0.0));
        assert!(r.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn finite_and_bounded() {
        let mut p = prepared(0.77);
        for n in 40..48 {
            p.note_on(n, 127);
        }
        let (l, r) = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        for v in l.iter().chain(r.iter()) {
            assert!(v.is_finite());
            assert!(v.abs() <= 4.0);
        }
    }

    #[test]
    fn every_param_extreme_is_finite() {
        let d = Autogun::new();
        let mut p = prepared(0.5);
        p.note_on(60, 100);
        for info in d.info().params.iter() {
            for v in [info.min, info.max] {
                p.set_param(info.id, v);
                let (l, r) = render(&mut p, 48_000.0, 512, 120.0, 0.0, true);
                assert!(l.iter().chain(r.iter()).all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn every_character_is_audible() {
        for c in 0..CHARACTERS {
            let mut p = prepared(0.2);
            p.set_param(P_CHARACTER, c as f32);
            p.note_on(57, 100);
            let (l, _) = render(&mut p, 48_000.0, 12_000, 120.0, 0.0, true);
            let peak = l.iter().fold(0.0f32, |a, b| a.max(b.abs()));
            assert!(peak > 0.005, "character {c} silent: {peak}");
        }
    }

    #[test]
    fn trigger_param_plays_a_note() {
        let mut p = prepared(0.5);
        p.set_param(PARAM_TRIGGER, 64.127);
        assert!(p.voices.iter().any(|v| v.active));
        p.set_param(PARAM_ALL_OFF, 1.0);
        assert!(p.voices.iter().all(|v| !v.active));
    }

    #[test]
    fn state_roundtrip() {
        let mut a = prepared(0.618);
        a.set_param(P_CHARACTER, 5.0);
        let bytes = a.save_state();
        let mut b = prepared(0.0);
        b.load_state(&bytes);
        assert_eq!(b.seed(), a.seed());
        assert_eq!(b.get_param(P_CHARACTER), 5.0);
    }
}
