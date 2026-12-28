//! `studio.ferrous.wavetraveller` — wavetable morphing synthesiser.
//!
//! Eight single-cycle tables of 2048 samples are generated procedurally at
//! construction: sine, triangle, saw, square, pulse, formant, a fixed-seed
//! noise-ish table and an organ stack. A morph position crossfades between
//! adjacent tables, and an LFO can scan the whole set so the timbre moves on
//! its own. Up to eight detuned unison voices run per note into a resonant
//! low-pass and an ADSR.
//!
//! # Triggering
//!
//! * Inherent: [`WaveTravellerProcessor::note_on`] / [`WaveTravellerProcessor::note_off`].
//! * Trait-visible fallback: parameter id [`PARAM_TRIGGER`] triggers a note
//!   packed as `note as f32 + velocity as f32 * 0.001`; parameter id
//!   [`PARAM_ALL_OFF`] releases every voice.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{decode_params, encode_params, midi_to_hz, soft_clip, Adsr, Rng, Svf, TAU};

/// Stored single-cycle tables.
pub const TABLES: usize = 8;

/// Samples per table.
pub const TABLE_LEN: usize = 2048;

/// Maximum unison voices.
pub const MAX_UNISON: usize = 8;

/// Polyphony.
pub const VOICES: usize = 8;

/// Parameter id that fires a note from a host automation lane.
///
/// Encode the note and velocity as `note as f32 + velocity as f32 * 0.001`.
pub const PARAM_TRIGGER: u32 = 100;

/// Parameter id that releases every voice.
pub const PARAM_ALL_OFF: u32 = 101;

const P_MORPH: u32 = 0;
const P_TABLE_COUNT: u32 = 1;
const P_LFO_RATE: u32 = 2;
const P_LFO_DEPTH: u32 = 3;
const P_UNISON: u32 = 4;
const P_DETUNE: u32 = 5;
const P_CUTOFF: u32 = 6;
const P_RESONANCE: u32 = 7;
const P_ATTACK: u32 = 8;
const P_DECAY: u32 = 9;
const P_SUSTAIN: u32 = 10;
const P_RELEASE: u32 = 11;
const P_VOLUME: u32 = 12;

/// Names of the eight built-in tables.
pub const TABLE_LABELS: [&str; TABLES] = [
    "Sine", "Triangle", "Saw", "Square", "Pulse", "Formant", "Noise", "Organ",
];

/// Builds the parameter table.
fn build_params() -> Vec<ParamInfo> {
    vec![
        ParamInfo::unit_norm(P_MORPH, "Morph", 0.0),
        ParamInfo {
            id: P_TABLE_COUNT,
            name: String::from("Table Count"),
            unit: String::new(),
            min: 1.0,
            max: TABLES as f32,
            default: TABLES as f32,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: TABLES as u32,
        },
        ParamInfo {
            id: P_LFO_RATE,
            name: String::from("LFO Rate"),
            unit: String::from("Hz"),
            min: 0.02,
            max: 20.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo::unit_norm(P_LFO_DEPTH, "LFO Depth", 0.0),
        ParamInfo {
            id: P_UNISON,
            name: String::from("Unison"),
            unit: String::new(),
            min: 1.0,
            max: MAX_UNISON as f32,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: MAX_UNISON as u32,
        },
        ParamInfo {
            id: P_DETUNE,
            name: String::from("Detune"),
            unit: String::from("ct"),
            min: 0.0,
            max: 50.0,
            default: 8.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: P_CUTOFF,
            name: String::from("Cutoff"),
            unit: String::from("Hz"),
            min: 40.0,
            max: 18_000.0,
            default: 12_000.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: P_RESONANCE,
            name: String::from("Resonance"),
            unit: String::new(),
            min: 0.5,
            max: 16.0,
            default: 0.9,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: P_ATTACK,
            name: String::from("Attack"),
            unit: String::from("s"),
            min: 0.001,
            max: 4.0,
            default: 0.01,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: P_DECAY,
            name: String::from("Decay"),
            unit: String::from("s"),
            min: 0.01,
            max: 4.0,
            default: 0.4,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo::unit_norm(P_SUSTAIN, "Sustain", 0.7),
        ParamInfo {
            id: P_RELEASE,
            name: String::from("Release"),
            unit: String::from("s"),
            min: 0.01,
            max: 6.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo::unit_norm(P_VOLUME, "Volume", 0.75),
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

/// Builds the eight procedural tables into one flat buffer.
fn build_tables() -> Vec<f32> {
    let mut out = vec![0.0f32; TABLES * TABLE_LEN];
    let mut rng = Rng::new(0x7ab1_e501);
    let mut noise_amps = [0.0f32; 24];
    for a in noise_amps.iter_mut() {
        *a = rng.unipolar();
    }
    for t in 0..TABLES {
        let base = t * TABLE_LEN;
        for i in 0..TABLE_LEN {
            let x = i as f32 / TABLE_LEN as f32;
            let v = match t {
                0 => (TAU * x).sin(),
                1 => 1.0 - 4.0 * (x - 0.5).abs(),
                2 => 2.0 * x - 1.0,
                3 => {
                    if x < 0.5 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                4 => {
                    if x < 0.25 {
                        1.0
                    } else {
                        -1.0
                    }
                }
                5 => {
                    // Three formant peaks over a saw-ish source.
                    let mut s = 0.0f32;
                    for k in 1..=16 {
                        let f = k as f32;
                        let a = (-((f - 4.0).powi(2)) / 8.0).exp()
                            + 0.6 * (-((f - 9.0).powi(2)) / 12.0).exp();
                        s += a * (TAU * f * x).sin() / f.sqrt();
                    }
                    s * 0.7
                }
                6 => {
                    let mut s = 0.0f32;
                    for k in 1..=24 {
                        s += noise_amps[k - 1] * (TAU * k as f32 * x).sin();
                    }
                    s * 0.35
                }
                _ => {
                    // Organ: fixed drawbar stack.
                    let bars: [(f32, f32); 6] = [
                        (1.0, 1.0),
                        (2.0, 0.7),
                        (3.0, 0.5),
                        (4.0, 0.35),
                        (6.0, 0.25),
                        (8.0, 0.18),
                    ];
                    bars.iter()
                        .map(|(f, a)| a * (TAU * f * x).sin())
                        .sum::<f32>()
                        * 0.6
                }
            };
            out[base + i] = v;
        }
        // Normalise each table to ±1.
        let peak = out[base..base + TABLE_LEN]
            .iter()
            .fold(0.0f32, |a, b| a.max(b.abs()));
        if peak > 1.0e-6 {
            for v in out[base..base + TABLE_LEN].iter_mut() {
                *v /= peak;
            }
        }
    }
    out
}

/// Reads one table with linear interpolation.
fn read_table(tables: &[f32], table: usize, phase: f32) -> f32 {
    let base = (table % TABLES) * TABLE_LEN;
    let p = phase - phase.floor();
    let x = p * TABLE_LEN as f32;
    let i0 = (x as usize) & (TABLE_LEN - 1);
    let i1 = (i0 + 1) & (TABLE_LEN - 1);
    let frac = x - x.floor();
    let a = tables[base + i0];
    let b = tables[base + i1];
    a + (b - a) * frac
}

/// One polyphonic voice.
#[derive(Clone, Copy, Debug)]
struct Voice {
    note: u8,
    phase: [f32; MAX_UNISON],
    env: Adsr,
    filter: Svf,
    active: bool,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            note: 0,
            phase: [0.0; MAX_UNISON],
            env: Adsr::default(),
            filter: Svf::default(),
            active: false,
        }
    }
}

/// One live Wave Traveller instance.
pub struct WaveTravellerProcessor {
    tables: Vec<f32>,
    voices: [Voice; VOICES],
    next_voice: usize,
    morph: f32,
    table_count: usize,
    lfo_rate: f32,
    lfo_depth: f32,
    unison: usize,
    detune: f32,
    cutoff: f32,
    resonance: f32,
    attack: f32,
    decay: f32,
    sustain: f32,
    release: f32,
    volume: f32,
    lfo_phase: f32,
    sample_rate: f32,
}

impl Default for WaveTravellerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl WaveTravellerProcessor {
    /// Builds an instance with the eight procedural tables ready.
    pub fn new() -> Self {
        Self {
            tables: build_tables(),
            voices: [Voice::default(); VOICES],
            next_voice: 0,
            morph: 0.0,
            table_count: TABLES,
            lfo_rate: 0.5,
            lfo_depth: 0.0,
            unison: 1,
            detune: 8.0,
            cutoff: 12_000.0,
            resonance: 0.9,
            attack: 0.01,
            decay: 0.4,
            sustain: 0.7,
            release: 0.5,
            volume: 0.75,
            lfo_phase: 0.0,
            sample_rate: 48_000.0,
        }
    }

    /// Reads a single stored table, for editors drawing the waveform.
    pub fn table_sample(&self, table: usize, index: usize) -> f32 {
        self.tables[(table % TABLES) * TABLE_LEN + (index % TABLE_LEN)]
    }

    /// The morphed sample for a phase in `0.0..1.0`, ignoring the LFO.
    pub fn morphed_sample(&self, phase: f32) -> f32 {
        let count = self.table_count.clamp(1, TABLES);
        let pos = self.morph.clamp(0.0, 1.0) * (count - 1) as f32;
        let i0 = pos.floor() as usize;
        let i1 = (i0 + 1).min(count - 1);
        let frac = pos - pos.floor();
        let a = read_table(&self.tables, i0, phase);
        let b = read_table(&self.tables, i1, phase);
        a + (b - a) * frac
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
        v.phase = [0.0; MAX_UNISON];
        v.active = true;
        v.env = Adsr::default();
        v.env.a = self.attack;
        v.env.d = self.decay;
        v.env.s = self.sustain;
        v.env.r = self.release;
        v.env.set_sample_rate(self.sample_rate);
        v.env.gate_on();
        v.filter.reset();
        v.filter.set(self.cutoff, self.resonance, self.sample_rate);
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

/// Decodes a packed trigger value into `(note, velocity)`.
fn decode_trigger(value: f32) -> (u8, u8) {
    let v = if value.is_finite() { value } else { 0.0 };
    let note = v.floor().clamp(0.0, 127.0) as u8;
    let vel = ((v - v.floor()) * 1000.0).round().clamp(0.0, 127.0) as u8;
    (note, vel)
}

impl Processor for WaveTravellerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        for v in self.voices.iter_mut() {
            *v = Voice::default();
            v.env.set_sample_rate(self.sample_rate);
        }
        self.lfo_phase = 0.0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = self.sample_rate;
        let count = self.table_count.clamp(1, TABLES);
        let unison = self.unison.clamp(1, MAX_UNISON);
        let detune = if self.detune.is_finite() {
            self.detune.clamp(0.0, 50.0)
        } else {
            0.0
        };
        let lfo_inc = self.lfo_rate.clamp(0.02, 20.0) / sr;
        let lfo_depth = if self.lfo_depth.is_finite() {
            self.lfo_depth.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let base_morph = if self.morph.is_finite() {
            self.morph.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let gain = if self.volume.is_finite() {
            self.volume.clamp(0.0, 1.0) * 0.35 / (unison as f32).sqrt()
        } else {
            0.0
        };

        for i in 0..frames {
            let lfo = (TAU * self.lfo_phase).sin() * lfo_depth;
            let pos = ((base_morph + lfo).clamp(0.0, 1.0)) * (count - 1) as f32;
            let i0 = pos.floor() as usize;
            let i1 = (i0 + 1).min(count - 1);
            let frac = pos - pos.floor();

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
                    v.filter.set(self.cutoff, self.resonance, sr);
                }
                let f0 = midi_to_hz(v.note as f32);
                let mut s = 0.0f32;
                for u in 0..unison {
                    let spread = if unison > 1 {
                        (u as f32 / (unison - 1) as f32) - 0.5
                    } else {
                        0.0
                    };
                    let cents = spread * 2.0 * detune;
                    let freq = f0 * (cents / 1200.0).exp2();
                    v.phase[u] += freq / sr;
                    if v.phase[u] >= 1.0 {
                        v.phase[u] -= 1.0;
                    }
                    let a = read_table(&self.tables, i0, v.phase[u]);
                    let b = read_table(&self.tables, i1, v.phase[u]);
                    s += a + (b - a) * frac;
                }
                let (lp, _, _) = v.filter.process(s);
                out += lp * env;
            }
            let y = soft_clip(out * gain);
            buffer.left[i] = y;
            buffer.right[i] = y;
            self.lfo_phase += lfo_inc;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_MORPH => self.morph = value,
            P_TABLE_COUNT => self.table_count = value.round().clamp(1.0, TABLES as f32) as usize,
            P_LFO_RATE => self.lfo_rate = value,
            P_LFO_DEPTH => self.lfo_depth = value,
            P_UNISON => self.unison = value.round().clamp(1.0, MAX_UNISON as f32) as usize,
            P_DETUNE => self.detune = value,
            P_CUTOFF => self.cutoff = value,
            P_RESONANCE => self.resonance = value,
            P_ATTACK => self.attack = value,
            P_DECAY => self.decay = value,
            P_SUSTAIN => self.sustain = value,
            P_RELEASE => self.release = value,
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
            P_MORPH => self.morph,
            P_TABLE_COUNT => self.table_count as f32,
            P_LFO_RATE => self.lfo_rate,
            P_LFO_DEPTH => self.lfo_depth,
            P_UNISON => self.unison as f32,
            P_DETUNE => self.detune,
            P_CUTOFF => self.cutoff,
            P_RESONANCE => self.resonance,
            P_ATTACK => self.attack,
            P_DECAY => self.decay,
            P_SUSTAIN => self.sustain,
            P_RELEASE => self.release,
            P_VOLUME => self.volume,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.all_notes_off();
        self.lfo_phase = 0.0;
    }

    fn tail_seconds(&self) -> f32 {
        6.0
    }

    fn save_state(&self) -> Vec<u8> {
        encode_params(&[
            self.morph,
            self.table_count as f32,
            self.lfo_rate,
            self.lfo_depth,
            self.unison as f32,
            self.detune,
            self.cutoff,
            self.resonance,
            self.attack,
            self.decay,
            self.sustain,
            self.release,
            self.volume,
        ])
    }

    fn load_state(&mut self, data: &[u8]) {
        let mut flat = [0.0f32; 13];
        if !decode_params(data, &mut flat) {
            return;
        }
        self.morph = flat[0];
        self.table_count = flat[1].round().clamp(1.0, TABLES as f32) as usize;
        self.lfo_rate = flat[2];
        self.lfo_depth = flat[3];
        self.unison = flat[4].round().clamp(1.0, MAX_UNISON as f32) as usize;
        self.detune = flat[5];
        self.cutoff = flat[6];
        self.resonance = flat[7];
        self.attack = flat[8];
        self.decay = flat[9];
        self.sustain = flat[10];
        self.release = flat[11];
        self.volume = flat[12];
    }
}

/// Descriptor for `studio.ferrous.wavetraveller`.
pub struct WaveTraveller {
    info: PluginInfo,
}

impl Default for WaveTraveller {
    fn default() -> Self {
        Self::new()
    }
}

impl WaveTraveller {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.wavetraveller"),
                name: String::from("Wave Traveller"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Eight procedural wavetables, morph crossfade, LFO table scanning and 8-voice unison.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// Builds a concrete instance, exposing the inherent note methods.
    pub fn create_instance(&self) -> WaveTravellerProcessor {
        WaveTravellerProcessor::new()
    }
}

impl Plugin for WaveTraveller {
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

    fn prepared() -> WaveTravellerProcessor {
        let mut p = WaveTravellerProcessor::new();
        p.prepare(48_000.0, 4096);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let w = WaveTraveller::new();
        assert_eq!(w.info().params.len(), 15);
        assert_eq!(w.info().category, "Synth");
    }

    #[test]
    fn tables_are_normalised_and_distinct() {
        let p = WaveTravellerProcessor::new();
        for t in 0..TABLES {
            let peak = (0..TABLE_LEN)
                .map(|i| p.table_sample(t, i).abs())
                .fold(0.0f32, f32::max);
            assert!((peak - 1.0).abs() < 1.0e-3, "table {t} peak {peak}");
        }
        let sine = p.table_sample(0, 512);
        let saw = p.table_sample(2, 512);
        assert!((sine - 1.0).abs() < 0.01, "sine {sine}");
        assert!((saw + 0.5).abs() < 0.01, "saw {saw}");
    }

    #[test]
    fn morph_crossfades() {
        let mut p = prepared();
        p.set_param(P_TABLE_COUNT, 8.0);
        p.set_param(P_MORPH, 0.0);
        let a = p.morphed_sample(0.25);
        p.set_param(P_MORPH, 1.0);
        let b = p.morphed_sample(0.25);
        assert!((a - b).abs() > 1.0e-3, "morph did not move: {a} {b}");
    }

    #[test]
    fn sounds_after_note_on() {
        let mut p = prepared();
        p.note_on(60, 110);
        let (l, r) = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak > 0.02, "peak {peak}");
    }

    #[test]
    fn silent_when_idle() {
        let mut p = prepared();
        let (l, r) = render(&mut p, 48_000.0, 4_800, 120.0, 0.0, true);
        assert!(l.iter().all(|v| *v == 0.0));
        assert!(r.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn finite_and_bounded() {
        let mut p = prepared();
        p.set_param(P_UNISON, 8.0);
        for n in 48..56 {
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
        let d = WaveTraveller::new();
        let mut p = prepared();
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
    fn lfo_scans_tables() {
        let mut p = prepared();
        p.set_param(P_MORPH, 0.0);
        p.set_param(P_LFO_DEPTH, 1.0);
        p.set_param(P_LFO_RATE, 8.0);
        p.note_on(60, 100);
        let (l, _) = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        let energy = |a: &[f32]| a.iter().map(|v| v.abs()).sum::<f32>() / a.len() as f32;
        let first = energy(&l[2_000..4_000]);
        let later = energy(&l[22_000..24_000]);
        let rel = (first - later).abs() / first.max(1.0e-6);
        assert!(rel > 0.02, "LFO did nothing: {first} vs {later}");
    }

    #[test]
    fn trigger_param_plays_a_note() {
        let mut p = prepared();
        p.set_param(PARAM_TRIGGER, 60.100);
        assert!(p.voices.iter().any(|v| v.active));
        p.set_param(PARAM_ALL_OFF, 1.0);
        assert!(p.voices.iter().all(|v| !v.active));
    }

    #[test]
    fn state_roundtrip() {
        let mut a = prepared();
        a.set_param(P_MORPH, 0.42);
        a.set_param(P_UNISON, 5.0);
        let bytes = a.save_state();
        let mut b = prepared();
        b.load_state(&bytes);
        assert_eq!(b.get_param(P_MORPH), 0.42);
        assert_eq!(b.get_param(P_UNISON), 5.0);
    }
}
