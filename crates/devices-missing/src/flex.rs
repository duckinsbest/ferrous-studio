//! `studio.ferrous.flex` — FLEX, a preset rompler with generated wavetables.
//!
//! Nothing is loaded from disk. Thirty-two presets are described by a compact
//! table (harmonic profile, filter, envelope, effect mix) and each preset's
//! 2048-sample wavetable is rendered deterministically during `prepare`. Two
//! instances on the same preset therefore produce bit-identical output: the
//! tables are a pure function of the preset index and the phases start at zero.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 7;
/// Number of built-in presets.
pub const PRESETS: usize = 32;
/// Wavetable length per preset.
pub const TABLE_LEN: usize = 2048;
/// Maximum simultaneous voices.
pub const POLYPHONY: usize = 32;

const P: [ParamDef; N] = [
    (0, "Preset", "", 0.0, 31.0, 0.0, F_AUTO | F_STEP, 32),
    (1, "Macro 1", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (2, "Macro 2", "", 0.0, 1.0, 0.0, F_AUTO | F_SMOOTH, 0),
    (3, "Brightness", "", 0.0, 1.0, 0.5, F_AUTO | F_SMOOTH, 0),
    (4, "Movement", "", 0.0, 1.0, 0.2, F_AUTO | F_SMOOTH, 0),
    (5, "Volume", "dB", -60.0, 12.0, -4.0, F_AUTO | F_SMOOTH, 0),
    (6, "Polyphony", "", 1.0, 32.0, 16.0, F_AUTO | F_STEP, 32),
];

/// One procedural preset recipe.
#[derive(Clone, Copy)]
struct Recipe {
    /// Relative amplitude of harmonic `n` is `1 / n^tilt`.
    tilt: f32,
    /// Odd-harmonic emphasis (square-like) versus all harmonics.
    odd: f32,
    /// Number of harmonics retained before the table is normalised.
    harmonics: u32,
    /// Base filter cutoff in Hz.
    cutoff: f32,
    /// Filter resonance 0..1.
    res: f32,
    /// Amplitude decay time in seconds.
    decay: f32,
    /// Sustain level 0..1.
    sustain: f32,
    /// Chorus / movement depth 0..1.
    chorus: f32,
    /// Detune of the second table oscillator in cents.
    detune: f32,
    /// Sub-octave mix 0..1.
    sub: f32,
}

const RECIPES: [Recipe; PRESETS] = [
    Recipe {
        tilt: 1.0,
        odd: 0.0,
        harmonics: 24,
        cutoff: 3200.0,
        res: 0.15,
        decay: 1.2,
        sustain: 0.55,
        chorus: 0.25,
        detune: 6.0,
        sub: 0.10,
    },
    Recipe {
        tilt: 0.7,
        odd: 0.8,
        harmonics: 20,
        cutoff: 2400.0,
        res: 0.25,
        decay: 0.9,
        sustain: 0.45,
        chorus: 0.15,
        detune: 4.0,
        sub: 0.15,
    },
    Recipe {
        tilt: 1.4,
        odd: 0.0,
        harmonics: 16,
        cutoff: 1400.0,
        res: 0.30,
        decay: 2.2,
        sustain: 0.65,
        chorus: 0.40,
        detune: 9.0,
        sub: 0.05,
    },
    Recipe {
        tilt: 0.5,
        odd: 0.0,
        harmonics: 32,
        cutoff: 5200.0,
        res: 0.10,
        decay: 0.6,
        sustain: 0.30,
        chorus: 0.10,
        detune: 3.0,
        sub: 0.00,
    },
    Recipe {
        tilt: 1.8,
        odd: 0.0,
        harmonics: 12,
        cutoff: 900.0,
        res: 0.45,
        decay: 3.0,
        sustain: 0.70,
        chorus: 0.55,
        detune: 12.0,
        sub: 0.20,
    },
    Recipe {
        tilt: 0.9,
        odd: 0.6,
        harmonics: 28,
        cutoff: 3600.0,
        res: 0.35,
        decay: 1.0,
        sustain: 0.40,
        chorus: 0.20,
        detune: 7.0,
        sub: 0.08,
    },
    Recipe {
        tilt: 1.1,
        odd: 0.0,
        harmonics: 22,
        cutoff: 2200.0,
        res: 0.20,
        decay: 1.6,
        sustain: 0.60,
        chorus: 0.30,
        detune: 5.0,
        sub: 0.12,
    },
    Recipe {
        tilt: 0.6,
        odd: 0.9,
        harmonics: 30,
        cutoff: 4600.0,
        res: 0.05,
        decay: 0.5,
        sustain: 0.25,
        chorus: 0.05,
        detune: 2.0,
        sub: 0.00,
    },
    Recipe {
        tilt: 1.6,
        odd: 0.3,
        harmonics: 14,
        cutoff: 1200.0,
        res: 0.50,
        decay: 2.6,
        sustain: 0.68,
        chorus: 0.60,
        detune: 14.0,
        sub: 0.18,
    },
    Recipe {
        tilt: 1.2,
        odd: 0.0,
        harmonics: 18,
        cutoff: 1800.0,
        res: 0.40,
        decay: 1.8,
        sustain: 0.58,
        chorus: 0.45,
        detune: 10.0,
        sub: 0.14,
    },
    Recipe {
        tilt: 0.8,
        odd: 0.5,
        harmonics: 26,
        cutoff: 3000.0,
        res: 0.22,
        decay: 1.1,
        sustain: 0.42,
        chorus: 0.22,
        detune: 6.5,
        sub: 0.09,
    },
    Recipe {
        tilt: 1.5,
        odd: 0.0,
        harmonics: 15,
        cutoff: 1500.0,
        res: 0.28,
        decay: 2.0,
        sustain: 0.62,
        chorus: 0.35,
        detune: 8.0,
        sub: 0.11,
    },
    Recipe {
        tilt: 0.4,
        odd: 0.0,
        harmonics: 36,
        cutoff: 6800.0,
        res: 0.08,
        decay: 0.4,
        sustain: 0.20,
        chorus: 0.08,
        detune: 1.5,
        sub: 0.00,
    },
    Recipe {
        tilt: 1.3,
        odd: 0.7,
        harmonics: 20,
        cutoff: 2600.0,
        res: 0.33,
        decay: 1.4,
        sustain: 0.52,
        chorus: 0.28,
        detune: 7.5,
        sub: 0.16,
    },
    Recipe {
        tilt: 1.0,
        odd: 0.2,
        harmonics: 24,
        cutoff: 2000.0,
        res: 0.18,
        decay: 1.7,
        sustain: 0.64,
        chorus: 0.38,
        detune: 5.5,
        sub: 0.07,
    },
    Recipe {
        tilt: 1.7,
        odd: 0.0,
        harmonics: 13,
        cutoff: 1000.0,
        res: 0.42,
        decay: 2.8,
        sustain: 0.72,
        chorus: 0.50,
        detune: 11.0,
        sub: 0.22,
    },
    Recipe {
        tilt: 0.75,
        odd: 0.0,
        harmonics: 34,
        cutoff: 4200.0,
        res: 0.12,
        decay: 0.8,
        sustain: 0.35,
        chorus: 0.12,
        detune: 3.5,
        sub: 0.04,
    },
    Recipe {
        tilt: 1.15,
        odd: 0.4,
        harmonics: 21,
        cutoff: 2500.0,
        res: 0.26,
        decay: 1.3,
        sustain: 0.48,
        chorus: 0.24,
        detune: 6.8,
        sub: 0.13,
    },
    Recipe {
        tilt: 0.65,
        odd: 1.0,
        harmonics: 25,
        cutoff: 3800.0,
        res: 0.16,
        decay: 0.7,
        sustain: 0.38,
        chorus: 0.18,
        detune: 4.5,
        sub: 0.05,
    },
    Recipe {
        tilt: 1.9,
        odd: 0.0,
        harmonics: 11,
        cutoff: 800.0,
        res: 0.55,
        decay: 3.2,
        sustain: 0.74,
        chorus: 0.65,
        detune: 15.0,
        sub: 0.24,
    },
    Recipe {
        tilt: 1.05,
        odd: 0.0,
        harmonics: 23,
        cutoff: 2100.0,
        res: 0.32,
        decay: 1.5,
        sustain: 0.56,
        chorus: 0.32,
        detune: 5.2,
        sub: 0.10,
    },
    Recipe {
        tilt: 0.55,
        odd: 0.6,
        harmonics: 29,
        cutoff: 5000.0,
        res: 0.06,
        decay: 0.55,
        sustain: 0.28,
        chorus: 0.06,
        detune: 2.5,
        sub: 0.02,
    },
    Recipe {
        tilt: 1.45,
        odd: 0.0,
        harmonics: 17,
        cutoff: 1300.0,
        res: 0.48,
        decay: 2.4,
        sustain: 0.66,
        chorus: 0.58,
        detune: 13.0,
        sub: 0.19,
    },
    Recipe {
        tilt: 0.95,
        odd: 0.3,
        harmonics: 27,
        cutoff: 3400.0,
        res: 0.24,
        decay: 1.05,
        sustain: 0.44,
        chorus: 0.26,
        detune: 7.2,
        sub: 0.08,
    },
    Recipe {
        tilt: 1.25,
        odd: 0.0,
        harmonics: 19,
        cutoff: 1700.0,
        res: 0.38,
        decay: 1.9,
        sustain: 0.60,
        chorus: 0.42,
        detune: 9.5,
        sub: 0.15,
    },
    Recipe {
        tilt: 0.85,
        odd: 0.0,
        harmonics: 31,
        cutoff: 4000.0,
        res: 0.14,
        decay: 0.75,
        sustain: 0.33,
        chorus: 0.14,
        detune: 4.2,
        sub: 0.03,
    },
    Recipe {
        tilt: 1.55,
        odd: 0.5,
        harmonics: 16,
        cutoff: 1150.0,
        res: 0.52,
        decay: 2.7,
        sustain: 0.70,
        chorus: 0.62,
        detune: 12.5,
        sub: 0.21,
    },
    Recipe {
        tilt: 1.0,
        odd: 0.0,
        harmonics: 22,
        cutoff: 2300.0,
        res: 0.20,
        decay: 1.45,
        sustain: 0.54,
        chorus: 0.30,
        detune: 6.2,
        sub: 0.11,
    },
    Recipe {
        tilt: 0.7,
        odd: 0.2,
        harmonics: 33,
        cutoff: 5600.0,
        res: 0.09,
        decay: 0.5,
        sustain: 0.24,
        chorus: 0.09,
        detune: 1.8,
        sub: 0.01,
    },
    Recipe {
        tilt: 1.35,
        odd: 0.0,
        harmonics: 18,
        cutoff: 1600.0,
        res: 0.44,
        decay: 2.1,
        sustain: 0.63,
        chorus: 0.48,
        detune: 10.5,
        sub: 0.17,
    },
    Recipe {
        tilt: 0.9,
        odd: 0.7,
        harmonics: 26,
        cutoff: 3100.0,
        res: 0.28,
        decay: 1.15,
        sustain: 0.46,
        chorus: 0.22,
        detune: 6.6,
        sub: 0.09,
    },
    Recipe {
        tilt: 1.2,
        odd: 0.1,
        harmonics: 20,
        cutoff: 1900.0,
        res: 0.36,
        decay: 1.75,
        sustain: 0.59,
        chorus: 0.40,
        detune: 8.8,
        sub: 0.14,
    },
];

fn build_table(recipe: &Recipe, out: &mut [f32]) {
    let n = out.len();
    let mut partials = vec![0.0f32; n];
    let mut rng = Rng::new(0xface_b00c ^ recipe.harmonics);
    for h in 1..=recipe.harmonics {
        let hf = h as f32;
        let mut amp = 1.0 / hf.powf(recipe.tilt);
        if recipe.odd > 0.0 {
            let odd = if h % 2 == 1 { 1.0 } else { 1.0 - recipe.odd };
            amp *= odd;
        }
        if hf > 8.0 {
            amp *= 1.0 - 0.35 * rng.unipolar();
        }
        if amp < 1e-5 {
            continue;
        }
        let phase_off = rng.unipolar() * 0.15;
        for (i, slot) in partials.iter_mut().enumerate() {
            let t = i as f32 / n as f32;
            *slot += (core::f32::consts::TAU * (t * hf + phase_off)).sin() * amp;
        }
    }
    let mut peak = 0.0f32;
    for v in partials.iter() {
        peak = peak.max(v.abs());
    }
    if peak > 1e-9 {
        for (o, v) in out.iter_mut().zip(partials.iter()) {
            *o = v / peak;
        }
    } else {
        for o in out.iter_mut() {
            *o = 0.0;
        }
    }
}

#[derive(Clone)]
struct FlexVoice {
    active: bool,
    gate: bool,
    note: u8,
    vel: f32,
    phase: f32,
    phase2: f32,
    sub_phase: f32,
    inc: f32,
    inc2: f32,
    env: Env,
    filt: Svf,
    age: u32,
}

impl FlexVoice {
    fn new() -> Self {
        Self {
            active: false,
            gate: false,
            note: 60,
            vel: 0.0,
            phase: 0.0,
            phase2: 0.0,
            sub_phase: 0.0,
            inc: 0.0,
            inc2: 0.0,
            env: Env::new(48_000.0),
            filt: Svf::new(),
            age: 0,
        }
    }
}

/// FLEX plugin descriptor.
pub struct FlexPlugin {
    info: PluginInfo,
}

impl Default for FlexPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl FlexPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.flex"),
                name: String::from("FLEX"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Preset rompler with 32 procedurally generated wavetables and a per-preset filter and envelope.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for FlexPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FlexProcessor::new())
    }
}

/// Live FLEX instance.
pub struct FlexProcessor {
    params: [f32; N],
    sr: f32,
    tables: Vec<f32>,
    voices: Vec<FlexVoice>,
    chorus_buf: Vec<f32>,
    chorus_write: usize,
    lfo: f32,
    active_count: usize,
}

impl Default for FlexProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl FlexProcessor {
    /// Creates an instance with defaults and no tables yet (built in `prepare`).
    pub fn new() -> Self {
        let mut voices = Vec::with_capacity(POLYPHONY);
        for _ in 0..POLYPHONY {
            voices.push(FlexVoice::new());
        }
        Self {
            params: default_values(&P),
            sr: 48_000.0,
            tables: vec![0.0; PRESETS * TABLE_LEN],
            voices,
            chorus_buf: vec![0.0; 4096],
            chorus_write: 0,
            lfo: 0.0,
            active_count: 0,
        }
    }

    /// Rebuilds every preset wavetable. Called from `prepare`; deterministic.
    fn rebuild_tables(&mut self) {
        let mut scratch = vec![0.0f32; TABLE_LEN];
        for (i, recipe) in RECIPES.iter().enumerate() {
            build_table(recipe, &mut scratch);
            let base = i * TABLE_LEN;
            self.tables[base..base + TABLE_LEN].copy_from_slice(&scratch);
        }
    }

    fn preset_index(&self) -> usize {
        (clampf(self.params[0], 0.0, (PRESETS - 1) as f32).round() as usize).min(PRESETS - 1)
    }

    fn poly_limit(&self) -> usize {
        (clampf(self.params[6], 1.0, POLYPHONY as f32).round() as usize).clamp(1, POLYPHONY)
    }

    /// Starts a note.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let note = note.clamp(0, 127);
        let limit = self.poly_limit();
        let mut used = 0usize;
        for v in self.voices.iter() {
            if v.active {
                used += 1;
            }
        }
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
        if used >= limit {
            idx = idx.or(Some(0));
        }
        let i = idx.unwrap_or(0);
        let recipe = &RECIPES[self.preset_index()];
        let detune = (recipe.detune / 1200.0).exp2();
        let f = note_to_hz(note as f32).max(20.0);
        let v = &mut self.voices[i];
        v.note = note;
        v.vel = (velocity as f32 / 127.0).clamp(0.0, 1.0);
        v.phase = 0.0;
        v.phase2 = 0.0;
        v.sub_phase = 0.0;
        v.inc = (f / self.sr).clamp(0.0, 0.49);
        v.inc2 = (f * detune / self.sr).clamp(0.0, 0.49);
        v.env.gate_on();
        v.env.set(0.004, recipe.decay, recipe.sustain, 0.25);
        v.filt.reset();
        v.gate = true;
        v.active = true;
        v.age = 0;
    }

    /// Releases a note.
    pub fn note_off(&mut self, note: u8) {
        for v in self.voices.iter_mut() {
            if v.active && v.gate && v.note == note {
                v.gate = false;
                v.env.gate_off();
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

impl Processor for FlexProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1000.0);
        let need = (self.sr * 0.05) as usize + 8;
        if self.chorus_buf.len() < need {
            self.chorus_buf.resize(need, 0.0);
        } else {
            for s in self.chorus_buf.iter_mut() {
                *s = 0.0;
            }
        }
        self.rebuild_tables();
        for v in self.voices.iter_mut() {
            v.env.set_sample_rate(self.sr);
        }
        self.chorus_write = 0;
        self.lfo = 0.0;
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
        let preset = self.preset_index();
        let recipe = RECIPES[preset];
        let table = &self.tables[preset * TABLE_LEN..(preset + 1) * TABLE_LEN];
        let macro1 = clampf(self.params[1], 0.0, 1.0);
        let macro2 = clampf(self.params[2], 0.0, 1.0);
        let bright = clampf(self.params[3], 0.0, 1.0);
        let movement = clampf(self.params[4], 0.0, 1.0);
        let vol = 10f32.powf(clampf(self.params[5], -60.0, 12.0) / 20.0);
        let limit = self.poly_limit();
        let cutoff = clampf(
            recipe.cutoff * (0.5 + 1.5 * bright) * (0.6 + 0.8 * macro1),
            60.0,
            sr * 0.45,
        );
        let res = clampf(recipe.res + 0.3 * macro2, 0.0, 0.95);
        let chorus_mix = clampf(recipe.chorus + 0.4 * macro2, 0.0, 1.0);
        let sub_mix = recipe.sub;
        let lfo_inc = (0.2 + 3.0 * movement) / sr;
        let cb_len = self.chorus_buf.len();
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
        let mut count = 0usize;
        for i in 0..frames {
            self.lfo += lfo_inc;
            if self.lfo >= 1.0 {
                self.lfo -= 1.0;
            }
            let lfo = (self.lfo * core::f32::consts::TAU).sin();
            let mut sum = 0.0f32;
            for v in self.voices.iter_mut().take(limit) {
                if !v.active {
                    continue;
                }
                let inc = v.inc * (1.0 + movement * 0.004 * lfo);
                let mut s = table_lookup(table, v.phase);
                v.phase += inc;
                if v.phase >= 1.0 {
                    v.phase -= 1.0;
                }
                s += table_lookup(table, v.phase2) * 0.6;
                v.phase2 += v.inc2 * (1.0 - movement * 0.004 * lfo);
                if v.phase2 >= 1.0 {
                    v.phase2 -= 1.0;
                }
                let sub = (v.sub_phase * core::f32::consts::TAU).sin();
                v.sub_phase += inc * 0.5;
                if v.sub_phase >= 1.0 {
                    v.sub_phase -= 1.0;
                }
                s = s * 0.6 + sub * sub_mix;
                v.filt.set(sr, cutoff * (1.0 + 0.25 * movement * lfo), res);
                let fs = v.filt.process(s, 0);
                let e = v.env.next();
                sum += fs * e * v.vel;
                v.age = v.age.saturating_add(1);
                if !v.env.is_active() {
                    v.active = false;
                    v.gate = false;
                }
            }
            count += 1;
            let d = self.chorus_buf[self.chorus_write];
            self.chorus_buf[self.chorus_write] = sum.clamp(-4.0, 4.0);
            self.chorus_write = if self.chorus_write + 1 >= cb_len {
                0
            } else {
                self.chorus_write + 1
            };
            let out = sanitize_sample((sum + d * chorus_mix * 0.5) * vol * 0.5, 4.0);
            buffer.left[i] = out;
            buffer.right[i] = out;
        }
        let _ = count;
        self.active_count = self.voices.iter().filter(|v| v.active).count();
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
            if idx == 0 {
                // preset switch silences voices so the new table starts clean
                for v in self.voices.iter_mut() {
                    v.active = false;
                    v.gate = false;
                    v.env.reset();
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
            v.env.reset();
            v.filt.reset();
            v.phase = 0.0;
            v.phase2 = 0.0;
        }
        for s in self.chorus_buf.iter_mut() {
            *s = 0.0;
        }
        self.chorus_write = 0;
        self.lfo = 0.0;
    }

    fn tail_seconds(&self) -> f32 {
        RECIPES[self.preset_index()].decay + 0.5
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
    fn thirty_two_presets() {
        assert_eq!(RECIPES.len(), 32);
        assert_eq!(PRESETS, 32);
    }

    #[test]
    fn tables_are_normalised_and_distinct() {
        let mut a = vec![0.0f32; TABLE_LEN];
        let mut b = vec![0.0f32; TABLE_LEN];
        build_table(&RECIPES[0], &mut a);
        build_table(&RECIPES[1], &mut b);
        let peak = a.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert!((peak - 1.0).abs() < 1e-3, "peak {peak}");
        let diff = a
            .iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(diff > 1e-3, "presets 0 and 1 have identical tables");
    }
}
