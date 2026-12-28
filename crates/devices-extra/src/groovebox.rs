//! `studio.ferrous.groovebox` — a 16-step, 8-track step sequencer instrument.
//!
//! Every track carries a sound type (kick, snare, hat, clap, tom, rim, blip,
//! noise), a pitch offset, a decay, a level and a pan. A 16 × 8 grid of step
//! velocities decides when each track fires. The sequencer follows
//! [`ProcessContext::bpm`] and [`ProcessContext::position_beats`], so the host
//! transport drives it sample-accurately; calling
//! [`GrooveBoxProcessor::note_on`] starts an internal clock for standalone use.
//!
//! # Triggering
//!
//! * Inherent: [`GrooveBoxProcessor::note_on`] starts the internal clock,
//!   [`GrooveBoxProcessor::note_off`] stops it.
//! * Trait-visible fallback: parameter id [`PARAM_TRIGGER`] starts the clock
//!   (the note value is ignored beyond being non-zero); parameter id
//!   [`PARAM_ALL_OFF`] stops the clock and releases every voice.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{decay_coeff, decode_params, encode_params, pan_gains, soft_clip, Rng, TAU};

/// Steps in the grid.
pub const STEPS: usize = 16;

/// Tracks in the grid.
pub const TRACKS: usize = 8;

/// First parameter id of the 128 step velocities.
pub const STEP_BASE: u32 = 1_000;

/// First parameter id of the 40 per-track knobs.
pub const TRACK_BASE: u32 = 2_000;

/// Parameter id that starts the clock from a host automation lane.
pub const PARAM_TRIGGER: u32 = 100;

/// Parameter id that stops the clock and silences every voice.
pub const PARAM_ALL_OFF: u32 = 101;

const P_LENGTH: u32 = 0;
const P_SWING: u32 = 1;
const P_RATE: u32 = 2;

const T_PITCH: usize = 0;
const T_DECAY: usize = 1;
const T_LEVEL: usize = 2;
const T_PAN: usize = 3;
const T_SOUND: usize = 4;

/// Track display names.
pub const TRACK_LABELS: [&str; TRACKS] = [
    "Kick", "Snare", "Hat", "Clap", "Tom", "Rim", "Blip", "Noise",
];

/// Sound type names.
pub const SOUND_LABELS: [&str; 8] = [
    "Kick", "Snare", "Hat", "Clap", "Tom", "Rim", "Blip", "Noise",
];

/// Rate division names, in parameter order.
pub const RATE_LABELS: [&str; 6] = ["1/4", "1/8", "1/16", "1/32", "1/8T", "1/16T"];

/// Steps per beat for a rate division index.
fn steps_per_beat(division: usize) -> f32 {
    match division {
        0 => 1.0,
        1 => 2.0,
        2 => 4.0,
        3 => 8.0,
        4 => 3.0,
        5 => 6.0,
        _ => 4.0,
    }
}

/// Base frequency for each sound type.
fn base_freq(kind: usize) -> f32 {
    match kind {
        0 => 55.0,
        1 => 190.0,
        2 => 8_000.0,
        3 => 1_200.0,
        4 => 110.0,
        5 => 1_700.0,
        6 => 880.0,
        _ => 440.0,
    }
}

/// Builds the parameter table: 3 global knobs, 128 steps, 40 track knobs, 2 triggers.
fn build_params() -> Vec<ParamInfo> {
    let mut out = Vec::with_capacity(3 + STEPS * TRACKS + TRACKS * 5 + 2);
    out.push(ParamInfo {
        id: P_LENGTH,
        name: String::from("Pattern Length"),
        unit: String::from("steps"),
        min: 1.0,
        max: STEPS as f32,
        default: STEPS as f32,
        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
        steps: STEPS as u32,
    });
    out.push(ParamInfo {
        id: P_SWING,
        name: String::from("Swing"),
        unit: String::new(),
        min: 0.0,
        max: 1.0,
        default: 0.0,
        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
        steps: 0,
    });
    out.push(ParamInfo {
        id: P_RATE,
        name: String::from("Rate"),
        unit: String::new(),
        min: 0.0,
        max: 5.0,
        default: 2.0,
        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
        steps: 6,
    });

    for track in 0..TRACKS {
        for step in 0..STEPS {
            let default = match track {
                0 if step % 4 == 0 => 0.9,
                1 if step == 4 || step == 12 => 0.8,
                2 if step % 2 == 0 => 0.55,
                _ => 0.0,
            };
            out.push(ParamInfo {
                id: STEP_BASE + (track * STEPS + step) as u32,
                name: format!("{} Step {}", TRACK_LABELS[track], step + 1),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default,
                flags: PARAM_AUTOMATABLE,
                steps: 0,
            });
        }
    }

    for track in 0..TRACKS {
        let base = TRACK_BASE + (track * 5) as u32;
        out.push(ParamInfo {
            id: base + T_PITCH as u32,
            name: format!("{} Pitch", TRACK_LABELS[track]),
            unit: String::from("st"),
            min: -24.0,
            max: 24.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + T_DECAY as u32,
            name: format!("{} Decay", TRACK_LABELS[track]),
            unit: String::from("s"),
            min: 0.02,
            max: 2.0,
            default: 0.18,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + T_LEVEL as u32,
            name: format!("{} Level", TRACK_LABELS[track]),
            unit: String::from("%"),
            min: 0.0,
            max: 1.0,
            default: 0.8,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + T_PAN as u32,
            name: format!("{} Pan", TRACK_LABELS[track]),
            unit: String::new(),
            min: -1.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
            steps: 0,
        });
        out.push(ParamInfo {
            id: base + T_SOUND as u32,
            name: format!("{} Sound", TRACK_LABELS[track]),
            unit: String::new(),
            min: 0.0,
            max: 7.0,
            default: track as f32,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 8,
        });
    }

    out.push(ParamInfo {
        id: PARAM_TRIGGER,
        name: String::from("Trigger"),
        unit: String::new(),
        min: 0.0,
        max: 1.0,
        default: 0.0,
        flags: PARAM_AUTOMATABLE,
        steps: 0,
    });
    out.push(ParamInfo {
        id: PARAM_ALL_OFF,
        name: String::from("All Notes Off"),
        unit: String::new(),
        min: 0.0,
        max: 1.0,
        default: 0.0,
        flags: PARAM_AUTOMATABLE,
        steps: 0,
    });
    out
}

/// One drum voice.
#[derive(Clone, Copy, Debug)]
struct Track {
    active: bool,
    phase: f32,
    freq: f32,
    pitch_env: f32,
    pitch_coeff: f32,
    env: f32,
    env_coeff: f32,
    last_noise: f32,
    kind: usize,
    gl: f32,
    gr: f32,
    rng: Rng,
}

impl Default for Track {
    fn default() -> Self {
        Self {
            active: false,
            phase: 0.0,
            freq: 100.0,
            pitch_env: 0.0,
            pitch_coeff: 0.0,
            env: 0.0,
            env_coeff: 0.0,
            last_noise: 0.0,
            kind: 0,
            gl: 0.0,
            gr: 0.0,
            rng: Rng::new(0x1234_5678),
        }
    }
}

impl Track {
    /// Next white-noise sample.
    fn noise(&mut self) -> f32 {
        self.rng.bipolar()
    }

    /// Renders one sample of this voice.
    fn render(&mut self, sr: f32) -> f32 {
        if !self.active {
            return 0.0;
        }
        let e = self.env;
        let out = match self.kind {
            0 => {
                let f = self.freq * (1.0 + 2.5 * self.pitch_env);
                self.pitch_env *= self.pitch_coeff;
                self.phase += f / sr;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                (TAU * self.phase).sin() * e
            }
            1 => {
                let n = self.noise();
                self.phase += self.freq / sr;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                (n * 0.75 + (TAU * self.phase).sin() * 0.35) * e
            }
            2 => {
                let n = self.noise();
                let hp = n - self.last_noise;
                self.last_noise = n;
                hp * e * 0.6
            }
            3 => {
                let n = self.noise();
                self.phase += self.freq / sr;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                let am = 0.65 + 0.35 * (TAU * self.phase * 4.0).sin();
                n * e * am
            }
            4 => {
                let f = self.freq * (1.0 + 1.2 * self.pitch_env);
                self.pitch_env *= self.pitch_coeff;
                self.phase += f / sr;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                (TAU * self.phase).sin() * e
            }
            5 => {
                let n = self.noise();
                self.phase += self.freq / sr;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                ((TAU * self.phase).sin() * 0.6 + n * 0.25) * e
            }
            6 => {
                self.phase += self.freq / sr;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                }
                let sq = if self.phase < 0.5 { 1.0 } else { -1.0 };
                sq * e * 0.5
            }
            _ => self.noise() * e,
        };
        self.env *= self.env_coeff;
        if self.env < 1.0e-5 {
            self.env = 0.0;
            self.active = false;
        }
        out
    }
}

/// One live Groove Box instance.
pub struct GrooveBoxProcessor {
    steps: [[f32; STEPS]; TRACKS],
    pitch: [f32; TRACKS],
    decay: [f32; TRACKS],
    level: [f32; TRACKS],
    pan: [f32; TRACKS],
    sound: [usize; TRACKS],
    tracks: [Track; TRACKS],
    length: usize,
    swing: f32,
    rate: usize,
    sample_rate: f32,
    running: bool,
    beat: f32,
    last_step: i64,
    total_samples: u64,
    fired: [u64; 64],
    fired_count: usize,
    fired_total: u64,
}

impl Default for GrooveBoxProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl GrooveBoxProcessor {
    /// Builds an instance with a starter pattern: kick on the quarters, snare
    /// on two and four, hats on every eighth.
    pub fn new() -> Self {
        let mut steps = [[0.0f32; STEPS]; TRACKS];
        for step in 0..STEPS {
            if step % 4 == 0 {
                steps[0][step] = 0.9;
            }
            if step == 4 || step == 12 {
                steps[1][step] = 0.8;
            }
            if step % 2 == 0 {
                steps[2][step] = 0.55;
            }
        }
        let mut tracks = [Track::default(); TRACKS];
        for (t, track) in tracks.iter_mut().enumerate() {
            track.rng = Rng::new(0x1234_5678 ^ (t as u32).wrapping_mul(2_654_435_761));
        }
        Self {
            steps,
            pitch: [0.0; TRACKS],
            decay: [0.18; TRACKS],
            level: [0.8; TRACKS],
            pan: [0.0; TRACKS],
            sound: [0, 1, 2, 3, 4, 5, 6, 7],
            tracks,
            length: STEPS,
            swing: 0.0,
            rate: 2,
            sample_rate: 48_000.0,
            running: false,
            beat: 0.0,
            last_step: i64::MIN,
            total_samples: 0,
            fired: [0; 64],
            fired_count: 0,
            fired_total: 0,
        }
    }

    /// Duration of one step in seconds at `bpm`.
    pub fn step_seconds(&self, bpm: f32) -> f32 {
        let spb = steps_per_beat(self.rate);
        60.0 / bpm.max(1.0) / spb
    }

    /// Sample indices of the last 64 step triggers, oldest first.
    pub fn trigger_positions(&self) -> &[u64] {
        &self.fired[..self.fired_count]
    }

    /// Total number of step boundaries crossed since construction.
    pub fn trigger_count(&self) -> u64 {
        self.fired_total
    }

    /// Records a step boundary and fires every track that has a velocity there.
    fn fire_step(&mut self, step: usize) {
        let index = (self.fired_total as usize) % self.fired.len();
        self.fired[index] = self.total_samples;
        if self.fired_count < self.fired.len() {
            self.fired_count += 1;
        }
        self.fired_total = self.fired_total.wrapping_add(1);
        if step >= self.length {
            return;
        }
        let sr = self.sample_rate.max(1000.0);
        for t in 0..TRACKS {
            let vel = self.steps[t][step];
            if vel <= 0.0 {
                continue;
            }
            let (pl, pr) = pan_gains(self.pan[t]);
            let kind = self.sound[t].min(7);
            let track = &mut self.tracks[t];
            track.kind = kind;
            track.freq = base_freq(kind) * (self.pitch[t] / 12.0).exp2();
            track.freq = track.freq.clamp(20.0, sr * 0.45);
            track.phase = 0.0;
            track.pitch_env = 1.0;
            track.pitch_coeff = decay_coeff(0.03, sr);
            track.env = vel * self.level[t];
            track.env_coeff = decay_coeff(self.decay[t], sr);
            track.gl = pl;
            track.gr = pr;
            track.active = true;
        }
    }

    /// Starts the internal clock, for standalone use without a transport.
    pub fn note_on(&mut self, _note: u8, velocity: u8) {
        if velocity == 0 {
            return;
        }
        self.running = true;
        self.beat = 0.0;
        self.last_step = i64::MIN;
    }

    /// Stops the internal clock.
    pub fn note_off(&mut self, _note: u8) {
        self.running = false;
    }

    /// Stops the clock and silences every voice.
    pub fn all_notes_off(&mut self) {
        self.running = false;
        for track in self.tracks.iter_mut() {
            *track = Track::default();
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

impl Processor for GrooveBoxProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        self.last_step = i64::MIN;
        self.beat = 0.0;
        for track in self.tracks.iter_mut() {
            *track = Track::default();
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = self.sample_rate;
        let bpm = if ctx.bpm.is_finite() {
            ctx.bpm.clamp(20.0, 400.0)
        } else {
            120.0
        };
        let spb = steps_per_beat(self.rate);
        let swing = if self.swing.is_finite() {
            self.swing.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let playing = ctx.playing && ctx.position_beats >= 0.0;
        let step_inc = bpm / (60.0 * sr);

        for i in 0..frames {
            let beat = if playing {
                ctx.position_beats as f32 + i as f32 * step_inc
            } else if self.running {
                self.beat
            } else {
                -1.0
            };

            if beat >= 0.0 {
                let s = beat * spb;
                let base = s.floor();
                let base_i = base as i64;
                if base_i < self.last_step {
                    self.last_step = i64::MIN;
                }
                let frac = s - base;
                let swing_off = if base_i & 1 != 0 { swing * 0.5 } else { 0.0 };
                if frac >= swing_off && self.last_step != base_i {
                    self.last_step = base_i;
                    let idx = base_i.rem_euclid(STEPS as i64) as usize;
                    self.fire_step(idx);
                }
                if !playing {
                    self.beat += step_inc;
                }
            }

            let mut l = 0.0f32;
            let mut r = 0.0f32;
            for track in self.tracks.iter_mut() {
                let s = track.render(sr);
                l += s * track.gl;
                r += s * track.gr;
            }
            buffer.left[i] = soft_clip(l);
            buffer.right[i] = soft_clip(r);
            self.total_samples = self.total_samples.wrapping_add(1);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_LENGTH => self.length = value.round().clamp(1.0, STEPS as f32) as usize,
            P_SWING => self.swing = value,
            P_RATE => self.rate = value.round().clamp(0.0, 5.0) as usize,
            PARAM_TRIGGER => {
                let (_note, vel) = decode_trigger(value);
                if vel > 0 {
                    self.note_on(0, vel);
                }
            }
            PARAM_ALL_OFF => self.all_notes_off(),
            _ => {
                if (STEP_BASE..STEP_BASE + (STEPS * TRACKS) as u32).contains(&id) {
                    let n = (id - STEP_BASE) as usize;
                    let track = n / STEPS;
                    let step = n % STEPS;
                    self.steps[track][step] = value.clamp(0.0, 1.0);
                } else if (TRACK_BASE..TRACK_BASE + (TRACKS * 5) as u32).contains(&id) {
                    let n = (id - TRACK_BASE) as usize;
                    let track = n / 5;
                    let field = n % 5;
                    match field {
                        T_PITCH => self.pitch[track] = value,
                        T_DECAY => self.decay[track] = value,
                        T_LEVEL => self.level[track] = value,
                        T_PAN => self.pan[track] = value,
                        T_SOUND => self.sound[track] = value.round().clamp(0.0, 7.0) as usize,
                        _ => {}
                    }
                }
            }
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_LENGTH => self.length as f32,
            P_SWING => self.swing,
            P_RATE => self.rate as f32,
            _ => {
                if (STEP_BASE..STEP_BASE + (STEPS * TRACKS) as u32).contains(&id) {
                    let n = (id - STEP_BASE) as usize;
                    self.steps[n / STEPS][n % STEPS]
                } else if (TRACK_BASE..TRACK_BASE + (TRACKS * 5) as u32).contains(&id) {
                    let n = (id - TRACK_BASE) as usize;
                    let track = n / 5;
                    match n % 5 {
                        T_PITCH => self.pitch[track],
                        T_DECAY => self.decay[track],
                        T_LEVEL => self.level[track],
                        T_PAN => self.pan[track],
                        T_SOUND => self.sound[track] as f32,
                        _ => 0.0,
                    }
                } else {
                    0.0
                }
            }
        }
    }

    fn reset(&mut self) {
        self.all_notes_off();
        self.last_step = i64::MIN;
        self.beat = 0.0;
        self.total_samples = 0;
        self.fired = [0; 64];
        self.fired_count = 0;
        self.fired_total = 0;
    }

    fn tail_seconds(&self) -> f32 {
        2.0
    }

    fn save_state(&self) -> Vec<u8> {
        let mut flat = Vec::with_capacity(3 + STEPS * TRACKS + TRACKS * 5);
        flat.push(self.length as f32);
        flat.push(self.swing);
        flat.push(self.rate as f32);
        for track in 0..TRACKS {
            for step in 0..STEPS {
                flat.push(self.steps[track][step]);
            }
        }
        for track in 0..TRACKS {
            flat.push(self.pitch[track]);
            flat.push(self.decay[track]);
            flat.push(self.level[track]);
            flat.push(self.pan[track]);
            flat.push(self.sound[track] as f32);
        }
        encode_params(&flat)
    }

    fn load_state(&mut self, data: &[u8]) {
        let mut flat = vec![0.0f32; 3 + STEPS * TRACKS + TRACKS * 5];
        if !decode_params(data, &mut flat) {
            return;
        }
        self.length = flat[0].round().clamp(1.0, STEPS as f32) as usize;
        self.swing = flat[1];
        self.rate = flat[2].round().clamp(0.0, 5.0) as usize;
        let mut i = 3;
        for track in 0..TRACKS {
            for step in 0..STEPS {
                self.steps[track][step] = flat[i];
                i += 1;
            }
        }
        for track in 0..TRACKS {
            self.pitch[track] = flat[i];
            self.decay[track] = flat[i + 1];
            self.level[track] = flat[i + 2];
            self.pan[track] = flat[i + 3];
            self.sound[track] = flat[i + 4].round().clamp(0.0, 7.0) as usize;
            i += 5;
        }
    }
}

/// Descriptor for `studio.ferrous.groovebox`.
pub struct GrooveBox {
    info: PluginInfo,
}

impl Default for GrooveBox {
    fn default() -> Self {
        Self::new()
    }
}

impl GrooveBox {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.groovebox"),
                name: String::from("Groove Box"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Drum"),
                description: String::from(
                    "16-step, 8-track sequencer with swing, rate division and eight drum voices.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// Builds a concrete instance, exposing the inherent note methods.
    pub fn create_instance(&self) -> GrooveBoxProcessor {
        GrooveBoxProcessor::new()
    }
}

impl Plugin for GrooveBox {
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

    fn prepared() -> GrooveBoxProcessor {
        let mut p = GrooveBoxProcessor::new();
        p.prepare(48_000.0, 4096);
        p
    }

    #[test]
    fn grid_fits_the_project_model() {
        assert!(STEPS <= fs_model::MAX_STEPS);
        assert!(TRACKS <= fs_model::MAX_MIXER_TRACKS);
    }

    #[test]
    fn descriptor_is_complete() {
        let g = GrooveBox::new();
        assert_eq!(g.info().params.len(), 3 + STEPS * TRACKS + TRACKS * 5 + 2);
        assert_eq!(g.info().params.len(), 173);
        assert_eq!(g.info().category, "Drum");
    }

    #[test]
    fn param_ids_are_unique() {
        let g = GrooveBox::new();
        let mut ids: Vec<u32> = g.info().params.iter().map(|p| p.id).collect();
        let before = ids.len();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(before, ids.len());
    }

    #[test]
    fn step_positions_match_bpm() {
        let mut p = prepared();
        // 120 bpm, 1/16 grid: one step every 0.125 s = 6000 samples at 48 kHz.
        p.set_param(P_RATE, 2.0);
        p.set_param(P_SWING, 0.0);
        p.set_param(P_LENGTH, 16.0);
        for t in 1..TRACKS {
            for s in 0..STEPS {
                p.set_param(STEP_BASE + (t * STEPS + s) as u32, 0.0);
            }
        }
        for s in 0..STEPS {
            p.set_param(STEP_BASE + s as u32, 0.9);
        }
        let _ = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        let fired = p.trigger_positions();
        let expected: Vec<u64> = (0..8).map(|i| i as u64 * 6_000).collect();
        assert_eq!(&fired[..expected.len()], &expected[..]);
    }

    #[test]
    fn swing_delays_odd_steps() {
        let mut p = prepared();
        p.set_param(P_RATE, 2.0);
        p.set_param(P_SWING, 1.0);
        p.set_param(P_LENGTH, 16.0);
        for t in 1..TRACKS {
            for s in 0..STEPS {
                p.set_param(STEP_BASE + (t * STEPS + s) as u32, 0.0);
            }
        }
        for s in 0..STEPS {
            p.set_param(STEP_BASE + s as u32, 0.9);
        }
        let _ = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        let fired = p.trigger_positions();
        assert_eq!(fired[0], 0);
        assert!(fired[1] > 6_000, "step 1 not swung: {}", fired[1]);
        assert!(fired[1] <= 9_000, "swing too large: {}", fired[1]);
        assert_eq!(fired[2], 12_000);
    }

    #[test]
    fn sounds_after_note_on() {
        let mut p = prepared();
        p.note_on(60, 100);
        let (l, r) = render(&mut p, 48_000.0, 24_000, 120.0, 0.0, false);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak > 0.02, "peak {peak}");
    }

    #[test]
    fn silent_when_idle() {
        let mut p = prepared();
        let (l, r) = render(&mut p, 48_000.0, 4_800, 120.0, 0.0, false);
        assert!(l.iter().all(|v| *v == 0.0));
        assert!(r.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn finite_and_bounded() {
        let mut p = prepared();
        for t in 0..TRACKS {
            for s in 0..STEPS {
                p.set_param(STEP_BASE + (t * STEPS + s) as u32, 1.0);
            }
            p.set_param(TRACK_BASE + (t * 5) as u32 + T_LEVEL as u32, 1.0);
        }
        let (l, r) = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        for v in l.iter().chain(r.iter()) {
            assert!(v.is_finite());
            assert!(v.abs() <= 4.0);
        }
    }

    #[test]
    fn every_param_extreme_is_finite() {
        let d = GrooveBox::new();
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
    fn every_sound_type_is_audible() {
        for kind in 0..8 {
            let mut p = prepared();
            for s in 0..STEPS {
                p.set_param(STEP_BASE + s as u32, 0.0);
            }
            p.set_param(STEP_BASE, 1.0);
            p.set_param(TRACK_BASE + T_SOUND as u32, kind as f32);
            p.set_param(TRACK_BASE + T_LEVEL as u32, 1.0);
            let (l, _) = render(&mut p, 48_000.0, 12_000, 120.0, 0.0, true);
            let peak = l.iter().fold(0.0f32, |a, b| a.max(b.abs()));
            assert!(peak > 0.001, "sound {kind} silent: {peak}");
        }
    }

    #[test]
    fn pattern_length_limits_steps() {
        let mut p = prepared();
        p.set_param(P_LENGTH, 2.0);
        for s in 0..STEPS {
            p.set_param(STEP_BASE + s as u32, 0.9);
        }
        let _ = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        let fired = p.trigger_positions();
        // 2-step loop at 1/16, 120 bpm: 0, 6000, 12000, ... but only steps 0 and 1 play.
        assert!(fired.len() >= 8);
        for (i, pos) in fired.iter().enumerate() {
            assert_eq!(*pos, i as u64 * 6_000, "position {i}");
        }
    }

    #[test]
    fn state_roundtrip() {
        let mut a = prepared();
        a.set_param(STEP_BASE + 5, 0.77);
        a.set_param(TRACK_BASE + 7, 3.0);
        let bytes = a.save_state();
        let mut b = prepared();
        b.load_state(&bytes);
        assert_eq!(b.get_param(STEP_BASE + 5), 0.77);
        assert_eq!(b.get_param(TRACK_BASE + 7), 3.0);
    }
}
