//! `studio.ferrous.speech` — formant speech synthesizer.
//!
//! Text is mapped letter by letter onto phoneme classes; each class carries
//! three formant targets and a voicing/noise mix. A glottal pulse train
//! (sawtooth with a soft roll-off) drives the voiced part, white noise drives
//! the fricatives, and three band-pass resonators shape the result. No TTS
//! engine, no samples: the whole chain is synthesised.

use crate::common::*;
use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

const N: usize = 6;
/// Maximum phonemes held for one utterance.
pub const MAX_PHONEMES: usize = 512;

const P: [ParamDef; N] = [
    (
        0,
        "Pitch",
        "Hz",
        60.0,
        400.0,
        118.0,
        F_AUTO | F_SMOOTH | F_LOG,
        0,
    ),
    (1, "Formant Shift", "", 0.5, 2.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (2, "Speed", "", 0.25, 4.0, 1.0, F_AUTO | F_SMOOTH, 0),
    (3, "Vibrato", "", 0.0, 1.0, 0.15, F_AUTO | F_SMOOTH, 0),
    (4, "Roughness", "", 0.0, 1.0, 0.1, F_AUTO | F_SMOOTH, 0),
    (5, "Gain", "dB", -60.0, 12.0, -6.0, F_AUTO | F_SMOOTH, 0),
];

/// One synthesised phoneme.
#[derive(Clone, Copy)]
struct Phoneme {
    f1: f32,
    f2: f32,
    f3: f32,
    voiced: f32,
    noise: f32,
    dur_s: f32,
    /// true for a silence/word gap
    silent: bool,
}

const SILENCE: Phoneme = Phoneme {
    f1: 500.0,
    f2: 1500.0,
    f3: 2500.0,
    voiced: 0.0,
    noise: 0.0,
    dur_s: 0.06,
    silent: true,
};

fn vowel(f1: f32, f2: f32, f3: f32) -> Phoneme {
    Phoneme {
        f1,
        f2,
        f3,
        voiced: 1.0,
        noise: 0.02,
        dur_s: 0.11,
        silent: false,
    }
}

fn fricative(f1: f32, f2: f32, f3: f32, mix: f32) -> Phoneme {
    Phoneme {
        f1,
        f2,
        f3,
        voiced: 0.12,
        noise: mix,
        dur_s: 0.07,
        silent: false,
    }
}

fn plosive(f1: f32, f2: f32, f3: f32) -> Phoneme {
    Phoneme {
        f1,
        f2,
        f3,
        voiced: 0.35,
        noise: 0.8,
        dur_s: 0.035,
        silent: false,
    }
}

/// Maps one lowercase grapheme to a phoneme. Unknown letters get a schwa.
fn grapheme_phoneme(c: char) -> Option<Phoneme> {
    let p = match c {
        'a' => vowel(730.0, 1090.0, 2440.0),
        'e' => vowel(530.0, 1840.0, 2480.0),
        'i' | 'y' => vowel(390.0, 1990.0, 2550.0),
        'o' => vowel(570.0, 840.0, 2410.0),
        'u' => vowel(440.0, 1020.0, 2240.0),
        'm' => vowel(280.0, 900.0, 2200.0),
        'n' => vowel(280.0, 1700.0, 2600.0),
        'l' => vowel(360.0, 1300.0, 2700.0),
        'r' => vowel(330.0, 1060.0, 1380.0),
        'w' => vowel(300.0, 610.0, 2200.0),
        's' => fricative(320.0, 4200.0, 6500.0, 0.9),
        'z' => fricative(320.0, 4200.0, 6500.0, 0.55),
        'f' => fricative(400.0, 1300.0, 2400.0, 0.8),
        'v' => fricative(400.0, 1300.0, 2400.0, 0.5),
        'h' => fricative(600.0, 1600.0, 2600.0, 0.6),
        'c' => plosive(400.0, 1900.0, 2600.0),
        'k' => plosive(400.0, 1900.0, 2600.0),
        't' => plosive(400.0, 2600.0, 3200.0),
        'd' => plosive(350.0, 1700.0, 2600.0),
        'b' => plosive(300.0, 900.0, 2300.0),
        'p' => plosive(300.0, 900.0, 2300.0),
        'g' => plosive(350.0, 1600.0, 2400.0),
        'j' => fricative(300.0, 2000.0, 2700.0, 0.4),
        'x' => fricative(350.0, 1800.0, 4200.0, 0.7),
        'q' => plosive(400.0, 1900.0, 2600.0),
        ' ' | '\n' | '\t' => SILENCE,
        '.' | ',' | '!' | '?' | ';' | ':' => Phoneme {
            dur_s: 0.12,
            ..SILENCE
        },
        _ => vowel(500.0, 1500.0, 2500.0),
    };
    Some(p)
}

#[derive(Clone)]
struct SpeechCore {
    phonemes: Vec<Phoneme>,
    cursor: usize,
    frame_in: usize,
    frames_per: f32,
    phase: f32,
    amp: f32,
    amp_target: f32,
    f1: [Svf; 3],
    formants: [f32; 3],
    rng: Rng,
    gate: bool,
    vibrato_phase: f32,
    prev_voiced: f32,
}

impl SpeechCore {
    fn new(sr: f32) -> Self {
        let mut f1 = [Svf::new(); 3];
        f1[0].set(sr, 700.0, 0.6);
        f1[1].set(sr, 1200.0, 0.7);
        f1[2].set(sr, 2600.0, 0.8);
        Self {
            phonemes: Vec::with_capacity(MAX_PHONEMES),
            cursor: 0,
            frame_in: 0,
            frames_per: 1.0,
            phase: 0.0,
            amp: 0.0,
            amp_target: 0.0,
            f1,
            formants: [700.0, 1200.0, 2600.0],
            rng: Rng::new(0x1a2b_3c4d),
            gate: false,
            vibrato_phase: 0.0,
            prev_voiced: 0.0,
        }
    }

    fn active(&self) -> bool {
        self.gate && self.cursor < self.phonemes.len()
    }
}

/// Speech synthesizer descriptor.
pub struct SpeechPlugin {
    info: PluginInfo,
}

impl Default for SpeechPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeechPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.speech"),
                name: String::from("Speech Synthesizer"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Formant speech synthesis from typed text: grapheme phonemes, glottal source and three resonators.",
                ),
                params: build_params(&P),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for SpeechPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SpeechProcessor::new())
    }
}

/// Live speech synthesizer instance.
pub struct SpeechProcessor {
    params: [f32; N],
    sr: f32,
    core: SpeechCore,
    text: Vec<char>,
}

impl Default for SpeechProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SpeechProcessor {
    /// Creates a silent instance at 48 kHz.
    pub fn new() -> Self {
        Self {
            params: default_values(&P),
            sr: 48_000.0,
            core: SpeechCore::new(48_000.0),
            text: Vec::new(),
        }
    }

    /// Replaces the text to speak. Called from the UI thread, never from `process`.
    pub fn set_text(&mut self, s: &str) {
        self.text.clear();
        self.text.extend(s.chars().take(4096));
        self.core.phonemes.clear();
        for c in self.text.iter() {
            let lc = c.to_ascii_lowercase();
            if let Some(p) = grapheme_phoneme(lc) {
                if self.core.phonemes.len() < MAX_PHONEMES {
                    self.core.phonemes.push(p);
                }
            }
        }
        if self.core.phonemes.is_empty() {
            self.core.phonemes.push(SILENCE);
        }
    }

    /// The current text buffer as a string.
    pub fn text(&self) -> String {
        self.text.iter().collect()
    }

    /// Starts speaking the current text from the beginning.
    pub fn speak(&mut self) {
        if self.core.phonemes.is_empty() {
            self.set_text("hello");
        }
        self.core.cursor = 0;
        self.core.frame_in = 0;
        self.core.gate = true;
        self.core.amp = 0.0;
        self.core.amp_target = 0.0;
        let first = self.core.phonemes[0];
        self.core.formants = [first.f1, first.f2, first.f3];
    }

    /// Stops speaking immediately.
    pub fn stop(&mut self) {
        self.core.gate = false;
        self.core.cursor = 0;
        self.core.amp = 0.0;
    }
}

impl Processor for SpeechProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1000.0);
        let was_gated = self.core.gate;
        let phonemes = self.core.phonemes.clone();
        self.core = SpeechCore::new(self.sr);
        self.core.phonemes = phonemes;
        self.core.gate = was_gated;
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
        if !self.core.active() {
            buffer.clear();
            return;
        }
        let pitch = clampf(self.params[0], 60.0, 400.0);
        let shift = clampf(self.params[1], 0.5, 2.0);
        let speed = clampf(self.params[2], 0.25, 4.0);
        let vib = clampf(self.params[3], 0.0, 1.0);
        let rough = clampf(self.params[4], 0.0, 1.0);
        let gain = 10f32.powf(clampf(self.params[5], -60.0, 12.0) / 20.0);

        let mut ph = self.core.phonemes[self.core.cursor];
        self.core.frames_per = (ph.dur_s / speed * sr).max(1.0);

        for i in 0..frames {
            if !self.core.active() {
                buffer.left[i] = 0.0;
                buffer.right[i] = 0.0;
                continue;
            }
            ph = self.core.phonemes[self.core.cursor];
            self.core.frame_in += 1;
            if self.core.frame_in as f32 >= self.core.frames_per {
                self.core.frame_in = 0;
                self.core.cursor += 1;
                if self.core.cursor >= self.core.phonemes.len() {
                    self.core.gate = false;
                    buffer.left[i] = 0.0;
                    buffer.right[i] = 0.0;
                    continue;
                }
                ph = self.core.phonemes[self.core.cursor];
                self.core.frames_per = (ph.dur_s / speed * sr).max(1.0);
            }

            let target_amp = if ph.silent { 0.0 } else { 0.85 };
            self.core.amp_target = target_amp;
            self.core.amp += (self.core.amp_target - self.core.amp) * 0.002;
            let glide = 0.15;
            self.core.formants[0] += (ph.f1 * shift - self.core.formants[0]) * glide;
            self.core.formants[1] += (ph.f2 * shift - self.core.formants[1]) * glide;
            self.core.formants[2] += (ph.f3 * shift - self.core.formants[2]) * glide;

            self.core.vibrato_phase += (5.5 / sr).min(0.5);
            if self.core.vibrato_phase >= 1.0 {
                self.core.vibrato_phase -= 1.0;
            }
            let vib_cents = (self.core.vibrato_phase * core::f32::consts::TAU).sin() * vib * 25.0;
            let f0 = pitch * (vib_cents / 1200.0).exp2();
            let inc = (f0 / sr).clamp(0.0, 0.45);

            self.core.phase += inc;
            if self.core.phase >= 1.0 {
                self.core.phase -= 1.0;
            }
            // glottal pulse: asymmetric saw with a rounded return
            let p = self.core.phase;
            let pulse = if p < 0.12 {
                (p / 0.12) * 2.0 - 1.0
            } else {
                1.0 - (p - 0.12) / 0.88 * 2.0
            };
            let mut src = pulse * ph.voiced;
            let noise = self.core.rng.bipolar() * (ph.noise + rough * 0.25);
            src += noise;

            for k in 0..3 {
                self.core.f1[k].set(sr, self.core.formants[k], 0.85 - 0.1 * k as f32);
            }
            let s0 = self.core.f1[0].process(src, 2) * 1.0;
            let s1 = self.core.f1[1].process(src, 2) * 0.55;
            let s2 = self.core.f1[2].process(src, 2) * 0.30;
            let voiced = s0 + s1 + s2 + noise * 0.15;

            self.core.prev_voiced = voiced;
            let out = sanitize_sample(voiced * self.core.amp * gain * 0.6, 4.0);
            buffer.left[i] = out;
            buffer.right[i] = out;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            NOTE_TRIGGER_PARAM => {
                let note = value.floor().clamp(0.0, 127.0) as u8;
                let hz = note_to_hz(note as f32);
                self.params[0] = clampf(hz, 60.0, 400.0);
                self.speak();
                return;
            }
            ALL_NOTES_OFF_PARAM => {
                self.stop();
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
        self.core.cursor = 0;
        self.core.frame_in = 0;
        self.core.gate = false;
        self.core.amp = 0.0;
        self.core.phase = 0.0;
        for f in self.core.f1.iter_mut() {
            f.reset();
        }
    }

    fn tail_seconds(&self) -> f32 {
        0.4
    }

    fn save_state(&self) -> Vec<u8> {
        let mut out = pack_values(&self.params);
        let text = self.text();
        out.extend_from_slice(text.as_bytes());
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        for (i, v) in unpack_values(data, N) {
            self.params[i] = v;
        }
        if data.len() > N * 4 {
            if let Ok(s) = core::str::from_utf8(&data[N * 4..]) {
                self.set_text(s);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn render(p: &mut SpeechProcessor, frames: usize) -> Vec<f32> {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let c = ProcessContext {
            sample_rate: 48_000.0,
            frames,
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
        l
    }

    #[test]
    fn text_maps_to_phonemes() {
        let mut p = SpeechProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_text("hello world");
        assert!(p.core.phonemes.len() >= 10);
        assert!(p.core.phonemes.iter().any(|ph| ph.silent));
        assert_eq!(p.text(), "hello world");
    }

    #[test]
    fn speak_produces_audible_output() {
        let mut p = SpeechProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_text("ferrous studio speech test");
        p.speak();
        let out = render(&mut p, 4800);
        let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak > 0.01, "speech too quiet: {peak}");
        assert!(out.iter().all(|s| s.is_finite()));
    }

    #[test]
    fn empty_text_still_speaks() {
        let mut p = SpeechProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_text("");
        p.speak();
        let out = render(&mut p, 2048);
        assert!(out.iter().all(|s| s.is_finite()));
    }
}
