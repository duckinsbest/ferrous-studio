//! Polyphonic-ready synth voice: two oscillators, amp envelope, filter with
//! its own envelope modulating the cutoff.

use crate::env::Adsr;
use crate::filter::Svf;
use crate::normalized_cutoff_to_hz;
use crate::osc::Osc;
use fs_model::SynthSettings;

/// One synth voice. The engine owns a pool of these and triggers them on
/// note-on; each voice is monophonic and allocation-free while running.
#[derive(Debug, Clone)]
pub struct SynthVoice {
    sr: f32,
    osc: [Osc; 2],
    amp: Adsr,
    filter_env: Adsr,
    filter: Svf,
    note: u8,
    /// current (glided) base frequency in Hz
    hz: f32,
    target_hz: f32,
    glide_coef: f32,
    active: bool,
    /// cached normalised cutoff to avoid recomputing filter coefficients
    last_cutoff_norm: f32,
}

impl SynthVoice {
    /// Creates a silent voice for the given sample rate.
    pub fn new(sr: f32) -> Self {
        let sr = if sr > 0.0 { sr } else { 44_100.0 };
        Self {
            sr,
            osc: [Osc::new(sr), Osc::new(sr)],
            amp: Adsr::new(sr),
            filter_env: Adsr::new(sr),
            filter: Svf::new(sr),
            note: 60,
            hz: 0.0,
            target_hz: 0.0,
            glide_coef: 1.0,
            active: false,
            last_cutoff_norm: -1.0,
        }
    }

    /// Sample rate this voice was built for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Currently held MIDI note.
    pub fn note(&self) -> u8 {
        self.note
    }

    /// True while the voice still produces sound (including release tail).
    pub fn is_active(&self) -> bool {
        self.active && self.amp.is_active()
    }

    /// Starts a note. Oscillator phases reset to zero for a click-free attack.
    pub fn note_on(&mut self, note: u8, velocity: u8, settings: &SynthSettings) {
        let was_active = self.is_active();
        self.note = note.min(127);
        self.target_hz = crate::midi_to_hz(self.note);
        if !was_active || settings.glide <= 0.0 {
            self.hz = self.target_hz;
        }
        let glide_time = 0.004 + settings.glide.clamp(0.0, 1.0) * 0.6;
        self.glide_coef = if settings.glide <= 0.0 {
            1.0
        } else {
            1.0 - (-1.0 / (glide_time * self.sr)).exp()
        };

        self.osc[0].reset(0.0);
        self.osc[1].reset(0.0);
        self.osc[0].set_wave(settings.osc[0].wave);
        self.osc[1].set_wave(settings.osc[1].wave);

        self.amp.set_env(&settings.amp_env);
        self.amp.trigger(velocity);
        self.filter_env.set_env(&settings.filter_env);
        self.filter_env.trigger(velocity);
        self.filter.reset();
        self.last_cutoff_norm = -1.0;
        self.active = true;
    }

    /// Releases the note (enters the amp release stage).
    pub fn note_off(&mut self) {
        self.amp.release();
        self.filter_env.release();
        if !self.amp.is_active() {
            self.active = false;
        }
    }

    /// Immediately silences the voice.
    pub fn reset(&mut self) {
        self.amp.reset();
        self.filter_env.reset();
        self.filter.reset();
        self.active = false;
        self.hz = 0.0;
        self.target_hz = 0.0;
    }

    /// Produces one sample.
    pub fn tick(&mut self, settings: &SynthSettings) -> f32 {
        if !self.active {
            return 0.0;
        }

        // pitch glide toward the target
        if self.glide_coef >= 1.0 {
            self.hz = self.target_hz;
        } else {
            self.hz += (self.target_hz - self.hz) * self.glide_coef;
        }

        let amp = self.amp.tick();
        let fenv = self.filter_env.tick();
        if !self.amp.is_active() {
            self.active = false;
            return 0.0;
        }

        // oscillator frequencies: coarse semitones + fine cents, osc 2 detuned
        // by the unison spread (±spread * 15 cents)
        let base = self.hz;
        let detune1 = settings.osc[0].coarse as f32 + settings.osc[0].fine * 0.01;
        let detune2 = settings.osc[1].coarse as f32
            + settings.osc[1].fine * 0.01
            + settings.osc[1].spread.clamp(0.0, 1.0) * 0.15;
        let inc1 = (base * semitone_ratio(detune1) / self.sr).clamp(0.0, 0.49);
        let inc2 = (base * semitone_ratio(detune2) / self.sr).clamp(0.0, 0.49);

        let s1 = self.osc[0].tick(inc1) * settings.osc[0].level.clamp(0.0, 1.0);
        let s2 = self.osc[1].tick(inc2) * settings.osc[1].level.clamp(0.0, 1.0);
        let mut x = (s1 + s2) * 0.5;

        // filter cutoff = base cutoff + env_amount * filter env
        let base_cut = settings.filter.cutoff.clamp(0.0, 1.0);
        let amount = settings.filter.env_amount.clamp(0.0, 1.0);
        let cut_norm = (base_cut + amount * fenv * (1.0 - base_cut)).clamp(0.0, 1.0);
        if (cut_norm - self.last_cutoff_norm).abs() > 1e-4 {
            let hz = normalized_cutoff_to_hz(cut_norm, self.sr);
            self.filter
                .set(settings.filter.kind, hz, settings.filter.resonance);
            self.last_cutoff_norm = cut_norm;
        }
        x = self.filter.process(x);

        let out = x * amp;
        if out.is_finite() {
            out.clamp(-4.0, 4.0)
        } else {
            0.0
        }
    }
}

/// `2^(semitones/12)` without needing `powf` on integer paths.
#[inline]
fn semitone_ratio(semitones: f32) -> f32 {
    (semitones * (1.0 / 12.0)).exp2()
}
