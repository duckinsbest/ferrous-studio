//! Synthesised drum voices — one struct covering all eight `DrumKind`s.

use crate::filter::Svf;
use crate::osc::Rng;
use fs_model::{DrumKind, DrumSettings, FilterKind};

/// Which filter the noise section of the current drum feeds.
#[derive(Debug, Clone, Copy)]
enum NoiseShape {
    /// no noise component
    None,
    /// high-passed noise (hats, cymbal, rim)
    High,
    /// band-passed noise (snare, clap)
    Band,
}

/// A single synthesised drum hit.
///
/// `tone` and `decay` from [`DrumSettings`] map onto the synthesis parameters
/// (pitch, filter frequency, decay time) so both audibly change the sound.
#[derive(Debug, Clone)]
pub struct DrumVoice {
    sr: f32,
    kind: DrumKind,
    active: bool,
    amp: f32,
    amp_coef: f32,
    /// pitch envelope state (Hz)
    pitch: f32,
    pitch_target: f32,
    pitch_coef: f32,
    phase: f32,
    body_level: f32,
    noise_level: f32,
    noise_shape: NoiseShape,
    filter: Svf,
    rng: Rng,
    /// click transient level
    click: f32,
    click_coef: f32,
    /// clap burst scheduling
    burst_timer: f32,
    burst_interval: f32,
    bursts_left: u32,
    /// current settings snapshot for per-sample params
    tone: f32,
    decay: f32,
    gain: f32,
}

impl DrumVoice {
    /// Creates a silent drum voice for the given sample rate.
    pub fn new(sr: f32) -> Self {
        let sr = if sr > 0.0 { sr } else { 44_100.0 };
        Self {
            sr,
            kind: DrumKind::Kick,
            active: false,
            amp: 0.0,
            amp_coef: 0.999,
            pitch: 50.0,
            pitch_target: 45.0,
            pitch_coef: 0.999,
            phase: 0.0,
            body_level: 1.0,
            noise_level: 0.0,
            noise_shape: NoiseShape::None,
            filter: Svf::new(sr),
            rng: Rng::new(0xDEAD_BEEF),
            click: 0.0,
            click_coef: 0.999,
            burst_timer: 0.0,
            burst_interval: 0.008,
            bursts_left: 0,
            tone: 0.5,
            decay: 0.5,
            gain: 0.9,
        }
    }

    /// Sample rate this voice was built for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// True while the hit still produces sound.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Fires a drum hit, configuring the synthesis from `settings`.
    pub fn trigger(&mut self, settings: &DrumSettings) {
        self.kind = settings.kind;
        self.tone = settings.tone.clamp(0.0, 1.0);
        self.decay = settings.decay.clamp(0.0, 1.0);
        self.gain = settings.gain.clamp(0.0, 2.0);

        let sr = self.sr;
        self.active = true;
        self.amp = 1.0;
        self.phase = 0.0;
        self.click = 0.0;
        self.bursts_left = 0;
        self.burst_timer = 0.0;
        self.filter.reset();

        // base decay time in seconds per kind, scaled by `decay`
        let decay_secs = match self.kind {
            DrumKind::Kick => 0.22 + 0.75 * self.decay,
            DrumKind::Snare => 0.12 + 0.35 * self.decay,
            DrumKind::HatClosed => 0.025 + 0.10 * self.decay,
            DrumKind::HatOpen => 0.20 + 0.55 * self.decay,
            DrumKind::Clap => 0.10 + 0.35 * self.decay,
            DrumKind::Tom => 0.25 + 0.60 * self.decay,
            DrumKind::Rim => 0.012 + 0.045 * self.decay,
            DrumKind::Cymbal => 0.80 + 1.80 * self.decay,
        };
        self.amp_coef = (-1.0 / (decay_secs * sr / 3.0)).exp();

        match self.kind {
            DrumKind::Kick => {
                self.pitch = 95.0 + 70.0 * self.tone;
                self.pitch_target = 42.0 + 18.0 * self.tone;
                self.pitch_coef = (-1.0 / (0.030 * sr)).exp();
                self.body_level = 1.0;
                self.noise_level = 0.0;
                self.noise_shape = NoiseShape::None;
                // click transient: a very short noise burst
                self.click = 0.55;
                self.click_coef = (-1.0 / (0.0025 * sr)).exp();
            }
            DrumKind::Snare => {
                self.pitch = 170.0 + 90.0 * self.tone;
                self.pitch_target = self.pitch;
                self.pitch_coef = 1.0;
                self.body_level = 0.55;
                self.noise_level = 0.9;
                self.noise_shape = NoiseShape::Band;
                let f = 1_200.0 + 2_600.0 * self.tone;
                self.filter.set(FilterKind::BandPass, f, 0.25);
            }
            DrumKind::HatClosed | DrumKind::HatOpen => {
                self.pitch = 0.0;
                self.pitch_target = 0.0;
                self.pitch_coef = 1.0;
                self.body_level = 0.0;
                self.noise_level = 1.0;
                self.noise_shape = NoiseShape::High;
                let f = 5_000.0 + 5_000.0 * self.tone;
                self.filter.set(FilterKind::HighPass, f, 0.1);
            }
            DrumKind::Clap => {
                self.pitch = 0.0;
                self.pitch_target = 0.0;
                self.pitch_coef = 1.0;
                self.body_level = 0.0;
                self.noise_level = 1.0;
                self.noise_shape = NoiseShape::Band;
                let f = 800.0 + 1_400.0 * self.tone;
                self.filter.set(FilterKind::BandPass, f, 0.35);
                self.burst_interval = 0.008;
                self.bursts_left = 3;
                self.burst_timer = 0.0;
                self.amp = 0.0;
            }
            DrumKind::Tom => {
                self.pitch = 150.0 + 110.0 * self.tone;
                self.pitch_target = 80.0 + 40.0 * self.tone;
                self.pitch_coef = (-1.0 / (0.055 * sr)).exp();
                self.body_level = 1.0;
                self.noise_level = 0.05;
                self.noise_shape = NoiseShape::Band;
                self.filter.set(FilterKind::BandPass, 1_500.0, 0.2);
                self.click = 0.18;
                self.click_coef = (-1.0 / (0.002 * sr)).exp();
            }
            DrumKind::Rim => {
                self.pitch = 0.0;
                self.pitch_target = 0.0;
                self.pitch_coef = 1.0;
                self.body_level = 0.0;
                self.noise_level = 1.0;
                self.noise_shape = NoiseShape::High;
                self.filter
                    .set(FilterKind::HighPass, 3_000.0 + 3_000.0 * self.tone, 0.3);
                self.click = 0.6;
                self.click_coef = (-1.0 / (0.0015 * sr)).exp();
            }
            DrumKind::Cymbal => {
                self.pitch = 0.0;
                self.pitch_target = 0.0;
                self.pitch_coef = 1.0;
                self.body_level = 0.0;
                self.noise_level = 1.0;
                self.noise_shape = NoiseShape::High;
                self.filter
                    .set(FilterKind::HighPass, 3_500.0 + 3_000.0 * self.tone, 0.1);
            }
        }
    }

    /// Immediately silences the voice.
    pub fn reset(&mut self) {
        self.active = false;
        self.amp = 0.0;
        self.click = 0.0;
        self.bursts_left = 0;
        self.filter.reset();
    }

    /// Produces one sample.
    pub fn tick(&mut self, settings: &DrumSettings) -> f32 {
        if !self.active {
            return 0.0;
        }
        // follow live edits of tone/decay/gain without re-triggering
        if settings.kind == self.kind {
            self.tone = settings.tone.clamp(0.0, 1.0);
            self.decay = settings.decay.clamp(0.0, 1.0);
            self.gain = settings.gain.clamp(0.0, 2.0);
        }

        let dt = 1.0 / self.sr;

        // clap burst scheduler: three fast noise bursts then the tail
        if self.kind == DrumKind::Clap {
            if self.bursts_left > 0 {
                self.burst_timer += dt;
                if self.burst_timer >= self.burst_interval {
                    self.burst_timer = 0.0;
                    self.bursts_left -= 1;
                    self.amp = 1.0;
                    self.noise_level = 1.0;
                } else {
                    self.amp *= self.amp_coef;
                }
            } else {
                self.amp *= self.amp_coef;
            }
        } else {
            self.amp *= self.amp_coef;
        }

        // pitch envelope
        if self.pitch_coef < 1.0 {
            self.pitch = self.pitch_target + (self.pitch - self.pitch_target) * self.pitch_coef;
        }

        // body (pitched sine)
        let mut out = 0.0;
        if self.body_level > 0.0 {
            let inc = (self.pitch / self.sr).clamp(0.0, 0.49);
            self.phase += inc;
            if self.phase >= 1.0 {
                self.phase -= 1.0;
            }
            out += (self.phase * core::f32::consts::TAU).sin() * self.body_level;
        }

        // noise section
        if self.noise_level > 0.0 {
            let n = self.rng.next_f32();
            let shaped = match self.noise_shape {
                NoiseShape::None => 0.0,
                NoiseShape::High => self.filter.process(n),
                NoiseShape::Band => self.filter.process(n) * 1.4,
            };
            out += shaped * self.noise_level;
        }

        // click transient
        if self.click > 1e-4 {
            out += self.rng.next_f32() * self.click;
            self.click *= self.click_coef;
        }

        let env = self.amp * self.gain;
        out *= env;

        if self.amp < 1e-4 && self.bursts_left == 0 && self.click < 1e-4 {
            self.active = false;
        }

        if out.is_finite() {
            out.clamp(-4.0, 4.0)
        } else {
            self.reset();
            0.0
        }
    }
}
