//! Sample-accurate ADSR envelope.

use fs_model::Envelope;

/// Envelope stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdsrStage {
    /// Not playing.
    Idle,
    /// Ramping up to full level.
    Attack,
    /// Falling toward the sustain level.
    Decay,
    /// Holding at the sustain level.
    Sustain,
    /// Falling to silence after note-off.
    Release,
}

/// Sample-accurate ADSR envelope with an exponential-ish decay/release curve.
#[derive(Debug, Clone)]
pub struct Adsr {
    sr: f32,
    stage: AdsrStage,
    level: f32,
    attack_inc: f32,
    decay_coef: f32,
    sustain: f32,
    release_coef: f32,
    vel_sens: f32,
    vel_gain: f32,
}

impl Adsr {
    /// Creates an idle envelope for the given sample rate.
    pub fn new(sr: f32) -> Self {
        let mut e = Self {
            sr: if sr > 0.0 { sr } else { 44_100.0 },
            stage: AdsrStage::Idle,
            level: 0.0,
            attack_inc: 1.0,
            decay_coef: 0.999,
            sustain: 0.75,
            release_coef: 0.999,
            vel_sens: 0.6,
            vel_gain: 1.0,
        };
        e.set_env(&Envelope::default());
        e
    }

    /// Updates the envelope shape. Takes effect immediately for running stages.
    pub fn set_env(&mut self, env: &Envelope) {
        let sr = self.sr;
        let attack = env.attack.max(0.0002);
        self.attack_inc = 1.0 / (attack * sr);
        // one-pole toward sustain, time constant ~ decay / 3
        let decay = env.decay.max(0.001);
        self.decay_coef = (-1.0 / (decay * sr / 3.0)).exp();
        self.sustain = env.sustain.clamp(0.0, 1.0);
        let release = env.release.max(0.001);
        self.release_coef = (-1.0 / (release * sr / 3.0)).exp();
        self.vel_sens = env.vel_sens.clamp(0.0, 1.0);
    }

    /// Starts the attack stage. Velocity scales the output through `vel_sens`.
    pub fn trigger(&mut self, velocity: u8) {
        let vel = (velocity.min(127) as f32) / 127.0;
        self.vel_gain = 1.0 - self.vel_sens + self.vel_sens * vel;
        self.stage = AdsrStage::Attack;
        self.level = 0.0;
    }

    /// Triggers with an explicit velocity-sensitivity override (0..1).
    pub fn trigger_with_sens(&mut self, velocity: u8, vel_sens: f32) {
        let vel = (velocity.min(127) as f32) / 127.0;
        let s = vel_sens.clamp(0.0, 1.0);
        self.vel_gain = 1.0 - s + s * vel;
        self.stage = AdsrStage::Attack;
        self.level = 0.0;
    }

    /// Enters the release stage, decaying from the current level.
    pub fn release(&mut self) {
        if self.stage != AdsrStage::Idle {
            self.stage = AdsrStage::Release;
        }
    }

    /// Immediately silences the envelope.
    pub fn reset(&mut self) {
        self.stage = AdsrStage::Idle;
        self.level = 0.0;
    }

    /// Current stage.
    pub fn stage(&self) -> AdsrStage {
        self.stage
    }

    /// Current (velocity-scaled) envelope level.
    pub fn level(&self) -> f32 {
        self.level * self.vel_gain
    }

    /// True while the envelope is producing signal.
    pub fn is_active(&self) -> bool {
        self.stage != AdsrStage::Idle
    }

    /// Produces the next envelope sample.
    pub fn tick(&mut self) -> f32 {
        match self.stage {
            AdsrStage::Idle => return 0.0,
            AdsrStage::Attack => {
                self.level += self.attack_inc;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = AdsrStage::Decay;
                }
            }
            AdsrStage::Decay => {
                self.level = self.sustain + (self.level - self.sustain) * self.decay_coef;
                if (self.level - self.sustain).abs() < 1e-4 {
                    self.level = self.sustain;
                    self.stage = AdsrStage::Sustain;
                }
            }
            AdsrStage::Sustain => {
                self.level = self.sustain;
            }
            AdsrStage::Release => {
                self.level *= self.release_coef;
                if self.level < 1e-5 {
                    self.level = 0.0;
                    self.stage = AdsrStage::Idle;
                }
            }
        }
        if self.level.is_finite() {
            (self.level * self.vel_gain).clamp(0.0, 1.0)
        } else {
            self.reset();
            0.0
        }
    }
}
