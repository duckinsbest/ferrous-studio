//! Control-rate modulation sources: LFOs and envelope followers.
//!
//! Both are allocation-free, panic-free and designed to run inside
//! [`fs_plugin_api::Processor::process`]. The LFO advances at the control rate
//! (once per coefficient update) rather than per sample, which is what makes a
//! swept cutoff affordable.

use core::f32::consts::PI;

/// LFO shapes available to the modulated filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LfoShape {
    /// Smooth bipolar sine.
    Sine,
    /// Linear ramp up then down.
    Triangle,
    /// Rising ramp with a hard reset.
    Saw,
    /// Hard switch between `-1` and `+1`.
    Square,
    /// Stepped random value, refreshed once per cycle.
    SampleHold,
}

impl LfoShape {
    /// Every shape, in menu order.
    pub const ALL: [LfoShape; 5] = [
        LfoShape::Sine,
        LfoShape::Triangle,
        LfoShape::Saw,
        LfoShape::Square,
        LfoShape::SampleHold,
    ];

    /// Maps a stepped parameter value to a shape, saturating at the ends.
    pub fn from_index(index: u32) -> Self {
        Self::ALL[(index as usize).min(Self::ALL.len() - 1)]
    }

    /// Stable menu index.
    pub fn index(self) -> u32 {
        match self {
            LfoShape::Sine => 0,
            LfoShape::Triangle => 1,
            LfoShape::Saw => 2,
            LfoShape::Square => 3,
            LfoShape::SampleHold => 4,
        }
    }

    /// Short label for the UI.
    pub fn label(self) -> &'static str {
        match self {
            LfoShape::Sine => "sine",
            LfoShape::Triangle => "triangle",
            LfoShape::Saw => "saw",
            LfoShape::Square => "square",
            LfoShape::SampleHold => "S&H",
        }
    }
}

/// Bipolar low-frequency oscillator, output in `-1.0..=1.0`.
#[derive(Debug, Clone, Copy)]
pub struct Lfo {
    phase: f32,
    held: f32,
    last: f32,
    rng: u32,
}

impl Default for Lfo {
    fn default() -> Self {
        Self {
            phase: 0.0,
            held: 0.0,
            last: 0.0,
            rng: 0x9E37_79B9,
        }
    }
}

impl Lfo {
    /// Fresh oscillator at phase zero.
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the oscillator to phase zero with a cleared sample-and-hold.
    pub fn reset(&mut self) {
        self.phase = 0.0;
        self.held = 0.0;
        self.last = 0.0;
    }

    /// The value produced by the most recent [`Lfo::tick`], without advancing.
    pub fn value(&self) -> f32 {
        self.last
    }

    /// Advances by `rate_hz / sample_rate` of a cycle and returns the new value.
    ///
    /// `rate_hz` is clamped to `0..=40`, so a wild automation lane can never
    /// make the phase run away.
    #[inline]
    pub fn tick(&mut self, rate_hz: f32, shape: LfoShape, sample_rate: f32) -> f32 {
        let sr = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let rate = if rate_hz.is_finite() {
            rate_hz.clamp(0.0, 40.0)
        } else {
            0.0
        };
        let inc = rate / sr;
        let prev = self.phase;
        self.phase += inc;
        if self.phase >= 1.0 {
            self.phase -= self.phase.floor();
            self.held = self.next_random();
        }
        if self.phase < prev {
            self.held = self.next_random();
        }

        let p = self.phase;
        let out = match shape {
            LfoShape::Sine => (2.0 * PI * p).sin(),
            LfoShape::Triangle => {
                if p < 0.5 {
                    4.0 * p - 1.0
                } else {
                    3.0 - 4.0 * p
                }
            }
            LfoShape::Saw => 2.0 * p - 1.0,
            LfoShape::Square => {
                if p < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            LfoShape::SampleHold => self.held,
        };
        self.last = if out.is_finite() {
            out.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        self.last
    }

    /// xorshift32 — deterministic, allocation-free, good enough for S&H.
    fn next_random(&mut self) -> f32 {
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        let unit = (x >> 8) as f32 / 16_777_216.0;
        unit * 2.0 - 1.0
    }
}

/// Attack/release envelope follower, output in `0.0..=1.0`.
///
/// Attack and release are one-pole time constants in seconds. A time of zero
/// makes that stage instantaneous.
#[derive(Debug, Clone, Copy, Default)]
pub struct EnvFollower {
    env: f32,
}

impl EnvFollower {
    /// Fresh follower at rest.
    pub fn new() -> Self {
        Self { env: 0.0 }
    }

    /// Drops the envelope back to zero.
    pub fn reset(&mut self) {
        self.env = 0.0;
    }

    /// Current envelope value without advancing.
    pub fn value(&self) -> f32 {
        self.env
    }

    /// Feeds one sample and returns the smoothed magnitude.
    #[inline]
    pub fn process(&mut self, x: f32, attack_s: f32, release_s: f32, sample_rate: f32) -> f32 {
        let sr = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let rect = if x.is_finite() { x.abs() } else { 0.0 };
        let time = if rect > self.env { attack_s } else { release_s };
        let coeff = time_coeff(time, sr);
        self.env += (rect - self.env) * coeff;
        if !self.env.is_finite() {
            self.env = 0.0;
        }
        self.env.clamp(0.0, 4.0)
    }

    /// Converts a linear envelope into an octave offset for cutoff modulation.
    #[inline]
    pub fn octaves(&self, depth: f32, max_octaves: f32) -> f32 {
        let d = if depth.is_finite() { depth } else { 0.0 };
        self.env * d * max_octaves
    }
}

/// One-pole smoothing coefficient for a time constant in seconds.
#[inline]
pub fn time_coeff(time_s: f32, sample_rate: f32) -> f32 {
    if !time_s.is_finite() || time_s <= 0.0 {
        return 1.0;
    }
    let sr = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
        sample_rate
    } else {
        48_000.0
    };
    let x = -1.0 / (time_s * sr);
    (1.0 - x.exp()).clamp(0.0, 1.0)
}

/// Soft clipper with unity slope at zero.
///
/// `gain` is the drive gain. `tanh(x * gain) / gain` leaves small signals
/// essentially untouched and saturates large ones, so raising drive adds
/// harmonics without a level jump. The result is clamped and NaN-guarded, so a
/// hostile input can never poison the filter state downstream.
#[inline]
pub fn soft_clip(x: f32, gain: f32) -> f32 {
    let g = if gain.is_finite() && gain > 1e-6 {
        gain
    } else {
        1.0
    };
    let y = (x * g).tanh() / g;
    if y.is_finite() {
        y.clamp(-8.0, 8.0)
    } else {
        0.0
    }
}

/// Applies a bipolar octave offset to a cutoff, clamped to the audible band.
#[inline]
pub fn modulated_cutoff(base_hz: f32, octave_offset: f32, sample_rate: f32) -> f32 {
    let sr = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
        sample_rate
    } else {
        48_000.0
    };
    let nyquist = sr * 0.5;
    let base = if base_hz.is_finite() {
        base_hz.clamp(1.0, nyquist)
    } else {
        1_000.0
    };
    let oct = if octave_offset.is_finite() {
        octave_offset.clamp(-12.0, 12.0)
    } else {
        0.0
    };
    (base * 2f32.powf(oct)).clamp(1.0, nyquist * 0.95)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lfo_stays_bipolar_and_bounded() {
        let mut lfo = Lfo::new();
        for shape in LfoShape::ALL {
            lfo.reset();
            for _ in 0..20_000 {
                let v = lfo.tick(7.0, shape, 48_000.0);
                assert!(v.is_finite(), "{shape:?}");
                assert!((-1.001..=1.001).contains(&v), "{shape:?} -> {v}");
            }
        }
    }

    #[test]
    fn lfo_sine_completes_a_cycle() {
        let mut lfo = Lfo::new();
        let mut prev = lfo.tick(1.0, LfoShape::Sine, 48_000.0);
        let mut crossings = 0;
        for _ in 0..48_000 {
            let v = lfo.tick(1.0, LfoShape::Sine, 48_000.0);
            if prev < 0.0 && v >= 0.0 {
                crossings += 1;
            }
            prev = v;
        }
        assert!(crossings >= 1, "no cycle in one second");
    }

    #[test]
    fn lfo_handles_zero_rate_and_nan_rate() {
        let mut lfo = Lfo::new();
        let a = lfo.tick(0.0, LfoShape::Saw, 48_000.0);
        let b = lfo.tick(f32::NAN, LfoShape::Saw, 48_000.0);
        assert!(a.is_finite() && b.is_finite());
    }

    #[test]
    fn env_follower_tracks_and_decays() {
        let mut e = EnvFollower::new();
        for _ in 0..4_800 {
            e.process(0.5, 0.001, 0.05, 48_000.0);
        }
        let peak = e.value();
        assert!((peak - 0.5).abs() < 0.02, "peak {peak}");
        for _ in 0..48_000 {
            e.process(0.0, 0.001, 0.05, 48_000.0);
        }
        assert!(e.value() < 0.01, "decayed to {}", e.value());
    }

    #[test]
    fn env_follower_ignores_non_finite_input() {
        let mut e = EnvFollower::new();
        e.process(f32::NAN, 0.01, 0.01, 48_000.0);
        e.process(f32::INFINITY, 0.01, 0.01, 48_000.0);
        assert!(e.value().is_finite());
    }

    #[test]
    fn modulated_cutoff_is_clamped() {
        assert!((modulated_cutoff(1_000.0, 0.0, 48_000.0) - 1_000.0).abs() < 1e-3);
        assert!(modulated_cutoff(1_000.0, 99.0, 48_000.0) < 24_000.0);
        assert!(modulated_cutoff(1_000.0, -99.0, 48_000.0) >= 1.0);
        assert!(modulated_cutoff(f32::NAN, f32::NAN, f32::NAN).is_finite());
    }

    #[test]
    fn time_coeff_is_bounded() {
        assert_eq!(time_coeff(0.0, 48_000.0), 1.0);
        assert_eq!(time_coeff(-1.0, 48_000.0), 1.0);
        let c = time_coeff(0.01, 48_000.0);
        assert!(c > 0.0 && c < 1.0, "{c}");
    }
}
