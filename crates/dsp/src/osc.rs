//! PolyBLEP anti-aliased oscillator and a tiny internal xorshift PRNG.

use fs_model::Waveform;

/// Minimal xorshift32 PRNG — deterministic, allocation-free, no external deps.
#[derive(Debug, Clone)]
pub struct Rng {
    state: u32,
}

impl Rng {
    /// Creates a PRNG seeded with `seed` (zero is remapped to a non-zero constant).
    pub fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9 } else { seed },
        }
    }

    /// Advances the generator and returns the next `u32`.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Returns white noise in `-1.0..1.0`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        // map 0..u32::MAX onto -1..1
        (self.next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

/// PolyBLEP correction term for a band-limited step at `t` with increment `dt`.
#[inline]
fn poly_blep(t: f32, dt: f32) -> f32 {
    if dt <= 0.0 {
        return 0.0;
    }
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

/// PolyBLEP anti-aliased oscillator.
///
/// Phase runs in `0.0..1.0`. All waveforms are generated in place with no
/// allocation, and output is roughly `-1.0..1.0` (triangle is normalised).
#[derive(Debug, Clone)]
pub struct Osc {
    sr: f32,
    wave: Waveform,
    phase: f32,
    /// leaky integrator state for the triangle waveform
    tri: f32,
    rng: Rng,
}

impl Osc {
    /// Creates an oscillator for the given sample rate, defaulting to a sine wave.
    pub fn new(sr: f32) -> Self {
        Self {
            sr: if sr > 0.0 { sr } else { 44_100.0 },
            wave: Waveform::Sine,
            phase: 0.0,
            tri: 0.0,
            rng: Rng::new(0x1234_5678),
        }
    }

    /// Sample rate this oscillator was built for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Selects the waveform.
    pub fn set_wave(&mut self, wave: Waveform) {
        self.wave = wave;
    }

    /// Current waveform.
    pub fn wave(&self) -> Waveform {
        self.wave
    }

    /// Resets the phase (wrapped into `0..1`) and internal state.
    pub fn reset(&mut self, phase: f32) {
        let p = phase - phase.floor();
        self.phase = if p.is_finite() { p } else { 0.0 };
        self.tri = 0.0;
    }

    /// Sets the noise seed.
    pub fn set_seed(&mut self, seed: u32) {
        self.rng = Rng::new(seed);
    }

    /// Produces one sample. `phase_inc` is `hz / sample_rate`.
    pub fn tick(&mut self, phase_inc: f32) -> f32 {
        let inc = if phase_inc.is_finite() {
            phase_inc.clamp(0.0, 0.5)
        } else {
            0.0
        };

        let out = match self.wave {
            Waveform::Sine => (self.phase * core::f32::consts::TAU).sin(),
            Waveform::Saw => {
                let raw = 2.0 * self.phase - 1.0;
                raw - poly_blep(self.phase, inc)
            }
            Waveform::Square => {
                let raw = if self.phase < 0.5 { 1.0 } else { -1.0 };
                let mut second = self.phase + 0.5;
                if second >= 1.0 {
                    second -= 1.0;
                }
                raw + poly_blep(self.phase, inc) - poly_blep(second, inc)
            }
            Waveform::Triangle => {
                // integrate a band-limited square, leaky so DC cannot drift
                let sq = if self.phase < 0.5 { 1.0 } else { -1.0 };
                let mut second = self.phase + 0.5;
                if second >= 1.0 {
                    second -= 1.0;
                }
                let blep = sq + poly_blep(self.phase, inc) - poly_blep(second, inc);
                self.tri += 4.0 * inc * blep;
                self.tri *= 0.9995;
                self.tri.clamp(-1.2, 1.2)
            }
            Waveform::Noise => self.rng.next_f32(),
        };

        if self.wave != Waveform::Noise {
            self.phase += inc;
            if self.phase >= 1.0 {
                self.phase -= 1.0;
            }
        }

        if out.is_finite() {
            out.clamp(-1.5, 1.5)
        } else {
            0.0
        }
    }
}
