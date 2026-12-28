//! Shared DSP primitives for the transient family.
//!
//! Everything is allocation-free after construction: the only `Vec`
//! allocation happens in [`DelayLine::resize`], which processors call from
//! `prepare` and never from `process`.

use fs_plugin_api::ParamInfo;

/// Converts a linear amplitude to decibels, flooring at `-200 dB` so that
/// silence maps to a finite number instead of `-inf`.
#[inline]
pub fn lin_to_db(x: f32) -> f32 {
    let a = x.abs();
    if a < 1e-10 {
        -200.0
    } else {
        20.0 * a.log10()
    }
}

/// Converts decibels to a linear amplitude.
#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// One-pole smoothing coefficient for a given time constant in milliseconds.
///
/// Returns `1.0` for non-positive times, which makes the smoother a
/// pass-through.
#[inline]
pub fn time_coeff(time_ms: f32, sample_rate: f32) -> f32 {
    if time_ms <= 0.0 || sample_rate <= 0.0 {
        1.0
    } else {
        let n = time_ms * 0.001 * sample_rate;
        if n <= 0.0 {
            1.0
        } else {
            1.0 - (-1.0 / n).exp()
        }
    }
}

/// Clamps a value into `[lo, hi]` while guaranteeing a finite result.
///
/// NaN maps to `lo`, so a malformed host value can never poison the audio
/// path with a non-finite sample.
#[inline]
pub fn sane(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        lo
    }
}

/// Builds a [`ParamInfo`] with the boilerplate spelled out once.
pub fn param(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
    flags: u32,
    steps: u32,
) -> ParamInfo {
    ParamInfo {
        id,
        name: String::from(name),
        unit: String::from(unit),
        min,
        max,
        default,
        flags,
        steps,
    }
}

/* ──────────────────────────── one-pole ──────────────────────────── */

/// A one-pole low-pass, used as a parameter smoother and as a level meter.
#[derive(Debug, Clone, Copy)]
pub struct OnePole {
    z: f32,
    c: f32,
}

impl OnePole {
    /// Creates a smoother with a `time_ms` time constant.
    pub fn new(time_ms: f32, sample_rate: f32) -> Self {
        Self {
            z: 0.0,
            c: time_coeff(time_ms, sample_rate),
        }
    }

    /// Recomputes the coefficient for a new sample rate.
    pub fn set_time(&mut self, time_ms: f32, sample_rate: f32) {
        self.c = time_coeff(time_ms, sample_rate);
    }

    /// Clears the state.
    pub fn reset(&mut self) {
        self.z = 0.0;
    }

    /// Current state.
    pub fn value(&self) -> f32 {
        self.z
    }

    /// Pushes one sample.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.z += (x - self.z) * self.c;
        self.z
    }
}

/* ────────────────────────── envelope ─────────────────────────── */

/// An attack/release envelope follower over the rectified input.
#[derive(Debug, Clone, Copy)]
pub struct EnvFollower {
    env: f32,
    atk: f32,
    rel: f32,
}

impl EnvFollower {
    /// Builds a follower with the given attack and release times.
    pub fn new(attack_ms: f32, release_ms: f32, sample_rate: f32) -> Self {
        let mut s = Self {
            env: 0.0,
            atk: 0.0,
            rel: 0.0,
        };
        s.set_times(attack_ms, release_ms, sample_rate);
        s
    }

    /// Recomputes both coefficients.
    pub fn set_times(&mut self, attack_ms: f32, release_ms: f32, sample_rate: f32) {
        self.atk = time_coeff(attack_ms, sample_rate);
        self.rel = time_coeff(release_ms, sample_rate);
    }

    /// Clears the envelope.
    pub fn reset(&mut self) {
        self.env = 0.0;
    }

    /// Current envelope value.
    pub fn value(&self) -> f32 {
        self.env
    }

    /// Advances one sample with `x` (unrectified; the follower rectifies).
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let a = x.abs();
        let c = if a > self.env { self.atk } else { self.rel };
        self.env += (a - self.env) * c;
        self.env
    }
}

/* ───────────────────────────── biquad ───────────────────────────── */

/// A direct-form-I biquad used for tilt filtering and low-mono splitting.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Biquad {
    /// A pass-through section.
    pub fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// Second-order low-pass, RBJ cookbook, Q = std::f32::consts::FRAC_1_SQRT_2.
    pub fn lowpass(sample_rate: f32, freq: f32) -> Self {
        let sr = sample_rate.max(1.0);
        let f = freq.clamp(10.0, sr * 0.45);
        let w = 2.0 * std::f32::consts::PI * f / sr;
        let cw = w.cos();
        let alpha = w.sin() / (2.0 * std::f32::consts::FRAC_1_SQRT_2);
        let a0 = 1.0 + alpha;
        let mut s = Self::identity();
        s.b0 = (1.0 - cw) * 0.5 / a0;
        s.b1 = (1.0 - cw) / a0;
        s.b2 = s.b0;
        s.a1 = -2.0 * cw / a0;
        s.a2 = (1.0 - alpha) / a0;
        s
    }

    /// Clears the filter memory.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// One sample through the section.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/* ──────────────────────────── allpass ──────────────────────────── */

/// A first-order allpass used to decorrelate the side signal.
#[derive(Debug, Clone, Copy)]
pub struct Allpass1 {
    c: f32,
    x1: f32,
    y1: f32,
}

impl Allpass1 {
    /// Builds an allpass with coefficient `c` (stability requires `|c| < 1`).
    pub fn new(c: f32) -> Self {
        Self {
            c: c.clamp(-0.95, 0.95),
            x1: 0.0,
            y1: 0.0,
        }
    }

    /// Sets the coefficient, clamped for stability.
    pub fn set_coeff(&mut self, c: f32) {
        self.c = c.clamp(-0.95, 0.95);
    }

    /// Clears the state.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    /// One sample through the allpass.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = -self.c * x + self.x1 + self.c * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

/* ─────────────────────────── delay line ─────────────────────────── */

/// A circular delay line sized once in `prepare`.
#[derive(Debug, Clone)]
pub struct DelayLine {
    buf: Vec<f32>,
    pos: usize,
}

impl DelayLine {
    /// Allocates a line of `cap` samples.
    pub fn new(cap: usize) -> Self {
        Self {
            buf: vec![0.0; cap.max(2)],
            pos: 0,
        }
    }

    /// Reallocates the line. Only call from `prepare`.
    pub fn resize(&mut self, cap: usize) {
        self.buf = vec![0.0; cap.max(2)];
        self.pos = 0;
    }

    /// Clears the contents without reallocating.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    /// Number of samples the line can hold.
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// Writes `x` and returns the sample `delay` positions back.
    #[inline]
    pub fn write_read(&mut self, x: f32, delay: usize) -> f32 {
        let cap = self.buf.len();
        let d = delay.min(cap - 1);
        self.buf[self.pos] = x;
        let r = self.buf[(self.pos + cap - d) % cap];
        self.pos = (self.pos + 1) % cap;
        r
    }
}

/// Equal-power pan gains for a `-1..1` position.
#[inline]
pub fn pan_gains(pan: f32) -> (f32, f32) {
    let p = (pan.clamp(-1.0, 1.0) + 1.0) * 0.25 * std::f32::consts::PI;
    (p.cos(), p.sin())
}
