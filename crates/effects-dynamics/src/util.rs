//! Shared DSP primitives for the dynamics family.
//!
//! Everything here is allocation-free after construction: the only `Vec`
//! allocation happens inside [`DelayLine::resize`], which the processors call
//! from `prepare` and never from `process`.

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

/// One-pole smoothing coefficient for a given time constant.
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
/// NaN is mapped to `lo`; this keeps the audio path free of non-finite values
/// even if a host hands us a malformed parameter.
#[inline]
pub fn sane(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        lo
    }
}

/* ────────────────────────────── biquad ────────────────────────────── */

/// A direct-form-II transposed biquad section.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    /// A pass-through section (used before the first design call).
    pub fn identity() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Clears the filter memory.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// 2nd-order Butterworth low-pass (RBJ bilinear form, `Q = 1/√2`).
    pub fn butterworth_lp(sample_rate: f32, freq: f32) -> Self {
        let (w0, cos_w0, alpha) = Self::prewarp(sample_rate, freq);
        let _ = w0;
        let a0 = 1.0 + alpha;
        let b0 = (1.0 - cos_w0) * 0.5;
        let b1 = 1.0 - cos_w0;
        let b2 = b0;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// 2nd-order Butterworth high-pass (RBJ bilinear form, `Q = 1/√2`).
    pub fn butterworth_hp(sample_rate: f32, freq: f32) -> Self {
        let (_, cos_w0, alpha) = Self::prewarp(sample_rate, freq);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 + cos_w0) * 0.5;
        let b1 = -(1.0 + cos_w0);
        let b2 = b0;
        Self {
            b0: b0 / a0,
            b1: b1 / a0,
            b2: b2 / a0,
            a1: (-2.0 * cos_w0) / a0,
            a2: (1.0 - alpha) / a0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn prewarp(sample_rate: f32, freq: f32) -> (f32, f32, f32) {
        let sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let nyq = sr * 0.5;
        let f = freq.clamp(1.0, nyq * 0.98);
        let w0 = 2.0 * std::f32::consts::PI * f / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        // Butterworth: Q = 1/sqrt(2)  =>  alpha = sin(w0) / (2Q) = sin(w0)/sqrt(2)
        let alpha = sin_w0 * std::f32::consts::FRAC_1_SQRT_2;
        (w0, cos_w0, alpha)
    }

    /// Runs one sample through the section.
    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

/// A 4th-order Linkwitz-Riley filter: two cascaded Butterworth 2nd-order
/// sections. LR4 low-pass and high-pass sum to a 2nd-order all-pass, so a
/// three-way tree built from them reconstructs the input in magnitude.
#[derive(Debug, Clone, Copy)]
pub struct LinkwitzRiley4 {
    s1: Biquad,
    s2: Biquad,
}

impl LinkwitzRiley4 {
    /// Builds an LR4 low-pass at `freq`.
    pub fn lowpass(sample_rate: f32, freq: f32) -> Self {
        Self {
            s1: Biquad::butterworth_lp(sample_rate, freq),
            s2: Biquad::butterworth_lp(sample_rate, freq),
        }
    }

    /// Builds an LR4 high-pass at `freq`.
    pub fn highpass(sample_rate: f32, freq: f32) -> Self {
        Self {
            s1: Biquad::butterworth_hp(sample_rate, freq),
            s2: Biquad::butterworth_hp(sample_rate, freq),
        }
    }

    /// Clears both sections.
    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }

    /// Runs one sample through both sections.
    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        self.s2.tick(self.s1.tick(x))
    }
}

/* ─────────────────────────── one-pole filters ─────────────────────────── */

/// One-pole high-pass used on detector / side-chain paths.
///
/// `cutoff` is in Hz; the filter is a standard DC blocker with a tunable
/// corner, which is exactly what a side-chain HPF wants (no resonance, no
/// overshoot, negligible cost).
#[derive(Debug, Clone, Copy)]
pub struct OnePoleHp {
    coeff: f32,
    prev_in: f32,
    prev_out: f32,
}

impl OnePoleHp {
    /// Builds the section for a corner frequency.
    pub fn new(sample_rate: f32, cutoff: f32) -> Self {
        let sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let f = cutoff.clamp(1.0, sr * 0.49);
        let rc = 1.0 / (2.0 * std::f32::consts::PI * f);
        let dt = 1.0 / sr;
        let coeff = rc / (rc + dt);
        Self {
            coeff,
            prev_in: 0.0,
            prev_out: 0.0,
        }
    }

    /// Clears state.
    pub fn reset(&mut self) {
        self.prev_in = 0.0;
        self.prev_out = 0.0;
    }

    /// Runs one sample.
    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        let y = self.coeff * (self.prev_out + x - self.prev_in);
        self.prev_in = x;
        self.prev_out = y;
        y
    }
}

/* ─────────────────────────── envelope follower ─────────────────────────── */

/// Peak envelope follower with independent attack and release coefficients.
///
/// The detector is peak-based (instant attack on a rising edge is controlled
/// by `attack_coeff`), which is what a compressor wants: it reacts to the
/// crest of a transient rather than its average power.
#[derive(Debug, Clone, Copy)]
pub struct EnvFollower {
    env: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl EnvFollower {
    /// Builds a follower with times in milliseconds.
    pub fn new(attack_ms: f32, release_ms: f32, sample_rate: f32) -> Self {
        Self {
            env: 0.0,
            attack_coeff: time_coeff(attack_ms, sample_rate),
            release_coeff: time_coeff(release_ms, sample_rate),
        }
    }

    /// Retunes the follower without clearing its envelope.
    pub fn set_times(&mut self, attack_ms: f32, release_ms: f32, sample_rate: f32) {
        self.attack_coeff = time_coeff(attack_ms, sample_rate);
        self.release_coeff = time_coeff(release_ms, sample_rate);
    }

    /// Clears the envelope.
    pub fn reset(&mut self) {
        self.env = 0.0;
    }

    /// Feeds one rectified peak sample and returns the envelope.
    #[inline]
    pub fn tick(&mut self, peak: f32) -> f32 {
        let p = if peak.is_finite() { peak.abs() } else { 0.0 };
        let c = if p > self.env {
            self.attack_coeff
        } else {
            self.release_coeff
        };
        self.env += (p - self.env) * c;
        if self.env < 1e-12 {
            self.env = 0.0;
        }
        self.env
    }

    /// Current envelope value.
    pub fn value(&self) -> f32 {
        self.env
    }
}

/* ───────────────────────────── delay line ───────────────────────────── */

/// Fixed-capacity ring buffer used for look-ahead.
///
/// Capacity is set once in `prepare`; `push` never allocates and never
/// branches on capacity growth.
#[derive(Debug, Clone)]
pub struct DelayLine {
    buf: Vec<f32>,
    idx: usize,
}

impl DelayLine {
    /// Allocates a line of `capacity` samples.
    pub fn with_capacity(capacity: usize) -> Self {
        let cap = capacity.max(1) + 4;
        Self {
            buf: vec![0.0; cap],
            idx: 0,
        }
    }

    /// Grows or shrinks the line, preserving nothing. Called from `prepare`
    /// only.
    pub fn resize(&mut self, capacity: usize) {
        let cap = capacity.max(1) + 4;
        if self.buf.len() != cap {
            self.buf.clear();
            self.buf.resize(cap, 0.0);
        } else {
            for v in self.buf.iter_mut() {
                *v = 0.0;
            }
        }
        self.idx = 0;
    }

    /// Clears without reallocating.
    pub fn reset(&mut self) {
        for v in self.buf.iter_mut() {
            *v = 0.0;
        }
        self.idx = 0;
    }

    /// Largest delay this line can hold.
    pub fn capacity(&self) -> usize {
        self.buf.len().saturating_sub(1)
    }

    /// Writes `x` and returns the sample written `delay` steps ago.
    ///
    /// `delay == 0` returns `x` unchanged.
    #[inline]
    pub fn push(&mut self, x: f32, delay: usize) -> f32 {
        let cap = self.buf.len();
        self.buf[self.idx] = x;
        let d = delay.min(cap - 1);
        let read = (self.idx + cap - d) % cap;
        let out = if d == 0 { x } else { self.buf[read] };
        self.idx += 1;
        if self.idx >= cap {
            self.idx = 0;
        }
        out
    }
}

/* ─────────────────────────── gain computer ─────────────────────────── */

/// Soft-knee downward gain computer, all in the dB domain.
///
/// Returns the gain reduction in dB (positive means attenuation).
#[inline]
pub fn soft_knee_gr(input_db: f32, threshold_db: f32, ratio: f32, knee_db: f32) -> f32 {
    let r = ratio.max(1.0);
    let slope = 1.0 - 1.0 / r;
    let over = input_db - threshold_db;
    if knee_db <= 0.0 {
        if over > 0.0 {
            over * slope
        } else {
            0.0
        }
    } else {
        let half = knee_db * 0.5;
        if over <= -half {
            0.0
        } else if over >= half {
            over * slope
        } else {
            // Quadratic interpolation across the knee.
            let t = over + half;
            slope * t * t / (2.0 * knee_db)
        }
    }
}

/// Upward-compressor gain computer: boosts material *below* the threshold.
///
/// Returns the gain in dB (positive means boost).
#[inline]
pub fn upward_gain_db(input_db: f32, threshold_db: f32, ratio: f32) -> f32 {
    let r = ratio.max(1.0);
    let under = threshold_db - input_db;
    if under > 0.0 {
        under * (1.0 - 1.0 / r)
    } else {
        0.0
    }
}

/* ─────────────────────────── stereo helpers ─────────────────────────── */

/// Peak of a stereo pair, used for stereo-linked detection.
#[inline]
pub fn stereo_peak(l: f32, r: f32) -> f32 {
    let al = if l.is_finite() { l.abs() } else { 0.0 };
    let ar = if r.is_finite() { r.abs() } else { 0.0 };
    if al > ar {
        al
    } else {
        ar
    }
}

/// Flushes denormal-sized values to zero so long release tails do not drag
/// the CPU into denormal arithmetic.
#[inline]
pub fn flush(v: f32) -> f32 {
    if v.abs() < 1e-20 {
        0.0
    } else {
        v
    }
}
