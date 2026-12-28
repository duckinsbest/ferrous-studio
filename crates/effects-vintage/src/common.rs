//! Shared DSP building blocks for the vintage effect bundle.
//!
//! Every primitive here is allocation-free after [`DelayLine::prepare`],
//! panic-free, denormal-safe and free of `unsafe`. The pieces are deliberately
//! small so each effect can be read on its own: a fractional delay line, an RBJ
//! biquad, a Linkwitz-Riley 4th-order crossover, a first-order allpass for the
//! phaser, an LFO, the constant-power pan law and a BBD-style compander.

use std::f32::consts::{PI, TAU};

/// Sample rate used whenever a caller hands in a nonsense rate.
pub const FALLBACK_SR: f32 = 48_000.0;

/* ───────────────────────────── housekeeping ─────────────────────────── */

/// Replaces non-finite samples with silence and flushes denormals.
#[inline]
pub fn flush(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x.abs() < 1e-20 {
        return 0.0;
    }
    x
}

/// Clamps a sample into a survivable window and kills non-finite values.
#[inline]
pub fn sanitize(x: f32) -> f32 {
    let v = flush(x);
    v.clamp(-32.0, 32.0)
}

/// Padé approximation of `tanh` — saturates smoothly and never overflows.
#[inline]
pub fn soft_clip(x: f32) -> f32 {
    let v = if x.is_finite() {
        x.clamp(-3.0, 3.0)
    } else {
        0.0
    };
    let v2 = v * v;
    v * (27.0 + v2) / (27.0 + 9.0 * v2)
}

/// Coerces a sample rate into something usable.
#[inline]
pub fn safe_sr(sr: f32) -> f32 {
    if sr.is_finite() && sr > 0.0 {
        sr
    } else {
        FALLBACK_SR
    }
}

/// Milliseconds converted to a (fractional) sample count.
#[inline]
pub fn ms_to_samples(ms: f32, sample_rate: f32) -> f32 {
    let sr = safe_sr(sample_rate);
    let m = if ms.is_finite() { ms.max(0.0) } else { 0.0 };
    m * 0.001 * sr
}

/// Constant-power pan gains for a position in `-1.0..1.0` (left..right).
///
/// Returns `(left, right)` with `left² + right² == 1`.
#[inline]
pub fn pan_gains(position: f32) -> (f32, f32) {
    let p = if position.is_finite() {
        position.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let theta = (p + 1.0) * 0.25 * PI;
    (theta.cos(), theta.sin())
}

/// Normalises a phase into `0.0..1.0`, tolerating negatives and NaN.
#[inline]
pub fn wrap01(phase: f32) -> f32 {
    if !phase.is_finite() {
        return 0.0;
    }
    let p = phase - phase.floor();
    if p >= 1.0 {
        0.0
    } else {
        p
    }
}

/* ──────────────────────────── delay line ────────────────────────────── */

/// Fractional delay line backed by a power-of-two ring buffer.
///
/// Capacity is fixed in [`DelayLine::prepare`]; reading and writing afterwards
/// touches no heap memory and cannot panic.
#[derive(Debug, Clone, Default)]
pub struct DelayLine {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
}

impl DelayLine {
    /// Empty line; call [`DelayLine::prepare`] before use.
    pub fn new() -> Self {
        Self {
            buf: Vec::new(),
            mask: 0,
            write: 0,
        }
    }

    /// Allocates (or reuses) a buffer holding at least `max_samples` frames.
    pub fn prepare(&mut self, max_samples: usize) {
        let want = max_samples.max(16).next_power_of_two();
        if self.buf.len() != want {
            self.buf = vec![0.0; want];
        } else {
            self.buf.fill(0.0);
        }
        self.mask = want - 1;
        self.write = 0;
    }

    /// Zeroes the contents without reallocating.
    pub fn clear(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    /// Number of frames the line can hold.
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    /// True once [`DelayLine::prepare`] has been called.
    pub fn is_ready(&self) -> bool {
        !self.buf.is_empty()
    }

    /// Writes one frame and advances the write head.
    #[inline]
    pub fn push(&mut self, sample: f32) {
        if self.buf.is_empty() {
            return;
        }
        self.buf[self.write & self.mask] = sample;
        self.write = self.write.wrapping_add(1);
    }

    /// Reads `delay_samples` frames back with linear interpolation.
    #[inline]
    pub fn read(&self, delay_samples: f32) -> f32 {
        if self.buf.is_empty() {
            return 0.0;
        }
        let max = (self.mask as f32) - 2.0;
        let d = if delay_samples.is_finite() {
            delay_samples.clamp(1.0, max)
        } else {
            1.0
        };
        let whole = d.floor();
        let frac = d - whole;
        let i0 = whole as usize;
        let i1 = i0 + 1;
        let a = self.buf[self.write.wrapping_sub(i0) & self.mask];
        let b = self.buf[self.write.wrapping_sub(i1) & self.mask];
        a + (b - a) * frac
    }
}

/* ───────────────────────────── biquad ───────────────────────────────── */

/// The RBJ filter shapes the bundle needs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterKind {
    /// 12 dB/oct low-pass.
    LowPass,
    /// 12 dB/oct high-pass.
    HighPass,
    /// Constant-peak-gain band-pass.
    BandPass,
    /// Narrow notch.
    Notch,
    /// High shelf, `gain_db` above the corner.
    HighShelf,
    /// Low shelf, `gain_db` below the corner.
    LowShelf,
}

impl FilterKind {
    /// Number of shapes the stepped selectors offer.
    pub const COUNT: u32 = 6;

    /// Maps a stepped selector index onto a shape, wrapping out of range.
    pub fn from_index(index: u32) -> Self {
        match index % Self::COUNT {
            0 => Self::LowPass,
            1 => Self::HighPass,
            2 => Self::BandPass,
            3 => Self::Notch,
            4 => Self::HighShelf,
            _ => Self::LowShelf,
        }
    }

    /// Stable label for the browser.
    pub fn label(self) -> &'static str {
        match self {
            Self::LowPass => "Low Pass",
            Self::HighPass => "High Pass",
            Self::BandPass => "Band Pass",
            Self::Notch => "Notch",
            Self::HighShelf => "High Shelf",
            Self::LowShelf => "Low Shelf",
        }
    }
}

/// Second-order RBJ biquad in transposed direct form II.
#[derive(Debug, Clone, Copy, Default)]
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
    /// Identity filter: passes the signal through untouched.
    pub fn new() -> Self {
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

    /// Configures the filter from a shape, corner frequency, quality and shelf gain.
    pub fn set(&mut self, kind: FilterKind, sample_rate: f32, freq: f32, q: f32, gain_db: f32) {
        let sr = safe_sr(sample_rate);
        let nyquist = sr * 0.49;
        let f = if freq.is_finite() {
            freq.clamp(5.0, nyquist)
        } else {
            1_000.0
        };
        let q = if q.is_finite() {
            q.clamp(0.05, 16.0)
        } else {
            0.707
        };
        let w0 = TAU * f / sr;
        let cos_w0 = w0.cos();
        let sin_w0 = w0.sin();
        let alpha = sin_w0 / (2.0 * q);

        let (b0, b1, b2, a0, a1, a2) = match kind {
            FilterKind::LowPass => {
                let b1 = 1.0 - cos_w0;
                let b0 = b1 * 0.5;
                (b0, b1, b0, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha)
            }
            FilterKind::HighPass => {
                let b0 = (1.0 + cos_w0) * 0.5;
                (
                    b0,
                    -(1.0 + cos_w0),
                    b0,
                    1.0 + alpha,
                    -2.0 * cos_w0,
                    1.0 - alpha,
                )
            }
            FilterKind::BandPass => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos_w0, 1.0 - alpha),
            FilterKind::Notch => (
                1.0,
                -2.0 * cos_w0,
                1.0,
                1.0 + alpha,
                -2.0 * cos_w0,
                1.0 - alpha,
            ),
            FilterKind::HighShelf | FilterKind::LowShelf => {
                let amp = 10f32.powf(gain_db.clamp(-30.0, 30.0) / 40.0);
                let sq = amp.sqrt();
                let beta = 2.0 * sq * alpha;
                if kind == FilterKind::HighShelf {
                    let b0 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 + beta);
                    let b1 = -2.0 * amp * ((amp - 1.0) + (amp + 1.0) * cos_w0);
                    let b2 = amp * ((amp + 1.0) + (amp - 1.0) * cos_w0 - beta);
                    let a0 = (amp + 1.0) - (amp - 1.0) * cos_w0 + beta;
                    let a1 = 2.0 * ((amp - 1.0) - (amp + 1.0) * cos_w0);
                    let a2 = (amp + 1.0) - (amp - 1.0) * cos_w0 - beta;
                    (b0, b1, b2, a0, a1, a2)
                } else {
                    let b0 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 + beta);
                    let b1 = 2.0 * amp * ((amp - 1.0) - (amp + 1.0) * cos_w0);
                    let b2 = amp * ((amp + 1.0) - (amp - 1.0) * cos_w0 - beta);
                    let a0 = (amp + 1.0) + (amp - 1.0) * cos_w0 + beta;
                    let a1 = -2.0 * ((amp - 1.0) + (amp + 1.0) * cos_w0);
                    let a2 = (amp + 1.0) + (amp - 1.0) * cos_w0 - beta;
                    (b0, b1, b2, a0, a1, a2)
                }
            }
        };

        let inv = if a0.abs() > 1e-12 { 1.0 / a0 } else { 0.0 };
        self.b0 = b0 * inv;
        self.b1 = b1 * inv;
        self.b2 = b2 * inv;
        self.a1 = a1 * inv;
        self.a2 = a2 * inv;
        if !(self.b0.is_finite()
            && self.b1.is_finite()
            && self.b2.is_finite()
            && self.a1.is_finite()
            && self.a2.is_finite())
        {
            *self = Self::new();
        }
    }

    /// Convenience: a 12 dB/oct low-pass.
    pub fn lowpass(&mut self, sample_rate: f32, freq: f32) {
        self.set(FilterKind::LowPass, sample_rate, freq, 0.707, 0.0);
    }

    /// Convenience: a 12 dB/oct high-pass.
    pub fn highpass(&mut self, sample_rate: f32, freq: f32) {
        self.set(FilterKind::HighPass, sample_rate, freq, 0.707, 0.0);
    }

    /// Clears the filter history.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// Runs one sample through the filter.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        if y.is_finite() {
            flush(y)
        } else {
            self.reset();
            0.0
        }
    }
}

/* ───────────────────────── Linkwitz-Riley 4th ───────────────────────── */

/// 4th-order Linkwitz-Riley crossover leg: two cascaded Butterworth biquads.
///
/// Low-pass and high-pass legs at the same corner sum to an allpass, which is
/// what makes a three-way split reconstruct the input without a phase hole.
#[derive(Debug, Clone, Copy, Default)]
pub struct Lr4 {
    s1: Biquad,
    s2: Biquad,
}

impl Lr4 {
    /// Unconfigured leg; call [`Lr4::lowpass`] or [`Lr4::highpass`].
    pub fn new() -> Self {
        Self {
            s1: Biquad::new(),
            s2: Biquad::new(),
        }
    }

    /// Configures both sections as low-pass at `freq`.
    pub fn lowpass(&mut self, sample_rate: f32, freq: f32) {
        let q = std::f32::consts::FRAC_1_SQRT_2;
        self.s1.set(FilterKind::LowPass, sample_rate, freq, q, 0.0);
        self.s2.set(FilterKind::LowPass, sample_rate, freq, q, 0.0);
    }

    /// Configures both sections as high-pass at `freq`.
    pub fn highpass(&mut self, sample_rate: f32, freq: f32) {
        let q = std::f32::consts::FRAC_1_SQRT_2;
        self.s1.set(FilterKind::HighPass, sample_rate, freq, q, 0.0);
        self.s2.set(FilterKind::HighPass, sample_rate, freq, q, 0.0);
    }

    /// Clears both sections.
    pub fn reset(&mut self) {
        self.s1.reset();
        self.s2.reset();
    }

    /// Runs one sample through both sections.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.s2.process(self.s1.process(x))
    }
}

/* ───────────────────────────── allpass ──────────────────────────────── */

/// First-order allpass section used by the optical phaser.
///
/// The phase sweeps a full 180° between DC and Nyquist, which is what produces
/// the moving notches when several of them are summed with the dry signal.
#[derive(Debug, Clone, Copy)]
pub struct Allpass1 {
    coeff: f32,
    x1: f32,
    y1: f32,
}

impl Default for Allpass1 {
    fn default() -> Self {
        Self::new()
    }
}

impl Allpass1 {
    /// Identity section with no phase rotation.
    pub fn new() -> Self {
        Self {
            coeff: 0.0,
            x1: 0.0,
            y1: 0.0,
        }
    }

    /// Places the section's 90° point at `freq` Hz.
    pub fn set_freq(&mut self, sample_rate: f32, freq: f32) {
        let sr = safe_sr(sample_rate);
        let f = if freq.is_finite() {
            freq.clamp(10.0, sr * 0.45)
        } else {
            500.0
        };
        // Bilinear allpass: the 90° point lands on `freq`.
        let t = (PI * f / sr).tan();
        let a = (1.0 - t) / (1.0 + t);
        self.coeff = if a.is_finite() {
            a.clamp(-0.9999, 0.9999)
        } else {
            0.0
        };
    }

    /// Clears the section history.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    /// Runs one sample through the section.
    ///
    /// Implements `H(z) = (a - z⁻¹) / (1 - a z⁻¹)`, whose pole sits at `+a` so
    /// the 90° point of the phase sweep lands on the requested frequency.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.coeff * (x + self.y1) - self.x1;
        self.x1 = x;
        self.y1 = if y.is_finite() { y } else { 0.0 };
        self.y1
    }
}

/* ──────────────────────────────── LFO ───────────────────────────────── */

/// LFO waveform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// Smooth sinusoid.
    Sine,
    /// Symmetric triangle.
    Triangle,
}

impl Shape {
    /// Evaluates the shape at a normalised phase.
    pub fn value(self, phase: f32) -> f32 {
        let p = wrap01(phase);
        match self {
            Shape::Sine => (TAU * p).sin(),
            Shape::Triangle => 4.0 * (p - 0.5).abs() - 1.0,
        }
    }
}

/// Free-running normalised-phase oscillator.
///
/// The phase is an accumulator wrapped every advance, so it can never drift
/// outside `0.0..1.0` however long the transport runs.
#[derive(Debug, Clone)]
pub struct Lfo {
    phase: f32,
    inc: f32,
}

impl Lfo {
    /// Creates a stopped oscillator with the given starting phase.
    pub fn new(phase: f32) -> Self {
        Self {
            phase: wrap01(phase),
            inc: 0.0,
        }
    }

    /// Sets the rate in Hz, clamped to half the sample rate.
    pub fn set_rate(&mut self, hz: f32, sample_rate: f32) {
        let sr = safe_sr(sample_rate);
        let rate = if hz.is_finite() { hz.max(0.0) } else { 0.0 };
        self.inc = (rate / sr).clamp(0.0, 0.5);
    }

    /// Current normalised phase.
    pub fn phase(&self) -> f32 {
        self.phase
    }

    /// Forces the phase to a normalised position.
    pub fn set_phase(&mut self, phase: f32) {
        self.phase = wrap01(phase);
    }

    /// Advances one sample and returns the new phase.
    #[inline]
    pub fn advance(&mut self) -> f32 {
        self.phase += self.inc;
        if !(0.0..1.0).contains(&self.phase) {
            self.phase = wrap01(self.phase);
        }
        self.phase
    }

    /// Advances one sample and evaluates `shape` at `phase + offset`.
    #[inline]
    pub fn next_offset(&mut self, shape: Shape, offset: f32) -> f32 {
        let p = self.advance();
        shape.value(p + offset)
    }
}

/* ──────────────────────────── compander ─────────────────────────────── */

/// Bucket-brigade compander: square-root encode, square-law decode.
///
/// The encoder lifts low-level detail before it enters the noisy delay line;
/// the decoder applies the exact inverse, so the wanted signal comes back
/// unchanged while anything picked up inside the line (clock noise, hiss) is
/// pushed down by the expansion curve. This is the trick every BBD chorus used
/// to keep its noise floor quiet.
#[derive(Debug, Clone, Copy)]
pub struct Compander {
    unity: f32,
}

impl Default for Compander {
    fn default() -> Self {
        Self::new(0.5)
    }
}

impl Compander {
    /// Builds a compander whose unity point sits at `unity` (linear amplitude).
    pub fn new(unity: f32) -> Self {
        let u = if unity.is_finite() && unity > 0.0 {
            unity
        } else {
            0.5
        };
        Self { unity: u }
    }

    /// Encoder: `sign(x) * u * sqrt(|x| / u)`.
    #[inline]
    pub fn encode(&self, x: f32) -> f32 {
        let a = x.abs();
        if !a.is_finite() || a <= 0.0 {
            return 0.0;
        }
        let s = if x < 0.0 { -1.0 } else { 1.0 };
        s * self.unity * (a / self.unity).sqrt()
    }

    /// Decoder: `sign(y) * u * (|y| / u)²`.
    #[inline]
    pub fn decode(&self, y: f32) -> f32 {
        let a = y.abs();
        if !a.is_finite() || a <= 0.0 {
            return 0.0;
        }
        let s = if y < 0.0 { -1.0 } else { 1.0 };
        let n = a / self.unity;
        sanitize(s * self.unity * n * n)
    }
}

/* ─────────────────────────────── noise ──────────────────────────────── */

/// Cheap deterministic white noise (xorshift32), one sample at a time.
#[derive(Debug, Clone)]
pub struct WhiteNoise {
    state: u32,
}

impl WhiteNoise {
    /// Seeds the generator; a zero seed is remapped so the sequence never sticks.
    pub fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9 } else { seed },
        }
    }

    /// Returns the next sample in `-1.0..1.0`.
    #[inline]
    pub fn next(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        (x >> 8) as f32 / 8_388_608.0 - 1.0
    }
}

/* ──────────────────────────── small helpers ─────────────────────────── */

/// One-pole gain smoother that cannot go non-finite.
#[derive(Debug, Clone, Copy)]
pub struct Smooth {
    value: f32,
    coeff: f32,
}

impl Smooth {
    /// Starts at `initial` with the given time constant in milliseconds.
    pub fn new(initial: f32, sample_rate: f32, time_ms: f32) -> Self {
        let mut s = Self {
            value: initial,
            coeff: 1.0,
        };
        s.set_time(time_ms, sample_rate);
        s
    }

    /// Sets the smoothing time constant; `0 ms` disables smoothing.
    pub fn set_time(&mut self, time_ms: f32, sample_rate: f32) {
        let sr = safe_sr(sample_rate);
        let t = if time_ms.is_finite() {
            time_ms.max(0.0)
        } else {
            0.0
        };
        self.coeff = if t <= 0.0 {
            1.0
        } else {
            (1.0 - (-1.0 / (t * 0.001 * sr)).exp()).clamp(0.0, 1.0)
        };
    }

    /// Jumps to a value without ramping.
    pub fn set_immediate(&mut self, v: f32) {
        self.value = if v.is_finite() { v } else { 0.0 };
    }

    /// Current value.
    pub fn value(&self) -> f32 {
        self.value
    }

    /// Advances one sample toward `target`.
    #[inline]
    pub fn process(&mut self, target: f32) -> f32 {
        let t = if target.is_finite() { target } else { 0.0 };
        self.value += (t - self.value) * self.coeff;
        if !self.value.is_finite() {
            self.value = 0.0;
        }
        self.value
    }
}

/// Maps a normalised `0.0..1.0` control onto `-1.0..1.0`.
#[inline]
pub fn bipolar(norm: f32) -> f32 {
    if norm.is_finite() {
        norm.clamp(0.0, 1.0) * 2.0 - 1.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_line_reads_back_the_pushed_sample() {
        let mut line = DelayLine::new();
        line.prepare(64);
        line.push(1.0);
        for _ in 0..3 {
            line.push(0.0);
        }
        assert!(line.read(4.0) - 1.0 < 1e-6);
        assert!(line.read(1.0).abs() < 1e-6);
    }

    #[test]
    fn delay_line_survives_garbage_delays() {
        let mut line = DelayLine::new();
        line.prepare(32);
        line.push(0.5);
        for d in [-1e9f32, 0.0, 1e9, f32::NAN, f32::INFINITY] {
            assert!(line.read(d).is_finite());
        }
    }

    #[test]
    fn unprepared_delay_line_is_silent() {
        let line = DelayLine::new();
        assert_eq!(line.read(2.0), 0.0);
        assert!(!line.is_ready());
    }

    #[test]
    fn lr4_legs_sum_to_flat_magnitude() {
        // Low + high at the same corner must sum to an allpass: same energy.
        let mut lp = Lr4::new();
        let mut hp = Lr4::new();
        lp.lowpass(48_000.0, 1_000.0);
        hp.highpass(48_000.0, 1_000.0);
        let mut sum_energy = 0.0f32;
        let mut in_energy = 0.0f32;
        for i in 0..20_000 {
            let x = (TAU * 440.0 * i as f32 / 48_000.0).sin();
            let y = lp.process(x) + hp.process(x);
            if i > 2_000 {
                sum_energy += y * y;
                in_energy += x * x;
            }
        }
        let ratio = sum_energy / in_energy.max(1e-9);
        assert!((ratio - 1.0).abs() < 0.05, "ratio {ratio}");
    }

    #[test]
    fn biquad_filters_energy_the_right_way() {
        let mut lp = Biquad::new();
        lp.lowpass(48_000.0, 500.0);
        let mut hp = Biquad::new();
        hp.highpass(48_000.0, 5_000.0);
        let mut lo = 0.0f32;
        let mut hi = 0.0f32;
        for i in 0..48_000 {
            let x = (TAU * 100.0 * i as f32 / 48_000.0).sin();
            lo += lp.process(x).abs();
            hi += hp.process(x).abs();
        }
        assert!(lo > hi * 10.0, "lo {lo} hi {hi}");
    }

    #[test]
    fn biquad_survives_extremes() {
        for kind in [
            FilterKind::LowPass,
            FilterKind::HighPass,
            FilterKind::BandPass,
            FilterKind::Notch,
            FilterKind::HighShelf,
            FilterKind::LowShelf,
        ] {
            for f in [0.0f32, 1.0, 30_000.0, f32::NAN] {
                let mut b = Biquad::new();
                b.set(kind, 48_000.0, f, 0.707, 12.0);
                for _ in 0..200 {
                    assert!(b.process(0.4).is_finite());
                }
            }
        }
    }

    #[test]
    fn allpass_has_unit_magnitude() {
        let mut ap = Allpass1::new();
        ap.set_freq(48_000.0, 800.0);
        let mut out = 0.0f32;
        let mut inp = 0.0f32;
        for i in 0..20_000 {
            let x = (TAU * 700.0 * i as f32 / 48_000.0).sin();
            let y = ap.process(x);
            if i > 1_000 {
                out += y * y;
                inp += x * x;
            }
        }
        let ratio = out / inp.max(1e-9);
        assert!((ratio - 1.0).abs() < 0.02, "ratio {ratio}");
    }

    #[test]
    fn compander_round_trips_and_kills_small_signals() {
        let c = Compander::new(0.5);
        for x in [0.001f32, 0.1, 0.25, 0.5, 1.0] {
            let back = c.decode(c.encode(x));
            assert!((back - x).abs() < 1e-4, "{x} -> {back}");
        }
        let quiet = c.decode(0.01);
        assert!(quiet < 0.01 * 0.05, "quiet {quiet}");
    }

    #[test]
    fn lfo_phase_stays_normalised() {
        let mut lfo = Lfo::new(0.0);
        lfo.set_rate(9.0, 48_000.0);
        for _ in 0..200_000 {
            let p = lfo.advance();
            assert!((0.0..1.0).contains(&p));
        }
    }

    #[test]
    fn noise_is_bounded_and_not_constant() {
        let mut n = WhiteNoise::new(7);
        let mut min = 1.0f32;
        let mut max = -1.0f32;
        for _ in 0..10_000 {
            let v = n.next();
            assert!((-1.0..=1.0).contains(&v));
            min = min.min(v);
            max = max.max(v);
        }
        assert!(max - min > 1.0);
    }

    #[test]
    fn pan_is_constant_power() {
        for i in 0..=20 {
            let p = -1.0 + i as f32 * 0.1;
            let (l, r) = pan_gains(p);
            assert!((l * l + r * r - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn soft_clip_is_bounded_and_monotonic() {
        let mut prev = -1.0f32;
        for i in -400..=400 {
            let x = i as f32 * 0.02;
            let y = soft_clip(x);
            assert!(y.abs() <= 1.0);
            assert!(y >= prev - 1e-6);
            prev = y;
        }
        assert_eq!(soft_clip(f32::NAN), 0.0);
    }
}
