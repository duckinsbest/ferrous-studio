//! Shared DSP primitives for the modulation effects.
//!
//! Everything here is allocation-free once prepared, panic-free and free of
//! `unsafe`. The building blocks are deliberately small: an LFO, a fractional
//! delay line, a biquad for the chorus tone controls, a one-pole slew limiter
//! and the constant-power pan law used by [`crate::autopan`].

use std::f32::consts::{PI, TAU};

/// Number of distinct LFO shapes the stepped shape selectors accept.
pub const SHAPE_COUNT: u32 = 4;

/// LFO waveform.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Shape {
    /// Smooth sinusoid, the default for every modulation source.
    Sine,
    /// Linear rise and fall, symmetric around the midpoint.
    Triangle,
    /// Hard alternation between `-1` and `+1`.
    Square,
    /// Sample-and-hold: one new random value per cycle.
    Random,
}

impl Shape {
    /// Every shape in selector order.
    pub const ALL: [Shape; 4] = [Shape::Sine, Shape::Triangle, Shape::Square, Shape::Random];

    /// Maps a stepped parameter value onto a shape, wrapping out-of-range input.
    pub fn from_index(index: u32) -> Self {
        match index % SHAPE_COUNT {
            0 => Shape::Sine,
            1 => Shape::Triangle,
            2 => Shape::Square,
            _ => Shape::Random,
        }
    }

    /// Stable label for the browser and preset UI.
    pub fn label(self) -> &'static str {
        match self {
            Shape::Sine => "Sine",
            Shape::Triangle => "Triangle",
            Shape::Square => "Square",
            Shape::Random => "Random",
        }
    }
}

/// Wraps a phase into `0.0..1.0`, tolerating negatives and non-finite input.
#[inline]
pub fn wrap01(phase: f32) -> f32 {
    if !phase.is_finite() {
        return 0.0;
    }
    let mut p = phase - phase.floor();
    if p >= 1.0 {
        p = 0.0;
    }
    p
}

/// Free-running low-frequency oscillator with a held random source.
///
/// The phase is kept as a normalised `0.0..1.0` accumulator and wrapped every
/// advance, so it can never drift outside that window no matter how long the
/// transport runs or how the rate is automated.
#[derive(Debug, Clone)]
pub struct Lfo {
    phase: f32,
    inc: f32,
    held: f32,
    rng: u32,
}

impl Lfo {
    /// Creates an oscillator with the given seed for the random shape.
    pub fn new(seed: u32) -> Self {
        let mut lfo = Self {
            phase: 0.0,
            inc: 0.0,
            held: 0.0,
            rng: seed | 1,
        };
        lfo.held = lfo.next_random();
        lfo
    }

    /// Sets the rate in Hz; the phase increment is clamped to half the sample rate.
    pub fn set_rate(&mut self, hz: f32, sample_rate: f32) {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let rate = if hz.is_finite() { hz.max(0.0) } else { 0.0 };
        self.inc = (rate / sr).clamp(0.0, 0.5);
    }

    /// Current normalised phase, always inside `0.0..1.0`.
    pub fn phase(&self) -> f32 {
        self.phase
    }

    /// Forces the phase to a normalised position.
    pub fn set_phase(&mut self, phase: f32) {
        self.phase = wrap01(phase);
    }

    /// Advances one sample and returns the new normalised phase.
    pub fn advance(&mut self) -> f32 {
        self.phase += self.inc;
        if self.phase >= 1.0 || self.phase < 0.0 {
            self.phase = wrap01(self.phase);
            self.held = self.next_random();
        }
        self.phase
    }

    /// Evaluates a shape at an arbitrary phase without advancing.
    pub fn value_at(&self, shape: Shape, phase: f32) -> f32 {
        let p = wrap01(phase);
        let v = match shape {
            Shape::Sine => (TAU * p).sin(),
            Shape::Triangle => 4.0 * (p - 0.5).abs() - 1.0,
            Shape::Square => {
                if p < 0.5 {
                    1.0
                } else {
                    -1.0
                }
            }
            Shape::Random => self.held,
        };
        v.clamp(-1.0, 1.0)
    }

    /// Advances one sample and returns the shaped value in `-1.0..1.0`.
    pub fn next(&mut self, shape: Shape) -> f32 {
        let p = self.advance();
        self.value_at(shape, p)
    }

    /// Advances one sample and evaluates the shape at `phase + offset`.
    pub fn next_offset(&mut self, shape: Shape, offset: f32) -> f32 {
        let p = self.advance();
        self.value_at(shape, p + offset)
    }

    fn next_random(&mut self) -> f32 {
        // xorshift32: cheap, deterministic, no allocation.
        let mut x = self.rng;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.rng = x;
        let unit = (x >> 8) as f32 / 16_777_216.0; // 0.0..1.0
        unit * 2.0 - 1.0
    }
}

/// Fractional delay line with a power-of-two ring buffer.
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
        let want = max_samples.max(8).next_power_of_two();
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
        let max = (self.mask as f32) - 1.0;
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

/// Second-order RBJ biquad used for the chorus wet-path tone controls.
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

    /// Recomputes a 12 dB/oct low-pass at `freq` Hz with quality `q`.
    pub fn set_lowpass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let (w0, cos_w0, alpha) = Self::prewarp(sample_rate, freq, q);
        let _ = w0;
        let a0 = 1.0 + alpha;
        let b1 = 1.0 - cos_w0;
        let b0 = b1 * 0.5;
        let b2 = b0;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        self.set_coeffs(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }

    /// Recomputes a 12 dB/oct high-pass at `freq` Hz with quality `q`.
    pub fn set_highpass(&mut self, sample_rate: f32, freq: f32, q: f32) {
        let (_w0, cos_w0, alpha) = Self::prewarp(sample_rate, freq, q);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 + cos_w0) * 0.5;
        let b1 = -(1.0 + cos_w0);
        let b2 = b0;
        let a1 = -2.0 * cos_w0;
        let a2 = 1.0 - alpha;
        self.set_coeffs(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0);
    }

    /// Clears the filter history.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// Runs one sample through the filter (transposed direct form II).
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
            y
        } else {
            self.reset();
            0.0
        }
    }

    fn set_coeffs(&mut self, b0: f32, b1: f32, b2: f32, a1: f32, a2: f32) {
        self.b0 = b0;
        self.b1 = b1;
        self.b2 = b2;
        self.a1 = a1;
        self.a2 = a2;
    }

    fn prewarp(sample_rate: f32, freq: f32, q: f32) -> (f32, f32, f32) {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let nyquist = sr * 0.49;
        let f = if freq.is_finite() {
            freq.clamp(10.0, nyquist)
        } else {
            1_000.0
        };
        let q = if q.is_finite() {
            q.clamp(0.1, 8.0)
        } else {
            0.707
        };
        let w0 = TAU * f / sr;
        let cos_w0 = w0.cos();
        let alpha = w0.sin() / (2.0 * q);
        (w0, cos_w0, alpha)
    }
}

/// One-pole slew limiter used for gain smoothing.
#[derive(Debug, Clone, Copy)]
pub struct Slew {
    y: f32,
    coeff: f32,
}

impl Slew {
    /// Instant (coefficient `1.0`) follower starting at `initial`.
    pub fn new(initial: f32) -> Self {
        Self {
            y: initial,
            coeff: 1.0,
        }
    }

    /// Sets the smoothing time constant; `0 ms` disables smoothing.
    pub fn set_time_ms(&mut self, ms: f32, sample_rate: f32) {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let t = if ms.is_finite() { ms.max(0.0) } else { 0.0 };
        self.coeff = if t <= 0.0 {
            1.0
        } else {
            (1.0 - (-1.0 / (t * 0.001 * sr)).exp()).clamp(0.0, 1.0)
        };
    }

    /// Jumps to a value without ramping.
    pub fn set_immediate(&mut self, v: f32) {
        self.y = v;
    }

    /// Current smoothed value.
    pub fn value(&self) -> f32 {
        self.y
    }

    /// Advances one sample toward `target`.
    #[inline]
    pub fn process(&mut self, target: f32) -> f32 {
        self.y += (target - self.y) * self.coeff;
        if !self.y.is_finite() {
            self.y = 0.0;
        }
        self.y
    }
}

/// Constant-power pan gains for a position in `-1.0..1.0` (left..right).
///
/// Returns `(left, right)` with `left² + right² == 1`.
#[inline]
pub fn constant_power_pan(position: f32) -> (f32, f32) {
    let p = if position.is_finite() {
        position.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let theta = (p + 1.0) * 0.25 * PI;
    (theta.cos(), theta.sin())
}

/// Converts a normalised `0.0..1.0` control into decibels of `-60..+24`.
#[inline]
pub fn norm_to_db(norm: f32) -> f32 {
    let n = if norm.is_finite() {
        norm.clamp(0.0, 1.0)
    } else {
        0.0
    };
    -60.0 + n * 84.0
}

/// Number of samples a millisecond value occupies at a sample rate.
#[inline]
pub fn ms_to_samples(ms: f32, sample_rate: f32) -> f32 {
    let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
        sample_rate
    } else {
        48_000.0
    };
    let m = if ms.is_finite() { ms.max(0.0) } else { 0.0 };
    m * 0.001 * sr
}

/// Flushes denormals and clamps wild values so a feedback loop cannot explode.
#[inline]
pub fn sanitize_sample(x: f32) -> f32 {
    if !x.is_finite() {
        return 0.0;
    }
    if x.abs() < 1e-20 {
        return 0.0;
    }
    x.clamp(-32.0, 32.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wrap_stays_normalised() {
        for v in [-3.75f32, -0.001, 0.0, 0.5, 0.999, 1.0, 7.25] {
            let w = wrap01(v);
            assert!((0.0..1.0).contains(&w), "wrap01({v}) = {w}");
        }
        assert_eq!(wrap01(f32::NAN), 0.0);
    }

    #[test]
    fn lfo_phase_never_runs_away() {
        let mut lfo = Lfo::new(7);
        lfo.set_rate(9.99, 44_100.0);
        for _ in 0..500_000 {
            let p = lfo.advance();
            assert!((0.0..1.0).contains(&p), "phase {p}");
        }
    }

    #[test]
    fn lfo_shapes_stay_in_range() {
        let mut lfo = Lfo::new(1234);
        lfo.set_rate(3.0, 48_000.0);
        for shape in Shape::ALL {
            for _ in 0..200_000 {
                let v = lfo.next(shape);
                assert!(v.is_finite(), "{shape:?} produced {v}");
                assert!((-1.0..=1.0).contains(&v), "{shape:?} produced {v}");
            }
        }
    }

    #[test]
    fn lfo_rate_extremes_stay_bounded() {
        for rate in [0.0f32, 0.0001, 20.0, 1e6, f32::NAN] {
            let mut lfo = Lfo::new(3);
            lfo.set_rate(rate, 48_000.0);
            for _ in 0..50_000 {
                assert!((0.0..1.0).contains(&lfo.advance()));
            }
        }
    }

    #[test]
    fn lfo_zero_rate_freezes() {
        let mut lfo = Lfo::new(1);
        lfo.set_rate(0.0, 48_000.0);
        let p0 = lfo.advance();
        for _ in 0..10_000 {
            assert!((lfo.advance() - p0).abs() < 1e-6);
        }
    }

    #[test]
    fn lfo_offsets_wrap() {
        let lfo = Lfo::new(9);
        for off in [-5.0f32, -1.0, 0.0, 0.25, 1.5, 10.0] {
            let v = lfo.value_at(Shape::Sine, 0.25 + off);
            assert!(v.is_finite());
            assert!((-1.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn delay_line_reads_back_delayed() {
        let mut line = DelayLine::new();
        line.prepare(64);
        line.push(1.0);
        for _ in 0..3 {
            line.push(0.0);
        }
        assert!((line.read(1.0) - 0.0).abs() < 1e-6);
        assert!((line.read(4.0) - 1.0).abs() < 1e-6);
        assert!((line.read(2.5) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn delay_line_clamps_out_of_range() {
        let mut line = DelayLine::new();
        line.prepare(32);
        line.push(0.5);
        for d in [-100.0f32, 0.0, 1e9, f32::NAN, f32::INFINITY] {
            let v = line.read(d);
            assert!(v.is_finite(), "delay {d} produced {v}");
        }
    }

    #[test]
    fn delay_line_unprepared_is_silent() {
        let line = DelayLine::new();
        assert_eq!(line.read(1.0), 0.0);
    }

    #[test]
    fn biquad_stays_finite_and_filters() {
        let mut lp = Biquad::new();
        lp.set_lowpass(48_000.0, 1_000.0, 0.707);
        let mut hp = Biquad::new();
        hp.set_highpass(48_000.0, 1_000.0, 0.707);
        let mut lp_acc = 0.0f32;
        let mut hp_acc = 0.0f32;
        for i in 0..48_000 {
            let x = (TAU * 100.0 * i as f32 / 48_000.0).sin();
            lp_acc += lp.process(x).abs();
            hp_acc += hp.process(x).abs();
        }
        assert!(lp_acc > hp_acc * 2.0, "lp {lp_acc} hp {hp_acc}");
    }

    #[test]
    fn biquad_handles_extreme_frequencies() {
        for freq in [0.0f32, 1.0, 24_000.0, 1e9, f32::NAN] {
            let mut b = Biquad::new();
            b.set_lowpass(48_000.0, freq, 0.707);
            for _ in 0..1_000 {
                assert!(b.process(0.5).is_finite());
            }
        }
    }

    #[test]
    fn slew_converges_and_never_blows_up() {
        let mut s = Slew::new(0.0);
        s.set_time_ms(5.0, 48_000.0);
        for _ in 0..48_000 {
            s.process(1.0);
        }
        assert!((s.value() - 1.0).abs() < 1e-3, "got {}", s.value());
        s.set_time_ms(0.0, 48_000.0);
        assert!((s.process(0.0) - 0.0).abs() < 1e-6);
    }

    #[test]
    fn pan_law_is_constant_power() {
        for i in 0..=20 {
            let p = -1.0 + i as f32 * 0.1;
            let (l, r) = constant_power_pan(p);
            assert!((l * l + r * r - 1.0).abs() < 1e-5, "pos {p}: {l} {r}");
        }
        let (l, r) = constant_power_pan(0.0);
        assert!((l - r).abs() < 1e-6);
        let (l, r) = constant_power_pan(f32::NAN);
        assert!(l.is_finite() && r.is_finite());
    }

    #[test]
    fn sanitize_kills_non_finite() {
        assert_eq!(sanitize_sample(f32::NAN), 0.0);
        assert_eq!(sanitize_sample(f32::INFINITY), 0.0);
        assert_eq!(sanitize_sample(1e-30), 0.0);
        assert_eq!(sanitize_sample(1e9), 32.0);
        assert_eq!(sanitize_sample(0.25), 0.25);
    }

    #[test]
    fn shape_labels_cover_all() {
        for (i, s) in Shape::ALL.iter().enumerate() {
            assert_eq!(Shape::from_index(i as u32), *s);
            assert!(!s.label().is_empty());
        }
        assert_eq!(Shape::from_index(SHAPE_COUNT), Shape::Sine);
    }
}
