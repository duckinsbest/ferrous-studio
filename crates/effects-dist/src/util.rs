//! Small DSP building blocks shared by the distortion effects.
//!
//! Everything here is allocation-free once constructed and safe to call from a
//! real-time thread: no locks, no panics, no branches that can produce NaN out
//! of finite input.

use core::f32::consts::PI;

use crate::oversample::OS4_LATENCY;

/// Converts decibels to a linear gain factor.
#[inline]
pub fn db_to_gain(db: f32) -> f32 {
    10f32.powf(db / 20.0)
}

/// Clamps `x` into `[-limit, limit]`, mapping a non-finite value to zero.
#[inline]
pub fn clamp_out(x: f32, limit: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-limit, limit)
    } else {
        0.0
    }
}

/// Exponential map of a normalised `0..1` control onto `lo..hi` hertz.
#[inline]
pub fn exp_hz(t: f32, lo: f32, hi: f32) -> f32 {
    lo * (hi / lo).powf(t.clamp(0.0, 1.0))
}

/* ───────────────────────────── one pole ─────────────────────────────── */

/// Single-pole low-pass, used for tone controls and cabinet damping.
#[derive(Debug, Clone, Copy)]
pub struct OnePole {
    a: f32,
    z: f32,
}

impl OnePole {
    /// Creates a filter with a zeroed state.
    pub fn new() -> Self {
        Self { a: 0.0, z: 0.0 }
    }

    /// Sets the -3 dB corner. Clamped to a legal range for the sample rate.
    pub fn set_cutoff(&mut self, hz: f32, sr: f32) {
        let f = (hz / sr.max(1.0)).clamp(1e-6, 0.49);
        self.a = 1.0 - (-2.0 * PI * f).exp();
    }

    /// Clears the internal state.
    pub fn reset(&mut self) {
        self.z = 0.0;
    }

    /// Runs one sample.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.z += self.a * (x - self.z);
        self.z
    }
}

impl Default for OnePole {
    fn default() -> Self {
        Self::new()
    }
}

/// Single-pole high-pass, built as `x - lowpass(x)`.
#[derive(Debug, Clone, Copy)]
pub struct OnePoleHigh {
    lp: OnePole,
}

impl OnePoleHigh {
    /// Creates a filter with a zeroed state.
    pub fn new() -> Self {
        Self { lp: OnePole::new() }
    }

    /// Sets the -3 dB corner.
    pub fn set_cutoff(&mut self, hz: f32, sr: f32) {
        self.lp.set_cutoff(hz, sr);
    }

    /// Clears the internal state.
    pub fn reset(&mut self) {
        self.lp.reset();
    }

    /// Runs one sample.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        x - self.lp.process(x)
    }
}

impl Default for OnePoleHigh {
    fn default() -> Self {
        Self::new()
    }
}

/* ──────────────────────────── dc blocker ────────────────────────────── */

/// Asymmetric-safe DC blocker. A first-order high-pass at roughly 8 Hz for the
/// usual 48 kHz rate; the coefficient is recomputed in [`DcBlocker::set_rate`].
#[derive(Debug, Clone, Copy)]
pub struct DcBlocker {
    r: f32,
    x1: f32,
    y1: f32,
}

impl DcBlocker {
    /// Creates a blocker tuned for 48 kHz.
    pub fn new() -> Self {
        Self {
            r: 0.999_0,
            x1: 0.0,
            y1: 0.0,
        }
    }

    /// Retunes the pole for a new sample rate.
    pub fn set_rate(&mut self, sr: f32) {
        // ~8 Hz corner
        self.r = (-2.0 * PI * 8.0 / sr.max(1.0)).exp().clamp(0.9, 0.999_99);
    }

    /// Clears the internal state.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.y1 = 0.0;
    }

    /// Runs one sample.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = x - self.x1 + self.r * self.y1;
        self.x1 = x;
        self.y1 = y;
        y
    }
}

impl Default for DcBlocker {
    fn default() -> Self {
        Self::new()
    }
}

/* ───────────────────────────── biquad ───────────────────────────────── */

/// Transposed direct form II biquad with RBJ cookbook coefficient setters.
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
    /// Creates a pass-through biquad.
    pub fn new() -> Self {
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

    /// Makes the filter an exact pass-through without touching its state.
    pub fn set_identity(&mut self) {
        self.b0 = 1.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
        self.a1 = 0.0;
        self.a2 = 0.0;
    }

    /// Clears the internal state.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Peaking EQ, `q` sets the width and `gain_db` the height.
    pub fn set_peaking(&mut self, hz: f32, sr: f32, q: f32, gain_db: f32) {
        let f = hz.clamp(10.0, sr * 0.45);
        let w0 = 2.0 * PI * f / sr;
        let (sw, cw) = (w0.sin(), w0.cos());
        let alpha = sw / (2.0 * q.max(0.05));
        let a = 10f32.powf(gain_db / 40.0);
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cw) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cw) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }

    /// Second-order low-pass.
    pub fn set_lowpass(&mut self, hz: f32, sr: f32, q: f32) {
        let f = hz.clamp(10.0, sr * 0.45);
        let w0 = 2.0 * PI * f / sr;
        let (sw, cw) = (w0.sin(), w0.cos());
        let alpha = sw / (2.0 * q.max(0.05));
        let a0 = 1.0 + alpha;
        self.b0 = (1.0 - cw) * 0.5 / a0;
        self.b1 = (1.0 - cw) / a0;
        self.b2 = self.b0;
        self.a1 = -2.0 * cw / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    /// Second-order high-pass.
    pub fn set_highpass(&mut self, hz: f32, sr: f32, q: f32) {
        let f = hz.clamp(10.0, sr * 0.45);
        let w0 = 2.0 * PI * f / sr;
        let (sw, cw) = (w0.sin(), w0.cos());
        let alpha = sw / (2.0 * q.max(0.05));
        let a0 = 1.0 + alpha;
        self.b0 = (1.0 + cw) * 0.5 / a0;
        self.b1 = -(1.0 + cw) / a0;
        self.b2 = self.b0;
        self.a1 = -2.0 * cw / a0;
        self.a2 = (1.0 - alpha) / a0;
    }

    /// Runs one sample.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }
}

impl Default for Biquad {
    fn default() -> Self {
        Self::new()
    }
}

/* ─────────────────────────── dry alignment ──────────────────────────── */

/// Fixed [`OS4_LATENCY`]-sample delay used to time-align the dry path with the
/// oversampled wet path so that a partial mix does not comb-filter.
#[derive(Debug, Clone)]
pub struct DryDelay {
    buf: [f32; OS4_LATENCY],
    pos: usize,
}

impl DryDelay {
    /// Creates an empty delay line.
    pub fn new() -> Self {
        Self {
            buf: [0.0; OS4_LATENCY],
            pos: 0,
        }
    }

    /// Clears the line.
    pub fn reset(&mut self) {
        self.buf = [0.0; OS4_LATENCY];
        self.pos = 0;
    }

    /// Pushes one sample and returns the one from exactly [`OS4_LATENCY`] ago.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let out = self.buf[self.pos];
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos == OS4_LATENCY {
            self.pos = 0;
        }
        out
    }
}

impl Default for DryDelay {
    fn default() -> Self {
        Self::new()
    }
}

/* ────────────────────────────── shapes ──────────────────────────────── */

/// Triangle wave-folder: reflects `x` into `[-1, 1]` with period 4.
#[inline]
pub fn fold(x: f32) -> f32 {
    let mut y = x.rem_euclid(4.0);
    if y > 2.0 {
        y = 4.0 - y;
    }
    if y > 1.0 {
        y = 2.0 - y;
    }
    y
}

/// Sawtooth wrap into `[-1, 1)` with period 2.
#[inline]
pub fn wrap(x: f32) -> f32 {
    (x + 1.0).rem_euclid(2.0) - 1.0
}

/// Hard clip to the unit square.
#[inline]
pub fn hard_clip(x: f32) -> f32 {
    x.clamp(-1.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fold_reflects_into_unit_range() {
        for i in -200..=200 {
            let x = i as f32 * 0.05;
            let y = fold(x);
            assert!(y >= -1.0 && y <= 1.0, "fold({x}) = {y}");
        }
        assert!((fold(0.0)).abs() < 1e-6);
        assert!((fold(0.5) - 0.5).abs() < 1e-6);
        assert!((fold(1.5) - 0.5).abs() < 1e-6);
        assert!((fold(-0.5) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn wrap_stays_in_range() {
        for i in -500..=500 {
            let x = i as f32 * 0.1;
            let y = wrap(x);
            assert!(y >= -1.0 && y < 1.0 + 1e-5, "wrap({x}) = {y}");
        }
    }

    #[test]
    fn dc_blocker_removes_offset() {
        let mut d = DcBlocker::new();
        d.set_rate(48_000.0);
        let mut last = 0.0;
        for _ in 0..48_000 {
            last = d.process(0.5);
        }
        assert!(last.abs() < 1e-3, "residual dc {last}");
    }

    #[test]
    fn biquad_identity_is_transparent() {
        let mut b = Biquad::new();
        b.set_identity();
        for i in 0..64 {
            let x = (i as f32 * 0.1).sin();
            assert!((b.process(x) - x).abs() < 1e-6);
        }
    }

    #[test]
    fn dry_delay_is_exact() {
        let mut d = DryDelay::new();
        let mut got = 0.0;
        for n in 0..OS4_LATENCY * 2 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            got = d.process(x);
            if n == OS4_LATENCY {
                assert!((got - 1.0).abs() < 1e-9, "delay wrong at n={n}: {got}");
            }
            if n != OS4_LATENCY {
                assert!(got.abs() < 1e-9, "unexpected output at n={n}: {got}");
            }
        }
        assert!(got.abs() < 1e-9);
    }

    #[test]
    fn exp_hz_spans_range() {
        assert!((exp_hz(0.0, 20.0, 20_000.0) - 20.0).abs() < 1e-3);
        assert!((exp_hz(1.0, 20.0, 20_000.0) - 20_000.0).abs() < 1.0);
    }
}
