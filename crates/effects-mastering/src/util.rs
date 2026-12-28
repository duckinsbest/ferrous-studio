//! Shared DSP primitives for the mastering family.
//!
//! Everything here is allocation-free after construction. The only heap
//! allocation happens inside [`DelayLine::resize`], which processors call from
//! `prepare` and never from `process`.

use std::f32::consts::PI;

use fs_plugin_api::ParamInfo;

/* ────────────────────────────── scalars ────────────────────────────── */

/// Converts a linear amplitude to decibels, flooring at `-200 dB`.
#[inline]
pub fn lin_to_db(x: f32) -> f32 {
    let a = x.abs();
    if !a.is_finite() || a < 1e-10 {
        -200.0
    } else {
        20.0 * a.log10()
    }
}

/// Converts decibels to a linear amplitude.
#[inline]
pub fn db_to_lin(db: f32) -> f32 {
    if db.is_finite() {
        10f32.powf(db * 0.05)
    } else {
        0.0
    }
}

/// One-pole smoothing coefficient for a time constant in milliseconds.
///
/// Returns `1.0` for non-positive times, making the smoother a pass-through.
#[inline]
pub fn time_coeff(time_ms: f32, sample_rate: f32) -> f32 {
    if !(time_ms > 0.0) || !(sample_rate > 0.0) {
        return 1.0;
    }
    let n = time_ms * 0.001 * sample_rate;
    if n <= 0.0 {
        1.0
    } else {
        1.0 - (-1.0 / n).exp()
    }
}

/// Clamps into `[lo, hi]`, mapping non-finite input to `lo`.
#[inline]
pub fn sane(v: f32, lo: f32, hi: f32) -> f32 {
    if v.is_finite() {
        v.clamp(lo, hi)
    } else {
        lo
    }
}

/// Replaces a non-finite sample with silence.
#[inline]
pub fn flush(x: f32) -> f32 {
    if x.is_finite() {
        x
    } else {
        0.0
    }
}

/// Peak magnitude across both channels.
pub fn stereo_peak(left: &[f32], right: &[f32]) -> f32 {
    let mut p = 0.0f32;
    for i in 0..left.len().min(right.len()) {
        p = p.max(left[i].abs()).max(right[i].abs());
    }
    p
}

/// Bandwidth in octaves to peaking-filter `Q`.
pub fn octaves_to_q(octaves: f32) -> f32 {
    let bw = octaves.clamp(0.05, 8.0);
    let r = 2f32.powf(bw);
    (r.sqrt() / (r - 1.0)).clamp(0.1, 40.0)
}

/// Builds a parameter descriptor (internal convenience).
pub(crate) fn param(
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

/* ────────────────────────────── biquad ─────────────────────────────── */

/// A direct-form-II transposed biquad section (RBJ cookbook coefficients).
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
    /// Pass-through section.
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

    #[inline]
    fn from_raw(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        let inv = if a0.abs() < 1e-12 { 1.0 } else { 1.0 / a0 };
        Self {
            b0: b0 * inv,
            b1: b1 * inv,
            b2: b2 * inv,
            a1: a1 * inv,
            a2: a2 * inv,
            z1: 0.0,
            z2: 0.0,
        }
    }

    #[inline]
    fn prewarp(sample_rate: f32, freq: f32, q: f32) -> (f32, f32, f32) {
        let nyq = sample_rate * 0.5;
        let f = freq.clamp(8.0, nyq * 0.98);
        let w0 = 2.0 * PI * f / sample_rate.max(1.0);
        let cw = w0.cos();
        let sw = w0.sin();
        let q = q.clamp(0.05, 40.0);
        let alpha = sw / (2.0 * q);
        (cw, sw, alpha)
    }

    /// 2nd-order low-pass.
    pub fn lowpass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let (cw, _sw, alpha) = Self::prewarp(sample_rate, freq, q);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 - cw) * 0.5;
        let b1 = 1.0 - cw;
        let b2 = b0;
        Self::from_raw(b0, b1, b2, a0, -2.0 * cw, 1.0 - alpha)
    }

    /// 2nd-order high-pass.
    pub fn highpass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let (cw, _sw, alpha) = Self::prewarp(sample_rate, freq, q);
        let a0 = 1.0 + alpha;
        let b0 = (1.0 + cw) * 0.5;
        let b1 = -(1.0 + cw);
        let b2 = b0;
        Self::from_raw(b0, b1, b2, a0, -2.0 * cw, 1.0 - alpha)
    }

    /// Constant-peak-gain band-pass.
    pub fn bandpass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let (cw, _sw, alpha) = Self::prewarp(sample_rate, freq, q);
        let a0 = 1.0 + alpha;
        Self::from_raw(alpha, 0.0, -alpha, a0, -2.0 * cw, 1.0 - alpha)
    }

    /// Peaking bell with `gain_db` at the centre frequency.
    pub fn peaking(sample_rate: f32, freq: f32, q: f32, gain_db: f32) -> Self {
        let (cw, _sw, alpha) = Self::prewarp(sample_rate, freq, q);
        let a = 10f32.powf(gain_db.clamp(-60.0, 36.0) / 40.0);
        let a0 = 1.0 + alpha / a;
        Self::from_raw(
            1.0 + alpha * a,
            -2.0 * cw,
            1.0 - alpha * a,
            a0,
            -2.0 * cw,
            1.0 - alpha / a,
        )
    }

    /// High shelf with `gain_db` above `freq`.
    pub fn highshelf(sample_rate: f32, freq: f32, gain_db: f32, q: f32) -> Self {
        let (cw, sw, alpha) = Self::prewarp(sample_rate, freq, q);
        let a = 10f32.powf(gain_db.clamp(-60.0, 36.0) / 40.0);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) + (a - 1.0) * cw + two_sqrt_a_alpha);
        let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw);
        let b2 = a * ((a + 1.0) + (a - 1.0) * cw - two_sqrt_a_alpha);
        let a0 = (a + 1.0) - (a - 1.0) * cw + two_sqrt_a_alpha;
        let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw);
        let a2 = (a + 1.0) - (a - 1.0) * cw - two_sqrt_a_alpha;
        let _ = sw;
        Self::from_raw(b0, b1, b2, a0, a1, a2)
    }

    /// Low shelf with `gain_db` below `freq`.
    pub fn lowshelf(sample_rate: f32, freq: f32, gain_db: f32, q: f32) -> Self {
        let (cw, sw, alpha) = Self::prewarp(sample_rate, freq, q);
        let a = 10f32.powf(gain_db.clamp(-60.0, 36.0) / 40.0);
        let two_sqrt_a_alpha = 2.0 * a.sqrt() * alpha;
        let b0 = a * ((a + 1.0) - (a - 1.0) * cw + two_sqrt_a_alpha);
        let b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cw);
        let b2 = a * ((a + 1.0) - (a - 1.0) * cw - two_sqrt_a_alpha);
        let a0 = (a + 1.0) + (a - 1.0) * cw + two_sqrt_a_alpha;
        let a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cw);
        let a2 = (a + 1.0) + (a - 1.0) * cw - two_sqrt_a_alpha;
        let _ = sw;
        Self::from_raw(b0, b1, b2, a0, a1, a2)
    }

    /// Runs one sample through the section.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    /// Magnitude response at `hz`, as a linear gain.
    pub fn magnitude(&self, hz: f32, sample_rate: f32) -> f32 {
        let w = 2.0 * PI * hz.clamp(0.0, sample_rate * 0.5) / sample_rate.max(1.0);
        let (s1, c1) = w.sin_cos();
        let (s2, c2) = (2.0 * w).sin_cos();
        let nr = self.b0 + self.b1 * c1 + self.b2 * c2;
        let ni = -(self.b1 * s1 + self.b2 * s2);
        let dr = 1.0 + self.a1 * c1 + self.a2 * c2;
        let di = -(self.a1 * s1 + self.a2 * s2);
        let num = (nr * nr + ni * ni).sqrt();
        let den = (dr * dr + di * di).sqrt().max(1e-12);
        num / den
    }
}

/* ──────────────────────────── delay line ───────────────────────────── */

/// Fixed-capacity ring buffer. Allocation happens only in [`DelayLine::resize`].
pub struct DelayLine {
    buf: Vec<f32>,
    pos: usize,
}

impl DelayLine {
    /// Builds a line with `capacity` samples of storage.
    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            buf: vec![0.0; capacity.max(1)],
            pos: 0,
        }
    }

    /// Reallocates to `capacity`. Called from `prepare` only.
    pub fn resize(&mut self, capacity: usize) {
        let cap = capacity.max(1);
        if self.buf.len() != cap {
            self.buf = vec![0.0; cap];
        }
        self.pos = 0;
    }

    /// Clears the contents without reallocating.
    pub fn clear(&mut self) {
        for v in self.buf.iter_mut() {
            *v = 0.0;
        }
        self.pos = 0;
    }

    /// Number of samples of storage.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Writes one sample and advances the write head.
    #[inline]
    pub fn write(&mut self, x: f32) {
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos >= self.buf.len() {
            self.pos = 0;
        }
    }

    /// Reads the sample written `delay` calls ago (`0` = most recent).
    #[inline]
    pub fn read(&self, delay: usize) -> f32 {
        let n = self.buf.len();
        let d = delay.min(n - 1);
        self.buf[(self.pos + n - 1 - d) % n]
    }
}

/* ─────────────────────────── oversampling ──────────────────────────── */

/// Taps in the half-band interpolation / decimation filters.
pub const OS_TAPS: usize = 32;

/// Fixed-tap windowed-sinc FIR, normalised to unity DC gain.
#[derive(Debug, Clone)]
pub struct Fir {
    h: [f32; OS_TAPS],
    buf: [f32; OS_TAPS],
    pos: usize,
}

impl Fir {
    /// Designs the half-band low-pass (cutoff at a quarter of the high rate).
    pub fn halfband() -> Self {
        let n = OS_TAPS;
        let m = (n - 1) as f32 * 0.5;
        let fc = 0.25f32;
        let mut h = [0.0f32; OS_TAPS];
        let mut sum = 0.0f32;
        for k in 0..n {
            let x = k as f32 - m;
            let sinc = if x.abs() < 1e-9 {
                1.0
            } else {
                let a = 2.0 * PI * fc * x;
                a.sin() / a
            };
            let denom = (n - 1) as f32;
            let w = 0.42 - 0.5 * (2.0 * PI * k as f32 / denom).cos()
                + 0.08 * (4.0 * PI * k as f32 / denom).cos();
            h[k] = 2.0 * fc * sinc * w;
            sum += h[k];
        }
        let inv = if sum.abs() < 1e-12 { 1.0 } else { 1.0 / sum };
        for v in h.iter_mut() {
            *v *= inv;
        }
        Self {
            h,
            buf: [0.0; OS_TAPS],
            pos: 0,
        }
    }

    /// Clears the delay memory.
    pub fn reset(&mut self) {
        self.buf = [0.0; OS_TAPS];
        self.pos = 0;
    }

    /// Pushes one sample, returns one filtered sample.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        self.buf[self.pos] = x;
        let mut acc = 0.0f32;
        let mut idx = self.pos;
        for k in 0..OS_TAPS {
            acc += self.h[k] * self.buf[idx];
            idx = if idx == 0 { OS_TAPS - 1 } else { idx - 1 };
        }
        self.pos += 1;
        if self.pos >= OS_TAPS {
            self.pos = 0;
        }
        acc
    }
}

/// A 2× / 4× oversampling pair built from two half-band stages.
pub struct OverSampler {
    factor: usize,
    up1: Fir,
    up2: Fir,
    dn1: Fir,
    dn2: Fir,
}

impl OverSampler {
    /// Builds a converter for `factor` (1, 2 or 4).
    pub fn new(factor: usize) -> Self {
        let f = match factor {
            4 => 4,
            2 => 2,
            _ => 1,
        };
        Self {
            factor: f,
            up1: Fir::halfband(),
            up2: Fir::halfband(),
            dn1: Fir::halfband(),
            dn2: Fir::halfband(),
        }
    }

    /// Changes the factor (1, 2 or 4) and clears the filters.
    pub fn set_factor(&mut self, factor: usize) {
        let f = match factor {
            4 => 4,
            2 => 2,
            _ => 1,
        };
        if f != self.factor {
            self.factor = f;
            self.reset();
        }
    }

    /// Current oversampling factor.
    pub fn factor(&self) -> usize {
        self.factor
    }

    /// Clears all filter memory.
    pub fn reset(&mut self) {
        self.up1.reset();
        self.up2.reset();
        self.dn1.reset();
        self.dn2.reset();
    }

    /// Latency introduced by the filters, in base-rate samples.
    pub fn latency_samples(&self) -> usize {
        match self.factor {
            2 => (OS_TAPS - 1) / 2,
            4 => OS_TAPS - 1,
            _ => 0,
        }
    }

    /// Expands one input sample into `out`, returning how many were written.
    pub fn upsample(&mut self, x: f32, out: &mut [f32; 4]) -> usize {
        match self.factor {
            2 => {
                out[0] = self.up1.process(2.0 * x);
                out[1] = self.up1.process(0.0);
                2
            }
            4 => {
                let a = self.up1.process(2.0 * x);
                let b = self.up1.process(0.0);
                out[0] = self.up2.process(2.0 * a);
                out[1] = self.up2.process(0.0);
                out[2] = self.up2.process(2.0 * b);
                out[3] = self.up2.process(0.0);
                4
            }
            _ => {
                out[0] = x;
                1
            }
        }
    }

    /// Collapses `input` (as written by [`OverSampler::upsample`]) back to one sample.
    pub fn downsample(&mut self, input: &[f32]) -> f32 {
        match self.factor {
            2 => {
                let _a = self.dn1.process(input[0]);
                self.dn1.process(input[1])
            }
            4 => {
                let _a = self.dn1.process(input[0]);
                let b = self.dn1.process(input[1]);
                let _c = self.dn1.process(input[2]);
                let d = self.dn1.process(input[3]);
                let _e = self.dn2.process(b);
                self.dn2.process(d)
            }
            _ => input[0],
        }
    }
}

/* ───────────────────────────── helpers ─────────────────────────────── */

/// Soft clamps `x` into `(-1, 1)` with a cubic knee, leaving |x| < 0.5 untouched.
#[inline]
pub fn soft_limit(x: f32) -> f32 {
    let a = x.abs();
    if a <= 0.5 {
        x
    } else {
        let s = if x < 0.0 { -1.0 } else { 1.0 };
        let over = (a - 0.5).min(1.0);
        s * (0.5 + over - over * over * 0.25)
    }
}
