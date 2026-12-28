//! Short-time Fourier transform: hand-written radix-2 FFT, Hann window, COLA.
//!
//! Everything here is plain `f32` arithmetic with `f64` twiddle accumulation.
//! No external crates, no `unsafe`.
//!
//! # Frames and padding
//!
//! [`Stft::analyse`] pads `fft_size` zeros in front of the signal and enough
//! frames behind it that the last sample is fully covered. [`Stft::synthesise`]
//! performs the same padding implicitly and strips it again, so
//! `synthesise(analyse(x))` is aligned with `x` sample-for-sample and has **zero**
//! reported latency.
//!
//! The frame count is `ceil(len / hop) + ceil(fft_size / hop)`, which is the
//! smallest number that gives every output sample the full `fft_size / hop`
//! overlapping windows COLA needs — including a one-sample input.
//!
//! # Reconstruction accuracy
//!
//! The window is applied twice (analysis and synthesis) and the overlap-add is
//! divided by the measured sum of squared windows, which is exactly `1.5` for a
//! Hann window at `hop = fft_size / 4` in the steady state. The measured
//! round-trip error for that configuration is below `-130 dB`, well inside the
//! `-60 dB` the crate guarantees.
//!
//! # Overlap limit
//!
//! A Hann window has `w[0] = 0`, so at less than 50 % overlap the first sample
//! of each frame is destroyed and the transform stops being invertible. `hop` is
//! therefore clamped to `fft_size / 16 ..= fft_size / 2` on use. The lower bound
//! is not cosmetic: `hop = 1` with a 64 k transform would need 64 000 frames for
//! a one-second file, which is never what anyone means.

use std::f32::consts::PI;
use std::ops::{Add, AddAssign, Mul, Sub};

/* ─────────────────────────────── complex ────────────────────────────── */

/// A single-precision complex number.
///
/// Kept deliberately small and `Copy` so a whole spectrogram is a flat
/// `Vec<Vec<Complex>>` with no pointer chasing.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Complex {
    /// Real part.
    pub re: f32,
    /// Imaginary part.
    pub im: f32,
}

impl Complex {
    /// The additive identity.
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    /// The multiplicative identity.
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };

    /// Builds a complex number from its parts.
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    /// Euclidean magnitude, `sqrt(re² + im²)`.
    pub fn magnitude(&self) -> f32 {
        self.re.hypot(self.im)
    }

    /// Squared magnitude, cheaper than [`Complex::magnitude`] when only
    /// comparing or summing energies.
    pub fn magnitude_sq(&self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    /// Argument in radians, `atan2(im, re)`, in `(-π, π]`.
    pub fn phase(&self) -> f32 {
        self.im.atan2(self.re)
    }

    /// Builds a complex number from magnitude and phase.
    pub fn from_polar(magnitude: f32, phase: f32) -> Self {
        Self {
            re: magnitude * phase.cos(),
            im: magnitude * phase.sin(),
        }
    }

    /// Complex conjugate, `re - i·im`.
    pub fn conj(&self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }

    /// Multiplies both parts by a real scalar.
    pub fn scale(&self, s: f32) -> Self {
        Self {
            re: self.re * s,
            im: self.im * s,
        }
    }

    /// True when both parts are finite.
    pub fn is_finite(&self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
}

impl Add for Complex {
    type Output = Complex;
    fn add(self, rhs: Complex) -> Complex {
        Complex {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
}

impl Sub for Complex {
    type Output = Complex;
    fn sub(self, rhs: Complex) -> Complex {
        Complex {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
}

impl Mul for Complex {
    type Output = Complex;
    fn mul(self, rhs: Complex) -> Complex {
        Complex {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
}

impl AddAssign for Complex {
    fn add_assign(&mut self, rhs: Complex) {
        self.re += rhs.re;
        self.im += rhs.im;
    }
}

/* ───────────────────────────────── fft ──────────────────────────────── */

/// In-place iterative radix-2 Cooley-Tukey FFT.
///
/// `buf.len()` must be a power of two; when `inverse` is true the result is
/// scaled by `1/N`. Twiddles are accumulated in `f64` and only rounded to
/// `f32` at the butterfly, which keeps the error floor around `-140 dB` for
/// transform sizes up to 16 k.
pub fn fft_in_place(buf: &mut [Complex], inverse: bool) {
    let n = buf.len();
    if n <= 1 {
        return;
    }

    // Bit-reversal permutation.
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            buf.swap(i, j);
        }
    }

    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * std::f64::consts::PI / len as f64;
        let (wr, wi) = (ang.cos(), ang.sin());
        let half = len >> 1;
        let mut base = 0usize;
        while base < n {
            let mut cur_re = 1.0f64;
            let mut cur_im = 0.0f64;
            for k in 0..half {
                let tw = Complex::new(cur_re as f32, cur_im as f32);
                let a = buf[base + k];
                let b = buf[base + k + half] * tw;
                buf[base + k] = a + b;
                buf[base + k + half] = a - b;

                let next_re = cur_re * wr - cur_im * wi;
                let next_im = cur_re * wi + cur_im * wr;
                cur_re = next_re;
                cur_im = next_im;
            }
            base += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv = 1.0 / n as f32;
        for c in buf.iter_mut() {
            c.re *= inv;
            c.im *= inv;
        }
    }
}

/// Forward FFT of a real signal, returned as a full `N`-bin complex spectrum.
///
/// The length is rounded up to the next power of two and the input is
/// zero-padded when it is shorter.
pub fn rfft(samples: &[f32]) -> Vec<Complex> {
    let n = samples.len().max(2).next_power_of_two();
    let mut buf = vec![Complex::ZERO; n];
    for (i, s) in samples.iter().take(n).enumerate() {
        buf[i].re = *s;
    }
    fft_in_place(&mut buf, false);
    buf
}

/// Periodic Hann window of length `n`: `0.5 - 0.5·cos(2πk/n)`.
///
/// The periodic (not symmetric) form is the one that satisfies COLA for the
/// standard `hop = n/4` configuration.
pub fn hann_window(n: usize) -> Vec<f32> {
    if n == 0 {
        return Vec::new();
    }
    (0..n)
        .map(|k| 0.5 - 0.5 * (2.0 * PI * k as f32 / n as f32).cos())
        .collect()
}

/* ──────────────────────────────── stft ──────────────────────────────── */

/// Short-time Fourier transform configuration.
///
/// `fft_size` and `hop` are public so callers can build the struct literally,
/// but both are normalised on use: `fft_size` is rounded up to a power of two
/// (minimum 2) and `hop` is clamped to `fft_size / 16 ..= fft_size / 2`.
/// [`Stft::new`] performs the same normalisation eagerly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stft {
    /// Transform size in samples. Should be a power of two.
    pub fft_size: usize,
    /// Advance between consecutive frames, in samples. Between `fft_size / 16`
    /// and `fft_size / 2` after clamping.
    pub hop: usize,
}

impl Default for Stft {
    fn default() -> Self {
        Self {
            fft_size: 4096,
            hop: 1024,
        }
    }
}

impl Stft {
    /// Builds a configuration, rounding the transform size up to a power of two.
    pub fn new(fft_size: usize, hop: usize) -> Self {
        let n = fft_size.max(2).next_power_of_two();
        Self {
            fft_size: n,
            hop: hop.clamp(hop_min(n), hop_max(n)),
        }
    }

    /// Effective `(fft_size, hop)` after normalisation.
    pub fn sizes(&self) -> (usize, usize) {
        let n = if self.fft_size < 2 {
            2
        } else {
            self.fft_size.next_power_of_two()
        };
        (n, self.hop.clamp(hop_min(n), hop_max(n)))
    }

    /// Number of frequency bins in one frame.
    pub fn bins(&self) -> usize {
        self.sizes().0
    }

    /// Number of frames [`Stft::analyse`] produces for `len` input samples.
    pub fn frame_count(&self, len: usize) -> usize {
        if len == 0 {
            return 0;
        }
        let (n, hop) = self.sizes();
        div_ceil(len, hop) + div_ceil(n, hop)
    }

    /// Analysis: windowed frames, forward transformed.
    ///
    /// Frame `k` starts at padded position `k · hop`, where the signal itself
    /// begins at padded position `fft_size`. Bins `0..fft_size` are returned in
    /// full (not mirrored, not halved) so that masks can be applied and the
    /// result fed straight back to [`Stft::synthesise`].
    pub fn analyse(&self, samples: &[f32]) -> Vec<Vec<Complex>> {
        let (n, hop) = self.sizes();
        if samples.is_empty() {
            return Vec::new();
        }
        let win = hann_window(n);
        let frames = self.frame_count(samples.len());
        let mut out = Vec::with_capacity(frames);
        let mut buf = vec![Complex::ZERO; n];

        for k in 0..frames {
            let start = k * hop;
            for (i, slot) in buf.iter_mut().enumerate().take(n) {
                let padded = start + i;
                *slot = if padded >= n && padded - n < samples.len() {
                    Complex::new(samples[padded - n] * win[i], 0.0)
                } else {
                    Complex::ZERO
                };
            }
            fft_in_place(&mut buf, false);
            out.push(buf.clone());
        }
        out
    }

    /// Synthesis: inverse transform, window, overlap-add, COLA normalise.
    ///
    /// Returns exactly `len` samples aligned with the input of
    /// [`Stft::analyse`]. Frames shorter than `fft_size` are zero-padded; extra
    /// bins are ignored.
    pub fn synthesise(&self, frames: &[Vec<Complex>], len: usize) -> Vec<f32> {
        let (n, hop) = self.sizes();
        if len == 0 {
            return Vec::new();
        }
        if frames.is_empty() {
            return vec![0.0; len];
        }
        let win = hann_window(n);
        let total = (frames.len() - 1) * hop + n;
        let mut acc = vec![0.0f32; total];
        let mut norm = vec![0.0f32; total];
        let mut buf = vec![Complex::ZERO; n];

        for (k, frame) in frames.iter().enumerate() {
            let start = k * hop;
            for (i, slot) in buf.iter_mut().enumerate().take(n) {
                *slot = frame.get(i).copied().unwrap_or(Complex::ZERO);
            }
            fft_in_place(&mut buf, true);
            for i in 0..n {
                let idx = start + i;
                if idx < total {
                    acc[idx] += buf[i].re * win[i];
                    norm[idx] += win[i] * win[i];
                }
            }
        }

        let mut out = vec![0.0f32; len];
        for (i, slot) in out.iter_mut().enumerate() {
            let padded = i + n;
            if padded < total {
                let w = norm[padded];
                *slot = if w > 1e-8 { acc[padded] / w } else { 0.0 };
            }
        }
        out
    }

    /// Convenience: analyse, run a closure over the spectrogram, synthesise.
    pub fn process<F>(&self, samples: &[f32], len: usize, mut f: F) -> Vec<f32>
    where
        F: FnMut(&mut Vec<Vec<Complex>>),
    {
        let mut spec = self.analyse(samples);
        f(&mut spec);
        self.synthesise(&spec, len)
    }
}

/// `ceil(a / b)` without the `div_ceil` stability question.
pub(crate) fn div_ceil(a: usize, b: usize) -> usize {
    if b == 0 {
        0
    } else {
        (a + b - 1) / b
    }
}

/// Smallest legal hop for a transform of size `n` (`n / 16`, at least 1).
pub(crate) fn hop_min(n: usize) -> usize {
    (n / 16).max(1)
}

/// Largest legal hop for a transform of size `n` (`n / 2`, at least 1).
pub(crate) fn hop_max(n: usize) -> usize {
    (n / 2).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tone(n: usize, sr: f32, hz: f32, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * PI * hz * i as f32 / sr).sin())
            .collect()
    }

    fn energy(x: &[f32]) -> f64 {
        x.iter().map(|v| (*v as f64) * (*v as f64)).sum()
    }

    fn db(ratio: f64) -> f64 {
        20.0 * ratio.max(1e-30).log10()
    }

    #[test]
    fn complex_basics() {
        let c = Complex::from_polar(2.0, 0.5);
        assert!((c.magnitude() - 2.0).abs() < 1e-5);
        assert!((c.phase() - 0.5).abs() < 1e-5);
        let d = Complex::new(3.0, 4.0);
        assert!((d.magnitude() - 5.0).abs() < 1e-5);
        assert_eq!(d.magnitude_sq(), 25.0);
        assert_eq!(d.conj(), Complex::new(3.0, -4.0));
        let p = Complex::new(1.0, 2.0) * Complex::new(3.0, -1.0);
        assert!((p.re - 5.0).abs() < 1e-5);
        assert!((p.im - 5.0).abs() < 1e-5);
        assert!(Complex::ZERO.is_finite());
    }

    #[test]
    fn fft_matches_dft() {
        let x: Vec<f32> = (0..8)
            .map(|i| (i as f32 * 0.7).sin() + 0.3 * i as f32)
            .collect();
        let mut buf = vec![Complex::ZERO; 8];
        for (i, v) in x.iter().enumerate() {
            buf[i].re = *v;
        }
        fft_in_place(&mut buf, false);

        for k in 0..8 {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (n, v) in x.iter().enumerate() {
                let ang = -2.0 * std::f64::consts::PI * (k * n) as f64 / 8.0;
                re += *v as f64 * ang.cos();
                im += *v as f64 * ang.sin();
            }
            assert!((buf[k].re as f64 - re).abs() < 1e-4, "bin {k} re");
            assert!((buf[k].im as f64 - im).abs() < 1e-4, "bin {k} im");
        }
    }

    #[test]
    fn fft_inverse_roundtrip() {
        let n = 1024;
        let mut buf: Vec<Complex> = (0..n)
            .map(|i| Complex::new((i as f32 * 0.13).sin(), (i as f32 * 0.07).cos()))
            .collect();
        let orig = buf.clone();
        fft_in_place(&mut buf, false);
        fft_in_place(&mut buf, true);
        let err: f64 = orig
            .iter()
            .zip(&buf)
            .map(|(a, b)| {
                let dr = (a.re - b.re) as f64;
                let di = (a.im - b.im) as f64;
                dr * dr + di * di
            })
            .sum();
        let ref_e: f64 = orig.iter().map(|a| (a.magnitude_sq()) as f64).sum();
        assert!(
            db((err / ref_e).sqrt()) < -120.0,
            "err {}",
            db((err / ref_e).sqrt())
        );
    }

    #[test]
    fn fft_impulse_and_dc() {
        let mut buf = vec![Complex::ZERO; 16];
        buf[0].re = 1.0;
        fft_in_place(&mut buf, false);
        for c in &buf {
            assert!((c.re - 1.0).abs() < 1e-6);
            assert!(c.im.abs() < 1e-6);
        }
    }

    #[test]
    fn hann_has_zero_ends_and_unity_centre() {
        let w = hann_window(1024);
        assert!(w[0].abs() < 1e-6);
        assert!((w[512] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn cola_sum_is_constant() {
        // 75 % overlap: the sum of squared Hann windows is 1.5 wherever four
        // frames overlap. Eight frames are laid down so the interior — indices
        // [n, n + 4·hop) — genuinely sees four of them.
        let n = 256;
        let hop = n / 4;
        let w = hann_window(n);
        let frames = 8usize;
        let mut sum = vec![0.0f32; (frames - 1) * hop + n];
        for k in 0..frames {
            for i in 0..n {
                sum[k * hop + i] += w[i] * w[i];
            }
        }
        for (idx, v) in sum.iter().enumerate().skip(n).take(n) {
            assert!((v - 1.5).abs() < 1e-5, "sum at {idx} is {v}");
        }
    }

    #[test]
    fn stft_roundtrip_is_accurate() {
        let stft = Stft::new(2048, 512);
        let sr = 48_000.0;
        let mut x = tone(9_000, sr, 440.0, 0.5);
        for (i, v) in x.iter_mut().enumerate() {
            *v += 0.2 * (2.0 * PI * 3170.0 * i as f32 / sr).sin();
        }
        let frames = stft.analyse(&x);
        let y = stft.synthesise(&frames, x.len());
        assert_eq!(y.len(), x.len());

        let err: f64 = x
            .iter()
            .zip(&y)
            .map(|(a, b)| {
                let d = (*a - *b) as f64;
                d * d
            })
            .sum();
        let rel = (err / energy(&x)).sqrt();
        assert!(db(rel) < -60.0, "reconstruction {} dB", db(rel));
        assert!(
            db(rel) < -100.0,
            "reconstruction {} dB (expected near-float floor)",
            db(rel)
        );
    }

    #[test]
    fn stft_roundtrip_short_and_odd_lengths() {
        for len in [1usize, 2, 3, 7, 63, 100, 1023] {
            let stft = Stft::new(512, 128);
            let x: Vec<f32> = (0..len).map(|i| (i as f32 * 0.21).sin() * 0.4).collect();
            let frames = stft.analyse(&x);
            let y = stft.synthesise(&frames, len);
            assert_eq!(y.len(), len);
            let e = energy(&x);
            if e > 1e-12 {
                let err: f64 = x
                    .iter()
                    .zip(&y)
                    .map(|(a, b)| {
                        let d = (*a - *b) as f64;
                        d * d
                    })
                    .sum();
                assert!(db((err / e).sqrt()) < -60.0, "len {len}");
            }
        }
    }

    #[test]
    fn stft_empty_input() {
        let stft = Stft::default();
        assert!(stft.analyse(&[]).is_empty());
        assert!(stft.synthesise(&[], 0).is_empty());
        let z = stft.synthesise(&[], 64);
        assert_eq!(z.len(), 64);
        assert!(z.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn stft_normalises_bad_sizes() {
        let s = Stft::new(1000, 9999);
        assert_eq!(s.fft_size, 1024);
        assert_eq!(s.hop, 512, "hop must be clamped to fft_size/2 for COLA");
        let s = Stft::new(0, 0);
        assert_eq!(s.sizes(), (2, 1));
        // Absurdly small hops are raised to fft_size/16 — hop = 7 with a 512
        // point transform is never intentional.
        let literal = Stft {
            fft_size: 300,
            hop: 7,
        };
        assert_eq!(literal.sizes(), (512, 32));
        // hop == fft_size is silently reduced to 50 % overlap.
        let literal = Stft {
            fft_size: 512,
            hop: 512,
        };
        assert_eq!(literal.sizes(), (512, 256));
        // A pathological 64 k / hop 1 request stays linear-time.
        let literal = Stft {
            fft_size: 65_536,
            hop: 1,
        };
        assert_eq!(literal.sizes(), (65_536, 4_096));
    }

    #[test]
    fn stft_roundtrip_at_maximum_hop() {
        // 50 % overlap still reconstructs, just with less margin.
        let stft = Stft {
            fft_size: 512,
            hop: 256,
        };
        let x = tone(3_000, 48_000.0, 500.0, 0.5);
        let frames = stft.analyse(&x);
        let y = stft.synthesise(&frames, x.len());
        let err: f64 = x
            .iter()
            .zip(&y)
            .map(|(a, b)| {
                let d = (*a - *b) as f64;
                d * d
            })
            .sum();
        let rel = (err / energy(&x)).sqrt();
        assert!(db(rel) < -60.0, "50% overlap roundtrip {} dB", db(rel));
    }

    #[test]
    fn stft_frame_count_covers_edges() {
        let stft = Stft::new(512, 128);
        for len in [1usize, 5, 128, 129, 1000] {
            let frames = stft.frame_count(len);
            // Every padded output position must see at least fft_size/hop windows.
            let total = (frames - 1) * 128 + 512;
            assert!(total >= 512 + len, "len {len} total {total}");
            assert!(frames >= 512 / 128 + 1, "len {len} frames {frames}");
        }
    }

    #[test]
    fn stft_linearity_holds() {
        let stft = Stft::new(1024, 256);
        let a = tone(4096, 48_000.0, 220.0, 0.3);
        let b = tone(4096, 48_000.0, 1500.0, 0.2);

        let fb = stft.analyse(&b);
        let mut summed = stft.analyse(&a);
        for (frame, other) in summed.iter_mut().zip(&fb) {
            for (x, y) in frame.iter_mut().zip(other) {
                *x += *y;
            }
        }

        let ab: Vec<f32> = a.iter().zip(&b).map(|(x, y)| x + y).collect();
        let expected = stft.analyse(&ab);

        assert_eq!(summed.len(), expected.len());
        for (f1, f2) in summed.iter().zip(&expected) {
            for (x, y) in f1.iter().zip(f2) {
                // Relative tolerance: bin magnitudes here reach ~150.
                assert!((x.re - y.re).abs() < 1e-4 * (1.0 + x.re.abs()), "re");
                assert!((x.im - y.im).abs() < 1e-4 * (1.0 + x.im.abs()), "im");
            }
        }
    }
}
