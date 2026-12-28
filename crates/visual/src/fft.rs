//! Hand-written radix-2 iterative FFT.
//!
//! No external crates. Twiddle factors are accumulated in `f64` to keep the
//! error floor well below what the visualisers need.

use std::f64::consts::PI;

/// Analysis window shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowKind {
    /// Hann window: `0.5 - 0.5 cos(2πi/(n-1))`.
    Hann,
    /// Hamming window: `0.54 - 0.46 cos(2πi/(n-1))`.
    Hamming,
    /// Blackman window: `0.42 - 0.5 cos(2πi/(n-1)) + 0.08 cos(4πi/(n-1))`.
    Blackman,
}

impl WindowKind {
    /// Every supported window, in display order.
    pub const ALL: [WindowKind; 3] = [WindowKind::Hann, WindowKind::Hamming, WindowKind::Blackman];

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            WindowKind::Hann => "Hann",
            WindowKind::Hamming => "Hamming",
            WindowKind::Blackman => "Blackman",
        }
    }
}

/// Error returned by [`real_fft`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FftError {
    /// The transform length was zero or not a power of two.
    LengthNotPowerOfTwo,
    /// `out_re` or `out_im` was not the same length as the input.
    LengthMismatch,
}

impl std::fmt::Display for FftError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FftError::LengthNotPowerOfTwo => f.write_str("FFT length must be a power of two"),
            FftError::LengthMismatch => f.write_str("output buffers must match the input length"),
        }
    }
}

impl std::error::Error for FftError {}

/// True when `n` is a non-zero power of two.
pub fn is_power_of_two(n: usize) -> bool {
    n != 0 && n & (n - 1) == 0
}

/// In-place forward FFT.
///
/// `re` and `im` must have the same length and that length must be a power of
/// two. The transform is unnormalised.
///
/// # Panics
///
/// Panics when the lengths differ or are not a power of two.
pub fn fft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    assert_eq!(n, im.len(), "real and imaginary parts must match");
    assert!(is_power_of_two(n), "FFT length must be a power of two");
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
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let mut len = 2usize;
    while len <= n {
        let angle = -2.0 * PI / len as f64;
        let (wr, wi) = (angle.cos(), angle.sin());
        let half = len / 2;
        let mut base = 0usize;
        while base < n {
            let mut cur_r = 1.0f64;
            let mut cur_i = 0.0f64;
            for k in 0..half {
                let a = base + k;
                let b = a + half;
                let tr = re[b] as f64 * cur_r - im[b] as f64 * cur_i;
                let ti = re[b] as f64 * cur_i + im[b] as f64 * cur_r;
                re[b] = re[a] - tr as f32;
                im[b] = im[a] - ti as f32;
                re[a] += tr as f32;
                im[a] += ti as f32;
                let next_r = cur_r * wr - cur_i * wi;
                cur_i = cur_r * wi + cur_i * wr;
                cur_r = next_r;
            }
            base += len;
        }
        len <<= 1;
    }
}

/// In-place inverse FFT, normalised by `1/n`.
///
/// # Panics
///
/// Panics when the lengths differ or are not a power of two.
pub fn ifft(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    for v in im.iter_mut() {
        *v = -*v;
    }
    fft(re, im);
    let scale = 1.0 / n as f32;
    for i in 0..n {
        re[i] *= scale;
        im[i] *= -scale;
    }
}

/// Forward FFT of a real signal.
///
/// `samples`, `out_re` and `out_im` must all be the same power-of-two length.
/// The imaginary input is zero. The result is unnormalised.
pub fn real_fft(samples: &[f32], out_re: &mut [f32], out_im: &mut [f32]) -> Result<(), FftError> {
    let n = samples.len();
    if !is_power_of_two(n) {
        return Err(FftError::LengthNotPowerOfTwo);
    }
    if out_re.len() != n || out_im.len() != n {
        return Err(FftError::LengthMismatch);
    }
    out_re.copy_from_slice(samples);
    out_im.fill(0.0);
    fft(out_re, out_im);
    Ok(())
}

/// Fills `out[..n]` with a window of the requested shape.
///
/// For `n <= 1` the single value is `1.0`. Values are symmetric (the endpoint
/// is included once), which is what the spectrum analyser expects.
///
/// # Panics
///
/// Panics when `out.len() < n`.
pub fn window(kind: WindowKind, n: usize, out: &mut [f32]) {
    assert!(out.len() >= n, "window output too short");
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = 1.0;
        return;
    }
    let denom = (n - 1) as f32;
    for (i, slot) in out[..n].iter_mut().enumerate() {
        let x = i as f32 / denom;
        let a = (2.0 * std::f32::consts::PI * x).cos();
        *slot = match kind {
            WindowKind::Hann => 0.5 - 0.5 * a,
            WindowKind::Hamming => 0.54 - 0.46 * a,
            WindowKind::Blackman => {
                let b = (4.0 * std::f32::consts::PI * x).cos();
                0.42 - 0.5 * a + 0.08 * b
            }
        };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft(samples: &[f32]) -> Vec<(f32, f32)> {
        let n = samples.len();
        let mut out = Vec::with_capacity(n);
        for k in 0..n {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (i, &s) in samples.iter().enumerate() {
                let phase = -2.0 * PI * (k * i) as f64 / n as f64;
                re += s as f64 * phase.cos();
                im += s as f64 * phase.sin();
            }
            out.push((re as f32, im as f32));
        }
        out
    }

    fn signal(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32 / n as f32;
                0.7 * (2.0 * std::f32::consts::PI * 5.0 * t).sin()
                    + 0.3 * (2.0 * std::f32::consts::PI * 17.0 * t + 0.4).cos()
            })
            .collect()
    }

    fn check_against_naive(n: usize) {
        let s = signal(n);
        let want = naive_dft(&s);
        let mut re = s.clone();
        let mut im = vec![0.0f32; n];
        fft(&mut re, &mut im);
        let mut max_err = 0.0f32;
        for k in 0..n {
            max_err = max_err.max((re[k] - want[k].0).abs());
            max_err = max_err.max((im[k] - want[k].1).abs());
        }
        assert!(max_err < 1e-3, "n={n} max error {max_err}");
    }

    #[test]
    fn fft_matches_naive_dft_64() {
        check_against_naive(64);
    }

    #[test]
    fn fft_matches_naive_dft_256() {
        check_against_naive(256);
    }

    #[test]
    fn ifft_roundtrip() {
        let n = 128;
        let s = signal(n);
        let mut re = s.clone();
        let mut im = vec![0.0f32; n];
        fft(&mut re, &mut im);
        ifft(&mut re, &mut im);
        for i in 0..n {
            assert!((re[i] - s[i]).abs() < 1e-4, "sample {i}");
            assert!(im[i].abs() < 1e-4);
        }
    }

    #[test]
    fn real_fft_rejects_bad_sizes() {
        let mut re = [0.0f32; 3];
        let mut im = [0.0f32; 3];
        assert_eq!(
            real_fft(&[0.0; 3], &mut re, &mut im),
            Err(FftError::LengthNotPowerOfTwo)
        );
        let mut re = [0.0f32; 4];
        let mut im = [0.0f32; 3];
        assert_eq!(
            real_fft(&[0.0; 4], &mut re, &mut im),
            Err(FftError::LengthMismatch)
        );
    }

    #[test]
    fn windows_have_expected_edges() {
        for kind in WindowKind::ALL {
            let mut w = [0.0f32; 16];
            window(kind, 16, &mut w);
            let edge = match kind {
                WindowKind::Hamming => 0.08,
                _ => 0.0,
            };
            assert!((w[0] - edge).abs() < 1e-6, "{kind:?} start {}", w[0]);
            assert!((w[15] - edge).abs() < 1e-6, "{kind:?} end {}", w[15]);
            assert!(w[8] > 0.9, "{kind:?} centre {}", w[8]);
        }
    }
}
