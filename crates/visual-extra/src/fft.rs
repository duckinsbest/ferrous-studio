//! Hand-written radix-2 iterative FFT.
//!
//! No external crates, no allocation: the transform runs entirely on two
//! caller-owned slices. Twiddle factors are accumulated in `f64` so the error
//! floor stays far below what the band display needs.
//!
//! The transform is unnormalised: a real sine of amplitude `A` produces a
//! peak magnitude of `A * n / 2` (before any analysis window is applied).

use std::f64::consts::PI;

/// True when `n` is a non-zero power of two.
pub fn is_power_of_two(n: usize) -> bool {
    n != 0 && n & (n - 1) == 0
}

/// Smallest power of two greater than or equal to `n`, clamped to `1`.
pub fn next_power_of_two(n: usize) -> usize {
    if n <= 1 {
        return 1;
    }
    let mut p = 1usize;
    while p < n {
        p <<= 1;
    }
    p
}

/// In-place forward FFT.
///
/// `re` and `im` must have the same length and that length must be a power of
/// two. When either condition fails the call is a no-op — the DSP path must
/// never panic on a hostile buffer.
pub fn fft(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    if n != im.len() || !is_power_of_two(n) || n <= 1 {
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
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterflies, doubling the transform length each pass.
    let mut len = 2usize;
    while len <= n {
        let half = len / 2;
        let ang = -2.0 * PI / len as f64;
        let wlen_re = ang.cos();
        let wlen_im = ang.sin();
        let mut base = 0usize;
        while base < n {
            let mut w_re = 1.0f64;
            let mut w_im = 0.0f64;
            for k in 0..half {
                let i0 = base + k;
                let i1 = i0 + half;
                let t_re = re[i1] * w_re - im[i1] * w_im;
                let t_im = re[i1] * w_im + im[i1] * w_re;
                re[i1] = re[i0] - t_re;
                im[i1] = im[i0] - t_im;
                re[i0] += t_re;
                im[i0] += t_im;
                let next_re = w_re * wlen_re - w_im * wlen_im;
                let next_im = w_re * wlen_im + w_im * wlen_re;
                w_re = next_re;
                w_im = next_im;
            }
            base += len;
        }
        len <<= 1;
    }
}

/// Writes a Hann window of `n` coefficients into `out`.
///
/// `out` is left untouched beyond `n` entries. Used once during `prepare`, so
/// the allocation lives outside the audio callback.
pub fn hann_into(out: &mut [f64]) {
    let n = out.len();
    if n == 0 {
        return;
    }
    if n == 1 {
        out[0] = 1.0;
        return;
    }
    let denom = (n - 1) as f64;
    for (i, v) in out.iter_mut().enumerate() {
        *v = 0.5 - 0.5 * (2.0 * PI * i as f64 / denom).cos();
    }
}

/// Magnitude of each complex bin, written into `out`.
///
/// `out` must be at least `re.len() / 2 + 1` long; only the non-negative half
/// of the spectrum is produced.
pub fn magnitudes_into(re: &[f64], im: &[f64], out: &mut [f64]) {
    let bins = re.len() / 2 + 1;
    let n = bins.min(out.len()).min(re.len()).min(im.len());
    for i in 0..n {
        out[i] = (re[i] * re[i] + im[i] * im[i]).sqrt();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn naive_dft(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = re.len();
        let mut or = vec![0.0; n];
        let mut oi = vec![0.0; n];
        for k in 0..n {
            let mut sr = 0.0;
            let mut si = 0.0;
            for t in 0..n {
                let ang = -2.0 * PI * (k * t) as f64 / n as f64;
                let c = ang.cos();
                let s = ang.sin();
                sr += re[t] * c - im[t] * s;
                si += re[t] * s + im[t] * c;
            }
            or[k] = sr;
            oi[k] = si;
        }
        (or, oi)
    }

    #[test]
    fn fft_matches_naive_dft_at_256() {
        let n = 256usize;
        let mut re: Vec<f64> = (0..n)
            .map(|i| (i as f64 * 0.1).sin() + 0.25 * (i as f64 * 0.37).cos())
            .collect();
        let mut im = vec![0.0f64; n];
        let (nr, ni) = naive_dft(&re, &im);
        fft(&mut re, &mut im);
        for i in 0..n {
            assert!((re[i] - nr[i]).abs() < 1e-3, "re mismatch at {i}");
            assert!((im[i] - ni[i]).abs() < 1e-3, "im mismatch at {i}");
        }
    }

    #[test]
    fn fft_ignores_bad_lengths() {
        let mut re = vec![1.0, 2.0, 3.0];
        let mut im = vec![0.0; 3];
        fft(&mut re, &mut im);
        assert_eq!(re, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn hann_is_symmetric_and_zero_ended() {
        let mut w = vec![0.0f64; 9];
        hann_into(&mut w);
        assert!(w[0].abs() < 1e-12);
        assert!((w[4] - 1.0).abs() < 1e-12);
        assert!((w[1] - w[7]).abs() < 1e-12);
    }
}
