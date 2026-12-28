//! Short-time Fourier transform front end.
//!
//! HTDemucs analyses the waveform with `n_fft = 4096`, `hop = 1024`, a periodic
//! Hann window and `center = True` padding (the signal is extended by
//! `n_fft / 2` zeros on each side so frame `t` is centred on sample `t * hop`).
//! That gives `n_fft / 2 + 1 = 2049` frequency bins and `len / hop + 1` frames.
//!
//! # Layout
//!
//! Both [`stft`] and [`istft`] use **frequency-major** storage:
//!
//! ```text
//! re[f * n_frames + t]  ==  Re X[f, t]
//! im[f * n_frames + t]  ==  Im X[f, t]
//! ```
//!
//! This matches the `[F, T]` slice a PyTorch `torch.stft` returns once the batch
//! and channel axes are peeled off, and it is the layout the spectral branch of
//! [`crate::htdemucs`] consumes after adding a channel axis.
//!
//! # Scaling
//!
//! The forward transform is the plain DFT of the windowed frame — no `1/n`
//! factor, no `1/sqrt(n)` factor. A sinusoid of amplitude `A` therefore peaks at
//! roughly `A * n_fft / 4` (Hann coherent gain is `n_fft / 2`, split between the
//! positive and negative frequency). Reconstruction is exact because [`istft`]
//! divides by the accumulated squared window, so the scale cancels.
//!
//! # Transform size
//!
//! The FFT is a hand-written radix-2 decimation-in-time transform, so `n_fft`
//! must be a power of two. Both functions panic otherwise: a non-power-of-two
//! transform size is a programming error, not bad user input.

use std::f64::consts::PI;

/// Periodic Hann window of length `n`: `0.5 * (1 - cos(2*pi*i/n))`.
///
/// The periodic (not symmetric) form is what `torch.hann_window(n)` produces by
/// default and what keeps the overlap-add sum flat at `hop = n/4`.
pub fn hann_window(n: usize) -> Vec<f32> {
    let mut w = vec![0.0f32; n];
    for (i, v) in w.iter_mut().enumerate() {
        *v = (0.5 - 0.5 * ((2.0 * PI * i as f64) / n as f64).cos()) as f32;
    }
    w
}

/// Number of frames [`stft`] produces for `len` samples at `hop`.
///
/// `center = True` means frame 0 is centred on sample 0, hence the extra frame.
pub fn stft_frames(len: usize, hop: usize) -> usize {
    if hop == 0 {
        return 0;
    }
    len / hop + 1
}

/// In-place radix-2 complex FFT.
///
/// `re` and `im` must have the same power-of-two length. `inverse` flips the
/// sign of the twiddle factor and scales by `1/n`, so `fft(fft(x, false), true)`
/// is the identity.
fn fft_inplace(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    assert_eq!(n, im.len(), "re/im length mismatch");
    assert!(n.is_power_of_two(), "FFT length {n} is not a power of two");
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
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    // Butterflies. Twiddles are accumulated in f64 so long transforms do not
    // drift; the products themselves stay in f32.
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut len = 2usize;
    while len <= n {
        let ang = sign * 2.0 * PI / len as f64;
        let step_r = ang.cos();
        let step_i = ang.sin();
        let half = len / 2;
        let mut base = 0usize;
        while base < n {
            let mut cur_r = 1.0f64;
            let mut cur_i = 0.0f64;
            for k in 0..half {
                let (wr, wi) = (cur_r as f32, cur_i as f32);
                let a = base + k;
                let b = a + half;
                let vr = re[b] * wr - im[b] * wi;
                let vi = re[b] * wi + im[b] * wr;
                let ur = re[a];
                let ui = im[a];
                re[a] = ur + vr;
                im[a] = ui + vi;
                re[b] = ur - vr;
                im[b] = ui - vi;

                let next_r = cur_r * step_r - cur_i * step_i;
                cur_i = cur_r * step_i + cur_i * step_r;
                cur_r = next_r;
            }
            base += len;
        }
        len <<= 1;
    }

    if inverse {
        let inv = 1.0 / n as f32;
        for v in re.iter_mut() {
            *v *= inv;
        }
        for v in im.iter_mut() {
            *v *= inv;
        }
    }
}

/// Forward STFT of a mono signal.
///
/// Returns `(re, im)` in frequency-major order, each of length
/// `(n_fft / 2 + 1) * stft_frames(x.len(), hop)`.
///
/// # Panics
/// If `n_fft` is not a power of two, is zero, or `hop` is zero.
pub fn stft(x: &[f32], n_fft: usize, hop: usize) -> (Vec<f32>, Vec<f32>) {
    assert!(
        n_fft.is_power_of_two() && n_fft > 1,
        "n_fft must be a power of two"
    );
    assert!(hop > 0, "hop must be non-zero");
    let half = n_fft / 2;
    let nbins = half + 1;
    let frames = stft_frames(x.len(), hop);
    let win = hann_window(n_fft);

    let mut re = vec![0.0f32; nbins * frames];
    let mut im = vec![0.0f32; nbins * frames];

    let mut buf_re = vec![0.0f32; n_fft];
    let mut buf_im = vec![0.0f32; n_fft];

    for t in 0..frames {
        let start = t as isize * hop as isize - half as isize;
        for n in 0..n_fft {
            let idx = start + n as isize;
            buf_re[n] = if idx >= 0 && (idx as usize) < x.len() {
                x[idx as usize] * win[n]
            } else {
                0.0
            };
            buf_im[n] = 0.0;
        }
        fft_inplace(&mut buf_re, &mut buf_im, false);
        for f in 0..nbins {
            re[f * frames + t] = buf_re[f];
            im[f * frames + t] = buf_im[f];
        }
    }

    (re, im)
}

/// Inverse STFT with overlap-add and squared-window (COLA) normalisation.
///
/// `len` is the length of the original signal and must be a multiple of `hop`
/// for the frame count to round-trip; [`stft`] then reproduces `len` samples
/// exactly (to float rounding).
///
/// # Panics
/// If `n_fft` is not a power of two or `hop` is zero.
pub fn istft(re: &[f32], im: &[f32], n_fft: usize, hop: usize, len: usize) -> Vec<f32> {
    assert!(
        n_fft.is_power_of_two() && n_fft > 1,
        "n_fft must be a power of two"
    );
    assert!(hop > 0, "hop must be non-zero");
    let half = n_fft / 2;
    let nbins = half + 1;
    let frames = stft_frames(len, hop);
    assert_eq!(
        re.len(),
        nbins * frames,
        "spectrum length does not match len/hop"
    );
    assert_eq!(im.len(), re.len(), "re/im length mismatch");

    let win = hann_window(n_fft);
    let mut out = vec![0.0f32; len];
    let mut wsum = vec![0.0f32; len];

    let mut buf_re = vec![0.0f32; n_fft];
    let mut buf_im = vec![0.0f32; n_fft];

    for t in 0..frames {
        for n in 0..n_fft {
            buf_re[n] = 0.0;
            buf_im[n] = 0.0;
        }
        // Rebuild the Hermitian-symmetric full spectrum from the half spectrum.
        for f in 0..nbins {
            let r = re[f * frames + t];
            let i = im[f * frames + t];
            buf_re[f] = r;
            buf_im[f] = i;
            if f > 0 && f < half {
                buf_re[n_fft - f] = r;
                buf_im[n_fft - f] = -i;
            }
        }
        fft_inplace(&mut buf_re, &mut buf_im, true);

        let start = t as isize * hop as isize - half as isize;
        for n in 0..n_fft {
            let idx = start + n as isize;
            if idx >= 0 && (idx as usize) < len {
                let i = idx as usize;
                out[i] += buf_re[n] * win[n];
                wsum[i] += win[n] * win[n];
            }
        }
    }

    for (o, w) in out.iter_mut().zip(wsum.iter()) {
        if *w > 1e-8 {
            *o /= *w;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rms_err_db(a: &[f32], b: &[f32]) -> f64 {
        let n = a.len().min(b.len());
        let mut err = 0.0f64;
        let mut sig = 0.0f64;
        for i in 0..n {
            let d = a[i] as f64 - b[i] as f64;
            err += d * d;
            sig += (a[i] as f64) * (a[i] as f64);
        }
        if err == 0.0 {
            return f64::NEG_INFINITY;
        }
        10.0 * (err / sig.max(f64::MIN_POSITIVE)).log10()
    }

    fn test_signal(n: usize) -> Vec<f32> {
        // A few tones plus a swept component: broadband enough that a broken
        // bin or a shifted frame shows up in the error metric.
        (0..n)
            .map(|i| {
                let t = i as f32 / 44100.0;
                let sweep = (2.0 * std::f32::consts::PI * (200.0 + 3000.0 * t) * t).sin() * 0.3;
                0.5 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 1234.0 * t).sin()
                    + sweep
            })
            .collect()
    }

    #[test]
    fn fft_matches_dft() {
        let n = 64;
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 13) as f32) * 0.1 - 0.5).collect();
        let mut re = x.clone();
        let mut im = vec![0.0f32; n];
        fft_inplace(&mut re, &mut im, false);

        for k in 0..n {
            let mut sr = 0.0f64;
            let mut si = 0.0f64;
            for (i, &v) in x.iter().enumerate() {
                let ang = -2.0 * PI * (k * i) as f64 / n as f64;
                sr += v as f64 * ang.cos();
                si += v as f64 * ang.sin();
            }
            assert!((sr as f32 - re[k]).abs() < 1e-3, "bin {k} re");
            assert!((si as f32 - im[k]).abs() < 1e-3, "bin {k} im");
        }
    }

    #[test]
    fn fft_roundtrip_is_identity() {
        let n = 256;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.37).sin()).collect();
        let mut re = x.clone();
        let mut im = vec![0.0f32; n];
        fft_inplace(&mut re, &mut im, false);
        fft_inplace(&mut re, &mut im, true);
        for i in 0..n {
            assert!((re[i] - x[i]).abs() < 1e-5, "sample {i}");
            assert!(im[i].abs() < 1e-5, "imag {i}");
        }
    }

    #[test]
    fn stft_istft_roundtrip_below_minus_80_db() {
        let n_fft = 4096;
        let hop = 1024;
        let len = 44100; // 1 s, a multiple of hop
        let x = test_signal(len);

        let (re, im) = stft(&x, n_fft, hop);
        assert_eq!(re.len(), (n_fft / 2 + 1) * stft_frames(len, hop));

        let y = istft(&re, &im, n_fft, hop, len);
        assert_eq!(y.len(), len);

        let db = rms_err_db(&x, &y);
        assert!(db < -80.0, "round-trip error {db:.2} dB is above -80 dB");

        // Peak error relative to peak signal, as a second sanity check.
        let peak = x.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        let max_err = x
            .iter()
            .zip(y.iter())
            .fold(0.0f32, |a, (p, q)| a.max((p - q).abs()));
        assert!(max_err / peak < 1e-4, "peak error {}", max_err / peak);
    }

    #[test]
    fn stft_of_silence_is_zero() {
        let (re, im) = stft(&vec![0.0f32; 8192], 4096, 1024);
        assert!(re.iter().all(|v| *v == 0.0));
        assert!(im.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn istft_of_silence_is_zero() {
        let y = istft(
            &vec![0.0f32; 2049 * 5],
            &vec![0.0f32; 2049 * 5],
            4096,
            1024,
            4096,
        );
        assert!(y.iter().all(|v| v.abs() < 1e-9));
    }

    #[test]
    fn sine_lands_in_the_expected_bin() {
        let n_fft = 1024;
        let hop = 256;
        let len = 8192;
        let bin = 32usize;
        let freq = bin as f32 * 44100.0 / n_fft as f32;
        let x: Vec<f32> = (0..len)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / 44100.0).sin())
            .collect();
        let (re, im) = stft(&x, n_fft, hop);
        let frames = stft_frames(len, hop);

        // Middle frame, away from the centre-padding edges.
        let t = frames / 2;
        let mut best = (0usize, 0.0f32);
        for f in 0..=n_fft / 2 {
            let m = (re[f * frames + t].powi(2) + im[f * frames + t].powi(2)).sqrt();
            if m > best.1 {
                best = (f, m);
            }
        }
        assert_eq!(best.0, bin, "peak bin");
    }

    #[test]
    fn hann_window_is_periodic() {
        let w = hann_window(8);
        assert_eq!(w[0], 0.0);
        assert!((w[4] - 1.0).abs() < 1e-6);
        // Periodic: w[n] == w[n + n/2] reflected, and w[n] == w[N-n].
        for n in 1..8 {
            assert!((w[n] - w[8 - n]).abs() < 1e-6, "symmetry at {n}");
        }
    }

    #[test]
    fn cola_sum_is_flat_within_tolerance() {
        // Hann at 75% overlap: sum of squared windows is constant 1.5.
        let n = 4096;
        let hop = 1024;
        let w = hann_window(n);
        let frames = 8;
        let len = (frames - 1) * hop;
        let mut acc = vec![0.0f32; len];
        for t in 0..frames {
            for i in 0..n {
                let idx = (t * hop + i) as isize - (n / 2) as isize;
                if idx >= 0 && (idx as usize) < len {
                    acc[idx as usize] += w[i] * w[i];
                }
            }
        }
        for v in &acc[n / 2..len - n / 2] {
            assert!((v - 1.5).abs() < 1e-3, "COLA sum {v}");
        }
    }
}
