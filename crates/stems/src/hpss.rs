//! Harmonic / percussive source separation by median filtering.
//!
//! Implements the classic Fitzgerald (2010) approach:
//!
//! 1. Take the magnitude spectrogram.
//! 2. Median-filter it **along time**, per bin — a steady partial survives, a
//!    transient does not. That estimate is the *harmonic* magnitude.
//! 3. Median-filter it **along frequency**, per frame — broadband clicks
//!    survive, narrow partials do not. That estimate is the *percussive*
//!    magnitude.
//! 4. Build Wiener-style soft masks from the two power estimates and apply them
//!    to the original complex bins.
//!
//! Because the two masks are `H²/(H²+P²)` and `P²/(H²+P²)`, they sum to one in
//! every bin, so `harmonic + percussive == input` exactly. That property is what
//! makes the top-level [`crate::separator`] energy-conserving.
//!
//! # Honest quality note
//!
//! This is classical DSP, not a neural network. It separates *sustained* content
//! from *transient* content. It does not know what a voice is. Sibilants and
//! cymbals bleed into the harmonic side, and reverb tails land in whichever
//! median responds to them. Expect clearly audible artefacts; this sits well
//! below Demucs/Open-Unmix quality. It is, however, deterministic, allocation
//! predictable, and perfectly energy-conserving.

use crate::stft::Complex;

/// Median filter applied along the **time** axis of a magnitude spectrogram.
///
/// `mag` is indexed `[frame][bin]`. `kernel` is forced to an odd number and
/// clamped to the frame count. Frames near the edges use a truncated window
/// rather than a wrap-around, which avoids smearing the ends.
pub fn median_filter_time(mag: &[Vec<f32>], kernel: usize) -> Vec<Vec<f32>> {
    let nf = mag.len();
    if nf == 0 {
        return Vec::new();
    }
    let nb = mag.iter().map(|f| f.len()).min().unwrap_or(0);
    if nb == 0 {
        return vec![Vec::new(); nf];
    }
    let k = odd(kernel).min(nf).max(1);
    let h = k / 2;
    let mut out = vec![vec![0.0f32; nb]; nf];
    let mut scratch: Vec<f32> = Vec::with_capacity(k);

    for b in 0..nb {
        for f in 0..nf {
            scratch.clear();
            let lo = f.saturating_sub(h);
            let hi = (f + h + 1).min(nf);
            for ff in lo..hi {
                scratch.push(mag[ff][b]);
            }
            out[f][b] = median_small(&mut scratch);
        }
    }
    out
}

/// Median filter applied along the **frequency** axis of a magnitude spectrogram.
///
/// Same edge policy as [`median_filter_time`]: truncated window, no wrap.
pub fn median_filter_freq(mag: &[Vec<f32>], kernel: usize) -> Vec<Vec<f32>> {
    let nf = mag.len();
    if nf == 0 {
        return Vec::new();
    }
    let nb = mag.iter().map(|f| f.len()).min().unwrap_or(0);
    if nb == 0 {
        return vec![Vec::new(); nf];
    }
    let k = odd(kernel).min(nb).max(1);
    let h = k / 2;
    let mut out = vec![vec![0.0f32; nb]; nf];
    let mut scratch: Vec<f32> = Vec::with_capacity(k);

    for (f, frame) in mag.iter().enumerate().take(nf) {
        for b in 0..nb {
            scratch.clear();
            let lo = b.saturating_sub(h);
            let hi = (b + h + 1).min(nb);
            scratch.extend_from_slice(&frame[lo..hi]);
            out[f][b] = median_small(&mut scratch);
        }
    }
    out
}

/// Extracts the magnitude spectrogram `|X|` from complex frames.
pub fn magnitudes(spec: &[Vec<Complex>]) -> Vec<Vec<f32>> {
    spec.iter()
        .map(|frame| frame.iter().map(|c| c.magnitude()).collect())
        .collect()
}

/// Splits a complex spectrogram into harmonic and percussive halves.
///
/// * `harmonic_kernel` — length of the median window along time, in frames.
///   `17` at `hop = 1024` (`~21 ms` at 48 kHz) is a good default.
/// * `percussive_kernel` — length of the median window along frequency, in bins.
///   `17` at `fft_size = 4096` covers roughly `200 Hz` per side at 48 kHz.
///
/// Both kernels are forced odd. Returns `(harmonic, percussive)` with the same
/// shape as the input, and `harmonic[f][b] + percussive[f][b] == spec[f][b]`
/// to within `f32` rounding.
pub fn separate(
    spec: &[Vec<Complex>],
    harmonic_kernel: usize,
    percussive_kernel: usize,
) -> (Vec<Vec<Complex>>, Vec<Vec<Complex>>) {
    if spec.is_empty() {
        return (Vec::new(), Vec::new());
    }
    let mag = magnitudes(spec);
    let hm = median_filter_time(&mag, harmonic_kernel);
    let pm = median_filter_freq(&mag, percussive_kernel);

    let mut harm = Vec::with_capacity(spec.len());
    let mut perc = Vec::with_capacity(spec.len());

    for (f, frame) in spec.iter().enumerate() {
        let mut hf = Vec::with_capacity(frame.len());
        let mut pf = Vec::with_capacity(frame.len());
        for (b, bin) in frame.iter().enumerate() {
            let h = hm[f][b];
            let p = pm[f][b];
            let mask_h = soft_mask(h, p);
            hf.push(bin.scale(mask_h));
            pf.push(bin.scale(1.0 - mask_h));
        }
        harm.push(hf);
        perc.push(pf);
    }
    (harm, perc)
}

/// Wiener-style power mask `H² / (H² + P²)`.
///
/// Falls back to `0.5` when both estimates are negligible, which keeps the split
/// neutral for empty bins without a division by zero.
#[inline]
fn soft_mask(harmonic: f32, percussive: f32) -> f32 {
    let h2 = harmonic * harmonic;
    let p2 = percussive * percussive;
    let denom = h2 + p2;
    if denom > 1e-20 && denom.is_finite() {
        (h2 / denom).clamp(0.0, 1.0)
    } else {
        0.5
    }
}

/// Largest median window the crate will honour.
///
/// `63` frames at a 1024-sample hop is `1.34 s` at 48 kHz, and `63` bins at a
/// 4096-point transform is `738 Hz` — both far beyond anything a harmonic or
/// percussive median needs. Larger windows also cost `O(k²)` with the insertion
/// sort used here, so the cap is a hard runtime guarantee, not a suggestion.
pub const MAX_KERNEL: usize = 63;

/// Forces a kernel length to a positive odd number no larger than
/// [`MAX_KERNEL`].
#[inline]
fn odd(k: usize) -> usize {
    let k = k.min(MAX_KERNEL);
    if k == 0 {
        1
    } else if k % 2 == 0 {
        k + 1
    } else {
        k
    }
}

/// Median of a small buffer via insertion sort. `NaN`s are tolerated (they sort
/// to wherever the comparison happens to stop) and never panic.
#[inline]
fn median_small(buf: &mut [f32]) -> f32 {
    let n = buf.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return buf[0];
    }
    for i in 1..n {
        let v = buf[i];
        let mut j = i;
        while j > 0 && buf[j - 1] > v {
            buf[j] = buf[j - 1];
            j -= 1;
        }
        buf[j] = v;
    }
    buf[n / 2]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::stft::{hann_window, Stft};
    use std::f32::consts::PI;

    const SR: f32 = 48_000.0;

    fn energy(spec: &[Vec<Complex>]) -> f64 {
        spec.iter()
            .flat_map(|f| f.iter())
            .map(|c| c.magnitude_sq() as f64)
            .sum()
    }

    fn tone_bins(spec: &[Vec<Complex>], fft_size: usize, hz: f32) -> f64 {
        let centre = (hz / SR * fft_size as f32).round() as usize;
        let lo = centre.saturating_sub(3);
        let hi = (centre + 4).min(spec[0].len());
        spec.iter()
            .flat_map(|f| f[lo..hi].iter())
            .map(|c| c.magnitude_sq() as f64)
            .sum()
    }

    #[test]
    fn median_of_small_buffers() {
        let mut a = [3.0, 1.0, 2.0];
        assert_eq!(median_small(&mut a), 2.0);
        let mut b = [5.0];
        assert_eq!(median_small(&mut b), 5.0);
        let mut c: [f32; 0] = [];
        assert_eq!(median_small(&mut c), 0.0);
        let mut d = [4.0, 1.0, 9.0, 2.0, 7.0];
        assert_eq!(median_small(&mut d), 4.0);
    }

    #[test]
    fn median_filter_removes_isolated_spike_in_time() {
        let mut mag = vec![vec![0.1f32; 8]; 9];
        mag[4][3] = 10.0;
        let out = median_filter_time(&mag, 5);
        assert!(
            (out[4][3] - 0.1).abs() < 1e-5,
            "spike survived: {}",
            out[4][3]
        );
    }

    #[test]
    fn median_filter_keeps_sustained_ridge_in_time() {
        let mag = vec![vec![1.0f32; 4]; 16];
        let out = median_filter_time(&mag, 9);
        assert!((out[7][0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn median_filter_removes_narrow_peak_in_frequency() {
        let mut mag = vec![vec![0.2f32; 33]; 4];
        for f in 0..4 {
            mag[f][16] = 9.0;
        }
        let out = median_filter_freq(&mag, 17);
        assert!(
            (out[0][16] - 0.2).abs() < 1e-5,
            "peak survived: {}",
            out[0][16]
        );
    }

    #[test]
    fn masks_sum_to_one() {
        let stft = Stft::new(1024, 256);
        let x: Vec<f32> = (0..8192)
            .map(|i| {
                let t = i as f32 / SR;
                0.4 * (2.0 * PI * 440.0 * t).sin() + if i % 2000 == 0 { 0.6 } else { 0.0 }
            })
            .collect();
        let spec = stft.analyse(&x);
        let (h, p) = separate(&spec, 17, 17);
        for (f, frame) in spec.iter().enumerate() {
            for (b, bin) in frame.iter().enumerate() {
                let sum = h[f][b] + p[f][b];
                assert!((sum.re - bin.re).abs() < 1e-4, "re {f}/{b}");
                assert!((sum.im - bin.im).abs() < 1e-4, "im {f}/{b}");
            }
        }
    }

    #[test]
    fn hpss_separates_tone_from_clicks() {
        let fft = 2048usize;
        let hop = 512usize;
        let stft = Stft::new(fft, hop);
        let n = (SR * 2.0) as usize;
        let tone_hz = 880.0f32;
        let click_period = SR as usize / 2; // every 0.5 s
        let tone_amp = 0.15f32;
        let click_amp = 1.0f32;

        // A quiet steady tone plus a loud click train. The tone is deliberately
        // much quieter than the clicks: it is the *sustained* content, and the
        // test must show that sustain — not loudness — decides the split.
        let mut x = vec![0.0f32; n];
        let mut click_positions = Vec::new();
        for i in 0..n {
            x[i] = tone_amp * (2.0 * PI * tone_hz * i as f32 / SR).sin();
            if i % click_period == 0 {
                x[i] += click_amp;
                click_positions.push(i);
            }
        }

        let spec = stft.analyse(&x);
        let (harm, perc) = separate(&spec, 17, 17);

        // ── (A) tonal energy must land on the harmonic side ────────────────
        let th = tone_bins(&harm, fft, tone_hz);
        let tp = tone_bins(&perc, fft, tone_hz);
        let tonal_ratio = th / (th + tp).max(1e-12);
        assert!(tonal_ratio > 0.85, "tonal energy ratio {tonal_ratio:.3}");

        // ── (B) click energy must land on the percussive side ──────────────
        // Measured in the time domain right at the transients, where the tone
        // is a smooth background and the click is a step.
        let h_time = stft.synthesise(&harm, n);
        let p_time = stft.synthesise(&perc, n);
        let (mut eh, mut ep) = (0.0f64, 0.0f64);
        for &c in &click_positions {
            let lo = c.saturating_sub(5);
            let hi = (c + 6).min(n);
            for i in lo..hi {
                eh += (h_time[i] as f64) * (h_time[i] as f64);
                ep += (p_time[i] as f64) * (p_time[i] as f64);
            }
        }
        let click_ratio = ep / (eh + ep).max(1e-12);
        assert!(click_ratio > 0.7, "click energy ratio {click_ratio:.3}");

        println!(
            "HPSS: tonal energy -> harmonic {:.1} dB, click energy -> percussive {:.1} dB \
             ({} clicks)",
            10.0 * tonal_ratio.log10(),
            10.0 * click_ratio.log10(),
            click_positions.len()
        );
    }

    #[test]
    fn hpss_pure_tone_goes_harmonic() {
        let fft = 1024usize;
        let stft = Stft::new(fft, 256);
        let n = 16_384;
        let x: Vec<f32> = (0..n)
            .map(|i| 0.5 * (2.0 * PI * 500.0 * i as f32 / SR).sin())
            .collect();
        let spec = stft.analyse(&x);
        let (h, p) = separate(&spec, 17, 17);
        let eh = energy(&h);
        let ep = energy(&p);
        let ratio = eh / (eh + ep);
        assert!(ratio > 0.9, "harmonic share {ratio:.3}");
    }

    #[test]
    fn hpss_pure_click_goes_percussive() {
        let fft = 1024usize;
        let stft = Stft::new(fft, 256);
        let n = 16_384;
        let x: Vec<f32> = (0..n)
            .map(|i| if i % 1024 == 0 { 0.9 } else { 0.0 })
            .collect();
        let spec = stft.analyse(&x);
        let (h, p) = separate(&spec, 17, 17);
        let eh = energy(&h);
        let ep = energy(&p);
        let ratio = ep / (eh + ep);
        assert!(ratio > 0.5, "percussive share {ratio:.3}");
    }

    #[test]
    fn hpss_empty_and_degenerate() {
        let (h, p) = separate(&[], 17, 17);
        assert!(h.is_empty() && p.is_empty());

        let stft = Stft::new(256, 64);
        let spec = stft.analyse(&[0.0f32; 1024]);
        let (h, p) = separate(&spec, 0, 0);
        assert_eq!(h.len(), spec.len());
        assert_eq!(p.len(), spec.len());
        for (f, frame) in h.iter().enumerate() {
            for c in frame {
                assert!(c.is_finite(), "frame {f}");
            }
        }
    }

    #[test]
    fn hpss_silence_stays_silent() {
        let stft = Stft::new(256, 64);
        let spec = stft.analyse(&vec![0.0f32; 2048]);
        let (h, p) = separate(&spec, 9, 9);
        assert!(energy(&h) < 1e-12);
        assert!(energy(&p) < 1e-12);
    }

    #[test]
    fn window_is_used_consistently() {
        // Sanity: the Hann window used by the STFT has a unity peak.
        let w = hann_window(64);
        let max = w.iter().cloned().fold(0.0f32, f32::max);
        assert!((max - 1.0).abs() < 1e-5);
    }
}
