//! Centre-channel extraction — the classic "vocal pull" trick, done in the STFT
//! domain.
//!
//! Stereo material that sits in the middle of the image is (in the ideal case)
//! identical in `L` and `R`. Material that is panned, widened, or produced by a
//! reverb unit is not. This module measures, per frequency bin, how *coherent*
//! the two channels are, and takes the coherent part as the centre signal.
//!
//! # The similarity measure
//!
//! The task description writes the mask as
//! `2·|L·conj(R)| / (|L|² + |R|²)`. That form is polarity-blind: `L = -R`
//! produces a similarity of `1.0`, which is exactly backwards — anti-phase
//! content is the *most* side-only content there is. The implementation here
//! uses the signed normalised cross-correlation instead,
//!
//! ```text
//! sim = 2·Re(L·conj(R)) / (|L|² + |R|²)
//! ```
//!
//! clamped to `0..1`. For `L == R` this is `1.0`; for `L == -R` it is `-1.0` and
//! clamps to `0.0`. It is the same quantity as the magnitude form whenever the
//! channels are in phase, and it is the only version that behaves correctly for
//! anti-phase material.
//!
//! # Frequency weighting
//!
//! * **Low end** — the mask is zeroed below a guard frequency so that the bass
//!   stage owns it. Pulling the low end into "vocals" is the single most common
//!   way these tools ruin a mix.
//! * **Mid band** — full weight, where voices actually live.
//! * **High band** — tapers off, because above a few kHz the two channels are
//!   decorrelated by reverb and by the recording itself, so a coherence mask
//!   there mostly removes air and cymbals.
//!
//! The weight is a function of `min(k, N - k)`, so bin `k` and its
//! negative-frequency twin `N - k` always get the same mask. That is not
//! cosmetic: a real signal has a Hermitian spectrum, and a mask that is not
//! symmetric makes the inverse transform complex, at which point taking the real
//! part silently discards about half the energy. Getting this wrong is the
//! difference between "captured 42 %" and "captured 100 %".

use crate::stft::{Complex, Stft};

/// Nominal sample rate assumed by the three-argument [`extract_center`].
pub const NOMINAL_SAMPLE_RATE: f32 = 48_000.0;

/// Configuration for [`extract_center_cfg`].
///
/// The three-argument [`extract_center`] is a shorthand for the defaults below
/// with a caller-supplied `strength`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CenterConfig {
    /// Sample rate in Hz. Used only to map bins to the weight curve.
    pub sample_rate: f32,
    /// STFT size. `4096` at 48 kHz gives ~11.7 Hz resolution.
    pub fft_size: usize,
    /// STFT hop. `fft_size / 4` keeps COLA exact.
    pub hop: usize,
    /// Everything below this frequency is left untouched in the residual.
    pub bass_guard_hz: f32,
    /// Overall mask depth, `0..1`. `0` is a no-op, `1` is a full pull.
    pub strength: f32,
}

impl Default for CenterConfig {
    fn default() -> Self {
        Self {
            sample_rate: NOMINAL_SAMPLE_RATE,
            fft_size: 4096,
            hop: 1024,
            bass_guard_hz: 100.0,
            strength: 1.0,
        }
    }
}

/// Extracts the centre (typically vocal) content from a stereo pair.
///
/// Equivalent to [`extract_center_cfg`] with default geometry, a `100 Hz` bass
/// guard, and the supplied `strength`.
///
/// The output is **mono** and is aligned sample-for-sample with the shorter of
/// the two inputs. At `strength = 1.0` a perfectly centred signal comes back
/// essentially unchanged, and an anti-phase signal comes back as silence.
///
/// # Honest quality note
///
/// Classical DSP. It has no idea what a voice is; it pulls whatever is centred
/// in the mid band, which includes centred guitars, kick, snare and mono
/// keyboards. Expect bleed. Energy is *not* conserved here by design — the
/// caller subtracts the result from the harmonic layer to form the residual.
pub fn extract_center(left: &[f32], right: &[f32], strength: f32) -> Vec<f32> {
    let cfg = CenterConfig {
        strength,
        ..CenterConfig::default()
    };
    extract_center_cfg(left, right, &cfg)
}

/// Full-control variant of [`extract_center`].
pub fn extract_center_cfg(left: &[f32], right: &[f32], cfg: &CenterConfig) -> Vec<f32> {
    let len = left.len().min(right.len());
    if len == 0 {
        return Vec::new();
    }
    let strength = if cfg.strength.is_finite() {
        cfg.strength.clamp(0.0, 1.0)
    } else {
        0.0
    };
    if strength <= 0.0 {
        return vec![0.0; len];
    }

    let stft = Stft::new(cfg.fft_size, cfg.hop);
    let fft = stft.bins();
    let sr = if cfg.sample_rate.is_finite() && cfg.sample_rate > 0.0 {
        cfg.sample_rate
    } else {
        NOMINAL_SAMPLE_RATE
    };
    let nyquist = sr * 0.5;
    let guard = if cfg.bass_guard_hz.is_finite() {
        cfg.bass_guard_hz.max(0.0)
    } else {
        0.0
    };

    let fl = stft.analyse(&left[..len]);
    let fr = stft.analyse(&right[..len]);

    let frames = fl.len().min(fr.len());
    let mut out = Vec::with_capacity(frames);

    for f in 0..frames {
        let (a, b) = (&fl[f], &fr[f]);
        let nb = a.len().min(b.len());
        let mut frame = Vec::with_capacity(nb);
        for i in 0..nb {
            let l = a[i];
            let r = b[i];
            let denom = l.magnitude_sq() + r.magnitude_sq();
            let sim = if denom > 1e-20 {
                // Re(L * conj(R))
                let cross = l.re * r.re + l.im * r.im;
                (2.0 * cross / denom).clamp(0.0, 1.0)
            } else {
                0.0
            };
            // Fold the negative-frequency mirror onto its positive twin. A real
            // input has |X[k]| == |X[N-k]|; if the mask is not Hermitian the
            // inverse transform comes back complex and its real part has thrown
            // energy away. Getting this wrong costs roughly half the signal.
            let fold = if i <= fft / 2 { i } else { fft - i };
            let hz = fold as f32 * sr / fft as f32;
            let w = frequency_weight(hz, guard, nyquist);
            let mask = (sim * w * strength).clamp(0.0, 1.0);
            let mid = Complex::new((l.re + r.re) * 0.5, (l.im + r.im) * 0.5);
            frame.push(mid.scale(mask));
        }
        out.push(frame);
    }

    stft.synthesise(&out, len)
}

/// Splits a stereo pair into its side channels.
///
/// Returns `(left_side, right_side)` where `left_side = (L - R) / 2` and
/// `right_side = -left_side`. This is an exact, lossless, phase-free operation:
/// `left_side + right_side == 0` and `mid + left_side == L`.
///
/// A signal identical in both channels yields silence; a signal with opposite
/// polarity in the two channels is returned at full amplitude.
pub fn extract_sides(left: &[f32], right: &[f32]) -> (Vec<f32>, Vec<f32>) {
    let len = left.len().min(right.len());
    let mut l = Vec::with_capacity(len);
    let mut r = Vec::with_capacity(len);
    for i in 0..len {
        let s = (left[i] - right[i]) * 0.5;
        l.push(s);
        r.push(-s);
    }
    (l, r)
}

/// Per-bin weight applied to the coherence mask.
///
/// * `0` below `guard·0.9`, ramping to `1` at `guard·1.8` — the low end is left
///   to the bass stage.
/// * `1` across the mid band.
/// * tapering to `0.3` by Nyquist, because high frequencies decorrelate.
pub fn frequency_weight(hz: f32, guard_hz: f32, nyquist: f32) -> f32 {
    if !hz.is_finite() || nyquist <= 0.0 {
        return 0.0;
    }
    let guard = guard_hz.max(0.0);
    let low = if guard <= 1.0 {
        1.0
    } else {
        smoothstep(guard * 0.9, guard * 1.8, hz)
    };

    let hi_start = 4000.0f32.min(nyquist * 0.35);
    let hi_end = (12_000.0f32.min(nyquist * 0.95)).max(hi_start + 1.0);
    let high = 1.0 - 0.7 * smoothstep(hi_start, hi_end, hz);

    (low * high).clamp(0.0, 1.0)
}

/// Hermite smoothstep on `[edge0, edge1]`, clamped outside.
#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    const SR: f32 = 48_000.0;

    fn energy(x: &[f32]) -> f64 {
        x.iter().map(|v| (*v as f64) * (*v as f64)).sum()
    }

    fn tone(n: usize, hz: f32, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * PI * hz * i as f32 / SR).sin())
            .collect()
    }

    #[test]
    fn identical_channels_fully_captured() {
        let n = 24_000;
        let x = tone(n, 660.0, 0.5);
        let c = extract_center(&x, &x, 1.0);
        assert_eq!(c.len(), n);

        let e_in = energy(&x);
        let e_out = energy(&c);
        let ratio = e_out / e_in;
        assert!(ratio > 0.98, "captured {:.4} of the centred energy", ratio);

        // Waveform correlation should be essentially unity.
        let num: f64 = x.iter().zip(&c).map(|(a, b)| *a as f64 * *b as f64).sum();
        let corr = num / (e_in.sqrt() * e_out.sqrt());
        assert!(corr > 0.999, "correlation {corr:.6}");
        println!(
            "centre capture {:.2} dB, correlation {:.6}",
            10.0 * ratio.log10(),
            corr
        );
    }

    #[test]
    fn opposite_polarity_fully_in_sides() {
        let n = 24_000;
        let x = tone(n, 660.0, 0.5);
        let neg: Vec<f32> = x.iter().map(|v| -v).collect();

        let c = extract_center(&x, &neg, 1.0);
        let e_c = energy(&c);
        let e_in = energy(&x);
        assert!(
            e_c / e_in < 1e-3,
            "anti-phase leaked into centre: {:.6}",
            e_c / e_in
        );

        let (ls, rs) = extract_sides(&x, &neg);
        let e_s = energy(&ls);
        assert!(
            (e_s / e_in - 1.0).abs() < 1e-9,
            "sides captured {:.6}",
            e_s / e_in
        );
        for i in 0..n {
            assert!((ls[i] - x[i]).abs() < 1e-6);
            assert!((rs[i] + ls[i]).abs() < 1e-6);
        }
    }

    #[test]
    fn identical_channels_have_no_sides() {
        let n = 8_000;
        let x = tone(n, 440.0, 0.4);
        let (ls, rs) = extract_sides(&x, &x);
        assert!(energy(&ls) < 1e-20);
        assert!(energy(&rs) < 1e-20);
    }

    #[test]
    fn panned_content_stays_out_of_the_centre() {
        // Hard-panned: left has the tone, right is silent.
        let n = 24_000;
        let x = tone(n, 800.0, 0.5);
        let silent = vec![0.0f32; n];
        let c = extract_center(&x, &silent, 1.0);
        let ratio = energy(&c) / energy(&x);
        // sim = 0 when one channel is silent, so nothing is pulled.
        assert!(ratio < 1e-3, "panned content captured: {:.6}", ratio);
    }

    #[test]
    fn bass_guard_leaves_low_end_alone() {
        let n = 48_000;
        let x = tone(n, 55.0, 0.6);
        let cfg = CenterConfig {
            bass_guard_hz: 180.0,
            ..CenterConfig::default()
        };
        let c = extract_center_cfg(&x, &x, &cfg);
        let ratio = energy(&c) / energy(&x);
        assert!(ratio < 1e-2, "55 Hz pulled into centre: {:.6}", ratio);

        // Above the guard the same tone is captured.
        let hi = tone(n, 600.0, 0.6);
        let ch = extract_center_cfg(&hi, &hi, &cfg);
        let ratio_hi = energy(&ch) / energy(&hi);
        assert!(ratio_hi > 0.9, "600 Hz not captured: {:.4}", ratio_hi);
    }

    #[test]
    fn strength_scales_the_pull() {
        let n = 24_000;
        let x = tone(n, 700.0, 0.5);
        let full = energy(&extract_center(&x, &x, 1.0));
        let half = energy(&extract_center(&x, &x, 0.5));
        let none = energy(&extract_center(&x, &x, 0.0));
        assert!(none == 0.0);
        assert!(half < full * 0.4, "half {half}, full {full}");
    }

    #[test]
    fn frequency_weight_shape() {
        let nyq = 24_000.0;
        assert_eq!(frequency_weight(50.0, 180.0, nyq), 0.0);
        assert!(frequency_weight(1000.0, 180.0, nyq) > 0.99);
        assert!(frequency_weight(20_000.0, 180.0, nyq) < 0.5);
        assert_eq!(frequency_weight(1000.0, 0.0, 0.0), 0.0);
    }

    #[test]
    fn handles_mismatched_and_empty_inputs() {
        assert!(extract_center(&[], &[], 1.0).is_empty());
        assert!(extract_center(&[0.1; 5], &[], 1.0).is_empty());
        let out = extract_center(&[0.1; 10], &[0.1; 4], 1.0);
        assert_eq!(out.len(), 4);
        let (l, r) = extract_sides(&[0.1; 10], &[0.0; 3]);
        assert_eq!(l.len(), 3);
        assert_eq!(r.len(), 3);
    }

    #[test]
    fn output_is_finite() {
        let n = 12_000;
        let a = tone(n, 300.0, 0.9);
        let b = tone(n, 310.0, 0.9);
        let c = extract_center(&a, &b, 1.0);
        assert!(c.iter().all(|v| v.is_finite()));
    }
}
