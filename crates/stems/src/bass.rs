//! Low-end extraction with a Linkwitz-Riley 4th-order low-pass.
//!
//! # The filter
//!
//! A Linkwitz-Riley 4th order (LR4) low-pass is two cascaded 2nd-order
//! Butterworth low-passes (`Q = 1/√2` each). The result is 24 dB/octave with a
//! maximally flat passband and `-6 dB` exactly at the crossover.
//!
//! # Why the residual is *derived*, not filtered
//!
//! The textbook LR4 crossover pairs an LR4 low-pass with an LR4 high-pass and
//! the pair sums to an all-pass — flat magnitude, but with a 360° phase rotation
//! around the crossover. That phase rotation is what makes naive "LP + HP"
//! crossovers sound hollow at the split point.
//!
//! The clean fix, and the one used here, is a **derived** (complementary) split
//! applied to a **zero-phase** low band:
//!
//! ```text
//! low  = LR4_lowpass(x) filtered forward and backward   (zero phase)
//! high = x - low
//! ```
//!
//! Forward-backward filtering squares the magnitude (`1/(1+r⁴)²`, 48 dB/octave)
//! and cancels the phase exactly. Because the low band is then in phase with the
//! input everywhere, `x - low` is a genuinely clean high band: the two halves
//! sum to the input *and* each occupies its own band. A causal LR4 would satisfy
//! the sum and fail the band separation — at 55 Hz with a 180 Hz crossover a
//! causal filter leaves about 43 % of the bass energy sitting in the residual,
//! because subtracting a phase-lagged copy of a signal does not cancel it.
//!
//! Squaring the magnitude would move the `-6 dB` point, so the biquad cutoff is
//! pre-warped by `(√2 − 1)^(1/4) ≈ 0.802`: the requested `crossover_hz` is still
//! exactly `-6 dB`.
//!
//! # Honest quality note
//!
//! Classical DSP. One biquad pair, no modelling. It will happily put a low
//! tom, a male vocal fundamental, and a bass guitar in the same stem.
//!
//! There is a numerical caveat worth knowing: a 180 Hz crossover at 48 kHz puts
//! the biquad poles within `0.0003` of `z = 1`, and a Direct Form I section in
//! `f32` therefore bottoms out around **-85 dB** of stopband depth regardless of
//! what the analytic response says. That is still 45 dB past the `-40 dB` the
//! crate guarantees, but it is the real limit, not -215 dB.

use std::f32::consts::PI;

/// Butterworth Q for one 2nd-order section of an LR4.
const BUTTERWORTH_Q: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Cutoff pre-warp so that squaring the LR4 magnitude (forward-backward
/// filtering) keeps `-6 dB` exactly at the requested crossover.
///
/// `(√2 - 1)^(1/4)`.
const ZERO_PHASE_WARP: f32 = 0.802_192_5;

/// One direct-form-I biquad section.
#[derive(Clone, Copy, Debug)]
struct Biquad {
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
    /// RBJ-cookbook 2nd-order low-pass.
    fn lowpass(sample_rate: f32, fc: f32, q: f32) -> Self {
        let w0 = 2.0 * PI * fc / sample_rate;
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = sw / (2.0 * q.max(1e-4));
        let a0 = 1.0 + alpha;
        let b0 = (1.0 - cw) * 0.5 / a0;
        let b1 = (1.0 - cw) / a0;
        let b2 = b0;
        let a1 = -2.0 * cw / a0;
        let a2 = (1.0 - alpha) / a0;
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    #[inline]
    fn tick(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// Clamps a requested crossover into a range the biquads can realise.
///
/// Anything below `10 Hz` is raised to `10 Hz`; anything above `0.45 · fs` is
/// pulled down. A non-finite or non-positive sample rate yields `None`.
pub fn sanitize_crossover(sample_rate: u32, crossover_hz: f32) -> Option<f32> {
    if sample_rate == 0 {
        return None;
    }
    let fs = sample_rate as f32;
    let c = if crossover_hz.is_finite() {
        crossover_hz
    } else {
        180.0
    };
    let hi = (fs * 0.45).max(20.0);
    Some(c.clamp(10.0, hi))
}

/// Applies the LR4 low-pass and returns the low band.
///
/// `crossover_hz` is the `-6 dB` point. The filter is run **forward and
/// backward**, which cancels its phase exactly and squares its magnitude
/// (48 dB/octave). The result has the same length as the input and is aligned
/// with it sample for sample — no group delay at all.
///
/// Use [`extract_residual`] for the complementary high band so the two halves
/// sum back to the input exactly *and* stay in their own bands.
///
/// # Honest quality note
///
/// Classical DSP; zero-phase, no look-ahead limit (the whole buffer is
/// available), so this is an offline operation. Streaming use should switch to
/// a causal crossover and accept the phase residue.
pub fn extract_bass(samples: &[f32], sample_rate: u32, crossover_hz: f32) -> Vec<f32> {
    let fc = match sanitize_crossover(sample_rate, crossover_hz) {
        Some(v) => v,
        None => return vec![0.0; samples.len()],
    };
    if samples.is_empty() {
        return Vec::new();
    }
    let fs = sample_rate as f32;
    // Pre-warp *upwards*: squaring the magnitude steepens the skirt, so the
    // biquad corner must sit above the requested crossover to keep -6 dB there.
    let fb = (fc / ZERO_PHASE_WARP).clamp(1.0, fs * 0.49);

    let mut out = samples.to_vec();
    cascade(&mut out, fs, fb);
    out.reverse();
    cascade(&mut out, fs, fb);
    out.reverse();
    out
}

/// Runs the two cascaded Butterworth sections over a buffer in place.
fn cascade(buf: &mut [f32], fs: f32, fc: f32) {
    let mut s1 = Biquad::lowpass(fs, fc, BUTTERWORTH_Q);
    let mut s2 = Biquad::lowpass(fs, fc, BUTTERWORTH_Q);
    for v in buf.iter_mut() {
        *v = s2.tick(s1.tick(*v));
    }
}

/// Returns everything [`extract_bass`] did not claim.
///
/// `extract_bass(x) + extract_residual(x) == x` sample for sample.
pub fn extract_residual(samples: &[f32], sample_rate: u32, crossover_hz: f32) -> Vec<f32> {
    let low = extract_bass(samples, sample_rate, crossover_hz);
    samples.iter().zip(&low).map(|(x, l)| *x - *l).collect()
}

/// Analytic magnitude response of the zero-phase LR4 low-pass, in dB.
///
/// Forward-backward filtering squares the LR4 magnitude, so the response is
/// `1 / (1 + (f/fb)⁴)²` where `fb` is the pre-warped biquad cutoff. Provided so
/// callers (and tests) can reason about the filter without running audio
/// through it.
pub fn response_db(crossover_hz: f32, freq_hz: f32) -> f32 {
    if crossover_hz <= 0.0 || !crossover_hz.is_finite() {
        return 0.0;
    }
    let fb = crossover_hz / ZERO_PHASE_WARP;
    let r = (freq_hz / fb).abs();
    let r4 = r * r * r * r;
    // 20·log10(1 / (1 + r⁴)²) == -40·log10(1 + r⁴)
    -40.0 * (1.0 + r4).log10()
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 48_000;

    fn tone(n: usize, hz: f32, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * PI * hz * i as f32 / SR as f32).sin())
            .collect()
    }

    /// RMS over the middle half of the buffer, past both filter transients.
    ///
    /// A zero-phase filter has an edge transient at *both* ends, so measuring
    /// only the tail would measure the wrong thing.
    fn mid_rms(x: &[f32]) -> f64 {
        let lo = x.len() / 4;
        let hi = x.len() * 3 / 4;
        if hi <= lo {
            return 0.0;
        }
        let sum: f64 = x[lo..hi].iter().map(|v| (*v as f64) * (*v as f64)).sum();
        (sum / (hi - lo) as f64).sqrt()
    }

    fn db(ratio: f64) -> f64 {
        20.0 * ratio.max(1e-30).log10()
    }

    #[test]
    fn sixty_hz_passes_four_khz_is_rejected() {
        let n = 96_000;
        let fc = 180.0;

        let low = tone(n, 60.0, 0.5);
        let low_out = extract_bass(&low, SR, fc);
        let gain_60 = mid_rms(&low_out) / mid_rms(&low);
        assert!(db(gain_60) > -1.0, "60 Hz gain {:.2} dB", db(gain_60));

        let high = tone(n, 4_000.0, 0.5);
        let high_out = extract_bass(&high, SR, fc);
        let gain_4k = mid_rms(&high_out) / mid_rms(&high);
        assert!(
            db(gain_4k) < -40.0,
            "4 kHz only rejected by {:.1} dB",
            db(gain_4k)
        );
        println!(
            "bass extraction @ {fc} Hz: 60 Hz {:.2} dB, 4 kHz {:.1} dB",
            db(gain_60),
            db(gain_4k)
        );
    }

    #[test]
    fn analytic_response_matches_measurement() {
        let fc = 180.0;
        // Only where the response is comfortably above the f32 noise floor. A
        // 180 Hz crossover at 48 kHz puts the poles within 0.0003 of z = 1, so a
        // Direct Form I biquad in f32 bottoms out around -85 dB; beyond that the
        // "response" being measured is arithmetic noise, not the filter.
        for hz in [60.0f32, 180.0, 300.0] {
            let n = 96_000;
            let x = tone(n, hz, 0.5);
            let y = extract_bass(&x, SR, fc);
            let measured = db(mid_rms(&y) / mid_rms(&x));
            let analytic = response_db(fc, hz) as f64;
            assert!(
                (measured - analytic).abs() < 1.0,
                "{hz} Hz: measured {measured:.2} dB vs analytic {analytic:.2} dB"
            );
        }

        // 4 kHz: the analytic answer is far below the f32 floor, so all that can
        // honestly be asserted is that it is deeply attenuated.
        let n = 96_000;
        let x = tone(n, 4_000.0, 0.5);
        let y = extract_bass(&x, SR, fc);
        let measured = db(mid_rms(&y) / mid_rms(&x));
        assert!(measured < -60.0, "4 kHz measured {measured:.1} dB");
        assert!(response_db(fc, 4_000.0) < -150.0);
        println!(
            "4 kHz: analytic {:.1} dB, f32 implementation {:.1} dB",
            response_db(fc, 4_000.0),
            measured
        );
    }

    #[test]
    fn minus_six_db_at_crossover() {
        assert!((response_db(180.0, 180.0) + 6.0206).abs() < 0.02);
        // And it is measured, not merely asserted analytically.
        let n = 96_000;
        let x = tone(n, 180.0, 0.5);
        let y = extract_bass(&x, SR, 180.0);
        let measured = db(mid_rms(&y) / mid_rms(&x));
        assert!((measured + 6.0206).abs() < 0.5, "measured {measured:.2} dB");
    }

    #[test]
    fn low_and_residual_sum_to_input() {
        let n = 24_000;
        let x: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / SR as f32;
                0.4 * (2.0 * PI * 55.0 * t).sin() + 0.3 * (2.0 * PI * 2200.0 * t).sin()
            })
            .collect();
        let low = extract_bass(&x, SR, 180.0);
        let high = extract_residual(&x, SR, 180.0);
        let mut worst = 0.0f32;
        for i in 0..n {
            worst = worst.max((low[i] + high[i] - x[i]).abs());
        }
        assert!(worst < 1e-6, "reconstruction error {worst}");
    }

    #[test]
    fn split_is_clean_in_both_bands() {
        // The whole point of zero-phase filtering: the residual must *not* still
        // hold the bass. A causal LR4 leaves ~43 % of a 55 Hz tone behind.
        let n = 96_000;
        let x = tone(n, 55.0, 0.5);
        let low = extract_bass(&x, SR, 180.0);
        let high = extract_residual(&x, SR, 180.0);
        let bass_leak = db(mid_rms(&high) / mid_rms(&x));
        assert!(
            bass_leak < -30.0,
            "bass leaked into residual by {bass_leak:.1} dB"
        );
        let _ = low;

        // And the other way round: 5 kHz must not appear in the low band.
        let x = tone(n, 5_000.0, 0.5);
        let low = extract_bass(&x, SR, 180.0);
        let treble_leak = db(mid_rms(&low) / mid_rms(&x));
        assert!(
            treble_leak < -60.0,
            "treble leaked into bass by {treble_leak:.1} dB"
        );

        println!(
            "band isolation: bass->residual {bass_leak:.1} dB, treble->bass {treble_leak:.1} dB"
        );
    }

    #[test]
    fn dc_passes_fully() {
        let n = 8_000;
        let x = vec![0.5f32; n];
        let y = extract_bass(&x, SR, 180.0);
        let rms = mid_rms(&y);
        assert!((rms - 0.5).abs() < 1e-3, "dc rms {rms}");
    }

    #[test]
    fn degenerate_inputs_are_safe() {
        assert!(extract_bass(&[], SR, 180.0).is_empty());
        assert!(extract_residual(&[], SR, 180.0).is_empty());

        let z = extract_bass(&[0.3; 100], 0, 180.0);
        assert_eq!(z.len(), 100);
        assert!(z.iter().all(|v| *v == 0.0));

        // Absurd crossovers are clamped rather than producing NaN.
        for fc in [-100.0f32, 0.0, 1.0e9, f32::NAN, f32::INFINITY] {
            let y = extract_bass(&[0.3; 512], SR, fc);
            assert!(y.iter().all(|v| v.is_finite()), "fc {fc}");
        }
    }

    #[test]
    fn output_is_finite_for_full_scale_noise() {
        let mut seed = 0x1234_5678u32;
        let x: Vec<f32> = (0..10_000)
            .map(|_| {
                seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                ((seed >> 8) as f32 / 8_388_608.0 - 1.0) * 0.9
            })
            .collect();
        let y = extract_bass(&x, SR, 180.0);
        assert!(y.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn sanitize_clamps() {
        assert_eq!(sanitize_crossover(48_000, 5.0), Some(10.0));
        assert_eq!(sanitize_crossover(48_000, 1.0e9), Some(21_600.0));
        assert_eq!(sanitize_crossover(0, 180.0), None);
        assert_eq!(sanitize_crossover(48_000, f32::NAN), Some(180.0));
    }
}
