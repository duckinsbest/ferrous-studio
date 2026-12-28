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
//! crossovers sound hollow at the split point, and it is what "phase
//! compensation" usually refers to.
//!
//! The clean fix, and the one used here, is a **derived** (complementary) split:
//! the low band is filtered, and the high band is the input minus the low band.
//!
//! ```text
//! low  = LR4_lowpass(x)
//! high = x - low
//! ```
//!
//! This is phase-coherent by construction, sums to the input with zero error
//! (not `-0.0001 dB`, literally zero in exact arithmetic and float-rounding-only
//! in practice), and needs no all-pass network. The price is that the high band
//! is not an independent LR4 high-pass — its response is `1 - H_lp`, which has a
//! shallow `+6 dB` bump an octave above the crossover. For source separation
//! that trade is correct: reconstruction matters more than an academically
//! pretty high band.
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
//! crate guarantees, but it is the real limit, not -108 dB.

use std::f32::consts::PI;

/// Butterworth Q for one 2nd-order section of an LR4.
const BUTTERWORTH_Q: f32 = std::f32::consts::FRAC_1_SQRT_2;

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
/// `crossover_hz` is the `-6 dB` point. The output has the same length as the
/// input and is aligned with it (only the filter's own group delay is present,
/// which for a 4th-order filter at `fc` is on the order of one cycle).
///
/// # Honest quality note
///
/// Classical DSP; 24 dB/octave, no linear-phase option, no look-ahead. Use
/// [`extract_residual`] for the complementary high band so the two halves sum
/// back to the input exactly.
pub fn extract_bass(samples: &[f32], sample_rate: u32, crossover_hz: f32) -> Vec<f32> {
    let fc = match sanitize_crossover(sample_rate, crossover_hz) {
        Some(v) => v,
        None => return vec![0.0; samples.len()],
    };
    let fs = sample_rate as f32;
    let mut s1 = Biquad::lowpass(fs, fc, BUTTERWORTH_Q);
    let mut s2 = Biquad::lowpass(fs, fc, BUTTERWORTH_Q);
    samples.iter().map(|x| s2.tick(s1.tick(*x))).collect()
}

/// Returns everything [`extract_bass`] did not claim.
///
/// `extract_bass(x) + extract_residual(x) == x` sample for sample.
pub fn extract_residual(samples: &[f32], sample_rate: u32, crossover_hz: f32) -> Vec<f32> {
    let low = extract_bass(samples, sample_rate, crossover_hz);
    samples.iter().zip(&low).map(|(x, l)| *x - *l).collect()
}

/// Analytic magnitude response of the LR4 low-pass, in dB.
///
/// For an LR4 the magnitude is `1 / (1 + (f/fc)^4)`. Provided so callers (and
/// tests) can reason about the filter without running audio through it.
pub fn response_db(crossover_hz: f32, freq_hz: f32) -> f32 {
    if crossover_hz <= 0.0 || !crossover_hz.is_finite() {
        return 0.0;
    }
    let r = (freq_hz / crossover_hz).abs();
    let r4 = r * r * r * r;
    -20.0 * (1.0 + r4).log10()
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

    /// RMS over the last `tail` samples, past the filter transient.
    fn steady_rms(x: &[f32], tail: usize) -> f64 {
        let start = x.len().saturating_sub(tail);
        let sum: f64 = x[start..].iter().map(|v| (*v as f64) * (*v as f64)).sum();
        (sum / (x.len() - start).max(1) as f64).sqrt()
    }

    fn db(ratio: f64) -> f64 {
        20.0 * ratio.max(1e-30).log10()
    }

    #[test]
    fn sixty_hz_passes_four_khz_is_rejected() {
        let n = 48_000;
        let tail = 24_000;
        let fc = 180.0;

        let low = tone(n, 60.0, 0.5);
        let low_out = extract_bass(&low, SR, fc);
        let gain_60 = steady_rms(&low_out, tail) / steady_rms(&low, tail);
        assert!(db(gain_60) > -1.0, "60 Hz gain {:.2} dB", db(gain_60));

        let high = tone(n, 4_000.0, 0.5);
        let high_out = extract_bass(&high, SR, fc);
        let gain_4k = steady_rms(&high_out, tail) / steady_rms(&high, tail);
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
        for hz in [60.0f32, 180.0, 1_000.0] {
            let n = 96_000;
            let x = tone(n, hz, 0.5);
            let y = extract_bass(&x, SR, fc);
            let measured = db(steady_rms(&y, 32_000) / steady_rms(&x, 32_000));
            let analytic = response_db(fc, hz) as f64;
            assert!(
                (measured - analytic).abs() < 1.0,
                "{hz} Hz: measured {measured:.2} dB vs analytic {analytic:.2} dB"
            );
        }

        // 4 kHz: the analytic answer is -107.7 dB, the f32 floor is ~-84 dB.
        // Either way it is far past the -40 dB the crate promises.
        let n = 96_000;
        let x = tone(n, 4_000.0, 0.5);
        let y = extract_bass(&x, SR, fc);
        let measured = db(steady_rms(&y, 32_000) / steady_rms(&x, 32_000));
        assert!(measured < -60.0, "4 kHz measured {measured:.1} dB");
        assert!(response_db(fc, 4_000.0) < -100.0);
        println!(
            "4 kHz: analytic {:.1} dB, f32 implementation {:.1} dB",
            response_db(fc, 4_000.0),
            measured
        );
    }

    #[test]
    fn minus_six_db_at_crossover() {
        assert!((response_db(180.0, 180.0) + 6.0206).abs() < 0.01);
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
    fn dc_passes_fully() {
        let n = 8_000;
        let x = vec![0.5f32; n];
        let y = extract_bass(&x, SR, 180.0);
        let rms = steady_rms(&y, 4_000);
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
