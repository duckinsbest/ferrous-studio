//! RBJ Audio EQ Cookbook biquads.
//!
//! Every filter in this crate is built from the designs in Robert
//! Bristow-Johnson's *Audio EQ Cookbook*. Coefficients are normalised by `a0`
//! so the runtime difference equation is
//!
//! ```text
//! y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] - a1*y[n-1] - a2*y[n-2]
//! ```
//!
//! The state update is a direct-form-I topology: numerically well behaved for
//! the parameter ranges this crate exposes and trivially resettable.

use core::f32::consts::PI;

/// The eight cookbook response shapes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterType {
    /// Symmetric bell around the centre frequency.
    Peaking,
    /// Boosts or cuts everything below the corner.
    LowShelf,
    /// Boosts or cuts everything above the corner.
    HighShelf,
    /// 12 dB/octave rolloff above the corner.
    LowPass,
    /// 12 dB/octave rolloff below the corner.
    HighPass,
    /// Constant 0 dB peak band-pass.
    BandPass,
    /// Unity everywhere except a narrow band around the centre.
    Notch,
    /// Unity magnitude, phase rotates through the centre.
    AllPass,
}

impl FilterType {
    /// Every shape, in menu order.
    pub const ALL: [FilterType; 8] = [
        FilterType::Peaking,
        FilterType::LowShelf,
        FilterType::HighShelf,
        FilterType::LowPass,
        FilterType::HighPass,
        FilterType::BandPass,
        FilterType::Notch,
        FilterType::AllPass,
    ];

    /// Maps a stepped parameter value to a shape, saturating at the ends.
    pub fn from_index(index: u32) -> Self {
        Self::ALL[(index as usize).min(Self::ALL.len() - 1)]
    }

    /// Stable menu index.
    pub fn index(self) -> u32 {
        match self {
            FilterType::Peaking => 0,
            FilterType::LowShelf => 1,
            FilterType::HighShelf => 2,
            FilterType::LowPass => 3,
            FilterType::HighPass => 4,
            FilterType::BandPass => 5,
            FilterType::Notch => 6,
            FilterType::AllPass => 7,
        }
    }

    /// Short label for the browser / UI.
    pub fn label(self) -> &'static str {
        match self {
            FilterType::Peaking => "peak",
            FilterType::LowShelf => "low shelf",
            FilterType::HighShelf => "high shelf",
            FilterType::LowPass => "low pass",
            FilterType::HighPass => "high pass",
            FilterType::BandPass => "band pass",
            FilterType::Notch => "notch",
            FilterType::AllPass => "all pass",
        }
    }

    /// True when the shape's magnitude depends on the gain parameter.
    pub fn uses_gain(self) -> bool {
        matches!(
            self,
            FilterType::Peaking | FilterType::LowShelf | FilterType::HighShelf
        )
    }

    /// True when the shape is a pure magnitude-neutral all-pass.
    pub fn is_all_pass(self) -> bool {
        matches!(self, FilterType::AllPass)
    }
}

/// Normalised biquad coefficients (already divided by `a0`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Coeffs {
    /// Feed-forward coefficient for the current sample.
    pub b0: f32,
    /// Feed-forward coefficient, one sample back.
    pub b1: f32,
    /// Feed-forward coefficient, two samples back.
    pub b2: f32,
    /// Feedback coefficient, one sample back.
    pub a1: f32,
    /// Feedback coefficient, two samples back.
    pub a2: f32,
}

impl Coeffs {
    /// Exact passthrough: `H(z) = 1`.
    pub const IDENTITY: Coeffs = Coeffs {
        b0: 1.0,
        b1: 0.0,
        b2: 0.0,
        a1: 0.0,
        a2: 0.0,
    };

    /// Magnitude of `H(e^{jw})` for `w` in radians per sample.
    ///
    /// Returns `0.0` when the denominator collapses, which only happens for a
    /// pole sitting exactly on the unit circle — impossible for the clamped
    /// parameter ranges this crate designs with.
    pub fn magnitude_at(self, w: f32) -> f32 {
        let cw = w.cos();
        let sw = w.sin();
        let c2 = (2.0 * w).cos();
        let s2 = (2.0 * w).sin();

        let num_re = self.b0 + self.b1 * cw + self.b2 * c2;
        let num_im = -(self.b1 * sw + self.b2 * s2);
        let den_re = 1.0 + self.a1 * cw + self.a2 * c2;
        let den_im = -(self.a1 * sw + self.a2 * s2);

        let num = (num_re * num_re + num_im * num_im).sqrt();
        let den = (den_re * den_re + den_im * den_im).sqrt();
        if den < 1e-12 {
            0.0
        } else {
            num / den
        }
    }

    /// Magnitude in decibels at an absolute frequency.
    pub fn magnitude_db_at(self, freq_hz: f32, sample_rate: f32) -> f32 {
        let fs = sanitise_rate(sample_rate);
        let f = freq_hz.clamp(1.0, fs * 0.5 * 0.999);
        let w = 2.0 * PI * f / fs;
        let m = self.magnitude_at(w);
        20.0 * m.max(1e-12).log10()
    }

    /// True when the coefficients are finite and represent a stable filter.
    pub fn is_stable(self) -> bool {
        let ok = |v: f32| v.is_finite();
        if !(ok(self.b0) && ok(self.b1) && ok(self.b2) && ok(self.a1) && ok(self.a2)) {
            return false;
        }
        // Jury stability test for a second-order denominator.
        let a1 = self.a1;
        let a2 = self.a2;
        (1.0 + a1 + a2) > 0.0 && (1.0 - a1 + a2) > 0.0 && a2.abs() < 1.0
    }
}

impl Default for Coeffs {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Clamps a sample rate into a range the designs are valid for.
fn sanitise_rate(sample_rate: f32) -> f32 {
    if sample_rate.is_finite() && sample_rate >= 8_000.0 {
        sample_rate
    } else {
        48_000.0
    }
}

/// Designs a cookbook biquad.
///
/// * `kind` — response shape.
/// * `freq` — corner or centre frequency in Hz.
/// * `q` — quality factor, clamped to `0.05..40`.
/// * `gain_db` — shelf or bell gain in dB, clamped to `-60..60`.
/// * `sample_rate` — device rate in Hz.
///
/// Frequencies are clamped to `[1 Hz, 0.98 * Nyquist]` so a swept cutoff can
/// never push a pole outside the unit circle.
pub fn design(kind: FilterType, freq: f32, q: f32, gain_db: f32, sample_rate: f32) -> Coeffs {
    let fs = sanitise_rate(sample_rate);
    let nyquist = fs * 0.5;
    let f = if freq.is_finite() {
        freq.clamp(1.0, nyquist * 0.98)
    } else {
        1_000.0
    };
    let q = if q.is_finite() {
        q.clamp(0.05, 40.0)
    } else {
        std::f32::consts::FRAC_1_SQRT_2
    };
    let gain_db = if gain_db.is_finite() {
        gain_db.clamp(-60.0, 60.0)
    } else {
        0.0
    };

    let a = 10f32.powf(gain_db / 40.0);
    let w0 = 2.0 * PI * f / fs;
    let cw = w0.cos();
    let sw = w0.sin();
    let alpha = sw / (2.0 * q);

    let (b0, b1, b2, a0, a1, a2) = match kind {
        FilterType::Peaking => (
            1.0 + alpha * a,
            -2.0 * cw,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * cw,
            1.0 - alpha / a,
        ),
        FilterType::LowShelf => {
            let sa = a.sqrt() * alpha;
            (
                a * ((a + 1.0) - (a - 1.0) * cw + 2.0 * sa),
                2.0 * a * ((a - 1.0) - (a + 1.0) * cw),
                a * ((a + 1.0) - (a - 1.0) * cw - 2.0 * sa),
                (a + 1.0) + (a - 1.0) * cw + 2.0 * sa,
                -2.0 * ((a - 1.0) + (a + 1.0) * cw),
                (a + 1.0) + (a - 1.0) * cw - 2.0 * sa,
            )
        }
        FilterType::HighShelf => {
            let sa = a.sqrt() * alpha;
            (
                a * ((a + 1.0) + (a - 1.0) * cw + 2.0 * sa),
                -2.0 * a * ((a - 1.0) + (a + 1.0) * cw),
                a * ((a + 1.0) + (a - 1.0) * cw - 2.0 * sa),
                (a + 1.0) - (a - 1.0) * cw + 2.0 * sa,
                2.0 * ((a - 1.0) - (a + 1.0) * cw),
                (a + 1.0) - (a - 1.0) * cw - 2.0 * sa,
            )
        }
        FilterType::LowPass => (
            (1.0 - cw) * 0.5,
            1.0 - cw,
            (1.0 - cw) * 0.5,
            1.0 + alpha,
            -2.0 * cw,
            1.0 - alpha,
        ),
        FilterType::HighPass => (
            (1.0 + cw) * 0.5,
            -(1.0 + cw),
            (1.0 + cw) * 0.5,
            1.0 + alpha,
            -2.0 * cw,
            1.0 - alpha,
        ),
        FilterType::BandPass => (alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cw, 1.0 - alpha),
        FilterType::Notch => (1.0, -2.0 * cw, 1.0, 1.0 + alpha, -2.0 * cw, 1.0 - alpha),
        FilterType::AllPass => (
            1.0 - alpha,
            -2.0 * cw,
            1.0 + alpha,
            1.0 + alpha,
            -2.0 * cw,
            1.0 - alpha,
        ),
    };

    if !a0.is_finite() || a0.abs() < 1e-12 {
        return Coeffs::IDENTITY;
    }
    let inv = 1.0 / a0;
    let c = Coeffs {
        b0: b0 * inv,
        b1: b1 * inv,
        b2: b2 * inv,
        a1: a1 * inv,
        a2: a2 * inv,
    };
    if c.is_stable() {
        c
    } else {
        Coeffs::IDENTITY
    }
}

/// A single direct-form-I biquad section with persistent state.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    /// Current coefficients.
    pub coeffs: Coeffs,
    x1: f32,
    x2: f32,
    y1: f32,
    y2: f32,
}

impl Default for Biquad {
    fn default() -> Self {
        Self {
            coeffs: Coeffs::IDENTITY,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }
}

impl Biquad {
    /// Builds a section from coefficients, state zeroed.
    pub fn new(coeffs: Coeffs) -> Self {
        Self {
            coeffs,
            ..Default::default()
        }
    }

    /// Swaps in new coefficients, keeping the state (click-free retunes).
    pub fn set_coeffs(&mut self, coeffs: Coeffs) {
        self.coeffs = coeffs;
    }

    /// Designs in place.
    pub fn design(&mut self, kind: FilterType, freq: f32, q: f32, gain_db: f32, sample_rate: f32) {
        self.coeffs = design(kind, freq, q, gain_db, sample_rate);
    }

    /// Clears the delay line.
    pub fn reset(&mut self) {
        self.x1 = 0.0;
        self.x2 = 0.0;
        self.y1 = 0.0;
        self.y2 = 0.0;
    }

    /// One sample through the section.
    #[inline]
    pub fn process(&mut self, x: f32) -> f32 {
        let c = self.coeffs;
        let y = c.b0 * x + c.b1 * self.x1 + c.b2 * self.x2 - c.a1 * self.y1 - c.a2 * self.y2;
        if !y.is_finite() {
            self.reset();
            return 0.0;
        }
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn db_of(kind: FilterType, freq: f32, q: f32, gain: f32, at: f32) -> f32 {
        design(kind, freq, q, gain, 48_000.0).magnitude_db_at(at, 48_000.0)
    }

    #[test]
    fn peaking_is_unity_at_zero_gain() {
        let c = design(FilterType::Peaking, 1_000.0, 1.0, 0.0, 48_000.0);
        // A zero-gain bell is numerator == denominator, i.e. exactly 1.
        assert!((c.b0 - 1.0).abs() < 1e-6);
        assert!((c.b1 - c.a1).abs() < 1e-9, "b1 {} a1 {}", c.b1, c.a1);
        assert!((c.b2 - c.a2).abs() < 1e-9, "b2 {} a2 {}", c.b2, c.a2);
        for f in [20.0, 100.0, 1_000.0, 10_000.0, 20_000.0] {
            assert!(c.magnitude_db_at(f, 48_000.0).abs() < 1e-5, "{f} Hz");
        }
    }

    #[test]
    fn shelves_are_unity_at_zero_gain() {
        for k in [FilterType::LowShelf, FilterType::HighShelf] {
            let c = design(k, 500.0, 0.707, 0.0, 48_000.0);
            for f in [30.0, 100.0, 1_000.0, 10_000.0] {
                assert!(c.magnitude_db_at(f, 48_000.0).abs() < 1e-4, "{k:?} {f}");
            }
        }
    }

    #[test]
    fn peaking_hits_nominal_gain_at_centre() {
        for g in [-18.0, -6.0, 6.0, 12.0, 24.0] {
            let got = db_of(FilterType::Peaking, 1_000.0, 1.0, g, 1_000.0);
            assert!((got - g).abs() < 0.05, "gain {g} gave {got}");
        }
    }

    #[test]
    fn lowpass_rolls_off_above_corner() {
        let at_corner = db_of(FilterType::LowPass, 500.0, 0.707, 0.0, 500.0);
        assert!((at_corner + 3.0).abs() < 0.5, "corner {at_corner}");
        let far = db_of(FilterType::LowPass, 500.0, 0.707, 0.0, 5_000.0);
        assert!(far < -35.0, "5 kHz got {far}");
    }

    #[test]
    fn highpass_rolls_off_below_corner() {
        let far = db_of(FilterType::HighPass, 2_000.0, 0.707, 0.0, 100.0);
        assert!(far < -40.0, "100 Hz got {far}");
    }

    #[test]
    fn all_designs_are_stable_at_extremes() {
        for k in FilterType::ALL {
            for &f in &[1.0, 20.0, 1_000.0, 20_000.0, 30_000.0] {
                for &q in &[0.05, 0.1, 0.707, 18.0, 40.0] {
                    for &g in &[-60.0, -24.0, 0.0, 24.0, 60.0] {
                        let c = design(k, f, q, g, 48_000.0);
                        assert!(c.is_stable(), "{k:?} f={f} q={q} g={g}");
                    }
                }
            }
        }
    }

    #[test]
    fn impulse_response_decays_at_max_q() {
        let mut b = Biquad::new(design(FilterType::LowPass, 800.0, 18.0, 0.0, 48_000.0));
        let mut peak = 0.0f32;
        for i in 0..48_000 {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let y = b.process(x);
            assert!(y.is_finite());
            peak = peak.max(y.abs());
        }
        assert!(peak < 1e3, "peak {peak}");
        assert!(b.process(0.0).abs() < 1e-3, "still ringing");
    }

    #[test]
    fn magnitude_matches_measured_sine() {
        let mut b = Biquad::new(design(FilterType::Peaking, 1_000.0, 1.0, 12.0, 48_000.0));
        let sr = 48_000.0f32;
        let freq = 1_000.0f32;
        let inc = 2.0 * PI * freq / sr;
        let mut phase = 0.0f32;
        let (mut in_sq, mut out_sq, mut n) = (0.0f64, 0.0f64, 0usize);
        for i in 0..40_000 {
            let x = phase.sin() * 0.5;
            phase += inc;
            if phase > 2.0 * PI {
                phase -= 2.0 * PI;
            }
            let y = b.process(x);
            if i >= 20_000 {
                in_sq += (x as f64) * (x as f64);
                out_sq += (y as f64) * (y as f64);
                n += 1;
            }
        }
        let gain = (10.0 * (out_sq / in_sq).log10()) as f32;
        let predicted =
            design(FilterType::Peaking, 1_000.0, 1.0, 12.0, sr).magnitude_db_at(freq, sr);
        assert!(
            (gain - predicted).abs() < 0.1,
            "measured {gain} vs {predicted}"
        );
        assert!(n > 0);
    }

    #[test]
    fn filter_type_roundtrip() {
        for (i, k) in FilterType::ALL.iter().enumerate() {
            assert_eq!(FilterType::from_index(i as u32), *k);
            assert_eq!(k.index(), i as u32);
            assert!(!k.label().is_empty());
        }
        assert_eq!(FilterType::from_index(99), FilterType::AllPass);
    }
}
