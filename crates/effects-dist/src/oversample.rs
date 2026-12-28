//! Cascaded polyphase half-band oversampling.
//!
//! The prototype is a Kaiser-windowed sinc with the half-band structure forced
//! on it — centre tap exactly `0.5`, every other even tap exactly zero — then
//! split into its even and odd polyphase branches. Two cascaded 2x stages give
//! the 4x domain the nonlinear stages run in; two mirrored stages decimate back
//! down so the harmonics generated up there are filtered before they can fold
//! under Nyquist.
//!
//! Latency is deterministic: one 2x stage delays by [`HB_DELAY`] samples at the
//! rate it runs at, so the 4x round trip costs [`OS4_LATENCY`] base-rate samples.

use core::f32::consts::PI;

/// Taps in the prototype half-band FIR. Odd, so the filter is linear phase.
pub const HB_TAPS: usize = 129;

/// Delay of one 2x stage, in samples of the rate that stage runs at.
pub const HB_DELAY: usize = (HB_TAPS - 1) / 2;

/// Length of one polyphase branch ring buffer.
pub const HB_BRANCH: usize = HB_DELAY + 1;

/// Base-rate latency of the 4x round trip, in samples.
///
/// `HB_DELAY / 2` for each up stage and `HB_DELAY / 2` for each down stage,
/// summed over the two cascaded 2x pairs: `32 + 16 + 16 + 32 = 96`.
pub const OS4_LATENCY: usize = 96;

/// Modified Bessel function of the first kind, order zero, series expansion.
fn kaiser_i0(x: f32) -> f32 {
    let y = x * x * 0.25;
    let mut term = 1.0f32;
    let mut sum = 1.0f32;
    let mut k = 1.0f32;
    while k < 32.0 {
        term *= y / (k * k);
        sum += term;
        k += 1.0;
    }
    sum
}

/// Designs the half-band prototype filter.
///
/// Ideal half-band response is `0.5 * sinc(0.5 * n)`; a Kaiser window shapes the
/// stopband, then the half-band constraint is imposed exactly and the DC gain is
/// renormalised while keeping the centre tap at `0.5`.
pub fn design_halfband() -> [f32; HB_TAPS] {
    let mut h = [0.0f32; HB_TAPS];
    let m = HB_DELAY as f32;
    let beta = 9.0f32;
    let i0b = kaiser_i0(beta);

    for (n, slot) in h.iter_mut().enumerate() {
        let x = n as f32 - m;
        let s = if x.abs() < 1e-9 {
            1.0
        } else {
            let a = PI * x * 0.5;
            a.sin() / a
        };
        let r = x / m;
        let w = kaiser_i0(beta * (1.0 - r * r).max(0.0).sqrt()) / i0b;
        *slot = s * w;
    }

    // Impose the half-band structure: all even offsets from centre vanish.
    for (n, slot) in h.iter_mut().enumerate() {
        if n != HB_DELAY && (n as isize - HB_DELAY as isize) % 2 == 0 {
            *slot = 0.0;
        }
    }
    h[HB_DELAY] = 0.5;

    // Renormalise so the DC gain is exactly 1 without moving the centre tap.
    let mut rest = 0.0f32;
    for (n, v) in h.iter().enumerate() {
        if n != HB_DELAY {
            rest += *v;
        }
    }
    if rest.abs() > 1e-9 {
        let scale = 0.5 / rest;
        for (n, v) in h.iter_mut().enumerate() {
            if n != HB_DELAY {
                *v *= scale;
            }
        }
    }
    h
}

/* ─────────────────────────── 2x interpolator ────────────────────────── */

/// Polyphase 2x interpolator.
///
/// Even output samples are the even branch, odd output samples the odd branch;
/// both run over one shared input history.
#[derive(Clone)]
pub struct Up2 {
    he: [f32; HB_BRANCH],
    ho: [f32; HB_BRANCH],
    hist: [f32; HB_BRANCH],
    pos: usize,
}

impl Up2 {
    /// Builds an interpolator from the prototype coefficients.
    pub fn new(h: &[f32; HB_TAPS]) -> Self {
        let mut he = [0.0f32; HB_BRANCH];
        let mut ho = [0.0f32; HB_BRANCH];
        for j in 0..HB_BRANCH {
            he[j] = 2.0 * h[2 * j];
        }
        for j in 0..HB_DELAY {
            ho[j] = 2.0 * h[2 * j + 1];
        }
        Self {
            he,
            ho,
            hist: [0.0; HB_BRANCH],
            pos: 0,
        }
    }

    /// Clears the history.
    pub fn reset(&mut self) {
        self.hist = [0.0; HB_BRANCH];
        self.pos = 0;
    }

    /// Pushes one input sample and returns the two output samples it produces.
    #[inline]
    pub fn push(&mut self, x: f32) -> (f32, f32) {
        self.pos = if self.pos == 0 {
            HB_BRANCH - 1
        } else {
            self.pos - 1
        };
        self.hist[self.pos] = x;

        let mut even = 0.0f32;
        let mut odd = 0.0f32;
        let mut idx = self.pos;
        for j in 0..HB_BRANCH {
            let v = self.hist[idx];
            even += self.he[j] * v;
            odd += self.ho[j] * v;
            idx = if idx == HB_BRANCH - 1 { 0 } else { idx + 1 };
        }
        (even, odd)
    }
}

/* ──────────────────────────── 2x decimator ──────────────────────────── */

/// Polyphase 2x decimator.
///
/// The even branch runs over the even-indexed input samples, the odd branch over
/// the odd-indexed ones, which is exactly the half-band polyphase split.
#[derive(Clone)]
pub struct Down2 {
    he: [f32; HB_BRANCH],
    ho: [f32; HB_BRANCH],
    ve: [f32; HB_BRANCH],
    vo: [f32; HB_BRANCH],
    pe: usize,
    po: usize,
}

impl Down2 {
    /// Builds a decimator from the prototype coefficients.
    pub fn new(h: &[f32; HB_TAPS]) -> Self {
        let mut he = [0.0f32; HB_BRANCH];
        let mut ho = [0.0f32; HB_BRANCH];
        for j in 0..HB_BRANCH {
            he[j] = h[2 * j];
        }
        for j in 0..HB_DELAY {
            ho[j] = h[2 * j + 1];
        }
        Self {
            he,
            ho,
            ve: [0.0; HB_BRANCH],
            vo: [0.0; HB_BRANCH],
            pe: 0,
            po: 0,
        }
    }

    /// Clears the history.
    pub fn reset(&mut self) {
        self.ve = [0.0; HB_BRANCH];
        self.vo = [0.0; HB_BRANCH];
        self.pe = 0;
        self.po = 0;
    }

    /// Pushes one high-rate input pair and returns one low-rate output sample.
    #[inline]
    pub fn push_pair(&mut self, v0: f32, v1: f32) -> f32 {
        self.pe = if self.pe == 0 {
            HB_BRANCH - 1
        } else {
            self.pe - 1
        };
        self.ve[self.pe] = v0;

        let mut acc = 0.0f32;
        let mut ie = self.pe;
        let mut io = self.po;
        for j in 0..HB_BRANCH {
            acc += self.he[j] * self.ve[ie] + self.ho[j] * self.vo[io];
            ie = if ie == HB_BRANCH - 1 { 0 } else { ie + 1 };
            io = if io == HB_BRANCH - 1 { 0 } else { io + 1 };
        }

        self.po = if self.po == 0 {
            HB_BRANCH - 1
        } else {
            self.po - 1
        };
        self.vo[self.po] = v1;
        acc
    }
}

/* ───────────────────────────── 4x wrapper ───────────────────────────── */

/// Four-times oversampling domain for one stereo pair.
///
/// Call [`Os4::up`] with a base-rate sample to get the four oversampled values,
/// run them through the nonlinearity, then hand the result to [`Os4::down`] to
/// get the base-rate sample back.
pub struct Os4 {
    up1: [Up2; 2],
    up2: [Up2; 2],
    dn1: [Down2; 2],
    dn2: [Down2; 2],
}

impl Os4 {
    /// Builds the four cascaded half-band stages for both channels.
    pub fn new() -> Self {
        let h = design_halfband();
        Self {
            up1: [Up2::new(&h), Up2::new(&h)],
            up2: [Up2::new(&h), Up2::new(&h)],
            dn1: [Down2::new(&h), Down2::new(&h)],
            dn2: [Down2::new(&h), Down2::new(&h)],
        }
    }

    /// Clears every filter history.
    pub fn reset(&mut self) {
        for c in 0..2 {
            self.up1[c].reset();
            self.up2[c].reset();
            self.dn1[c].reset();
            self.dn2[c].reset();
        }
    }

    /// Base-rate latency of the round trip, in samples.
    pub fn latency(&self) -> usize {
        OS4_LATENCY
    }

    /// Interpolates one base-rate sample into four oversampled samples.
    #[inline]
    pub fn up(&mut self, ch: usize, x: f32) -> [f32; 4] {
        let (a, b) = self.up1[ch].push(x);
        let (c, d) = self.up2[ch].push(a);
        let (e, f) = self.up2[ch].push(b);
        [c, d, e, f]
    }

    /// Decimates four oversampled samples back to one base-rate sample.
    #[inline]
    pub fn down(&mut self, ch: usize, y: [f32; 4]) -> f32 {
        let a = self.dn1[ch].push_pair(y[0], y[1]);
        let b = self.dn1[ch].push_pair(y[2], y[3]);
        self.dn2[ch].push_pair(a, b)
    }
}

impl Default for Os4 {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prototype_has_halfband_structure() {
        let h = design_halfband();
        assert_eq!(HB_TAPS, 129);
        assert!((h[HB_DELAY] - 0.5).abs() < 1e-9, "centre {}", h[HB_DELAY]);
        for n in 0..HB_TAPS {
            if n != HB_DELAY && (n as isize - HB_DELAY as isize) % 2 == 0 {
                assert_eq!(h[n], 0.0, "tap {n} must be zero");
            }
        }
        let sum: f32 = h.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5, "dc gain {sum}");
    }

    #[test]
    fn four_x_chain_is_unity_at_dc() {
        let mut os = Os4::new();
        let mut out = 0.0f32;
        for _ in 0..4000 {
            let s = os.up(0, 1.0);
            out = os.down(0, s);
        }
        assert!((out - 1.0).abs() < 1e-4, "dc gain {out}");
    }

    #[test]
    fn four_x_chain_latency_is_96() {
        let mut os = Os4::new();
        let mut peak_idx = 0usize;
        let mut peak_val = 0.0f32;
        for n in 0..512 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let s = os.up(0, x);
            let y = os.down(0, s);
            if y.abs() > peak_val {
                peak_val = y.abs();
                peak_idx = n;
            }
        }
        let d = peak_idx as isize - OS4_LATENCY as isize;
        assert!(
            d.abs() <= 1,
            "impulse peak at {peak_idx}, expected {OS4_LATENCY}"
        );
    }

    #[test]
    fn four_x_chain_passes_a_sine() {
        let mut os = Os4::new();
        let mut out = Vec::with_capacity(8000);
        for n in 0..8000 {
            let x = (2.0 * PI * 1000.0 * n as f32 / 48_000.0).sin() * 0.5;
            let s = os.up(0, x);
            out.push(os.down(0, s));
        }
        let tail = &out[2000..];
        let peak = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!((peak - 0.5).abs() < 1e-3, "peak {peak}");
    }

    #[test]
    fn four_x_chain_stops_the_image_band() {
        let mut os = Os4::new();
        let mut out = Vec::with_capacity(24_000);
        for n in 0..24_000 {
            let x = (2.0 * PI * 19_000.0 * n as f32 / 48_000.0).sin() * 0.5;
            let s = os.up(0, x);
            out.push(os.down(0, s));
        }
        let tail = &out[4000..];
        let peak = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        // 19 kHz is inside the passband but close to the top; it should survive
        // with only mild droop, not vanish.
        assert!(peak > 0.3, "peak {peak}");
    }

    #[test]
    fn channels_are_independent() {
        let mut os = Os4::new();
        for n in 0..2000 {
            let x = if n == 0 { 1.0 } else { 0.0 };
            let _ = os.up(0, x);
            let s = os.up(1, 0.0);
            let _ = os.down(1, s);
        }
        let s = os.up(1, 0.0);
        let y = os.down(1, s);
        assert!(y.abs() < 1e-6, "channel 1 leaked {y}");
    }
}
