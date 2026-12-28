//! State-variable filter (Zavalishin TPT topology) — stable at high resonance.

use fs_model::FilterKind;

/// Topology-preserving-transform state-variable filter.
///
/// The TPT/Zavalishin form is used because the Chamberlin form blows up when
/// `cutoff` approaches Nyquist at high resonance. Coefficients are cached so
/// the `tan()` is only evaluated when the cutoff actually changes.
#[derive(Debug, Clone)]
pub struct Svf {
    sr: f32,
    kind: FilterKind,
    cutoff_hz: f32,
    resonance: f32,
    // TPT coefficients
    g: f32,
    k: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    ic1: f32,
    ic2: f32,
}

impl Svf {
    /// Creates a filter with a wide-open low-pass at the given sample rate.
    pub fn new(sr: f32) -> Self {
        let mut f = Self {
            sr: if sr > 0.0 { sr } else { 44_100.0 },
            kind: FilterKind::LowPass,
            cutoff_hz: 8_000.0,
            resonance: 0.0,
            g: 0.0,
            k: 2.0,
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            ic1: 0.0,
            ic2: 0.0,
        };
        f.update();
        f
    }

    /// Sets filter kind, cutoff in Hz and resonance in `0..1`.
    pub fn set(&mut self, kind: FilterKind, cutoff_hz: f32, resonance: f32) {
        let nyq = self.sr * 0.45;
        let hz = if cutoff_hz.is_finite() {
            cutoff_hz.clamp(10.0, nyq)
        } else {
            nyq
        };
        let res = resonance.clamp(0.0, 1.0);
        if kind != self.kind
            || (hz - self.cutoff_hz).abs() > 0.01
            || (res - self.resonance).abs() > 1e-4
        {
            self.kind = kind;
            self.cutoff_hz = hz;
            self.resonance = res;
            self.update();
        }
    }

    /// Sets the cutoff directly in Hz, keeping the current kind and resonance.
    pub fn set_cutoff_hz(&mut self, cutoff_hz: f32) {
        let kind = self.kind;
        let res = self.resonance;
        self.set(kind, cutoff_hz, res);
    }

    fn update(&mut self) {
        let wd = core::f32::consts::PI * self.cutoff_hz / self.sr;
        self.g = wd.tan();
        // resonance 0 -> k=2 (no peak), 1 -> k~0.05 (strong peak, still stable)
        self.k = 2.0 - 1.95 * self.resonance;
        let denom = 1.0 + self.g * (self.g + self.k);
        self.a1 = 1.0 / denom;
        self.a2 = self.g * self.a1;
        self.a3 = self.g * self.a2;
    }

    /// Processes one sample.
    pub fn process(&mut self, x: f32) -> f32 {
        let x = if x.is_finite() { x } else { 0.0 };
        let v3 = x - self.ic2;
        let v1 = self.a1 * self.ic1 + self.a2 * v3;
        let v2 = self.ic2 + self.a2 * self.ic1 + self.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        if !self.ic1.is_finite() || !self.ic2.is_finite() {
            self.ic1 = 0.0;
            self.ic2 = 0.0;
            return 0.0;
        }
        let low = v2;
        let band = v1;
        let high = x - self.k * v1 - v2;
        let out = match self.kind {
            FilterKind::LowPass => low,
            FilterKind::HighPass => high,
            FilterKind::BandPass => band,
            FilterKind::Notch => low + high,
        };
        if out.is_finite() {
            out
        } else {
            self.reset();
            0.0
        }
    }

    /// Clears filter memory.
    pub fn reset(&mut self) {
        self.ic1 = 0.0;
        self.ic2 = 0.0;
    }
}
