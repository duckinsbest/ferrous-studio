//! Small allocation-free DSP helpers shared by the four devices.

/// Full turn in radians.
pub(crate) const TAU: f32 = std::f32::consts::TAU;

/// Deterministic 32-bit linear congruential generator.
///
/// Cheap enough to run once per sample, and never allocates.
#[derive(Clone, Copy)]
pub(crate) struct Rng {
    state: u32,
}

impl Rng {
    /// Seeds the generator. A zero seed is forced to one.
    pub(crate) fn new(seed: u32) -> Self {
        Self { state: seed | 1 }
    }

    /// Next raw 32-bit value.
    pub(crate) fn next_u32(&mut self) -> u32 {
        self.state = self
            .state
            .wrapping_mul(1_664_525)
            .wrapping_add(1_013_904_223);
        self.state
    }

    /// Next value in `0.0..1.0`.
    pub(crate) fn unipolar(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// Next value in `-1.0..1.0`.
    pub(crate) fn bipolar(&mut self) -> f32 {
        self.unipolar() * 2.0 - 1.0
    }
}

/// One-pole coefficient for an exponential decay that reaches `1/e` after
/// `seconds`.
pub(crate) fn decay_coeff(seconds: f32, sample_rate: f32) -> f32 {
    let s = seconds.max(1.0e-4);
    (-1.0 / (s * sample_rate.max(1.0))).exp()
}

/// Equal-power pan gains for a `-1..1` position.
pub(crate) fn pan_gains(pan: f32) -> (f32, f32) {
    let angle = (pan.clamp(-1.0, 1.0) + 1.0) * 0.25 * std::f32::consts::PI;
    (angle.cos(), angle.sin())
}

/// State-variable low-pass / band-pass filter.
#[derive(Clone, Copy, Default)]
pub(crate) struct Svf {
    /// Low-pass state.
    pub(crate) low: f32,
    /// Band-pass state.
    pub(crate) band: f32,
}

impl Svf {
    /// Clears both integrators.
    pub(crate) fn reset(&mut self) {
        self.low = 0.0;
        self.band = 0.0;
    }

    /// Precomputes the frequency coefficient for a cutoff in Hz.
    pub(crate) fn coefficient(cutoff_hz: f32, sample_rate: f32) -> f32 {
        let norm = (cutoff_hz / sample_rate.max(1.0)).clamp(0.0, 0.45);
        (2.0 * (std::f32::consts::PI * norm).sin()).clamp(0.0, 0.95)
    }

    /// Advances the filter and returns the low-pass output.
    pub(crate) fn process(&mut self, input: f32, f: f32, q: f32) -> f32 {
        let high = input - self.low - q * self.band;
        self.band += f * high;
        self.low += f * self.band;
        if !self.low.is_finite() || !self.band.is_finite() {
            self.reset();
            return 0.0;
        }
        self.low
    }
}

/// Encodes a parameter block with a four-byte magic header.
pub(crate) fn encode_params(magic: &[u8; 4], params: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(4 + params.len() * 4);
    out.extend_from_slice(magic);
    for p in params {
        out.extend_from_slice(&p.to_le_bytes());
    }
    out
}

/// Decodes a parameter block produced by [`encode_params`].
///
/// Returns `false` when the header or length does not match, leaving the
/// destination untouched.
pub(crate) fn decode_params(magic: &[u8; 4], params: &mut [f32], data: &[u8]) -> bool {
    if data.len() != 4 + params.len() * 4 || &data[0..4] != magic {
        return false;
    }
    for (i, slot) in params.iter_mut().enumerate() {
        let at = 4 + i * 4;
        let mut raw = [0u8; 4];
        raw.copy_from_slice(&data[at..at + 4]);
        *slot = f32::from_le_bytes(raw);
    }
    true
}

/// Soft saturation that keeps the output finite and inside `-1..1`.
pub(crate) fn soft_clip(x: f32) -> f32 {
    if x.is_finite() {
        (x * 0.7).tanh()
    } else {
        0.0
    }
}
