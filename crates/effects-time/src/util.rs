//! Small allocation-free DSP helpers shared by the time-domain effects.
//!
//! Everything here is plain arithmetic on preallocated storage: no locking, no
//! allocation, no panics. Buffers are created once in `prepare` and only ever
//! written afterwards.

/// One-pole low-pass, used for the delay's feedback damping.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePoleLp {
    z: f32,
    a: f32,
}

impl OnePoleLp {
    /// Sets the corner frequency. `a` is the pole coefficient in `0..1`.
    pub fn set_cutoff(&mut self, hz: f32, sample_rate: f32) {
        let sr = if sample_rate > 1.0 {
            sample_rate
        } else {
            48_000.0
        };
        let fc = hz.clamp(1.0, sr * 0.49);
        self.a = (-2.0 * core::f32::consts::PI * fc / sr)
            .exp()
            .clamp(0.0, 0.999_99);
    }

    /// Runs one sample through the filter.
    pub fn process(&mut self, x: f32) -> f32 {
        self.z = x + self.a * (self.z - x);
        self.z
    }

    /// Clears the filter state.
    pub fn reset(&mut self) {
        self.z = 0.0;
    }
}

/// One-pole high-pass built as `input - lowpass(input)`.
#[derive(Clone, Copy, Debug, Default)]
pub struct OnePoleHp {
    lp: OnePoleLp,
}

impl OnePoleHp {
    /// Sets the corner frequency.
    pub fn set_cutoff(&mut self, hz: f32, sample_rate: f32) {
        self.lp.set_cutoff(hz, sample_rate);
    }

    /// Runs one sample through the filter.
    pub fn process(&mut self, x: f32) -> f32 {
        x - self.lp.process(x)
    }

    /// Clears the filter state.
    pub fn reset(&mut self) {
        self.lp.reset();
    }
}

/// Circular delay line with linear-interpolated fractional reads.
#[derive(Clone, Debug)]
pub struct DelayLine {
    buf: Vec<f32>,
    w: usize,
}

impl DelayLine {
    /// Allocates a line of `n` samples. Only called from `prepare`.
    pub fn new(n: usize) -> Self {
        Self {
            buf: vec![0.0; n.max(8)],
            w: 0,
        }
    }

    /// Capacity in samples.
    pub fn len(&self) -> usize {
        self.buf.len()
    }

    /// Zeroes the contents and rewinds the write head.
    pub fn clear(&mut self) {
        self.buf.fill(0.0);
        self.w = 0;
    }

    /// Pushes one sample.
    pub fn write(&mut self, x: f32) {
        self.buf[self.w] = if x.is_finite() { x } else { 0.0 };
        self.w += 1;
        if self.w >= self.buf.len() {
            self.w = 0;
        }
    }

    /// Reads `d` samples behind the write head, linearly interpolated.
    ///
    /// `d` is clamped into `1..len-1` so the read can never alias the write head
    /// or run off the end.
    pub fn read(&self, d: f32) -> f32 {
        let n = self.buf.len();
        let max_d = (n - 2) as f32;
        let d = if d.is_finite() {
            d.clamp(1.0, max_d)
        } else {
            1.0
        };
        let i = d as usize;
        let frac = d - i as f32;
        let a = (self.w + n - i) % n;
        let b = (self.w + n - i - 1) % n;
        self.buf[a] * (1.0 - frac) + self.buf[b] * frac
    }

    /// Index of the most recently written sample.
    pub fn write_index(&self) -> usize {
        let n = self.buf.len();
        (self.w + n - 1) % n
    }

    /// Raw slice access, for effects that index the ring themselves.
    pub fn as_slice(&self) -> &[f32] {
        &self.buf
    }
}

/// Xorshift32 PRNG — deterministic, allocation-free, good enough for grain
/// scatter and reverse decisions.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u32,
}

impl Rng {
    /// Seeds the generator; a zero seed is remapped so the state never sticks.
    pub fn new(seed: u32) -> Self {
        Self {
            state: if seed == 0 { 0x9E37_79B9 } else { seed },
        }
    }

    /// Next raw 32-bit value.
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Uniform in `0..1`.
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u32() >> 8) as f32 * (1.0 / 16_777_216.0)
    }

    /// Uniform in `-1..1`.
    pub fn next_bipolar(&mut self) -> f32 {
        self.next_f32() * 2.0 - 1.0
    }
}

/// Linear interpolation between two samples.
pub fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

/// A raised-cosine window over `0..1`, evaluated without a lookup table.
pub fn hann(t: f32) -> f32 {
    let s = (core::f32::consts::PI * t.clamp(0.0, 1.0)).sin();
    s * s
}

/// Folds a float index into `0..len` with wrap-around.
pub fn wrap_index(pos: f32, len: usize) -> usize {
    let n = len as f32;
    if !pos.is_finite() || n < 1.0 {
        return 0;
    }
    let mut m = pos % n;
    if m < 0.0 {
        m += n;
    }
    (m as usize).min(len - 1)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn delay_line_delays_by_asked_amount() {
        let mut line = DelayLine::new(64);
        line.write(1.0);
        for _ in 0..10 {
            line.write(0.0);
        }
        // 11 writes total: the impulse sits 11 samples back.
        assert!((line.read(11.0) - 1.0).abs() < 1e-6);
        assert!(line.read(10.0).abs() < 1e-6);
    }

    #[test]
    fn delay_line_survives_absurd_reads() {
        let mut line = DelayLine::new(16);
        line.write(0.5);
        assert!(line.read(f32::NAN).is_finite());
        assert!(line.read(-100.0).is_finite());
        assert!(line.read(1e9).is_finite());
    }

    #[test]
    fn rng_stays_in_range() {
        let mut r = Rng::new(7);
        for _ in 0..10_000 {
            let v = r.next_f32();
            assert!((0.0..1.0).contains(&v));
        }
    }

    #[test]
    fn hann_endpoints_are_zero() {
        assert!(hann(0.0).abs() < 1e-6);
        assert!(hann(1.0).abs() < 1e-6);
        assert!((hann(0.5) - 1.0).abs() < 1e-6);
    }
}
