//! Allocation-free DSP primitives shared by the space effects.
//!
//! Everything here is `pub(crate)`: the public surface of the crate is the five
//! plugins plus [`crate::register_all`]. All buffers are sized once in
//! `prepare`; the per-sample methods never allocate, lock or panic.

use fs_plugin_api::ParamInfo;
use std::f32::consts::PI;

/// Converts decibels to a linear amplitude factor.
pub(crate) fn db_to_lin(db: f32) -> f32 {
    10.0f32.powf(db * 0.05)
}

/// Builds a [`ParamInfo`] from borrowed strings.
pub(crate) fn param(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
    flags: u32,
    steps: u32,
) -> ParamInfo {
    ParamInfo {
        id,
        name: name.to_string(),
        unit: unit.to_string(),
        min,
        max,
        default,
        flags,
        steps,
    }
}

/// Fixed-capacity ring buffer with integer and fractional reads.
pub(crate) struct DelayLine {
    buf: Vec<f32>,
    pos: usize,
}

impl DelayLine {
    /// Empty line; call [`DelayLine::allocate`] before use.
    pub(crate) fn new() -> Self {
        Self {
            buf: Vec::new(),
            pos: 0,
        }
    }

    /// Resizes and clears the line.
    pub(crate) fn allocate(&mut self, len: usize) {
        self.buf.clear();
        self.buf.resize(len.max(2), 0.0);
        self.pos = 0;
    }

    /// Number of samples the line can hold.
    pub(crate) fn len(&self) -> usize {
        self.buf.len()
    }

    /// Clears the contents without changing the capacity.
    pub(crate) fn clear(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    /// Pushes one sample.
    pub(crate) fn write(&mut self, x: f32) {
        let n = self.buf.len();
        if n == 0 {
            return;
        }
        self.buf[self.pos] = x;
        self.pos += 1;
        if self.pos >= n {
            self.pos = 0;
        }
    }

    /// Reads the sample `delay` frames back. `delay` is clamped to `1..=len-1`.
    pub(crate) fn read(&self, delay: usize) -> f32 {
        let n = self.buf.len();
        if n < 2 {
            return 0.0;
        }
        let d = delay.clamp(1, n - 1);
        self.buf[(self.pos + n - d) % n]
    }

    /// Reads with linear interpolation between neighbouring taps.
    pub(crate) fn read_frac(&self, delay: f32) -> f32 {
        let n = self.buf.len();
        if n < 3 {
            return 0.0;
        }
        let d = delay.clamp(1.0, (n - 2) as f32);
        let base = d.floor();
        let frac = d - base;
        let i0 = (self.pos + n - base as usize) % n;
        let i1 = if i0 == 0 { n - 1 } else { i0 - 1 };
        self.buf[i0] * (1.0 - frac) + self.buf[i1] * frac
    }
}

/// One-pole low/high-pass section with independent state per instance.
pub(crate) struct OnePole {
    z: f32,
    a: f32,
}

impl OnePole {
    /// Zeroed state, unity cutoff coefficient.
    pub(crate) fn new() -> Self {
        Self { z: 0.0, a: 0.0 }
    }

    /// Sets the corner frequency in Hz for the current sample rate.
    pub(crate) fn set_cutoff(&mut self, hz: f32, sample_rate: f32) {
        let f = hz.clamp(1.0, sample_rate * 0.49);
        self.a = (-2.0 * PI * f / sample_rate).exp();
    }

    /// Low-pass output for one sample.
    pub(crate) fn lp(&mut self, x: f32) -> f32 {
        self.z = x + self.a * (self.z - x);
        self.z
    }

    /// High-pass output for one sample.
    pub(crate) fn hp(&mut self, x: f32) -> f32 {
        x - self.lp(x)
    }

    /// Clears the filter memory.
    pub(crate) fn clear(&mut self) {
        self.z = 0.0;
    }
}

/// Schroeder comb with a one-pole damping filter in the feedback path.
pub(crate) struct Comb {
    buf: Vec<f32>,
    pos: usize,
    store: f32,
}

impl Comb {
    /// Empty comb; call [`Comb::allocate`] before use.
    pub(crate) fn new() -> Self {
        Self {
            buf: Vec::new(),
            pos: 0,
            store: 0.0,
        }
    }

    /// Resizes and clears the comb.
    pub(crate) fn allocate(&mut self, len: usize) {
        self.buf.clear();
        self.buf.resize(len.max(2), 0.0);
        self.pos = 0;
        self.store = 0.0;
    }

    /// Clears the contents without changing the capacity.
    pub(crate) fn clear(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.store = 0.0;
    }

    /// Processes one sample through the comb.
    pub(crate) fn process(&mut self, x: f32, delay: usize, feedback: f32, damp: f32) -> f32 {
        let n = self.buf.len();
        if n < 2 {
            return 0.0;
        }
        let d = delay.clamp(1, n - 1);
        let idx = (self.pos + n - d) % n;
        let out = self.buf[idx];
        self.store = out * (1.0 - damp) + self.store * damp;
        self.buf[self.pos] = x + self.store * feedback;
        self.pos += 1;
        if self.pos >= n {
            self.pos = 0;
        }
        out
    }
}

/// Schroeder all-pass used for diffusion.
pub(crate) struct Allpass {
    buf: Vec<f32>,
    pos: usize,
    g: f32,
}

impl Allpass {
    /// Empty all-pass; call [`Allpass::allocate`] before use.
    pub(crate) fn new() -> Self {
        Self {
            buf: Vec::new(),
            pos: 0,
            g: 0.5,
        }
    }

    /// Resizes and clears the all-pass.
    pub(crate) fn allocate(&mut self, len: usize) {
        self.buf.clear();
        self.buf.resize(len.max(2), 0.0);
        self.pos = 0;
    }

    /// Sets the feedback coefficient.
    pub(crate) fn set_feedback(&mut self, g: f32) {
        self.g = g.clamp(0.0, 0.95);
    }

    /// Clears the contents without changing the capacity.
    pub(crate) fn clear(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
    }

    /// Processes one sample through the all-pass.
    pub(crate) fn process(&mut self, x: f32) -> f32 {
        let n = self.buf.len();
        if n < 2 {
            return x;
        }
        let delayed = self.buf[self.pos];
        let out = -x + delayed;
        self.buf[self.pos] = x + delayed * self.g;
        self.pos += 1;
        if self.pos >= n {
            self.pos = 0;
        }
        out
    }
}
