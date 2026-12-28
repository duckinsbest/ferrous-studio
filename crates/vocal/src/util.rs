//! Shared DSP primitives for the vocal processors.
//!
//! Everything here is allocation-free once prepared: buffers are sized by the
//! owning processor in its constructor or in `prepare`, never in `process`.

use std::f32::consts::PI;

/// Second-order section coefficients in transposed direct form II.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BiquadCoeffs {
    /// Feed-forward coefficient for the current sample.
    pub b0: f32,
    /// Feed-forward coefficient for the previous sample.
    pub b1: f32,
    /// Feed-forward coefficient for the second previous sample.
    pub b2: f32,
    /// Feedback coefficient for the previous output.
    pub a1: f32,
    /// Feedback coefficient for the second previous output.
    pub a2: f32,
}

impl Default for BiquadCoeffs {
    fn default() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
        }
    }
}

impl BiquadCoeffs {
    fn normalise(b0: f32, b1: f32, b2: f32, a0: f32, a1: f32, a2: f32) -> Self {
        let inv = if a0.abs() > 1e-12 { 1.0 / a0 } else { 1.0 };
        Self {
            b0: b0 * inv,
            b1: b1 * inv,
            b2: b2 * inv,
            a1: a1 * inv,
            a2: a2 * inv,
        }
    }

    /// RBJ low-pass with the given cutoff and Q.
    pub fn lowpass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let (cos_w, sin_w) = sin_cos_omega(sample_rate, freq);
        let alpha = sin_w / (2.0 * q.max(0.05));
        Self::normalise(
            (1.0 - cos_w) * 0.5,
            1.0 - cos_w,
            (1.0 - cos_w) * 0.5,
            1.0 + alpha,
            -2.0 * cos_w,
            1.0 - alpha,
        )
    }

    /// RBJ high-pass with the given cutoff and Q.
    pub fn highpass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let (cos_w, sin_w) = sin_cos_omega(sample_rate, freq);
        let alpha = sin_w / (2.0 * q.max(0.05));
        Self::normalise(
            (1.0 + cos_w) * 0.5,
            -(1.0 + cos_w),
            (1.0 + cos_w) * 0.5,
            1.0 + alpha,
            -2.0 * cos_w,
            1.0 - alpha,
        )
    }

    /// RBJ band-pass with unity peak gain.
    pub fn bandpass(sample_rate: f32, freq: f32, q: f32) -> Self {
        let (cos_w, sin_w) = sin_cos_omega(sample_rate, freq);
        let alpha = sin_w / (2.0 * q.max(0.05));
        Self::normalise(alpha, 0.0, -alpha, 1.0 + alpha, -2.0 * cos_w, 1.0 - alpha)
    }

    /// RBJ peaking EQ with `gain_db` at the centre frequency.
    pub fn peaking(sample_rate: f32, freq: f32, q: f32, gain_db: f32) -> Self {
        let (cos_w, sin_w) = sin_cos_omega(sample_rate, freq);
        let a = 10f32.powf(gain_db / 40.0);
        let alpha = sin_w / (2.0 * q.max(0.05));
        Self::normalise(
            1.0 + alpha * a,
            -2.0 * cos_w,
            1.0 - alpha * a,
            1.0 + alpha / a,
            -2.0 * cos_w,
            1.0 - alpha / a,
        )
    }
}

fn sin_cos_omega(sample_rate: f32, freq: f32) -> (f32, f32) {
    let sr = if sample_rate.is_finite() && sample_rate > 1.0 {
        sample_rate
    } else {
        48_000.0
    };
    let nyquist = (sr * 0.49).max(1.0);
    let mut f = if freq.is_finite() { freq } else { 1_000.0 };
    f = f.max(1.0).min(nyquist);
    let w = 2.0 * PI * f / sr;
    (w.cos(), w.sin())
}

/// Two-pole state for [`BiquadCoeffs`].
#[derive(Clone, Copy, Debug, Default)]
pub struct BiquadState {
    z1: f32,
    z2: f32,
}

impl BiquadState {
    /// Runs one sample through the section.
    pub fn process(&mut self, c: &BiquadCoeffs, x: f32) -> f32 {
        let y = c.b0 * x + self.z1;
        self.z1 = c.b1 * x - c.a1 * y + self.z2;
        self.z2 = c.b2 * x - c.a2 * y;
        y
    }

    /// Clears the history.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// One-pole envelope follower with separate attack and release.
#[derive(Clone, Copy, Debug)]
pub struct EnvFollower {
    value: f32,
    attack: f32,
    release: f32,
}

impl Default for EnvFollower {
    fn default() -> Self {
        Self {
            value: 0.0,
            attack: 0.01,
            release: 0.001,
        }
    }
}

impl EnvFollower {
    /// Recomputes the per-sample coefficients from millisecond times.
    pub fn set_times(&mut self, sample_rate: f32, attack_ms: f32, release_ms: f32) {
        let sr = if sample_rate.is_finite() && sample_rate > 1.0 {
            sample_rate
        } else {
            48_000.0
        };
        let a = attack_ms.max(0.01) * 0.001 * sr;
        let r = release_ms.max(0.01) * 0.001 * sr;
        self.attack = 1.0 - (-1.0 / a).exp();
        self.release = 1.0 - (-1.0 / r).exp();
    }

    /// Rectifies, smooths and returns the current envelope.
    pub fn process(&mut self, x: f32) -> f32 {
        let rect = x.abs();
        let coeff = if rect > self.value {
            self.attack
        } else {
            self.release
        };
        self.value += (rect - self.value) * coeff;
        if self.value > 1.0e6 {
            self.value = 1.0e6;
        }
        self.value
    }

    /// Clears the follower.
    pub fn reset(&mut self) {
        self.value = 0.0;
    }
}

/// Small xorshift generator used for unvoiced noise and breath.
#[derive(Clone, Copy, Debug)]
pub struct Rng {
    state: u32,
}

impl Rng {
    /// Seeds the generator; zero is remapped to one.
    pub fn new(seed: u32) -> Self {
        Self { state: seed | 1 }
    }

    /// Returns a value in `-1..1`.
    pub fn next_f32(&mut self) -> f32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        (x as f32 / u32::MAX as f32) * 2.0 - 1.0
    }
}

/// Fixed-capacity fractional delay line.
pub struct DelayLine {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
}

impl DelayLine {
    /// Allocates for delays up to `max_delay` samples.
    pub fn with_capacity(max_delay: usize) -> Self {
        let size = (max_delay + 2).next_power_of_two();
        Self {
            buf: vec![0.0; size],
            mask: size - 1,
            write: 0,
        }
    }

    /// Re-sizes for `max_delay` and clears the line.
    pub fn prepare(&mut self, max_delay: usize) {
        let size = (max_delay + 2).next_power_of_two();
        if self.buf.len() != size {
            self.buf = vec![0.0; size];
            self.mask = size - 1;
        }
        self.buf.fill(0.0);
        self.write = 0;
    }

    /// Writes `x` and reads the sample `delay` steps back.
    pub fn process(&mut self, x: f32, delay: usize) -> f32 {
        self.buf[self.write] = x;
        let d = delay.min(self.mask);
        let idx = (self.write + self.buf.len() - d) & self.mask;
        let y = self.buf[idx];
        self.write = (self.write + 1) & self.mask;
        y
    }

    /// Clears the line.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }
}

/// Granular pitch shifter with overlap-add and read-position resampling.
///
/// Grains are launched every `grain / overlap` samples and read the ring
/// buffer at `ratio` samples per output sample, which transposes pitch without
/// changing the output length. Latency is `4 * grain` samples, enough to read
/// the whole grain at the maximum ratio of four.
pub struct GrainShifter {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    window: Vec<f32>,
    ola: Vec<f32>,
    ola_mask: usize,
    ola_read: usize,
    grain: usize,
    hop: usize,
    overlap: usize,
    countdown: usize,
    ola_gain: f32,
}

impl GrainShifter {
    /// Allocates the ring, window and overlap-add buffers.
    pub fn new() -> Self {
        let mut s = Self {
            buf: vec![0.0; 32_768],
            mask: 32_767,
            write: 0,
            window: vec![0.0; 2_048],
            ola: vec![0.0; 2_048],
            ola_mask: 2_047,
            ola_read: 0,
            grain: 1_024,
            hop: 512,
            overlap: 2,
            countdown: 0,
            ola_gain: 1.0,
        };
        s.configure(1_024, 2);
        s
    }

    /// Selects grain length and overlap without allocating.
    pub fn configure(&mut self, grain: usize, overlap: usize) {
        let g = grain.clamp(64, 2_048);
        let k = overlap.clamp(2, 4);
        self.grain = g;
        self.overlap = k;
        self.hop = (g / k).max(1);
        self.ola_gain = 2.0 / k as f32;
        for j in 0..g {
            self.window[j] = 0.5 - 0.5 * (2.0 * PI * j as f32 / g as f32).cos();
        }
        self.ola.fill(0.0);
        self.ola_read = 0;
        self.countdown = 0;
    }

    /// Clears all audio history.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.ola.fill(0.0);
        self.write = 0;
        self.ola_read = 0;
        self.countdown = 0;
    }

    /// Processing latency in samples.
    pub fn latency(&self) -> usize {
        4 * self.grain
    }

    /// Pushes one input sample and returns one shifted output sample.
    pub fn process_sample(&mut self, x: f32, ratio: f32) -> f32 {
        let r = if ratio.is_finite() {
            ratio.clamp(0.25, 4.0)
        } else {
            1.0
        };
        self.buf[self.write] = x;
        if self.countdown == 0 {
            self.launch(r);
            self.countdown = self.hop;
        }
        self.countdown -= 1;
        let y = self.ola[self.ola_read] * self.ola_gain;
        self.ola[self.ola_read] = 0.0;
        self.ola_read = (self.ola_read + 1) & self.ola_mask;
        self.write = (self.write + 1) & self.mask;
        y
    }

    fn launch(&mut self, ratio: f32) {
        let len = self.buf.len();
        let lat = self.latency().min(len - 1);
        let mut idx = ((self.write + len - lat) & self.mask) as f32;
        let mut pos = self.ola_read;
        let g = self.grain;
        for j in 0..g {
            let i0 = idx as usize & self.mask;
            let frac = idx - i0 as f32;
            let i1 = (i0 + 1) & self.mask;
            let s = self.buf[i0] + (self.buf[i1] - self.buf[i0]) * frac;
            self.ola[pos] += s * self.window[j];
            pos = (pos + 1) & self.ola_mask;
            idx += ratio;
            if idx >= len as f32 {
                idx -= len as f32;
            }
        }
    }
}

impl Default for GrainShifter {
    fn default() -> Self {
        Self::new()
    }
}

/// Pitch-class sets for the built-in scale types.
pub const SCALE_STEPS: [&[i32]; 7] = [
    &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
    &[0, 2, 4, 5, 7, 9, 11],
    &[0, 2, 3, 5, 7, 8, 10],
    &[0, 2, 3, 5, 7, 8, 11],
    &[0, 2, 4, 7, 9],
    &[0, 3, 5, 6, 7, 10],
    &[0, 2, 3, 5, 7, 9, 10],
];

/// Display names matching [`SCALE_STEPS`].
pub const SCALE_NAMES: [&str; 7] = [
    "chromatic",
    "major",
    "minor",
    "harmonic minor",
    "pentatonic",
    "blues",
    "dorian",
];

/// Converts a MIDI note number to hertz.
pub fn midi_to_hz(midi: f32) -> f32 {
    440.0 * ((midi - 69.0) / 12.0).exp2()
}

/// Converts hertz to a fractional MIDI note number.
pub fn hz_to_midi(hz: f32) -> f32 {
    if hz.is_finite() && hz > 0.0 {
        69.0 + 12.0 * (hz / 440.0).log2()
    } else {
        0.0
    }
}

/// Snaps a fractional MIDI note to the nearest degree of a scale.
pub fn snap_to_scale(midi: f32, root: i32, scale: usize) -> f32 {
    let steps = SCALE_STEPS[scale.min(SCALE_STEPS.len() - 1)];
    let root = root.rem_euclid(12);
    let base = midi.floor() as i32;
    let mut best = base as f32;
    let mut best_dist = f32::MAX;
    for n in (base - 2)..=(base + 2) {
        let pc = (n - root).rem_euclid(12);
        if steps.contains(&pc) {
            let d = (midi - n as f32).abs();
            if d < best_dist {
                best_dist = d;
                best = n as f32;
            }
        }
    }
    best
}
