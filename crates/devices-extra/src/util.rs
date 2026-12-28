//! Allocation-free DSP helpers shared by the five devices.
//!
//! Everything here is `Copy` or plain scalar maths so that `process` can run
//! without touching the allocator.

/// Full turn in radians.
pub(crate) const TAU: f32 = std::f32::consts::TAU;

/// Deterministic 32-bit linear congruential generator.
///
/// Cheap enough to run once per sample and never allocates. Two generators
/// seeded with the same value produce the same stream, which is what makes
/// `studio.ferrous.autogun` reproducible.
#[derive(Clone, Copy, Debug)]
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

/// Per-sample multiplier for an exponential decay that reaches `1/e` after
/// `seconds`.
pub(crate) fn decay_coeff(seconds: f32, sample_rate: f32) -> f32 {
    let s = seconds.max(1.0e-4);
    (-1.0 / (s * sample_rate.max(1.0))).exp()
}

/// Equal-power pan gains for a `-1.0..1.0` position.
pub(crate) fn pan_gains(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0) * 0.5 + 0.5;
    let a = p * std::f32::consts::FRAC_PI_2;
    (a.cos(), a.sin())
}

/// Converts a fractional MIDI note to hertz.
pub(crate) fn midi_to_hz(note: f32) -> f32 {
    let n = note.clamp(0.0, 140.0);
    440.0 * ((n - 69.0) / 12.0).exp2()
}

/// Rational soft limiter. Asymptotically bounded by `±4.0`, never NaN.
pub(crate) fn soft_clip(x: f32) -> f32 {
    if x.is_finite() {
        x / (1.0 + 0.25 * x.abs())
    } else {
        0.0
    }
}

/// Topology-preserving state-variable filter.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Svf {
    k: f32,
    a1: f32,
    a2: f32,
    a3: f32,
    ic1: f32,
    ic2: f32,
}

impl Svf {
    /// Recomputes coefficients for a cutoff in hertz and a resonance `q`.
    pub(crate) fn set(&mut self, cutoff: f32, q: f32, sample_rate: f32) {
        let sr = sample_rate.max(1.0);
        let fc = cutoff.clamp(20.0, sr * 0.45);
        let g = (std::f32::consts::PI * fc / sr).tan();
        let k = 1.0 / q.clamp(0.5, 24.0);
        self.k = k;
        self.a1 = 1.0 / (1.0 + g * (g + k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
    }

    /// Advances one sample, returning `(lowpass, bandpass, highpass)`.
    pub(crate) fn process(&mut self, input: f32) -> (f32, f32, f32) {
        let v3 = input - self.ic2;
        let v1 = self.a1 * self.ic1 + self.a2 * v3;
        let v2 = self.ic2 + self.a2 * self.ic1 + self.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        (v2, v1, input - self.k * v1 - v2)
    }

    /// Clears the integrator state.
    pub(crate) fn reset(&mut self) {
        self.ic1 = 0.0;
        self.ic2 = 0.0;
    }
}

/// Linear attack, exponential decay/sustain/release envelope.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Adsr {
    /// Attack in seconds.
    pub a: f32,
    /// Decay in seconds.
    pub d: f32,
    /// Sustain level `0.0..1.0`.
    pub s: f32,
    /// Release in seconds.
    pub r: f32,
    stage: u8,
    level: f32,
    coeff: f32,
    sr: f32,
}

impl Default for Adsr {
    fn default() -> Self {
        Self {
            a: 0.01,
            d: 0.2,
            s: 0.7,
            r: 0.3,
            stage: 0,
            level: 0.0,
            coeff: 0.0,
            sr: 48_000.0,
        }
    }
}

impl Adsr {
    /// Updates the internal sample rate used for the ramps.
    pub(crate) fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(1.0);
    }

    /// Starts the attack stage.
    pub(crate) fn gate_on(&mut self) {
        self.stage = 1;
    }

    /// Enters release from the current level.
    pub(crate) fn gate_off(&mut self) {
        if self.stage != 0 {
            self.stage = 4;
            self.coeff = decay_coeff(self.r, self.sr);
        }
    }

    /// Kills the envelope immediately.
    pub(crate) fn hard_off(&mut self) {
        self.stage = 0;
        self.level = 0.0;
    }

    /// True while the envelope is producing signal.
    pub(crate) fn is_active(&self) -> bool {
        self.stage != 0
    }

    /// Advances one sample and returns the level.
    pub(crate) fn next(&mut self) -> f32 {
        match self.stage {
            1 => {
                self.level += 1.0 / (self.a.max(1.0e-4) * self.sr);
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = 2;
                    self.coeff = decay_coeff(self.d, self.sr);
                }
            }
            2 => {
                self.level = self.s + (self.level - self.s) * self.coeff;
                if (self.level - self.s).abs() < 1.0e-4 {
                    self.level = self.s;
                    self.stage = 3;
                }
            }
            3 => {}
            4 => {
                self.level *= self.coeff;
                if self.level < 1.0e-5 {
                    self.level = 0.0;
                    self.stage = 0;
                }
            }
            _ => {}
        }
        self.level
    }
}

/// Encodes a parameter slice as little-endian `f32` for `save_state`.
pub(crate) fn encode_params(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Restores a slice written by [`encode_params`]. Returns false on a size mismatch.
pub(crate) fn decode_params(data: &[u8], values: &mut [f32]) -> bool {
    if data.len() != values.len() * 4 {
        return false;
    }
    for (i, chunk) in data.chunks_exact(4).enumerate() {
        values[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    true
}

/// Renders a processor offline, used by the test suites of every device.
#[cfg(test)]
pub(crate) fn render(
    proc: &mut dyn fs_plugin_api::Processor,
    sample_rate: f32,
    total: usize,
    bpm: f32,
    start_beats: f64,
    playing: bool,
) -> (Vec<f32>, Vec<f32>) {
    let mut left = vec![0.0f32; total];
    let mut right = vec![0.0f32; total];
    let mut pos = start_beats;
    let mut done = 0usize;
    while done < total {
        let n = 256.min(total - done);
        let ctx = fs_plugin_api::ProcessContext {
            sample_rate,
            frames: n,
            bpm,
            position_beats: pos,
            playing,
        };
        let mut buf = fs_plugin_api::AudioBuffer {
            left: &mut left[done..done + n],
            right: &mut right[done..done + n],
        };
        proc.process(buf, &ctx);
        if playing {
            pos += n as f64 * bpm as f64 / (60.0 * sample_rate as f64);
        }
        done += n;
    }
    (left, right)
}
