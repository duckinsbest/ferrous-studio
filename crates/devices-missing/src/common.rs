//! Shared DSP primitives for the device pack.
//!
//! Everything here is allocation-free, lock-free and panic-free at audio rate.
//! State lives in plain `Copy` structs or buffers that are sized during
//! [`prepare`](fs_plugin_api::Processor::prepare).

use fs_plugin_api::{
    ParamInfo, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

/// One row of a parameter table: `(id, name, unit, min, max, default, flags, steps)`.
pub(crate) type ParamDef = (u32, &'static str, &'static str, f32, f32, f32, u32, u32);

/// Automatable flag alias.
pub(crate) const F_AUTO: u32 = PARAM_AUTOMATABLE;
/// Stepped flag alias.
pub(crate) const F_STEP: u32 = PARAM_STEPPED;
/// Bipolar flag alias.
pub(crate) const F_BIPOLAR: u32 = PARAM_BIPOLAR;
/// Logarithmic display flag alias.
pub(crate) const F_LOG: u32 = PARAM_LOG;
/// Ramped-change flag alias.
pub(crate) const F_SMOOTH: u32 = PARAM_SMOOTH;

/// Parameter id used as a note trigger when the host has no event queue.
pub const NOTE_TRIGGER_PARAM: u32 = 100;
/// Parameter id that releases every sounding note.
pub const ALL_NOTES_OFF_PARAM: u32 = 101;

/// Builds a `ParamInfo` vector from a static definition table.
pub(crate) fn build_params(defs: &[ParamDef]) -> Vec<ParamInfo> {
    defs.iter()
        .map(
            |&(id, name, unit, min, max, default, flags, steps)| ParamInfo {
                id,
                name: name.to_string(),
                unit: unit.to_string(),
                min,
                max,
                default,
                flags,
                steps,
            },
        )
        .collect()
}

/// Copies the defaults out of a definition table.
pub(crate) fn default_values<const N: usize>(defs: &[ParamDef; N]) -> [f32; N] {
    let mut out = [0.0; N];
    let mut i = 0;
    while i < N {
        out[i] = defs[i].5;
        i += 1;
    }
    out
}

/// Converts a MIDI note number to hertz (`A4 = 69 = 440 Hz`).
pub(crate) fn note_to_hz(note: f32) -> f32 {
    440.0 * ((note - 69.0) / 12.0).exp2()
}

/// Clamps without NaN propagation (NaN becomes `lo`).
pub(crate) fn clampf(x: f32, lo: f32, hi: f32) -> f32 {
    if x.is_nan() {
        lo
    } else if x < lo {
        lo
    } else if x > hi {
        hi
    } else {
        x
    }
}

/// Replaces non-finite samples with zero and hard-limits to `±limit`.
pub(crate) fn sanitize_sample(x: f32, limit: f32) -> f32 {
    if x.is_finite() {
        clampf(x, -limit, limit)
    } else {
        0.0
    }
}

/// Packs a parameter array into little-endian `f32` bytes.
pub(crate) fn pack_values(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Unpacks a preset blob into `(index, value)` pairs, never exceeding `count`.
pub(crate) fn unpack_values(data: &[u8], count: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
    let n = (data.len() / 4).min(count);
    (0..n).map(move |i| {
        let mut b = [0u8; 4];
        b.copy_from_slice(&data[i * 4..i * 4 + 4]);
        (i, f32::from_le_bytes(b))
    })
}

/// Deterministic xorshift32 noise source.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Rng {
    state: u32,
}

impl Rng {
    /// Creates a generator; a zero seed is remapped to a non-zero one.
    pub(crate) fn new(seed: u32) -> Self {
        Self { state: seed | 1 }
    }

    /// Next raw 32-bit value.
    pub(crate) fn next_u32(&mut self) -> u32 {
        let mut x = self.state;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.state = x;
        x
    }

    /// Uniform value in `[-1, 1)`.
    pub(crate) fn bipolar(&mut self) -> f32 {
        (self.next_u32() as f32) * (2.0 / 4_294_967_295.0) - 1.0
    }

    /// Uniform value in `[0, 1)`.
    pub(crate) fn unipolar(&mut self) -> f32 {
        (self.next_u32() as f32) * (1.0 / 4_294_967_295.0)
    }
}

/// Envelope stage.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum EnvStage {
    /// Silent, not gated.
    Idle,
    /// Rising towards one.
    Attack,
    /// Falling towards the sustain level.
    Decay,
    /// Holding the sustain level.
    Sustain,
    /// Falling towards zero.
    Release,
}

/// Linear-attack / exponential-decay ADSR. Times are in seconds.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Env {
    sr: f32,
    stage: EnvStage,
    level: f32,
    a: f32,
    d: f32,
    s: f32,
    r: f32,
    a_step: f32,
    d_coef: f32,
    r_coef: f32,
}

impl Env {
    /// Creates an idle envelope at the given sample rate.
    pub(crate) fn new(sr: f32) -> Self {
        let mut e = Self {
            sr: sr.max(1.0),
            stage: EnvStage::Idle,
            level: 0.0,
            a: 0.005,
            d: 0.25,
            s: 0.8,
            r: 0.3,
            a_step: 0.0,
            d_coef: 0.0,
            r_coef: 0.0,
        };
        e.recalc();
        e
    }

    /// Updates the sample rate.
    pub(crate) fn set_sample_rate(&mut self, sr: f32) {
        self.sr = sr.max(1.0);
        self.recalc();
    }

    /// Updates the four stage times.
    pub(crate) fn set(&mut self, a: f32, d: f32, s: f32, r: f32) {
        self.a = a.max(0.0005);
        self.d = d.max(0.0005);
        self.s = clampf(s, 0.0, 1.0);
        self.r = r.max(0.0005);
        self.recalc();
    }

    fn recalc(&mut self) {
        self.a_step = 1.0 / (self.a * self.sr).max(1.0);
        self.d_coef = 1.0 - (-1.0 / (self.d * self.sr * 0.35).max(1.0)).exp();
        self.r_coef = 1.0 - (-1.0 / (self.r * self.sr * 0.35).max(1.0)).exp();
    }

    /// Starts the attack stage.
    pub(crate) fn gate_on(&mut self) {
        self.stage = EnvStage::Attack;
    }

    /// Starts the release stage.
    pub(crate) fn gate_off(&mut self) {
        if self.stage != EnvStage::Idle {
            self.stage = EnvStage::Release;
        }
    }

    /// Silences the envelope immediately.
    pub(crate) fn reset(&mut self) {
        self.stage = EnvStage::Idle;
        self.level = 0.0;
    }

    /// True while the envelope is producing signal.
    pub(crate) fn is_active(&self) -> bool {
        self.stage != EnvStage::Idle
    }

    /// Advances one sample.
    pub(crate) fn next(&mut self) -> f32 {
        match self.stage {
            EnvStage::Idle => self.level = 0.0,
            EnvStage::Attack => {
                self.level += self.a_step;
                if self.level >= 1.0 {
                    self.level = 1.0;
                    self.stage = EnvStage::Decay;
                }
            }
            EnvStage::Decay => {
                self.level += (self.s - self.level) * self.d_coef;
                if (self.level - self.s).abs() < 1e-4 {
                    self.level = self.s;
                    self.stage = EnvStage::Sustain;
                }
            }
            EnvStage::Sustain => self.level = self.s,
            EnvStage::Release => {
                self.level += (0.0 - self.level) * self.r_coef;
                if self.level < 1e-5 {
                    self.level = 0.0;
                    self.stage = EnvStage::Idle;
                }
            }
        }
        self.level
    }
}

/// Topology-preserving state-variable filter (Zavalishin form).
///
/// Modes: `0` low-pass, `1` high-pass, `2` band-pass, `3` notch.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Svf {
    a1: f32,
    a2: f32,
    a3: f32,
    k: f32,
    ic1: f32,
    ic2: f32,
}

impl Svf {
    /// Creates a filter with neutral coefficients.
    pub(crate) fn new() -> Self {
        Self {
            a1: 0.0,
            a2: 0.0,
            a3: 0.0,
            k: 1.0,
            ic1: 0.0,
            ic2: 0.0,
        }
    }

    /// Clears the integrator state.
    pub(crate) fn reset(&mut self) {
        self.ic1 = 0.0;
        self.ic2 = 0.0;
    }

    /// Recomputes coefficients; `res` is `0..1` mapped to `Q = 0.5..20`.
    pub(crate) fn set(&mut self, sr: f32, cutoff: f32, res: f32) {
        let sr = sr.max(1000.0);
        let fc = clampf(cutoff, 10.0, sr * 0.45);
        let g = (core::f32::consts::PI * fc / sr).tan();
        let q = 0.5 + clampf(res, 0.0, 1.0) * 19.5;
        self.k = 1.0 / q;
        self.a1 = 1.0 / (1.0 + g * (g + self.k));
        self.a2 = g * self.a1;
        self.a3 = g * self.a2;
    }

    /// Processes one sample in the selected mode.
    pub(crate) fn process(&mut self, x: f32, mode: u8) -> f32 {
        let v3 = x - self.ic2;
        let v1 = self.a1 * self.ic1 + self.a2 * v3;
        let v2 = self.ic2 + self.a2 * self.ic1 + self.a3 * v3;
        self.ic1 = 2.0 * v1 - self.ic1;
        self.ic2 = 2.0 * v2 - self.ic2;
        match mode {
            0 => v2,
            1 => x - self.k * v1 - v2,
            2 => v1,
            _ => x - self.k * v1,
        }
    }
}

/// Four-pole ladder low-pass with saturating stages and self-oscillation.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Ladder {
    g: f32,
    k: f32,
    drive: f32,
    z: [f32; 4],
}

impl Ladder {
    /// Creates a ladder with neutral coefficients.
    pub(crate) fn new() -> Self {
        Self {
            g: 0.0,
            k: 0.0,
            drive: 0.0,
            z: [0.0; 4],
        }
    }

    /// Clears the four stage states.
    pub(crate) fn reset(&mut self) {
        self.z = [0.0; 4];
    }

    /// Recomputes coefficients; `res` near one self-oscillates.
    pub(crate) fn set(&mut self, sr: f32, cutoff: f32, res: f32, drive: f32) {
        let sr = sr.max(1000.0);
        let fc = clampf(cutoff, 12.0, sr * 0.45);
        self.g = 1.0 - (-2.0 * core::f32::consts::PI * fc / sr).exp();
        self.k = clampf(res, 0.0, 1.0) * 4.1;
        self.drive = clampf(drive, 0.0, 1.0);
    }

    /// Processes one sample through the ladder.
    pub(crate) fn process(&mut self, x: f32) -> f32 {
        let gain = 1.0 + self.drive * 6.0;
        let mut prev = ((x * gain).tanh() - self.k * self.z[3]).tanh();
        for i in 0..4 {
            self.z[i] += self.g * (prev - self.z[i].tanh());
            prev = self.z[i];
        }
        self.z[3]
    }
}

/// PolyBLEP residual for band-limited saw/square edges.
pub(crate) fn poly_blep(t: f32, dt: f32) -> f32 {
    if dt <= 0.0 {
        return 0.0;
    }
    if t < dt {
        let x = t / dt;
        x + x - x * x - 1.0
    } else if t > 1.0 - dt {
        let x = (t - 1.0) / dt;
        x * x + x + x + 1.0
    } else {
        0.0
    }
}

/// Band-limited sawtooth from a `0..1` phase and its increment.
pub(crate) fn saw(phase: f32, dt: f32) -> f32 {
    2.0 * phase - 1.0 - poly_blep(phase, dt)
}

/// Band-limited square from a `0..1` phase and its increment.
#[allow(dead_code)]
pub(crate) fn square(phase: f32, dt: f32) -> f32 {
    let mut v = if phase < 0.5 { 1.0 } else { -1.0 };
    v += poly_blep(phase, dt);
    let mut p2 = phase + 0.5;
    if p2 >= 1.0 {
        p2 -= 1.0;
    }
    v -= poly_blep(p2, dt);
    v
}

/// Pulse wave with a variable duty cycle, band-limited at both edges.
pub(crate) fn pulse(phase: f32, dt: f32, width: f32) -> f32 {
    let w = clampf(width, 0.02, 0.98);
    let mut v = if phase < w { 1.0 } else { -1.0 };
    v += poly_blep(phase, dt);
    let mut p2 = phase - w;
    if p2 < 0.0 {
        p2 += 1.0;
    }
    v -= poly_blep(p2, dt);
    v
}

/// Naive triangle from a `0..1` phase.
pub(crate) fn triangle(phase: f32) -> f32 {
    4.0 * (phase - 0.5).abs() - 1.0
}

/// Linear-interpolated wavetable lookup.
pub(crate) fn table_lookup(table: &[f32], phase: f32) -> f32 {
    let n = table.len();
    if n < 2 {
        return 0.0;
    }
    let p = phase - phase.floor();
    let x = p * n as f32;
    let i = x as usize;
    let i0 = if i >= n { n - 1 } else { i };
    let i1 = if i0 + 1 >= n { 0 } else { i0 + 1 };
    let f = x - i as f32;
    table[i0] * (1.0 - f) + table[i1] * f
}
