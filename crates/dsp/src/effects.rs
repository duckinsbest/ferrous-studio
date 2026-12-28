//! Effects: Freeverb-style reverb, delay, chorus, distortion, compressor,
//! bitcrusher and a 3-band EQ, plus an [`EffectState`] enum wrapper.

use fs_model::EffectKind;

/* ─────────────────────────────── reverb ──────────────────────────────── */

const COMB_TUNING: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_TUNING: [usize; 4] = [556, 441, 341, 225];

#[derive(Debug, Clone)]
struct Comb {
    buf: Vec<f32>,
    idx: usize,
    store: f32,
}

impl Comb {
    fn new(max: usize) -> Self {
        Self {
            buf: vec![0.0; max.max(1)],
            idx: 0,
            store: 0.0,
        }
    }

    fn resize(&mut self, len: usize) {
        let len = len.max(1);
        if self.buf.len() != len {
            self.buf.clear();
            self.buf.resize(len, 0.0);
        } else {
            for s in self.buf.iter_mut() {
                *s = 0.0;
            }
        }
        self.idx = 0;
        self.store = 0.0;
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32, damp: f32) -> f32 {
        let n = self.buf.len();
        let out = self.buf[self.idx];
        self.store = out * (1.0 - damp) + self.store * damp;
        self.buf[self.idx] = input + self.store * feedback;
        self.idx += 1;
        if self.idx >= n {
            self.idx = 0;
        }
        out
    }
}

#[derive(Debug, Clone)]
struct Allpass {
    buf: Vec<f32>,
    idx: usize,
}

impl Allpass {
    fn new(max: usize) -> Self {
        Self {
            buf: vec![0.0; max.max(1)],
            idx: 0,
        }
    }

    fn resize(&mut self, len: usize) {
        let len = len.max(1);
        if self.buf.len() != len {
            self.buf.clear();
            self.buf.resize(len, 0.0);
        } else {
            for s in self.buf.iter_mut() {
                *s = 0.0;
            }
        }
        self.idx = 0;
    }

    #[inline]
    fn process(&mut self, input: f32, feedback: f32) -> f32 {
        let n = self.buf.len();
        let bufout = self.buf[self.idx];
        let out = -input + bufout;
        self.buf[self.idx] = input + bufout * feedback;
        self.idx += 1;
        if self.idx >= n {
            self.idx = 0;
        }
        out
    }
}

/// Freeverb-style reverb: 8 parallel damped comb filters into 4 series
/// allpass filters.
///
/// `params[0]` = size, `params[1]` = damping, `params[2]` = width (blends a
/// second, offset allpass chain for a wider tail).
#[derive(Debug, Clone)]
pub struct Reverb {
    sr: f32,
    combs: [Comb; 8],
    allpasses: [Allpass; 4],
    /// second allpass chain, used by `width` for a wider tail
    spread: [Allpass; 2],
    mix: f32,
    feedback: f32,
    damp: f32,
    width: f32,
    pre: f32,
}

impl Reverb {
    /// Creates a reverb at the given sample rate.
    pub fn new(sr: f32) -> Self {
        let mut r = Self {
            sr: if sr > 0.0 { sr } else { 44_100.0 },
            combs: [
                Comb::new(4096),
                Comb::new(4096),
                Comb::new(4096),
                Comb::new(4096),
                Comb::new(4096),
                Comb::new(4096),
                Comb::new(4096),
                Comb::new(4096),
            ],
            allpasses: [
                Allpass::new(1024),
                Allpass::new(1024),
                Allpass::new(1024),
                Allpass::new(1024),
            ],
            spread: [Allpass::new(1024), Allpass::new(1024)],
            mix: 0.25,
            feedback: 0.84,
            damp: 0.2,
            width: 0.5,
            pre: 0.0,
        };
        r.prepare(r.sr);
        r
    }

    /// Reconfigures the delay lengths for `sr` and clears all memory.
    pub fn prepare(&mut self, sr: f32) {
        if sr > 0.0 {
            self.sr = sr;
        }
        let scale = self.sr / 44_100.0;
        for (i, c) in self.combs.iter_mut().enumerate() {
            c.resize((COMB_TUNING[i] as f32 * scale).round() as usize);
        }
        for (i, a) in self.allpasses.iter_mut().enumerate() {
            a.resize((ALLPASS_TUNING[i] as f32 * scale).round() as usize);
        }
        for (i, a) in self.spread.iter_mut().enumerate() {
            a.resize(((ALLPASS_TUNING[i] as f32 + 23.0) * scale).round() as usize);
        }
    }

    /// Sample rate this effect is configured for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Sets mix, size, damping and width.
    pub fn set_params(&mut self, mix: f32, params: [f32; 4]) {
        self.mix = mix.clamp(0.0, 1.0);
        let size = params[0].clamp(0.0, 1.0);
        self.feedback = 0.70 + 0.28 * size;
        self.damp = 0.05 + 0.75 * params[1].clamp(0.0, 1.0);
        self.width = params[2].clamp(0.0, 1.0);
        self.pre = 0.0;
    }

    /// Clears all delay memory.
    pub fn reset(&mut self) {
        for c in self.combs.iter_mut() {
            c.store = 0.0;
            c.idx = 0;
            for s in c.buf.iter_mut() {
                *s = 0.0;
            }
        }
        for a in self.allpasses.iter_mut().chain(self.spread.iter_mut()) {
            a.idx = 0;
            for s in a.buf.iter_mut() {
                *s = 0.0;
            }
        }
        self.pre = 0.0;
    }

    /// Processes one sample (dry/wet mixed internally).
    pub fn process(&mut self, x: f32) -> f32 {
        let dry = if x.is_finite() { x } else { 0.0 };
        // gentle input attenuation keeps the comb bank out of runaway feedback
        let input = dry * 0.015;
        let mut wet = 0.0;
        for c in self.combs.iter_mut() {
            wet += c.process(input, self.feedback, self.damp);
        }
        wet *= 0.25;
        for a in self.allpasses.iter_mut() {
            wet = a.process(wet, 0.5);
        }
        // width: blend in a decorrelated allpass tail
        let mut wide = wet;
        for a in self.spread.iter_mut() {
            wide = a.process(wide, 0.5);
        }
        let wet = wet * (1.0 - 0.5 * self.width) + wide * (0.5 * self.width);
        let out = dry * (1.0 - self.mix) + wet * self.mix * 2.2;
        if out.is_finite() {
            out.clamp(-8.0, 8.0)
        } else {
            self.reset();
            0.0
        }
    }
}

/* ──────────────────────────────── delay ──────────────────────────────── */

/// Feedback delay, 10 ms .. 1.5 s, with a low-pass in the feedback path.
///
/// `params[0]` = time, `params[1]` = feedback, `params[2]` = tone (feedback
/// damping), `params[3]` = unused.
#[derive(Debug, Clone)]
pub struct Delay {
    sr: f32,
    buf: Vec<f32>,
    write: usize,
    mix: f32,
    delay_samples: usize,
    feedback: f32,
    lp: f32,
    damp: f32,
}

impl Delay {
    /// Creates a delay at the given sample rate.
    pub fn new(sr: f32) -> Self {
        let sr = if sr > 0.0 { sr } else { 44_100.0 };
        let mut d = Self {
            sr,
            buf: vec![0.0; (sr as usize * 2).max(64)],
            write: 0,
            mix: 0.25,
            delay_samples: (sr * 0.25) as usize,
            feedback: 0.35,
            lp: 0.0,
            damp: 0.3,
        };
        d.prepare(sr);
        d
    }

    /// Reallocates the delay line for `sr` and clears it.
    pub fn prepare(&mut self, sr: f32) {
        if sr > 0.0 {
            self.sr = sr;
        }
        let len = (self.sr as usize * 2).max(64);
        if self.buf.len() != len {
            self.buf.clear();
            self.buf.resize(len, 0.0);
        } else {
            for s in self.buf.iter_mut() {
                *s = 0.0;
            }
        }
        self.write = 0;
        self.lp = 0.0;
    }

    /// Sample rate this effect is configured for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Sets mix, time, feedback and damping.
    pub fn set_params(&mut self, mix: f32, params: [f32; 4]) {
        self.mix = mix.clamp(0.0, 1.0);
        let t = 0.010 + params[0].clamp(0.0, 1.0) * 1.49;
        let max = (self.buf.len() as f32 - 2.0).max(1.0);
        self.delay_samples = ((t * self.sr) as usize).clamp(1, max as usize);
        self.feedback = params[1].clamp(0.0, 0.98) * 0.98;
        self.damp = 0.05 + 0.9 * params[2].clamp(0.0, 1.0);
    }

    /// Clears the delay line.
    pub fn reset(&mut self) {
        for s in self.buf.iter_mut() {
            *s = 0.0;
        }
        self.write = 0;
        self.lp = 0.0;
    }

    /// Processes one sample (dry/wet mixed internally).
    pub fn process(&mut self, x: f32) -> f32 {
        let dry = if x.is_finite() { x } else { 0.0 };
        let n = self.buf.len();
        let read = if self.write >= self.delay_samples {
            self.write - self.delay_samples
        } else {
            self.write + n - self.delay_samples
        };
        let delayed = self.buf[read];
        self.lp += (delayed - self.lp) * (1.0 - self.damp);
        let fb = self.lp.clamp(-2.0, 2.0);
        self.buf[self.write] = dry + fb * self.feedback;
        self.write += 1;
        if self.write >= n {
            self.write = 0;
        }
        let out = dry * (1.0 - self.mix) + delayed * self.mix;
        if out.is_finite() {
            out.clamp(-8.0, 8.0)
        } else {
            self.reset();
            0.0
        }
    }
}

/* ─────────────────────────────── chorus ──────────────────────────────── */

/// Modulated-delay chorus: 5..30 ms, `params[0]` = rate, `params[1]` = depth.
#[derive(Debug, Clone)]
pub struct Chorus {
    sr: f32,
    buf: Vec<f32>,
    write: usize,
    phase: f32,
    rate_hz: f32,
    depth: f32,
    mix: f32,
}

impl Chorus {
    /// Creates a chorus at the given sample rate.
    pub fn new(sr: f32) -> Self {
        let sr = if sr > 0.0 { sr } else { 44_100.0 };
        let mut c = Self {
            sr,
            buf: vec![0.0; (sr * 0.05) as usize + 8],
            write: 0,
            phase: 0.0,
            rate_hz: 0.6,
            depth: 0.5,
            mix: 0.25,
        };
        c.prepare(sr);
        c
    }

    /// Reallocates the delay line for `sr` and clears it.
    pub fn prepare(&mut self, sr: f32) {
        if sr > 0.0 {
            self.sr = sr;
        }
        let len = (self.sr * 0.05) as usize + 8;
        if self.buf.len() != len {
            self.buf.clear();
            self.buf.resize(len, 0.0);
        } else {
            for s in self.buf.iter_mut() {
                *s = 0.0;
            }
        }
        self.write = 0;
        self.phase = 0.0;
    }

    /// Sample rate this effect is configured for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Sets mix, rate and depth.
    pub fn set_params(&mut self, mix: f32, params: [f32; 4]) {
        self.mix = mix.clamp(0.0, 1.0);
        self.rate_hz = 0.05 + params[0].clamp(0.0, 1.0) * 5.0;
        self.depth = params[1].clamp(0.0, 1.0);
    }

    /// Clears the delay line.
    pub fn reset(&mut self) {
        for s in self.buf.iter_mut() {
            *s = 0.0;
        }
        self.write = 0;
        self.phase = 0.0;
    }

    /// Processes one sample (dry/wet mixed internally).
    pub fn process(&mut self, x: f32) -> f32 {
        let dry = if x.is_finite() { x } else { 0.0 };
        let n = self.buf.len();
        self.buf[self.write] = dry;
        self.phase += self.rate_hz / self.sr;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        }
        let lfo = (self.phase * core::f32::consts::TAU).sin() * 0.5 + 0.5;
        let ms = 5.0 + lfo * self.depth * 25.0;
        let delay = (ms * 0.001 * self.sr).clamp(1.0, (n - 2) as f32);
        let read_pos = self.write as f32 - delay;
        let read_pos = if read_pos < 0.0 {
            read_pos + n as f32
        } else {
            read_pos
        };
        let i0 = read_pos.floor() as usize % n;
        let i1 = (i0 + 1) % n;
        let frac = read_pos - read_pos.floor();
        let wet = self.buf[i0] + (self.buf[i1] - self.buf[i0]) * frac;
        self.write += 1;
        if self.write >= n {
            self.write = 0;
        }
        let out = dry * (1.0 - self.mix) + wet * self.mix;
        if out.is_finite() {
            out.clamp(-8.0, 8.0)
        } else {
            self.reset();
            0.0
        }
    }
}

/* ───────────────────────────── distortion ────────────────────────────── */

/// Soft-clipping distortion (`tanh`) with a one-pole low-pass tone control.
///
/// `params[0]` = drive, `params[1]` = tone.
#[derive(Debug, Clone)]
pub struct Distortion {
    sr: f32,
    mix: f32,
    drive: f32,
    lp_coef: f32,
    lp: f32,
}

impl Distortion {
    /// Creates a distortion at the given sample rate.
    pub fn new(sr: f32) -> Self {
        let sr = if sr > 0.0 { sr } else { 44_100.0 };
        let mut d = Self {
            sr,
            mix: 0.25,
            drive: 4.0,
            lp_coef: 0.5,
            lp: 0.0,
        };
        d.prepare(sr);
        d
    }

    /// Recomputes tone coefficients for `sr` and clears state.
    pub fn prepare(&mut self, sr: f32) {
        if sr > 0.0 {
            self.sr = sr;
        }
        self.set_params(self.mix, [0.5, 0.5, 0.0, 0.0]);
        self.reset();
    }

    /// Sample rate this effect is configured for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Sets mix, drive and tone.
    pub fn set_params(&mut self, mix: f32, params: [f32; 4]) {
        self.mix = mix.clamp(0.0, 1.0);
        self.drive = 1.0 + params[0].clamp(0.0, 1.0) * 39.0;
        let tone = params[1].clamp(0.0, 1.0);
        // tone 0 -> 300 Hz, tone 1 -> 18 kHz
        let cutoff = 300.0 * (18_000.0f32 / 300.0).powf(tone);
        let x = (-core::f32::consts::TAU * cutoff / self.sr).exp();
        self.lp_coef = 1.0 - x;
    }

    /// Clears the tone filter state.
    pub fn reset(&mut self) {
        self.lp = 0.0;
    }

    /// Processes one sample (dry/wet mixed internally).
    pub fn process(&mut self, x: f32) -> f32 {
        let dry = if x.is_finite() { x } else { 0.0 };
        let driven = (dry * self.drive).tanh();
        self.lp += (driven - self.lp) * self.lp_coef;
        let wet = self.lp;
        let out = dry * (1.0 - self.mix) + wet * self.mix;
        if out.is_finite() {
            out.clamp(-4.0, 4.0)
        } else {
            0.0
        }
    }
}

/* ───────────────────────────── compressor ────────────────────────────── */

/// Peak-detecting compressor.
///
/// `params[0]` = threshold, `params[1]` = ratio, `params[2]` = attack,
/// `params[3]` = release.
#[derive(Debug, Clone)]
pub struct Compressor {
    sr: f32,
    mix: f32,
    threshold_db: f32,
    ratio: f32,
    attack_coef: f32,
    release_coef: f32,
    env: f32,
    gain: f32,
}

impl Compressor {
    /// Creates a compressor at the given sample rate.
    pub fn new(sr: f32) -> Self {
        let sr = if sr > 0.0 { sr } else { 44_100.0 };
        let mut c = Self {
            sr,
            mix: 1.0,
            threshold_db: -18.0,
            ratio: 4.0,
            attack_coef: 0.01,
            release_coef: 0.001,
            env: 0.0,
            gain: 1.0,
        };
        c.prepare(sr);
        c
    }

    /// Recomputes time constants for `sr` and clears state.
    pub fn prepare(&mut self, sr: f32) {
        if sr > 0.0 {
            self.sr = sr;
        }
        self.set_params(self.mix, [0.5, 0.5, 0.1, 0.4]);
        self.reset();
    }

    /// Sample rate this effect is configured for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Sets mix, threshold, ratio, attack and release.
    pub fn set_params(&mut self, mix: f32, params: [f32; 4]) {
        self.mix = mix.clamp(0.0, 1.0);
        self.threshold_db = -40.0 + params[0].clamp(0.0, 1.0) * 40.0;
        self.ratio = 1.0 + params[1].clamp(0.0, 1.0) * 19.0;
        let attack = 0.0005 + params[2].clamp(0.0, 1.0) * 0.2;
        let release = 0.02 + params[3].clamp(0.0, 1.0) * 0.8;
        self.attack_coef = 1.0 - (-1.0 / (attack * self.sr)).exp();
        self.release_coef = 1.0 - (-1.0 / (release * self.sr)).exp();
    }

    /// Clears the detector state.
    pub fn reset(&mut self) {
        self.env = 0.0;
        self.gain = 1.0;
    }

    /// Current linear gain reduction (1.0 = no reduction).
    pub fn gain(&self) -> f32 {
        self.gain
    }

    /// Processes one sample (dry/wet mixed internally).
    pub fn process(&mut self, x: f32) -> f32 {
        let dry = if x.is_finite() { x } else { 0.0 };
        let level = dry.abs();
        let coef = if level > self.env {
            self.attack_coef
        } else {
            self.release_coef
        };
        self.env += (level - self.env) * coef;
        let env_db = 20.0 * self.env.max(1e-6).log10();
        let target_gain_db = if env_db > self.threshold_db {
            (self.threshold_db + (env_db - self.threshold_db) / self.ratio) - env_db
        } else {
            0.0
        };
        let target = 10.0f32.powf(target_gain_db / 20.0);
        // smooth the gain itself to avoid zipper noise
        self.gain += (target - self.gain) * self.attack_coef;
        if !self.gain.is_finite() {
            self.gain = 1.0;
        }
        let wet = dry * self.gain;
        let out = dry * (1.0 - self.mix) + wet * self.mix;
        if out.is_finite() {
            out.clamp(-8.0, 8.0)
        } else {
            0.0
        }
    }
}

/* ─────────────────────────────── bitcrush ────────────────────────────── */

/// Bit-depth and sample-rate reduction.
///
/// `params[0]` = bits (1..16), `params[1]` = sample-rate reduction amount.
#[derive(Debug, Clone)]
pub struct Bitcrush {
    sr: f32,
    mix: f32,
    bits: u32,
    hold: u32,
    counter: u32,
    held: f32,
}

impl Bitcrush {
    /// Creates a bitcrusher at the given sample rate.
    pub fn new(sr: f32) -> Self {
        let mut b = Self {
            sr: if sr > 0.0 { sr } else { 44_100.0 },
            mix: 0.25,
            bits: 8,
            hold: 1,
            counter: 0,
            held: 0.0,
        };
        b.prepare(b.sr);
        b
    }

    /// Resets the sample-and-hold counter.
    pub fn prepare(&mut self, sr: f32) {
        if sr > 0.0 {
            self.sr = sr;
        }
        self.counter = 0;
        self.held = 0.0;
    }

    /// Sample rate this effect is configured for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Sets mix, bit depth and rate reduction.
    pub fn set_params(&mut self, mix: f32, params: [f32; 4]) {
        self.mix = mix.clamp(0.0, 1.0);
        self.bits = (1.0 + params[0].clamp(0.0, 1.0) * 15.0)
            .round()
            .clamp(1.0, 16.0) as u32;
        self.hold = (1.0 + params[1].clamp(0.0, 1.0) * 49.0).round() as u32;
    }

    /// Clears the hold state.
    pub fn reset(&mut self) {
        self.counter = 0;
        self.held = 0.0;
    }

    /// Processes one sample (dry/wet mixed internally).
    pub fn process(&mut self, x: f32) -> f32 {
        let dry = if x.is_finite() { x } else { 0.0 };
        if self.counter == 0 {
            let steps = ((1u32 << self.bits.min(16)) - 1) as f32;
            let q = (dry.clamp(-1.0, 1.0) * 0.5 + 0.5) * steps;
            let q = q.round();
            self.held = (q / steps) * 2.0 - 1.0;
        }
        self.counter += 1;
        if self.counter >= self.hold.max(1) {
            self.counter = 0;
        }
        let out = dry * (1.0 - self.mix) + self.held * self.mix;
        if out.is_finite() {
            out.clamp(-4.0, 4.0)
        } else {
            0.0
        }
    }
}

/* ───────────────────────────────── eq3 ───────────────────────────────── */

/// Single biquad section (transposed direct form II).
#[derive(Debug, Clone, Copy, Default)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    s1: f32,
    s2: f32,
}

impl Biquad {
    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.s1;
        self.s1 = self.b1 * x - self.a1 * y + self.s2;
        self.s2 = self.b2 * x - self.a2 * y;
        if y.is_finite() {
            y
        } else {
            self.s1 = 0.0;
            self.s2 = 0.0;
            0.0
        }
    }

    fn set_low_shelf(&mut self, sr: f32, freq: f32, db: f32) {
        let a = 10.0f32.powf(db / 40.0);
        let w = core::f32::consts::TAU * freq / sr;
        let (sn, cs) = w.sin_cos();
        let alpha = sn * 0.5 * core::f32::consts::SQRT_2;
        let sq = a.sqrt();
        let a0 = (a + 1.0) + (a - 1.0) * cs + 2.0 * sq * alpha;
        self.b0 = a * ((a + 1.0) - (a - 1.0) * cs + 2.0 * sq * alpha) / a0;
        self.b1 = 2.0 * a * ((a - 1.0) - (a + 1.0) * cs) / a0;
        self.b2 = a * ((a + 1.0) - (a - 1.0) * cs - 2.0 * sq * alpha) / a0;
        self.a1 = -2.0 * ((a - 1.0) + (a + 1.0) * cs) / a0;
        self.a2 = ((a + 1.0) + (a - 1.0) * cs - 2.0 * sq * alpha) / a0;
    }

    fn set_high_shelf(&mut self, sr: f32, freq: f32, db: f32) {
        let a = 10.0f32.powf(db / 40.0);
        let w = core::f32::consts::TAU * freq / sr;
        let (sn, cs) = w.sin_cos();
        let alpha = sn * 0.5 * core::f32::consts::SQRT_2;
        let sq = a.sqrt();
        let a0 = (a + 1.0) - (a - 1.0) * cs + 2.0 * sq * alpha;
        self.b0 = a * ((a + 1.0) + (a - 1.0) * cs + 2.0 * sq * alpha) / a0;
        self.b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cs) / a0;
        self.b2 = a * ((a + 1.0) + (a - 1.0) * cs - 2.0 * sq * alpha) / a0;
        self.a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cs) / a0;
        self.a2 = ((a + 1.0) - (a - 1.0) * cs - 2.0 * sq * alpha) / a0;
    }

    fn set_peak(&mut self, sr: f32, freq: f32, q: f32, db: f32) {
        let a = 10.0f32.powf(db / 40.0);
        let w = core::f32::consts::TAU * freq / sr;
        let (sn, cs) = w.sin_cos();
        let alpha = sn / (2.0 * q.max(0.1));
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = -2.0 * cs / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = -2.0 * cs / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }
}

/// Three-band EQ: low shelf (200 Hz), mid peak (1 kHz) and high shelf (4 kHz).
///
/// `params[0..3]` map to `-18..+18 dB`.
#[derive(Debug, Clone)]
pub struct Eq3 {
    sr: f32,
    mix: f32,
    low: Biquad,
    mid: Biquad,
    high: Biquad,
}

impl Eq3 {
    /// Creates a flat 3-band EQ at the given sample rate.
    pub fn new(sr: f32) -> Self {
        let mut e = Self {
            sr: if sr > 0.0 { sr } else { 44_100.0 },
            mix: 1.0,
            low: Biquad::default(),
            mid: Biquad::default(),
            high: Biquad::default(),
        };
        e.prepare(e.sr);
        e
    }

    /// Recomputes coefficients for `sr` and clears state.
    pub fn prepare(&mut self, sr: f32) {
        if sr > 0.0 {
            self.sr = sr;
        }
        self.set_params(self.mix, [0.5, 0.5, 0.5, 0.0]);
        self.reset();
    }

    /// Sample rate this effect is configured for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Sets mix and the three band gains.
    pub fn set_params(&mut self, mix: f32, params: [f32; 4]) {
        self.mix = mix.clamp(0.0, 1.0);
        let db = |p: f32| (p.clamp(0.0, 1.0) * 2.0 - 1.0) * 18.0;
        let sr = self.sr;
        let nyq = sr * 0.45;
        self.low.set_low_shelf(sr, 200.0f32.min(nyq), db(params[0]));
        self.mid
            .set_peak(sr, 1_000.0f32.min(nyq), 1.0, db(params[1]));
        self.high
            .set_high_shelf(sr, 4_000.0f32.min(nyq), db(params[2]));
    }

    /// Clears filter memory.
    pub fn reset(&mut self) {
        self.low.s1 = 0.0;
        self.low.s2 = 0.0;
        self.mid.s1 = 0.0;
        self.mid.s2 = 0.0;
        self.high.s1 = 0.0;
        self.high.s2 = 0.0;
    }

    /// Processes one sample (dry/wet mixed internally).
    pub fn process(&mut self, x: f32) -> f32 {
        let dry = if x.is_finite() { x } else { 0.0 };
        let mut wet = self.low.process(dry);
        wet = self.mid.process(wet);
        wet = self.high.process(wet);
        let out = dry * (1.0 - self.mix) + wet * self.mix;
        if out.is_finite() {
            out.clamp(-8.0, 8.0)
        } else {
            self.reset();
            0.0
        }
    }
}

/* ───────────────────────────── effect state ──────────────────────────── */

/// Owns the concrete state for one effect slot, whatever its kind.
///
/// The engine keeps one of these per mixer slot and calls
/// [`EffectState::set`] each block, then [`EffectState::process`] per sample.
#[derive(Debug, Clone)]
pub enum EffectState {
    /// Freeverb-style reverb.
    Reverb(Reverb),
    /// Feedback delay.
    Delay(Delay),
    /// Modulated-delay chorus.
    Chorus(Chorus),
    /// Soft-clip distortion.
    Distortion(Distortion),
    /// Peak compressor.
    Compressor(Compressor),
    /// Bit-depth / rate crusher.
    Bitcrush(Bitcrush),
    /// 3-band EQ.
    Eq3(Eq3),
}

impl EffectState {
    /// Builds the state matching `kind` at `sr`.
    pub fn make(kind: EffectKind, sr: f32) -> Self {
        match kind {
            EffectKind::Reverb => EffectState::Reverb(Reverb::new(sr)),
            EffectKind::Delay => EffectState::Delay(Delay::new(sr)),
            EffectKind::Chorus => EffectState::Chorus(Chorus::new(sr)),
            EffectKind::Distortion => EffectState::Distortion(Distortion::new(sr)),
            EffectKind::Compressor => EffectState::Compressor(Compressor::new(sr)),
            EffectKind::Bitcrush => EffectState::Bitcrush(Bitcrush::new(sr)),
            EffectKind::Eq3 => EffectState::Eq3(Eq3::new(sr)),
        }
    }

    /// The kind this state represents.
    pub fn kind(&self) -> EffectKind {
        match self {
            EffectState::Reverb(_) => EffectKind::Reverb,
            EffectState::Delay(_) => EffectKind::Delay,
            EffectState::Chorus(_) => EffectKind::Chorus,
            EffectState::Distortion(_) => EffectKind::Distortion,
            EffectState::Compressor(_) => EffectKind::Compressor,
            EffectState::Bitcrush(_) => EffectKind::Bitcrush,
            EffectState::Eq3(_) => EffectKind::Eq3,
        }
    }

    /// Sample rate the wrapped effect is configured for.
    pub fn sample_rate(&self) -> f32 {
        match self {
            EffectState::Reverb(e) => e.sample_rate(),
            EffectState::Delay(e) => e.sample_rate(),
            EffectState::Chorus(e) => e.sample_rate(),
            EffectState::Distortion(e) => e.sample_rate(),
            EffectState::Compressor(e) => e.sample_rate(),
            EffectState::Bitcrush(e) => e.sample_rate(),
            EffectState::Eq3(e) => e.sample_rate(),
        }
    }

    /// Re-prepares internal buffers for a new sample rate.
    pub fn prepare(&mut self, sr: f32) {
        match self {
            EffectState::Reverb(e) => e.prepare(sr),
            EffectState::Delay(e) => e.prepare(sr),
            EffectState::Chorus(e) => e.prepare(sr),
            EffectState::Distortion(e) => e.prepare(sr),
            EffectState::Compressor(e) => e.prepare(sr),
            EffectState::Bitcrush(e) => e.prepare(sr),
            EffectState::Eq3(e) => e.prepare(sr),
        }
    }

    /// Applies mix and the four normalised parameters.
    pub fn set_params(&mut self, mix: f32, params: [f32; 4]) {
        match self {
            EffectState::Reverb(e) => e.set_params(mix, params),
            EffectState::Delay(e) => e.set_params(mix, params),
            EffectState::Chorus(e) => e.set_params(mix, params),
            EffectState::Distortion(e) => e.set_params(mix, params),
            EffectState::Compressor(e) => e.set_params(mix, params),
            EffectState::Bitcrush(e) => e.set_params(mix, params),
            EffectState::Eq3(e) => e.set_params(mix, params),
        }
    }

    /// Clears all internal state.
    pub fn reset(&mut self) {
        match self {
            EffectState::Reverb(e) => e.reset(),
            EffectState::Delay(e) => e.reset(),
            EffectState::Chorus(e) => e.reset(),
            EffectState::Distortion(e) => e.reset(),
            EffectState::Compressor(e) => e.reset(),
            EffectState::Bitcrush(e) => e.reset(),
            EffectState::Eq3(e) => e.reset(),
        }
    }

    /// Processes one sample (dry/wet mixed internally).
    pub fn process(&mut self, x: f32) -> f32 {
        match self {
            EffectState::Reverb(e) => e.process(x),
            EffectState::Delay(e) => e.process(x),
            EffectState::Chorus(e) => e.process(x),
            EffectState::Distortion(e) => e.process(x),
            EffectState::Compressor(e) => e.process(x),
            EffectState::Bitcrush(e) => e.process(x),
            EffectState::Eq3(e) => e.process(x),
        }
    }
}
