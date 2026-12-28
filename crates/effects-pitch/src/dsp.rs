//! Shared signal-processing primitives for the pitch bundle.
//!
//! Everything here is allocation-free after [`Shifter::resize`] /
//! [`PitchDetector::resize`] / [`Hilbert::resize`], lock-free and panic-free.
//! All state lives in `Vec`s that are sized once, inside `prepare`.

use std::f32::consts::PI;

/* ────────────────────────── two-head shifter ────────────────────────── */

/// Crossfade law used between the two read heads of a [`Shifter`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Xfade {
    /// Straight linear ramp — cheapest, slight amplitude dip mid-grain.
    Linear,
    /// Squared sine / squared cosine — constant power.
    SinSquared,
    /// Raised-cosine (half-Hann) window — softest grain edges.
    Hann,
}

impl Xfade {
    /// Maps a stepped parameter value to a law.
    pub fn from_index(index: u32) -> Self {
        match index {
            0 => Xfade::Linear,
            2 => Xfade::Hann,
            _ => Xfade::SinSquared,
        }
    }
}

/// Two-head windowed delay-line pitch shifter.
///
/// The read pointer moves through the delay line at `ratio` times the write
/// rate, so the material comes out transposed by `ratio`. A single moving head
/// would click at every wrap, so two heads run half a window apart and are
/// crossfaded: head A is faded out exactly where it wraps, head B takes over.
///
/// Latency is one window (both heads live between 0 and `window` samples
/// behind the write pointer).
#[derive(Debug, Clone)]
pub struct Shifter {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
    phase: f32,
    window: f32,
    shape: Xfade,
    ratio: f32,
}

impl Shifter {
    /// Empty shifter; call [`Shifter::resize`] before audio.
    pub fn new() -> Self {
        Self {
            buf: vec![0.0; 64],
            mask: 63,
            write: 0,
            phase: 0.0,
            window: 16.0,
            shape: Xfade::SinSquared,
            ratio: 1.0,
        }
    }

    /// Sizes the delay line for `window` samples of grain at `sample_rate`.
    pub fn resize(&mut self, window: usize, _sample_rate: f32) {
        let w = window.max(16);
        let size = (w * 2).next_power_of_two();
        self.buf = vec![0.0; size];
        self.mask = size - 1;
        self.write = 0;
        self.phase = 0.0;
        self.window = w as f32;
        self.ratio = 1.0;
    }

    /// Grain length in samples.
    pub fn window(&self) -> usize {
        self.window as usize
    }

    /// Changes the grain length without reallocating.
    ///
    /// The line is sized for the largest window in `prepare`; callers may move
    /// between windows up to that size on the audio thread.
    pub fn set_window(&mut self, window: usize) {
        let max = (self.buf.len() / 2).max(16);
        self.window = window.clamp(16, max) as f32;
    }

    /// Selects the crossfade law.
    pub fn set_shape(&mut self, shape: Xfade) {
        self.shape = shape;
    }

    /// Offsets the grain phase, used to decorrelate the two channels.
    pub fn set_phase(&mut self, phase: f32) {
        self.phase = phase.rem_euclid(1.0);
    }

    /// Clears the line without reallocating.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
        self.phase = 0.0;
        self.ratio = 1.0;
    }

    #[inline]
    fn gains(&self, t: f32) -> (f32, f32) {
        let g1 = match self.shape {
            Xfade::Linear => t,
            Xfade::SinSquared => {
                let s = (PI * 0.5 * t).sin();
                s * s
            }
            Xfade::Hann => 0.5 - 0.5 * (PI * t).cos(),
        };
        (g1, 1.0 - g1)
    }

    #[inline]
    fn read(&self, delay: f32) -> f32 {
        let pos = self.write as f32 - delay;
        let i = pos.floor();
        let frac = pos - i;
        let i0 = (i as i64 as usize) & self.mask;
        let i1 = i0.wrapping_sub(1) & self.mask;
        self.buf[i0] * (1.0 - frac) + self.buf[i1] * frac
    }

    /// Pushes one sample and returns one shifted sample.
    ///
    /// `ratio` is the transposition factor (`2^(semitones/12)`), clamped to a
    /// musically sane 1/8..8 so a wild automation lane cannot stall the head.
    #[inline]
    pub fn tick(&mut self, input: f32, ratio: f32) -> f32 {
        let r = if ratio.is_finite() {
            ratio.clamp(0.125, 8.0)
        } else {
            1.0
        };
        self.ratio = r;

        self.write = (self.write + 1) & self.mask;
        self.buf[self.write] = if input.is_finite() { input } else { 0.0 };

        let dp = (1.0 - r) / self.window;
        self.phase += dp;
        if self.phase >= 1.0 {
            self.phase -= 1.0;
        } else if self.phase < 0.0 {
            self.phase += 1.0;
        }

        let d1 = self.phase * self.window;
        let d2 = ((self.phase + 0.5) % 1.0) * self.window;
        let (g1, g2) = self.gains(self.phase);
        let a = self.read(d1);
        let b = self.read(d2);
        a * g1 + b * g2
    }
}

impl Default for Shifter {
    fn default() -> Self {
        Self::new()
    }
}

/* ───────────────────────────── detection ───────────────────────────── */

/// Control-rate autocorrelation pitch detector.
///
/// Input is decimated by four (with a one-pole anti-alias pre-filter), which
/// puts a 12 kHz analysis stream under a 1024-sample window and makes a full
/// 40..1500 Hz lag sweep cheap enough to run every control block.
#[derive(Debug, Clone)]
pub struct PitchDetector {
    ring: Vec<f32>,
    scratch: Vec<f32>,
    pos: usize,
    filled: usize,
    lp: f32,
    dec_phase: usize,
    dec_factor: usize,
    /// Most recent estimate in Hz, `0.0` before the first confident read.
    pub hz: f32,
    /// Normalised autocorrelation peak, `0.0..1.0`.
    pub confidence: f32,
}

impl PitchDetector {
    /// Empty detector; call [`PitchDetector::resize`] before audio.
    pub fn new() -> Self {
        Self {
            ring: vec![0.0; 1024],
            scratch: vec![0.0; 1024],
            pos: 0,
            filled: 0,
            lp: 0.0,
            dec_phase: 0,
            dec_factor: 4,
            hz: 0.0,
            confidence: 0.0,
        }
    }

    /// Sizes the analysis window for `sample_rate`.
    pub fn resize(&mut self, sample_rate: f32) {
        let n = ((sample_rate * 0.085) as usize).clamp(512, 2048);
        self.ring = vec![0.0; n];
        self.scratch = vec![0.0; n];
        self.pos = 0;
        self.filled = 0;
        self.lp = 0.0;
        self.dec_phase = 0;
        self.hz = 0.0;
        self.confidence = 0.0;
    }

    /// Clears history without reallocating.
    pub fn reset(&mut self) {
        self.ring.fill(0.0);
        self.scratch.fill(0.0);
        self.pos = 0;
        self.filled = 0;
        self.lp = 0.0;
        self.dec_phase = 0;
        self.hz = 0.0;
        self.confidence = 0.0;
    }

    /// Feeds one sample.
    #[inline]
    pub fn push(&mut self, x: f32) {
        let v = if x.is_finite() { x } else { 0.0 };
        self.lp += 0.35 * (v - self.lp);
        self.dec_phase += 1;
        if self.dec_phase >= self.dec_factor {
            self.dec_phase = 0;
            self.ring[self.pos] = self.lp;
            self.pos += 1;
            if self.pos >= self.ring.len() {
                self.pos = 0;
            }
            if self.filled < self.ring.len() {
                self.filled += 1;
            }
        }
    }

    /// Runs the lag sweep and updates [`PitchDetector::hz`] / `confidence`.
    ///
    /// Returns the estimate; leaves the previous value untouched when the
    /// window is not full or the signal is too quiet.
    pub fn analyze(&mut self, sample_rate: f32) -> f32 {
        let n = self.ring.len();
        if self.filled < n {
            return self.hz;
        }

        // Unroll the ring oldest-first.
        let split = self.pos;
        self.scratch[..n - split].copy_from_slice(&self.ring[split..]);
        self.scratch[n - split..].copy_from_slice(&self.ring[..split]);
        let x = &self.scratch;

        let energy: f32 = x.iter().map(|v| v * v).sum();
        let rms = (energy / n as f32).sqrt();
        if rms < 1e-4 {
            self.confidence *= 0.9;
            return self.hz;
        }

        let dec_sr = sample_rate / self.dec_factor as f32;
        let min_lag = ((dec_sr / 1500.0) as usize).max(2);
        let max_lag = ((dec_sr / 40.0) as usize).min(n / 2);

        let mut best_lag = 0usize;
        let mut best = 0.0f32;
        let mut prev = 0.0f32;
        let mut best_prev = 0.0f32;
        let mut best_next = 0.0f32;

        for lag in min_lag..max_lag {
            let mut sum = 0.0f32;
            for i in 0..(n - lag) {
                sum += x[i] * x[i + lag];
            }
            let r = sum / energy.max(1e-9);
            if r > best {
                best = r;
                best_lag = lag;
                best_prev = prev;
            }
            prev = r;
        }

        if best_lag == 0 || best < 0.25 {
            self.confidence *= 0.85;
            return self.hz;
        }

        // One look-ahead for the right shoulder of the peak.
        if best_lag + 1 < max_lag {
            let lag = best_lag + 1;
            let mut sum = 0.0f32;
            for i in 0..(n - lag) {
                sum += x[i] * x[i + lag];
            }
            best_next = sum / energy.max(1e-9);
        }

        let denom = best_prev - 2.0 * best + best_next;
        let delta = if denom.abs() > 1e-9 {
            (0.5 * (best_prev - best_next) / denom).clamp(-0.5, 0.5)
        } else {
            0.0
        };
        let lag = best_lag as f32 + delta;
        if lag > 0.0 {
            let hz = dec_sr / lag;
            if (40.0..=1500.0).contains(&hz) {
                self.hz = hz;
                self.confidence = best.clamp(0.0, 1.0);
            }
        }
        self.hz
    }
}

impl Default for PitchDetector {
    fn default() -> Self {
        Self::new()
    }
}

/* ─────────────────────────── Hilbert pair ──────────────────────────── */

/// Number of taps in the Hilbert FIR — odd, so the group delay is exact.
pub const HILBERT_TAPS: usize = 61;

/// 90° phase-shifting FIR used to form an analytic signal.
///
/// A type-III odd-length filter: `h[k] = 2/(π n)` for odd `n`, zero for even
/// `n`, Blackman-windowed to tame the passband ripple. Group delay is
/// `(HILBERT_TAPS - 1) / 2` samples.
#[derive(Debug, Clone)]
pub struct Hilbert {
    taps: [f32; HILBERT_TAPS],
    line: Vec<f32>,
    pos: usize,
}

impl Hilbert {
    /// Builds the coefficients for `sample_rate` (the filter is rate-agnostic
    /// in the digital domain; the argument is kept for symmetry).
    pub fn new(sample_rate: f32) -> Self {
        let mut taps = [0.0f32; HILBERT_TAPS];
        let m = (HILBERT_TAPS - 1) as f32 * 0.5;
        for (k, tap) in taps.iter_mut().enumerate() {
            let n = k as f32 - m;
            if n.abs() < 0.5 {
                continue;
            }
            let odd = (n.abs() as i32) % 2 == 1;
            if !odd {
                continue;
            }
            let w = 0.42 - 0.5 * (2.0 * PI * k as f32 / (HILBERT_TAPS as f32 - 1.0)).cos()
                + 0.08 * (4.0 * PI * k as f32 / (HILBERT_TAPS as f32 - 1.0)).cos();
            *tap = 2.0 / (PI * n) * w;
        }
        // The window costs roughly 8 dB of passband gain; normalise the taps to
        // unity at a mid-band reference so the quadrature path matches the
        // in-phase path in level.
        let sr = if sample_rate.is_finite() && sample_rate > 1000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let wref = 2.0 * PI * (sr * 0.0125) / sr;
        let (mut re, mut im) = (0.0f32, 0.0f32);
        for (k, &h) in taps.iter().enumerate() {
            re += h * (wref * k as f32).cos();
            im -= h * (wref * k as f32).sin();
        }
        let mag = (re * re + im * im).sqrt();
        if mag > 1e-6 {
            let g = 1.0 / mag;
            for tap in taps.iter_mut() {
                *tap *= g;
            }
        }
        Self {
            taps,
            line: vec![0.0; HILBERT_TAPS],
            pos: 0,
        }
    }

    /// Sizes the internal line; the coefficients are fixed.
    pub fn resize(&mut self, _sample_rate: f32) {
        self.line = vec![0.0; HILBERT_TAPS];
        self.pos = 0;
    }

    /// Clears history without reallocating.
    pub fn reset(&mut self) {
        self.line.fill(0.0);
        self.pos = 0;
    }

    /// Group delay in samples.
    pub fn latency(&self) -> usize {
        (HILBERT_TAPS - 1) / 2
    }

    /// Returns the 90°-shifted copy of the input.
    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        self.line[self.pos] = if x.is_finite() { x } else { 0.0 };
        let mut acc = 0.0f32;
        let mut idx = self.pos;
        for &h in self.taps.iter() {
            acc += h * self.line[idx];
            idx = if idx == 0 { HILBERT_TAPS - 1 } else { idx - 1 };
        }
        self.pos += 1;
        if self.pos >= HILBERT_TAPS {
            self.pos = 0;
        }
        acc
    }
}

/* ─────────────────────────── integer delay ─────────────────────────── */

/// Fixed-tap delay line with fractional read, used to time-align the in-phase
/// path with the Hilbert FIR's group delay.
#[derive(Debug, Clone)]
pub struct DelayLine {
    buf: Vec<f32>,
    mask: usize,
    write: usize,
}

impl DelayLine {
    /// Sizes the line to hold at least `len` samples.
    pub fn new(len: usize) -> Self {
        let size = len.max(4).next_power_of_two();
        Self {
            buf: vec![0.0; size],
            mask: size - 1,
            write: 0,
        }
    }

    /// Re-sizes without keeping history.
    pub fn resize(&mut self, len: usize) {
        let size = len.max(4).next_power_of_two();
        self.buf = vec![0.0; size];
        self.mask = size - 1;
        self.write = 0;
    }

    /// Clears the line.
    pub fn reset(&mut self) {
        self.buf.fill(0.0);
        self.write = 0;
    }

    /// Writes one sample and returns the sample `delay` steps back.
    #[inline]
    pub fn tick(&mut self, x: f32, delay: usize) -> f32 {
        self.write = (self.write + 1) & self.mask;
        self.buf[self.write] = if x.is_finite() { x } else { 0.0 };
        let d = delay.min(self.mask);
        let idx = self.write.wrapping_sub(d) & self.mask;
        self.buf[idx]
    }
}

/* ─────────────────────────────── biquad ────────────────────────────── */

/// Direct-form-II-transposed biquad, used for the formant-tilt approximation.
#[derive(Debug, Clone, Copy)]
pub struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    /// Pass-through.
    pub fn new() -> Self {
        Self {
            b0: 1.0,
            b1: 0.0,
            b2: 0.0,
            a1: 0.0,
            a2: 0.0,
            z1: 0.0,
            z2: 0.0,
        }
    }

    /// Clears the delay elements.
    pub fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }

    /// Configures a peaking EQ.
    pub fn peaking(&mut self, sample_rate: f32, freq: f32, q: f32, gain_db: f32) {
        let sr = sample_rate.max(1.0);
        let f = freq.clamp(20.0, sr * 0.45);
        let w0 = 2.0 * PI * f / sr;
        let cw = w0.cos();
        let sw = w0.sin();
        let alpha = sw / (2.0 * q.max(0.1));
        let a = 10f32.powf(gain_db / 40.0);
        let a0 = 1.0 + alpha / a;
        self.b0 = (1.0 + alpha * a) / a0;
        self.b1 = (-2.0 * cw) / a0;
        self.b2 = (1.0 - alpha * a) / a0;
        self.a1 = (-2.0 * cw) / a0;
        self.a2 = (1.0 - alpha / a) / a0;
    }

    /// Bypasses the filter.
    pub fn set_bypass(&mut self) {
        self.b0 = 1.0;
        self.b1 = 0.0;
        self.b2 = 0.0;
        self.a1 = 0.0;
        self.a2 = 0.0;
    }

    /// One sample in, one sample out.
    #[inline]
    pub fn tick(&mut self, x: f32) -> f32 {
        let v = if x.is_finite() { x } else { 0.0 };
        let y = self.b0 * v + self.z1;
        self.z1 = self.b1 * v - self.a1 * y + self.z2;
        self.z2 = self.b2 * v - self.a2 * y;
        if !y.is_finite() {
            self.z1 = 0.0;
            self.z2 = 0.0;
            return 0.0;
        }
        y
    }
}

impl Default for Biquad {
    fn default() -> Self {
        Self::new()
    }
}

/* ───────────────────────────── utilities ───────────────────────────── */

/// Transposition factor for a semitone offset.
#[inline]
pub fn semis_to_ratio(semitones: f32) -> f32 {
    if !semitones.is_finite() {
        return 1.0;
    }
    2f32.powf(semitones.clamp(-48.0, 48.0) / 12.0)
}

/// MIDI note number for a frequency, unrounded.
#[inline]
pub fn hz_to_midi(hz: f32) -> f32 {
    if !(hz.is_finite() && hz > 0.0) {
        return 69.0;
    }
    69.0 + 12.0 * (hz / 440.0).log2()
}

/// Frequency for a MIDI note number.
#[inline]
pub fn midi_to_hz(note: f32) -> f32 {
    if !note.is_finite() {
        return 440.0;
    }
    440.0 * 2f32.powf((note - 69.0) / 12.0)
}

/// Xorshift32 — allocation-free noise for the arpeggiator's random shape.
#[derive(Debug, Clone, Copy)]
pub struct Rng(u32);

impl Rng {
    /// Seeds the generator.
    pub fn new(seed: u32) -> Self {
        Self(seed | 1)
    }

    /// Next raw word.
    #[inline]
    pub fn next_u32(&mut self) -> u32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        x
    }

    /// Uniform in `0..n` (`n == 0` returns 0).
    #[inline]
    pub fn below(&mut self, n: usize) -> usize {
        if n == 0 {
            0
        } else {
            (self.next_u32() as usize) % n
        }
    }
}

/* ────────────────────────────── tests ──────────────────────────────── */

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shifter_passes_at_unity_ratio() {
        let mut s = Shifter::new();
        s.resize(256, 48_000.0);
        let mut last = 0.0;
        for i in 0..20_000 {
            let x = (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin();
            last = s.tick(x, 1.0);
        }
        assert!(last.is_finite());
        assert!(last.abs() < 2.0);
    }

    #[test]
    fn detector_finds_sine() {
        let mut d = PitchDetector::new();
        d.resize(48_000.0);
        for i in 0..48_000 {
            d.push((2.0 * PI * 445.0 * i as f32 / 48_000.0).sin());
        }
        let hz = d.analyze(48_000.0);
        assert!((hz - 445.0).abs() < 4.0, "got {hz}");
        assert!(d.confidence > 0.5);
    }

    #[test]
    fn hilbert_quadrature() {
        let mut h = Hilbert::new(48_000.0);
        let mut d = DelayLine::new(HILBERT_TAPS);
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for i in 0..8000 {
            let x = (2.0 * PI * 440.0 * i as f32 / 48_000.0).sin();
            // Time-align the in-phase path with the FIR's group delay.
            xs.push(d.tick(x, (HILBERT_TAPS - 1) / 2));
            ys.push(h.tick(x));
        }
        // Steady state: the aligned pair must be in quadrature, equal in power.
        let mut dot = 0.0f32;
        let mut ex = 0.0f32;
        let mut ey = 0.0f32;
        for i in 4000..8000 {
            dot += xs[i] * ys[i];
            ex += xs[i] * xs[i];
            ey += ys[i] * ys[i];
        }
        let cos_phi = dot / (ex.sqrt() * ey.sqrt()).max(1e-9);
        assert!(cos_phi.abs() < 0.03, "not quadrature: {cos_phi}");
        // A 61-tap Hilbert is only flat above roughly sr/(2 * taps); 440 Hz is
        // near the edge, so allow a few dB of low-end droop.
        let ratio = (ey / ex).sqrt();
        assert!((0.6..1.6).contains(&ratio), "gain mismatch: {ratio}");
    }

    #[test]
    fn rng_is_deterministic() {
        let mut a = Rng::new(7);
        let mut b = Rng::new(7);
        for _ in 0..16 {
            assert_eq!(a.next_u32(), b.next_u32());
        }
    }

    #[test]
    fn midi_roundtrip() {
        assert!((midi_to_hz(hz_to_midi(440.0)) - 440.0).abs() < 0.01);
        assert!((midi_to_hz(hz_to_midi(445.0)) - 445.0).abs() < 0.01);
    }
}
