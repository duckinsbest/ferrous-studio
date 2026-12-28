//! Pitch detection, note segmentation, and scale snapping.
//!
//! Detection uses normalised autocorrelation with parabolic interpolation of
//! the winning lag. That is cheap, allocation-light and accurate to well under
//! a hertz on clean periodic material, which is what the offline editor needs.

/// Lowest detected frequency, in Hz.
pub const MIN_HZ: f32 = 55.0;
/// Highest detected frequency, in Hz.
pub const MAX_HZ: f32 = 2000.0;

/// One contiguous run of frames judged to share a pitch.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NoteSegment {
    /// First frame of the run.
    pub start_sample: usize,
    /// One past the last frame of the run.
    pub end_sample: usize,
    /// Detected frequency in Hz.
    pub hz: f32,
    /// Nearest MIDI note number.
    pub midi: u8,
    /// Deviation from that note, in cents, in `-50.0..50.0`.
    pub cents: f32,
}

/// Named scales expressed as semitone masks relative to a root.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scale {
    /// All twelve semitones.
    Chromatic,
    /// Ionian mode.
    Major,
    /// Natural minor (Aeolian).
    Minor,
    /// Minor with a raised seventh.
    HarmonicMinor,
    /// Major pentatonic.
    Pentatonic,
    /// Six-note blues scale.
    Blues,
    /// Dorian mode.
    Dorian,
}

impl Scale {
    /// Semitone mask indexed from the root: `true` means the degree is in scale.
    pub fn notes(self) -> [bool; 12] {
        let mut m = [false; 12];
        let degrees: &[usize] = match self {
            Scale::Chromatic => &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11],
            Scale::Major => &[0, 2, 4, 5, 7, 9, 11],
            Scale::Minor => &[0, 2, 3, 5, 7, 8, 10],
            Scale::HarmonicMinor => &[0, 2, 3, 5, 7, 8, 11],
            Scale::Pentatonic => &[0, 2, 4, 7, 9],
            Scale::Blues => &[0, 3, 5, 6, 7, 10],
            Scale::Dorian => &[0, 2, 3, 5, 7, 9, 10],
        };
        for &d in degrees {
            if d < 12 {
                m[d] = true;
            }
        }
        m
    }
}

/// Converts a frequency to a fractional MIDI note number (A4 = 69 = 440 Hz).
pub fn hz_to_midi(hz: f32) -> f32 {
    if !hz.is_finite() || hz <= 0.0 {
        return 0.0;
    }
    69.0 + 12.0 * (hz / 440.0).log2()
}

/// Converts a fractional MIDI note number back to Hz.
pub fn midi_to_hz(midi: f32) -> f32 {
    if !midi.is_finite() {
        return 0.0;
    }
    440.0 * 2f32.powf((midi - 69.0) / 12.0)
}

/// Estimates the fundamental frequency of `samples`.
///
/// Returns `None` for silence, DC-only input, or anything too short to hold a
/// couple of periods at [`MIN_HZ`].
pub fn detect_pitch(samples: &[f32], sample_rate: u32) -> Option<f32> {
    if sample_rate == 0 || samples.len() < 64 {
        return None;
    }
    let sr = sample_rate as f32;
    let window = samples.len().min(3072);
    let frame = &samples[..window];

    // Remove DC so a constant offset cannot dominate the correlation.
    let mean = frame.iter().map(|v| *v as f64).sum::<f64>() / window as f64;
    let x: Vec<f32> = frame.iter().map(|v| *v - mean as f32).collect();

    let mut peak = 0.0f32;
    for v in &x {
        peak = peak.max(v.abs());
    }
    if !peak.is_finite() || peak < 1e-6 {
        return None;
    }

    let min_lag = ((sr / MAX_HZ).floor() as usize).max(2);
    let max_lag = ((sr / MIN_HZ).ceil() as usize).min(window.saturating_sub(2));
    if max_lag <= min_lag + 2 {
        return None;
    }

    let lo = min_lag.saturating_sub(1).max(1);
    let hi = (max_lag + 1).min(window.saturating_sub(2));
    if hi <= lo {
        return None;
    }

    let mut r = vec![0.0f32; hi + 2];
    for lag in lo..=hi {
        let m = window - lag;
        let mut num = 0.0f64;
        let mut e1 = 0.0f64;
        let mut e2 = 0.0f64;
        for i in 0..m {
            let a = x[i] as f64;
            let b = x[i + lag] as f64;
            num += a * b;
            e1 += a * a;
            e2 += b * b;
        }
        let den = (e1 * e2).sqrt();
        r[lag] = if den > 1e-12 { (num / den) as f32 } else { 0.0 };
    }

    let mut best = 0.0f32;
    let mut best_lag = min_lag;
    for lag in min_lag..=max_lag {
        if r[lag] > best {
            best = r[lag];
            best_lag = lag;
        }
    }
    if best < 0.3 {
        return None;
    }

    // Prefer the first local maximum that is nearly as strong as the global
    // one; that is the fundamental rather than a sub-octave multiple.
    let mut chosen = best_lag;
    for lag in (min_lag + 1)..max_lag {
        if r[lag] >= 0.9 * best && r[lag] >= r[lag - 1] && r[lag] >= r[lag + 1] {
            chosen = lag;
            break;
        }
    }

    // Parabolic interpolation around the winning lag.
    let y0 = r[chosen - 1];
    let y1 = r[chosen];
    let y2 = r[chosen + 1];
    let denom = y0 - 2.0 * y1 + y2;
    let delta = if denom.abs() > 1e-9 {
        (0.5 * (y0 - y2) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let lag = chosen as f32 + delta;
    if lag <= 0.0 {
        return None;
    }
    let hz = sr / lag;
    if !hz.is_finite() || !(MIN_HZ..=MAX_HZ).contains(&hz) {
        return None;
    }
    Some(hz)
}

/// Splits `samples` into pitch-stable segments using a hop of `hop` frames.
///
/// Each analysis window is `min(samples.len(), 2048)` frames long. Silent or
/// unvoiced frames are skipped rather than emitted as gaps.
pub fn detect_notes(samples: &[f32], sample_rate: u32, hop: usize) -> Vec<NoteSegment> {
    let hop = hop.max(1);
    if samples.len() < 64 || sample_rate == 0 {
        return Vec::new();
    }
    let win = samples.len().min(2048).max(64);
    let mut out: Vec<NoteSegment> = Vec::new();
    let mut pos = 0usize;
    while pos + win <= samples.len() {
        if let Some(hz) = detect_pitch(&samples[pos..pos + win], sample_rate) {
            let m = hz_to_midi(hz);
            let midi = m.round().clamp(0.0, 127.0) as u8;
            let cents = ((m - midi as f32) * 100.0).clamp(-50.0, 50.0);
            match out.last_mut() {
                Some(last) if last.midi == midi => {
                    last.end_sample = pos + win;
                    last.hz = hz;
                }
                _ => out.push(NoteSegment {
                    start_sample: pos,
                    end_sample: pos + win,
                    hz,
                    midi,
                    cents,
                }),
            }
        }
        pos += hop;
    }
    out
}

/// Snaps a detuned note onto the nearest degree of `scale` rooted at `root`.
///
/// `midi` is the integer note and `cents` the offset. Ties resolve downward, so
/// C# in C major lands on C. The result is a fractional MIDI number.
pub fn snap_to_scale(midi: u8, cents: f32, root: u8, scale: Scale) -> f32 {
    let mask = scale.notes();
    let root = (root % 12) as i32;
    let cents = if cents.is_finite() { cents } else { 0.0 };
    let total = midi as f32 + cents / 100.0;
    let rounded = total.round();

    let mut best = rounded;
    let mut best_dist = f32::INFINITY;
    for d in 0..=6i32 {
        for sign in [-1i32, 1i32] {
            let cand = rounded as i32 + sign * d;
            let pc = (((cand - root) % 12) + 12) % 12;
            if mask[pc as usize] {
                let dist = (cand as f32 - total).abs();
                if dist < best_dist - 1e-6 {
                    best_dist = dist;
                    best = cand as f32;
                }
            }
        }
    }
    best.clamp(0.0, 127.0)
}

/// Convenience: the scale degree mask rotated for display, root first.
pub fn scale_degrees(scale: Scale, root: u8) -> Vec<u8> {
    let mask = scale.notes();
    let root = root % 12;
    (0..12u8)
        .filter(|s| mask[*s as usize])
        .map(|s| (root + s) % 12)
        .collect()
}
