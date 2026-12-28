//! Time and pitch manipulation for the offline editor.
//!
//! [`time_stretch`] is WSOLA: fixed synthesis hop, an analysis hop derived from
//! the stretch factor, and a local cross-correlation search that keeps the
//! overlap region phase-aligned. Pitch is preserved because no sample rate is
//! changed and the waveform periodicity survives the overlap-add.
//!
//! [`pitch_shift`] composes WSOLA with a band-limited resample, which is the
//! classic two-stage transposer.

use std::f32::consts::PI;

use crate::buffer::resample_ratio;

/// Stretches `samples` in time by `factor` while keeping pitch.
///
/// `factor > 1` lengthens, `factor < 1` shortens. Returns a copy for invalid or
/// near-unity factors.
pub fn time_stretch(samples: &[f32], sample_rate: u32, factor: f32) -> Vec<f32> {
    let _ = sample_rate;
    if samples.is_empty() || !factor.is_finite() || factor <= 0.0 {
        return samples.to_vec();
    }
    if (factor - 1.0).abs() < 1e-3 {
        return samples.to_vec();
    }
    let n = samples.len();
    let mut win = 1024usize;
    while win > 64 && win * 4 > n {
        win /= 2;
    }
    if win < 8 || n < 16 {
        return samples.to_vec();
    }
    let hop_s = (win / 2).max(1);
    let hop_a = ((hop_s as f32) / factor).max(1.0);
    let out_len = ((n as f32) * factor).round().max(1.0) as usize;
    let search = (win / 8).max(1);

    let hann: Vec<f32> = (0..win)
        .map(|i| {
            let t = i as f32 / (win - 1).max(1) as f32;
            0.5 - 0.5 * (2.0 * PI * t).cos()
        })
        .collect();

    let mut out = vec![0.0f32; out_len + win];
    let mut norm = vec![0.0f32; out_len + win];
    let mut prev_tail = vec![0.0f32; hop_s];

    let max_start = n.saturating_sub(win);
    let frames = out_len / hop_s + 1;

    for k in 0..frames {
        let nominal = (k as f32 * hop_a).round() as isize;
        let mut start = nominal.clamp(0, max_start as isize) as usize;

        if k > 0 && max_start > 0 {
            let lo = start.saturating_sub(search);
            let hi = (start + search).min(max_start);
            let mut best_score = f32::NEG_INFINITY;
            let mut best_pos = start;
            let mut p = lo;
            while p <= hi {
                let mut num = 0.0f32;
                let mut den = 0.0f32;
                for i in 0..hop_s {
                    let a = samples[p + i];
                    let b = prev_tail[i];
                    num += a * b;
                    den += a * a;
                }
                let score = if den > 1e-12 { num / den.sqrt() } else { 0.0 };
                if score > best_score {
                    best_score = score;
                    best_pos = p;
                }
                p += 1;
            }
            start = best_pos;
        }

        let out_pos = k * hop_s;
        for i in 0..win {
            let si = start + i;
            if si >= n {
                break;
            }
            let oi = out_pos + i;
            if oi >= out.len() {
                break;
            }
            out[oi] += samples[si] * hann[i];
            norm[oi] += hann[i];
        }
        for i in 0..hop_s {
            let si = start + hop_s + i;
            prev_tail[i] = if si < n { samples[si] } else { 0.0 };
        }
    }

    for (o, w) in out.iter_mut().zip(norm.iter()) {
        if *w > 1e-6 {
            *o /= *w;
        }
    }
    out.truncate(out_len);
    out
}

/// Shifts pitch by `semitones` without changing duration.
///
/// Stretches by the transposition ratio, then resamples back down by the same
/// ratio, which moves every partial up by `2^(semitones/12)`.
pub fn pitch_shift(samples: &[f32], sample_rate: u32, semitones: f32) -> Vec<f32> {
    if samples.is_empty() || !semitones.is_finite() {
        return samples.to_vec();
    }
    let ratio = 2f32.powf(semitones / 12.0);
    if !ratio.is_finite() || ratio <= 0.0 || (ratio - 1.0).abs() < 1e-4 {
        return samples.to_vec();
    }
    let stretched = time_stretch(samples, sample_rate, ratio);
    resample_ratio(&stretched, 1.0 / ratio as f64)
}

/// Reverses `samples`, runs them through a small Schroeder reverb, reverses again.
///
/// The reverb tail therefore arrives *before* the transient, which is the
/// reversed-reverb swell used on vocals and risers.
pub fn reverse_reverb(samples: &[f32], sample_rate: u32, secs: f32) -> Vec<f32> {
    if samples.is_empty() || sample_rate == 0 {
        return samples.to_vec();
    }
    let sr = sample_rate as f32;
    let secs = if secs.is_finite() {
        secs.clamp(0.01, 10.0)
    } else {
        0.5
    };
    let n = samples.len();
    let mut buf: Vec<f32> = samples.iter().rev().copied().collect();
    buf.resize(n, 0.0);

    // Four parallel feedback combs with mutually prime delays.
    let comb_secs = [0.0297f32, 0.0371, 0.0411, 0.0437];
    let mut acc = vec![0.0f32; n];
    for d in comb_secs {
        let delay = ((d * sr) as usize).max(1);
        let g = 0.5f32.powf(delay as f32 / (secs * sr).max(1.0));
        let mut line = vec![0.0f32; delay];
        let mut idx = 0usize;
        for i in 0..n {
            let y = line[idx];
            line[idx] = (buf[i] + y * g).clamp(-8.0, 8.0);
            acc[i] += y;
            idx += 1;
            if idx >= delay {
                idx = 0;
            }
        }
    }

    // Two serial allpass diffusers.
    let mut wet = acc;
    for d in [0.0050f32, 0.0017] {
        let delay = ((d * sr) as usize).max(1);
        let g = 0.5f32;
        let mut line = vec![0.0f32; delay];
        let mut idx = 0usize;
        for i in 0..n {
            let x = wet[i];
            let delayed = line[idx];
            let y = -g * x + delayed;
            line[idx] = (x + g * y).clamp(-8.0, 8.0);
            wet[i] = y;
            idx += 1;
            if idx >= delay {
                idx = 0;
            }
        }
    }

    let mut out = vec![0.0f32; n];
    for i in 0..n {
        out[i] = (buf[i] + wet[i] * 0.35).clamp(-8.0, 8.0);
    }
    out.reverse();
    out
}
