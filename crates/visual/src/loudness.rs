//! ITU-R BS.1770-style loudness and true-peak measurement.
//!
//! Two biquads per channel form the K-weighting curve: a high shelf around
//! 1.68 kHz (+4 dB) followed by the RLB high-pass at 38 Hz. Loudness is
//! computed from mean square over 400 ms blocks with 100 ms hops, an absolute
//! gate at −70 LUFS and a relative gate 10 LU below the ungated mean.
//!
//! True peak is estimated with 4× oversampling using a windowed-sinc kernel.

use std::f64::consts::PI;

/// Silence floor used when converting to dB where a finite value is required.
pub const SILENCE_LUFS: f32 = -120.0;

/// One measurement frame.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Loudness {
    /// Gated integrated loudness in LUFS; `-inf` for silence.
    pub integrated_lufs: f32,
    /// Last 400 ms in LUFS; `-inf` when the input is shorter than 400 ms.
    pub momentary_lufs: f32,
    /// Last 3 s in LUFS; `-inf` when the input is shorter than 3 s.
    pub short_term_lufs: f32,
    /// Highest interpolated sample peak in dBTP; `-inf` for silence.
    pub true_peak_db: f32,
}

impl Loudness {
    /// A silent frame: every field at negative infinity.
    pub fn silent() -> Self {
        Self {
            integrated_lufs: f32::NEG_INFINITY,
            momentary_lufs: f32::NEG_INFINITY,
            short_term_lufs: f32::NEG_INFINITY,
            true_peak_db: f32::NEG_INFINITY,
        }
    }
}

/// Direct-form-II transposed biquad.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    pub(crate) fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    pub(crate) fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

/// RBJ high-shelf section.
fn high_shelf(sample_rate: f32, f0: f32, gain_db: f32, q: f32) -> Biquad {
    let sr = sample_rate.max(1000.0);
    let a = 10f32.powf(gain_db / 40.0);
    let w0 = 2.0 * PI as f32 * f0.min(sr * 0.45) / sr;
    let cosw = w0.cos();
    let alpha = w0.sin() / (2.0 * q.max(1e-4));
    let sqrt_a = a.sqrt();
    let a0 = (a + 1.0) - (a - 1.0) * cosw + 2.0 * sqrt_a * alpha;
    let b0 = a * ((a + 1.0) + (a - 1.0) * cosw + 2.0 * sqrt_a * alpha);
    let b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cosw);
    let b2 = a * ((a + 1.0) + (a - 1.0) * cosw - 2.0 * sqrt_a * alpha);
    let a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cosw);
    let a2 = (a + 1.0) - (a - 1.0) * cosw - 2.0 * sqrt_a * alpha;
    Biquad {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
        z1: 0.0,
        z2: 0.0,
    }
}

/// RBJ high-pass section.
fn high_pass(sample_rate: f32, f0: f32, q: f32) -> Biquad {
    let sr = sample_rate.max(1000.0);
    let w0 = 2.0 * PI as f32 * f0.min(sr * 0.45) / sr;
    let cosw = w0.cos();
    let alpha = w0.sin() / (2.0 * q.max(1e-4));
    let a0 = 1.0 + alpha;
    let b0 = (1.0 + cosw) * 0.5;
    let b1 = -(1.0 + cosw);
    let b2 = (1.0 + cosw) * 0.5;
    let a1 = -2.0 * cosw;
    let a2 = 1.0 - alpha;
    Biquad {
        b0: b0 / a0,
        b1: b1 / a0,
        b2: b2 / a0,
        a1: a1 / a0,
        a2: a2 / a0,
        z1: 0.0,
        z2: 0.0,
    }
}

/// K-weighting filters for `sample_rate`, in processing order.
pub(crate) fn k_filters(sample_rate: f32) -> (Biquad, Biquad) {
    (
        high_shelf(sample_rate, 1681.974_4, 3.999_843_7, 0.707_175_2),
        high_pass(sample_rate, 38.135_47, 0.500_327_04),
    )
}

/// Converts a mean-square value to LUFS.
pub(crate) fn lufs_from_ms(ms: f32) -> f32 {
    if ms > 0.0 && ms.is_finite() {
        -0.691 + 10.0 * ms.log10()
    } else {
        f32::NEG_INFINITY
    }
}

/// Integrated loudness with BS.1770 gating.
pub(crate) fn integrated_from_blocks(blocks: &[f32]) -> f32 {
    let mut abs_sum = 0.0f64;
    let mut abs_count = 0usize;
    for &l in blocks {
        if l.is_finite() && l > -70.0 {
            abs_sum += 10f64.powf(l as f64 / 10.0);
            abs_count += 1;
        }
    }
    if abs_count == 0 {
        return f32::NEG_INFINITY;
    }
    let abs_mean = (abs_sum / abs_count as f64) as f32;
    let rel_gate = lufs_from_ms(abs_mean) - 10.0;
    let mut gated_sum = 0.0f64;
    let mut gated_count = 0usize;
    for &l in blocks {
        if l.is_finite() && l > -70.0 && l > rel_gate {
            gated_sum += 10f64.powf(l as f64 / 10.0);
            gated_count += 1;
        }
    }
    if gated_count == 0 {
        return lufs_from_ms(abs_mean);
    }
    lufs_from_ms((gated_sum / gated_count as f64) as f32)
}

/// Estimates the true peak (linear) of interleaved audio with 4× oversampling.
pub(crate) fn true_peak_estimate(samples: &[f32], channels: usize) -> f32 {
    let ch = channels.max(1);
    if samples.is_empty() {
        return 0.0;
    }
    let frames = samples.len() / ch;
    if frames == 0 {
        return 0.0;
    }
    const HALF: isize = 8;
    const PHASES: usize = 4;
    let mut peak = 0.0f32;
    for c in 0..ch {
        for i in 0..frames {
            let raw = samples[i * ch + c].abs();
            if raw.is_finite() {
                peak = peak.max(raw);
            }
        }
        for i in 0..frames {
            for p in 1..PHASES {
                let frac = p as f64 / PHASES as f64;
                let mut acc = 0.0f64;
                let mut norm = 0.0f64;
                for k in (-HALF + 1)..=HALF {
                    let idx = (i as isize + k).clamp(0, frames as isize - 1) as usize;
                    let x = samples[idx * ch + c] as f64;
                    let t = k as f64 - frac;
                    let sinc = if t.abs() < 1e-12 {
                        1.0
                    } else {
                        (PI * t).sin() / (PI * t)
                    };
                    let width = (2 * HALF + 1) as f64;
                    let wpos = (k + HALF) as f64 / (width - 1.0);
                    let w = 0.42 - 0.5 * (2.0 * PI * wpos).cos() + 0.08 * (4.0 * PI * wpos).cos();
                    let h = sinc * w;
                    acc += x * h;
                    norm += h;
                }
                if norm.abs() > 1e-9 {
                    let v = (acc / norm).abs();
                    if v.is_finite() {
                        peak = peak.max(v as f32);
                    }
                }
            }
        }
    }
    peak
}

/// Measures `samples` (interleaved, `channels` wide) at `sample_rate`.
pub fn measure(samples: &[f32], sample_rate: u32, channels: usize) -> Loudness {
    let ch = channels.max(1);
    let sr = sample_rate.max(1000) as f32;
    let frames = samples.len() / ch;
    if frames == 0 {
        return Loudness::silent();
    }

    let (s1, s2) = k_filters(sr);
    let mut f1 = vec![s1; ch];
    let mut f2 = vec![s2; ch];
    let mut weighted = Vec::with_capacity(frames);
    for i in 0..frames {
        let mut acc = 0.0f32;
        for c in 0..ch {
            let x = samples[i * ch + c];
            let y = f2[c].process(f1[c].process(x));
            acc += y * y;
        }
        weighted.push(if acc.is_finite() { acc } else { 0.0 });
    }

    let block = ((0.4 * sr) as usize).max(1);
    let hop = ((0.1 * sr) as usize).max(1);
    let mut blocks = Vec::new();
    if frames >= block {
        let mut start = 0usize;
        while start + block <= frames {
            let sum: f32 = weighted[start..start + block].iter().sum();
            blocks.push(lufs_from_ms(sum / block as f32));
            start += hop;
        }
    }
    let integrated = integrated_from_blocks(&blocks);

    let momentary = if frames >= block {
        let sum: f32 = weighted[frames - block..].iter().sum();
        lufs_from_ms(sum / block as f32)
    } else {
        f32::NEG_INFINITY
    };

    let st_block = ((3.0 * sr) as usize).max(1);
    let short_term = if frames >= st_block {
        let sum: f32 = weighted[frames - st_block..].iter().sum();
        lufs_from_ms(sum / st_block as f32)
    } else {
        f32::NEG_INFINITY
    };

    let tp = true_peak_estimate(samples, ch);
    let true_peak_db = if tp > 0.0 {
        20.0 * tp.log10()
    } else {
        f32::NEG_INFINITY
    };

    Loudness {
        integrated_lufs: integrated,
        momentary_lufs: momentary,
        short_term_lufs: short_term,
        true_peak_db,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine_stereo(freq: f32, amp: f32, sr: u32, secs: f32) -> Vec<f32> {
        let frames = (sr as f32 * secs) as usize;
        let mut out = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let s = amp * (2.0 * PI * freq * i as f32 / sr as f32 + PI * 0.5).sin();
            out.push(s);
            out.push(s);
        }
        out
    }

    #[test]
    fn minus_twenty_dbfs_sine_reads_about_minus_twenty_lufs() {
        let l = measure(&sine_stereo(1000.0, 0.1, 48_000, 5.0), 48_000, 2);
        assert!(
            (l.integrated_lufs + 20.0).abs() < 3.0,
            "integrated {}",
            l.integrated_lufs
        );
        assert!(
            (l.momentary_lufs + 20.0).abs() < 3.0,
            "momentary {}",
            l.momentary_lufs
        );
        assert!(
            (l.short_term_lufs + 20.0).abs() < 3.0,
            "short {}",
            l.short_term_lufs
        );
    }

    #[test]
    fn silence_is_negative_infinity() {
        let l = measure(&[0.0; 48_000], 48_000, 2);
        assert!(l.integrated_lufs.is_infinite() && l.integrated_lufs < 0.0);
        assert!(l.momentary_lufs.is_infinite() && l.momentary_lufs < 0.0);
        assert!(l.true_peak_db.is_infinite() && l.true_peak_db < 0.0);
    }

    #[test]
    fn zero_dbfs_true_peak_is_at_least_zero_dbtp() {
        let s = sine_stereo(1000.0, 1.0, 48_000, 0.5);
        let l = measure(&s, 48_000, 2);
        assert!(l.true_peak_db >= 0.0, "true peak {}", l.true_peak_db);
    }

    #[test]
    fn filters_are_stable_at_common_rates() {
        for sr in [44_100.0f32, 48_000.0, 96_000.0, 192_000.0] {
            let (mut a, mut b) = k_filters(sr);
            let mut last = 0.0f32;
            for i in 0..4800 {
                let x = (2.0 * PI as f32 * 1000.0 * i as f32 / sr).sin() * 0.5;
                last = b.process(a.process(x));
                assert!(last.is_finite());
            }
            assert!(last.abs() < 2.0, "sr {sr} unstable: {last}");
        }
    }
}
