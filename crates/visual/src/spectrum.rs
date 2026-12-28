//! Magnitude spectrum analysis.
//!
//! [`Spectrum::bins`] stores single-sided linear magnitude, normalised for the
//! window's coherent gain so a full-scale sine reads about `1.0` at its peak
//! bin. Frequencies above Nyquist are folded away: bin `k` sits at
//! `k * sample_rate / (2 * bins.len())`.

use crate::fft::{self, WindowKind};

/// Floor used by [`Spectrum::magnitude_db`] so silence never returns `-inf`.
pub const MIN_DB: f32 = -120.0;

/// One analysed frame.
#[derive(Debug, Clone, PartialEq)]
pub struct Spectrum {
    /// Single-sided linear magnitudes, `fft_size / 2` entries.
    pub bins: Vec<f32>,
    /// Sample rate the frame was captured at.
    pub sample_rate: u32,
}

impl Spectrum {
    /// Spacing between adjacent bins in Hz.
    pub fn bin_hz(&self) -> f32 {
        if self.bins.is_empty() {
            0.0
        } else {
            self.sample_rate as f32 / (2.0 * self.bins.len() as f32)
        }
    }

    /// Magnitude at `hz` in dB, clamped to [`MIN_DB`].
    ///
    /// The nearest bin is used; values outside the spectrum clamp to the
    /// first/last bin.
    pub fn magnitude_db(&self, hz: f32) -> f32 {
        if self.bins.is_empty() || !hz.is_finite() {
            return MIN_DB;
        }
        let bh = self.bin_hz();
        if bh <= 0.0 {
            return MIN_DB;
        }
        let idx = (hz / bh).round() as isize;
        let idx = idx.clamp(0, self.bins.len() as isize - 1) as usize;
        let mag = self.bins[idx];
        if !mag.is_finite() || mag <= 0.0 {
            MIN_DB
        } else {
            (20.0 * mag.log10()).max(MIN_DB)
        }
    }

    /// Total energy: the sum of squared magnitudes over every bin.
    pub fn total_energy(&self) -> f32 {
        self.bins.iter().map(|m| m * m).sum()
    }

    /// Energy per band for a bar display.
    ///
    /// `edges_hz` are band boundaries in ascending order; the result has
    /// `edges_hz.len() - 1` entries. A bin belongs to the band whose upper edge
    /// it falls below, and the final band also takes the Nyquist bin. Bins
    /// below the first edge are ignored, so passing `0.0` as the first edge
    /// makes the energies sum exactly to [`Spectrum::total_energy`].
    pub fn band_energies(&self, edges_hz: &[f32]) -> Vec<f32> {
        if edges_hz.len() < 2 {
            return Vec::new();
        }
        let mut out = vec![0.0f32; edges_hz.len() - 1];
        self.accumulate_bands(edges_hz, &mut out);
        out
    }

    /// Fills an existing band-energy buffer, avoiding allocation.
    ///
    /// `out` must be `edges_hz.len() - 1` long. Extra entries are left alone.
    pub fn accumulate_bands(&self, edges_hz: &[f32], out: &mut [f32]) {
        if edges_hz.len() < 2 || out.is_empty() {
            return;
        }
        let bands = edges_hz.len() - 1;
        let bh = self.bin_hz();
        let clear_to = bands.min(out.len());
        for slot in out[..clear_to].iter_mut() {
            *slot = 0.0;
        }
        if bh <= 0.0 {
            return;
        }
        for (k, &m) in self.bins.iter().enumerate() {
            let f = k as f32 * bh;
            if f < edges_hz[0] {
                continue;
            }
            let mut band = bands - 1;
            for b in 0..bands {
                if f < edges_hz[b + 1] {
                    band = b;
                    break;
                }
            }
            if band < out.len() {
                out[band] += m * m;
            }
        }
    }

    /// Spectral centroid in Hz (energy-weighted mean frequency).
    pub fn centroid_hz(&self) -> f32 {
        let bh = self.bin_hz();
        let mut num = 0.0f64;
        let mut den = 0.0f64;
        for (k, &m) in self.bins.iter().enumerate() {
            let p = (m as f64) * (m as f64);
            num += p * (k as f64 * bh as f64);
            den += p;
        }
        if den <= 0.0 {
            0.0
        } else {
            (num / den) as f32
        }
    }

    /// Frequency below which `pct` percent of the energy lies.
    ///
    /// `pct` is clamped to `0..=100`.
    pub fn rolloff_hz(&self, pct: f32) -> f32 {
        let total = self.total_energy();
        if total <= 0.0 {
            return 0.0;
        }
        let target = total * (pct.clamp(0.0, 100.0) / 100.0);
        let bh = self.bin_hz();
        let mut acc = 0.0f32;
        for (k, &m) in self.bins.iter().enumerate() {
            acc += m * m;
            if acc >= target {
                return k as f32 * bh;
            }
        }
        (self.bins.len().saturating_sub(1)) as f32 * bh
    }

    /// Spectral flatness in `0..1`: geometric mean over arithmetic mean of
    /// bin power. Near `0` for tonal material, near `1` for noise.
    pub fn flatness(&self) -> f32 {
        if self.bins.is_empty() {
            return 0.0;
        }
        let n = self.bins.len() as f64;
        let mut log_sum = 0.0f64;
        let mut lin_sum = 0.0f64;
        for &m in &self.bins {
            let p = ((m as f64) * (m as f64)).max(1e-20);
            log_sum += p.ln();
            lin_sum += p;
        }
        let geo = (log_sum / n).exp();
        let arith = lin_sum / n;
        if arith <= 0.0 {
            0.0
        } else {
            (geo / arith).clamp(0.0, 1.0) as f32
        }
    }
}

/// Analyses up to `fft_size` samples into a [`Spectrum`].
///
/// A non-power-of-two `fft_size` is rounded up to the next power of two.
/// Shorter input is zero-padded; longer input uses the first `fft_size`
/// samples.
pub fn analyse(samples: &[f32], sample_rate: u32, fft_size: usize, window: WindowKind) -> Spectrum {
    let n = fft_size.max(2).next_power_of_two();
    let mut re = vec![0.0f32; n];
    let mut im = vec![0.0f32; n];
    let mut w = vec![0.0f32; n];
    fft::window(window, n, &mut w);
    let gain: f32 = w.iter().sum();
    let gain = if gain.abs() < 1e-9 { 1.0 } else { gain };

    for i in 0..n {
        re[i] = samples.get(i).copied().unwrap_or(0.0) * w[i];
    }
    fft::fft(&mut re, &mut im);

    let half = n / 2;
    let mut bins = Vec::with_capacity(half);
    for k in 0..half {
        let mag = (re[k] * re[k] + im[k] * im[k]).sqrt();
        let scale = if k == 0 || k + 1 == half {
            1.0 / gain
        } else {
            2.0 / gain
        };
        let v = mag * scale;
        bins.push(if v.is_finite() { v } else { 0.0 });
    }
    Spectrum { bins, sample_rate }
}

/// Log-spaced band edges from `lo_hz` to `hi_hz` inclusive, `bands + 1` values.
pub fn log_edges(lo_hz: f32, hi_hz: f32, bands: usize) -> Vec<f32> {
    let bands = bands.max(1);
    let lo = lo_hz.max(1.0);
    let hi = hi_hz.max(lo * 1.0001);
    let ratio = (hi / lo).ln();
    (0..=bands)
        .map(|i| lo * (ratio * i as f32 / bands as f32).exp())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn sine(freq: f32, sr: u32, n: usize, amp: f32) -> Vec<f32> {
        (0..n)
            .map(|i| amp * (2.0 * PI * freq * i as f32 / sr as f32).sin())
            .collect()
    }

    #[test]
    fn peak_lands_on_one_khz_bin() {
        let sr = 48_000;
        let n = 2048;
        let spec = analyse(&sine(1000.0, sr, n, 0.8), sr, n, WindowKind::Hann);
        let bh = spec.bin_hz();
        let peak = spec
            .bins
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        let expect = (1000.0 / bh).round() as usize;
        assert!(
            peak.abs_diff(expect) <= 1,
            "peak bin {peak}, expected {expect} (bin {bh} Hz)"
        );
        let centroid = spec.centroid_hz();
        assert!((centroid - 1000.0).abs() < 60.0, "centroid {centroid}");
    }

    #[test]
    fn band_energies_sum_to_total() {
        let sr = 48_000;
        let n = 1024;
        let spec = analyse(&sine(440.0, sr, n, 0.5), sr, n, WindowKind::Hann);
        let mut edges = log_edges(20.0, sr as f32 / 2.0, 15);
        edges.insert(0, 0.0);
        let bands = spec.band_energies(&edges);
        assert_eq!(bands.len(), 16);
        let sum: f32 = bands.iter().sum();
        let total = spec.total_energy();
        assert!(total > 0.0);
        assert!(
            (sum - total).abs() / total < 1e-5,
            "sum {sum} total {total}"
        );
    }

    #[test]
    fn magnitude_db_and_helpers_are_finite() {
        let spec = analyse(&[0.0; 512], 44_100, 512, WindowKind::Blackman);
        assert_eq!(spec.magnitude_db(1000.0), MIN_DB);
        assert_eq!(spec.centroid_hz(), 0.0);
        assert_eq!(spec.rolloff_hz(0.95), 0.0);
        assert!(spec.flatness().is_finite());
    }
}
