//! `studio.ferrous.spectroman` — spectrum analyser with a local FFT.
//!
//! Audio passes through untouched. Analysis runs on the hand-written radix-2
//! transform in [`crate::fft`]; the result is a set of log-spaced bands,
//! dB-normalised into `0..1`, plus a peak-hold layer with a decay rate.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::fft::{fft, hann_into};
use crate::{log_smooth, smooth, stepped};

/// Parameter id: FFT size, one of 512 / 1024 / 2048 / 4096 / 8192.
pub const P_FFT_SIZE: u32 = 0;
/// Parameter id: temporal smoothing `0..=1`.
pub const P_SMOOTHING: u32 = 1;
/// Parameter id: spectral tilt in dB per octave.
pub const P_TILT: u32 = 2;
/// Parameter id: display floor in dB.
pub const P_FLOOR: u32 = 3;
/// Parameter id: peak-hold decay in dB per second.
pub const P_PEAK_DECAY: u32 = 4;
/// Parameter id: number of display bands, `8..=32`.
pub const P_BAND_COUNT: u32 = 5;

/// Smallest supported FFT length.
pub const MIN_FFT: usize = 512;
/// Largest supported FFT length.
pub const MAX_FFT: usize = 8192;
/// Hard cap on display bands; `bands()` never returns more than this.
pub const MAX_BANDS: usize = 32;
/// Smallest display band count.
pub const MIN_BANDS: usize = 8;
/// Lowest analysed frequency in Hz.
pub const F_MIN: f32 = 20.0;
/// Highest analysed frequency in Hz.
pub const F_MAX: f32 = 20_000.0;

/// Descriptor for Spectroman.
pub struct SpectromanPlugin {
    info: PluginInfo,
}

impl Default for SpectromanPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectromanPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.spectroman"),
                name: String::from("Spectroman"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through spectrum analyser: 32 log bands, tilt, smoothing and peak hold on a local FFT.",
                ),
                params: vec![
                    stepped(P_FFT_SIZE, "FFT Size", 512.0, 8192.0, 2048.0, 5),
                    smooth(P_SMOOTHING, "Smoothing", "", 0.0, 1.0, 0.4),
                    crate::bipolar(P_TILT, "Tilt", "dB/oct", -6.0, 6.0, 0.0),
                    smooth(P_FLOOR, "Floor", "dB", -140.0, -20.0, -90.0),
                    log_smooth(P_PEAK_DECAY, "Peak Decay", "dB/s", 0.0, 60.0, 12.0),
                    stepped(P_BAND_COUNT, "Band Count", 8.0, 32.0, 32.0, 25),
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for SpectromanPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SpectromanProcessor::new())
    }
}

/// Live analyser. Pass-through for audio, analysis on demand.
pub struct SpectromanProcessor {
    fft_size: usize,
    smoothing: f32,
    tilt: f32,
    floor_db: f32,
    peak_decay: f32,
    band_count: usize,
    sample_rate: f32,

    window: Vec<f64>,
    ring: Vec<f64>,
    ring_pos: usize,
    re: Vec<f64>,
    im: Vec<f64>,
    mag: Vec<f64>,

    bands: Vec<f32>,
    peaks: Vec<f32>,
    edges: Vec<f32>,
}

impl Default for SpectromanProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectromanProcessor {
    /// Fresh analyser: 2048-point FFT, 32 bands, 48 kHz assumed until `prepare`.
    pub fn new() -> Self {
        let mut p = Self {
            fft_size: 2048,
            smoothing: 0.4,
            tilt: 0.0,
            floor_db: -90.0,
            peak_decay: 12.0,
            band_count: MAX_BANDS,
            sample_rate: 48_000.0,
            window: Vec::new(),
            ring: Vec::new(),
            ring_pos: 0,
            re: Vec::new(),
            im: Vec::new(),
            mag: Vec::new(),
            bands: vec![0.0; MAX_BANDS],
            peaks: vec![0.0; MAX_BANDS],
            edges: vec![0.0; MAX_BANDS + 1],
        };
        p.reconfigure();
        p
    }

    /// Rebuilds every derived buffer. Called from `new` and `set_param` only —
    /// never from `process`.
    fn reconfigure(&mut self) {
        let n = self.fft_size.clamp(MIN_FFT, MAX_FFT);
        self.fft_size = n;
        self.band_count = self.band_count.clamp(MIN_BANDS, MAX_BANDS);

        self.window = vec![0.0; n];
        hann_into(&mut self.window);
        self.ring = vec![0.0; n];
        self.ring_pos = 0;
        self.re = vec![0.0; n];
        self.im = vec![0.0; n];
        self.mag = vec![0.0; n / 2 + 1];

        self.rebuild_edges();
        self.bands.iter_mut().for_each(|b| *b = 0.0);
        self.peaks.iter_mut().for_each(|b| *b = 0.0);
    }

    fn rebuild_edges(&mut self) {
        let nyquist = self.sample_rate * 0.5;
        let f_max = F_MAX.min(nyquist).max(F_MIN * 2.0);
        let count = self.band_count;
        self.edges.resize(count + 1, 0.0);
        let ratio = (f_max / F_MIN).ln();
        for i in 0..=count {
            let t = i as f32 / count as f32;
            self.edges[i] = F_MIN * (ratio * t).exp();
        }
        self.edges[count] = f_max;
    }

    /// FFT length currently in use.
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// Number of bands currently exposed.
    pub fn band_count(&self) -> usize {
        self.band_count
    }

    /// Band edges in Hz; `band_count + 1` entries, ascending.
    pub fn band_edges(&self) -> &[f32] {
        &self.edges[..self.band_count + 1]
    }

    /// Normalised band magnitudes, `0..1`, `band_count` long.
    pub fn bands(&self) -> &[f32] {
        &self.bands[..self.band_count]
    }

    /// Peak-hold band magnitudes with decay, `band_count` long.
    pub fn peak_bands(&self) -> &[f32] {
        &self.peaks[..self.band_count]
    }

    /// Index of the band containing `freq`, if it falls inside the analysed range.
    pub fn band_index_for(&self, freq: f32) -> Option<usize> {
        if !freq.is_finite() || freq < F_MIN {
            return None;
        }
        let edges = self.band_edges();
        let last = self.band_count;
        if freq >= edges[last] {
            return None;
        }
        for i in 0..last {
            if freq >= edges[i] && freq < edges[i + 1] {
                return Some(i);
            }
        }
        None
    }

    /// Analyses `samples`, updating [`SpectromanProcessor::bands`] and the peaks.
    ///
    /// Shorter inputs are zero-padded at the front; longer ones use the tail.
    /// No allocation happens here — every buffer is preallocated.
    pub fn analyse(&mut self, samples: &[f32]) {
        let n = self.fft_size;
        if n == 0 || self.re.len() != n {
            return;
        }
        let take = samples.len().min(n);
        let start = samples.len() - take;
        for i in 0..n {
            self.re[i] = 0.0;
            self.im[i] = 0.0;
        }
        for i in 0..take {
            let s = samples[start + i];
            let v = if s.is_finite() { s as f64 } else { 0.0 };
            self.re[n - take + i] = v * self.window[n - take + i];
        }
        self.transform();
        let dt = n as f32 / self.sample_rate.max(1.0);
        self.update_bands(dt);
    }

    /// Windowed transform of the ring contents, used by `process`.
    fn transform_ring(&mut self) {
        let n = self.fft_size;
        if n == 0 || self.ring.len() != n {
            return;
        }
        for i in 0..n {
            self.re[i] = self.ring[i] * self.window[i];
            self.im[i] = 0.0;
        }
        self.transform();
        let dt = n as f32 / self.sample_rate.max(1.0);
        self.update_bands(dt);
    }

    fn transform(&mut self) {
        fft(&mut self.re, &mut self.im);
        let bins = self.mag.len();
        let n = self.re.len();
        // Undo the Hann coherent gain (0.5) and the one-sided factor (2) so a
        // full-scale sine reads 0 dBFS: 2 / (n * 0.5) == 4 / n.
        let scale = if n > 0 { 4.0 / n as f64 } else { 0.0 };
        for k in 0..bins.min(n) {
            let re = self.re[k];
            let im = self.im[k];
            let m = (re * re + im * im).sqrt() * scale;
            self.mag[k] = if m.is_finite() { m } else { 0.0 };
        }
    }

    fn update_bands(&mut self, dt_secs: f32) {
        let n = self.fft_size;
        if n == 0 {
            return;
        }
        let sr = if self.sample_rate.is_finite() && self.sample_rate > 0.0 {
            self.sample_rate
        } else {
            48_000.0
        };
        let bin_hz = sr / n as f32;
        let span = (-self.floor_db).max(1.0);
        let smooth = self.smoothing.clamp(0.0, 0.999);
        let decay_norm = (self.peak_decay.max(0.0) * dt_secs / span).clamp(0.0, 1.0);
        let count = self.band_count;
        let bins = self.mag.len();

        for b in 0..count {
            let lo = self.edges[b];
            let hi = self.edges[b + 1];
            let mut peak = 0.0f64;
            let mut first = ((lo / bin_hz).ceil() as usize).max(1);
            let last = ((hi / bin_hz).floor() as usize).min(bins.saturating_sub(1));
            if first > last {
                first = last;
            }
            for k in first..=last {
                let m = self.mag[k];
                if m > peak {
                    peak = m;
                }
            }
            let db = 20.0 * peak.max(1e-12).log10();
            let centre = (lo * hi).max(1.0).sqrt();
            let tilt_db = self.tilt * (centre / 1000.0).log2();
            let norm = (((db + tilt_db as f64) - self.floor_db as f64) / span as f64) as f32;
            let norm = if norm.is_finite() {
                norm.clamp(0.0, 1.0)
            } else {
                0.0
            };

            let prev = self.bands[b];
            let next = prev + (norm - prev) * (1.0 - smooth);
            self.bands[b] = if next.is_finite() {
                next.clamp(0.0, 1.0)
            } else {
                0.0
            };

            let held = (self.peaks[b] - decay_norm).max(self.bands[b]);
            self.peaks[b] = if held.is_finite() {
                held.clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
}

impl Processor for SpectromanProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.rebuild_edges();
        self.ring_pos = 0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let n = self.fft_size;
        if n == 0 || self.ring.len() != n {
            return;
        }
        for i in 0..frames {
            let s = buffer.left[i];
            self.ring[self.ring_pos] = if s.is_finite() { s as f64 } else { 0.0 };
            self.ring_pos += 1;
            if self.ring_pos >= n {
                self.ring_pos = 0;
                self.transform_ring();
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_FFT_SIZE => {
                let v = crate::finite_or(value, 2048.0).clamp(MIN_FFT as f32, MAX_FFT as f32);
                let n = crate::fft::next_power_of_two(v.max(1.0) as usize).clamp(MIN_FFT, MAX_FFT);
                if n != self.fft_size {
                    self.fft_size = n;
                    self.reconfigure();
                }
            }
            P_SMOOTHING => self.smoothing = crate::finite_or(value, 0.4).clamp(0.0, 1.0),
            P_TILT => self.tilt = crate::finite_or(value, 0.0).clamp(-6.0, 6.0),
            P_FLOOR => self.floor_db = crate::finite_or(value, -90.0).clamp(-140.0, -20.0),
            P_PEAK_DECAY => self.peak_decay = crate::finite_or(value, 12.0).clamp(0.0, 60.0),
            P_BAND_COUNT => {
                let v = crate::finite_or(value, 32.0).clamp(MIN_BANDS as f32, MAX_BANDS as f32);
                let c = v.round() as usize;
                if c != self.band_count {
                    self.band_count = c;
                    self.rebuild_edges();
                    for b in self.bands.iter_mut() {
                        *b = 0.0;
                    }
                    for b in self.peaks.iter_mut() {
                        *b = 0.0;
                    }
                }
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_FFT_SIZE => self.fft_size as f32,
            P_SMOOTHING => self.smoothing,
            P_TILT => self.tilt,
            P_FLOOR => self.floor_db,
            P_PEAK_DECAY => self.peak_decay,
            P_BAND_COUNT => self.band_count as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ring_pos = 0;
        for v in self.ring.iter_mut() {
            *v = 0.0;
        }
        for b in self.bands.iter_mut() {
            *b = 0.0;
        }
        for b in self.peaks.iter_mut() {
            *b = 0.0;
        }
    }

    fn latency_samples(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn sine(freq: f32, n: usize, sr: f32) -> Vec<f32> {
        (0..n)
            .map(|i| (2.0 * PI as f32 * freq * i as f32 / sr).sin())
            .collect()
    }

    fn analyser(fft_size: usize, bands: usize) -> SpectromanProcessor {
        let mut p = SpectromanProcessor::new();
        p.set_param(P_FFT_SIZE, fft_size as f32);
        p.set_param(P_BAND_COUNT, bands as f32);
        p.set_param(P_SMOOTHING, 0.0);
        p.set_param(P_TILT, 0.0);
        p.set_param(P_FLOOR, -120.0);
        p.prepare(48_000.0, 512);
        p
    }

    #[test]
    fn one_khz_sine_peaks_in_the_band_containing_one_khz() {
        let mut p = analyser(4096, 32);
        let s = sine(1000.0, 4096, 48_000.0);
        p.analyse(&s);
        let bands = p.bands();
        let mut best = 0usize;
        for i in 1..bands.len() {
            if bands[i] > bands[best] {
                best = i;
            }
        }
        let edges = p.band_edges();
        assert!(
            edges[best] <= 1000.0 && 1000.0 < edges[best + 1],
            "peak band {best} spans {}..{}",
            edges[best],
            edges[best + 1]
        );
        assert_eq!(p.band_index_for(1000.0), Some(best));
    }

    #[test]
    fn low_and_high_tones_land_in_low_and_high_bands() {
        let mut p = analyser(4096, 32);
        p.analyse(&sine(60.0, 4096, 48_000.0));
        let low_peak = p
            .bands()
            .iter()
            .enumerate()
            .fold(
                (0usize, 0.0f32),
                |a, (i, v)| if *v > a.1 { (i, *v) } else { a },
            )
            .0;
        let low_want = p.band_index_for(60.0).unwrap();
        p.analyse(&sine(8000.0, 4096, 48_000.0));
        let high_peak = p
            .bands()
            .iter()
            .enumerate()
            .fold(
                (0usize, 0.0f32),
                |a, (i, v)| if *v > a.1 { (i, *v) } else { a },
            )
            .0;
        let high_want = p.band_index_for(8000.0).unwrap();
        assert!(
            low_peak.abs_diff(low_want) <= 1,
            "60 Hz peak {low_peak} vs {low_want}"
        );
        assert!(
            high_peak.abs_diff(high_want) <= 1,
            "8 kHz peak {high_peak} vs {high_want}"
        );
        assert!(low_peak < high_peak, "low {low_peak} high {high_peak}");
        assert!(low_peak <= 5);
        assert!(high_peak >= 24);
    }

    #[test]
    fn bands_are_normalised_and_finite() {
        let mut p = analyser(2048, 16);
        p.analyse(&sine(440.0, 2048, 48_000.0));
        assert_eq!(p.bands().len(), 16);
        assert_eq!(p.peak_bands().len(), 16);
        for v in p.bands().iter().chain(p.peak_bands().iter()) {
            assert!(v.is_finite());
            assert!((0.0..=1.0).contains(v), "band out of range: {v}");
        }
    }

    #[test]
    fn silence_reads_as_floor() {
        let mut p = analyser(1024, 32);
        p.analyse(&[0.0f32; 1024]);
        for v in p.bands() {
            assert!(*v < 1e-3, "silence produced {v}");
        }
    }

    #[test]
    fn peaks_decay_toward_the_live_band() {
        let mut p = analyser(1024, 32);
        p.set_param(P_PEAK_DECAY, 60.0);
        p.analyse(&sine(1000.0, 1024, 48_000.0));
        let held: Vec<f32> = p.peak_bands().to_vec();
        for _ in 0..8 {
            p.analyse(&[0.0f32; 1024]);
        }
        let after: Vec<f32> = p.peak_bands().to_vec();
        let held_sum: f32 = held.iter().sum();
        let after_sum: f32 = after.iter().sum();
        assert!(
            after_sum < held_sum,
            "peaks did not decay: {held_sum} -> {after_sum}"
        );
    }

    #[test]
    fn band_edges_are_ascending_and_span_the_range() {
        let p = analyser(2048, 32);
        let e = p.band_edges();
        assert_eq!(e.len(), 33);
        for w in e.windows(2) {
            assert!(w[1] > w[0]);
        }
        assert!((e[0] - F_MIN).abs() < 1e-3);
        assert!((e[32] - F_MAX).abs() < 1.0);
    }

    #[test]
    fn band_count_param_resizes_the_slice() {
        let mut p = SpectromanProcessor::new();
        p.set_param(P_BAND_COUNT, 8.0);
        assert_eq!(p.bands().len(), 8);
        assert_eq!(p.band_edges().len(), 9);
        p.set_param(P_BAND_COUNT, 32.0);
        assert_eq!(p.bands().len(), 32);
    }

    #[test]
    fn fft_sizes_are_powers_of_two_in_range() {
        let mut p = SpectromanProcessor::new();
        for v in [512.0, 1024.0, 2048.0, 4096.0, 8192.0, 300.0, 99_999.0] {
            p.set_param(P_FFT_SIZE, v);
            assert!(crate::fft::is_power_of_two(p.fft_size()));
            assert!((MIN_FFT..=MAX_FFT).contains(&p.fft_size()));
        }
    }

    #[test]
    fn process_feeds_the_analyser_without_touching_audio() {
        let mut p = analyser(1024, 32);
        let mut l = sine(1000.0, 1024, 48_000.0);
        let mut r = l.clone();
        let want = l.clone();
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 1024,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx);
        for i in 0..1024 {
            assert_eq!(l[i].to_bits(), want[i].to_bits());
        }
        let mut best = 0usize;
        for i in 1..p.bands().len() {
            if p.bands()[i] > p.bands()[best] {
                best = i;
            }
        }
        assert_eq!(p.band_index_for(1000.0), Some(best));
    }

    #[test]
    fn degenerate_analysis_does_not_panic() {
        let mut p = analyser(512, 8);
        p.analyse(&[]);
        p.analyse(&[f32::NAN, f32::INFINITY, -1.0]);
        for v in p.bands() {
            assert!(v.is_finite());
        }
    }

    #[test]
    fn reset_clears_the_display() {
        let mut p = analyser(512, 8);
        p.analyse(&sine(500.0, 512, 48_000.0));
        assert!(p.bands().iter().any(|v| *v > 0.0));
        p.reset();
        assert!(p.bands().iter().all(|v| *v == 0.0));
        assert!(p.peak_bands().iter().all(|v| *v == 0.0));
    }
}
