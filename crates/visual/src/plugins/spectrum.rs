//! `studio.ferrous.spectrum` — pass-through spectrum analyser.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::fft::{self, WindowKind};
use crate::plugins::{
    finite_or, param, readonly, stepped, BIPOLAR_SMOOTH, LOG_SMOOTH, SMOOTH_AUTOMATABLE,
};
use crate::spectrum::{log_edges, Spectrum};

/// Parameter id: FFT size as a base-2 exponent (`9..=13`).
pub const P_FFT_SIZE: u32 = 0;
/// Parameter id: analysis window selector.
pub const P_WINDOW: u32 = 1;
/// Parameter id: temporal smoothing `0..1`.
pub const P_SMOOTHING: u32 = 2;
/// Parameter id: spectral tilt in dB per octave.
pub const P_TILT: u32 = 3;
/// Parameter id: display floor in dB.
pub const P_FLOOR: u32 = 4;
/// Parameter id: peak-hold decay in dB per second.
pub const P_PEAK_DECAY: u32 = 5;
/// First parameter id used by the 16 read-only band energies.
pub const P_BAND_BASE: u32 = 16;
/// Number of read-only band-energy parameters.
pub const BAND_COUNT: usize = 16;

/// Largest supported FFT.
pub const MAX_FFT: usize = 8192;
/// Smallest supported FFT.
pub const MIN_FFT: usize = 512;

/// Descriptor for the Spectrum plugin.
pub struct SpectrumPlugin {
    info: PluginInfo,
}

impl Default for SpectrumPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectrumPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let mut params: Vec<ParamInfo> = vec![
            stepped(P_FFT_SIZE, "FFT Size", 512.0, 8192.0, 2048.0, 5),
            stepped(P_WINDOW, "Window", 0.0, 2.0, 0.0, 3),
            param(
                P_SMOOTHING,
                "Smoothing",
                "",
                0.0,
                1.0,
                0.5,
                SMOOTH_AUTOMATABLE,
                0,
            ),
            param(P_TILT, "Tilt", "dB/oct", -6.0, 6.0, 0.0, BIPOLAR_SMOOTH, 0),
            param(
                P_FLOOR,
                "Floor",
                "dB",
                -140.0,
                -20.0,
                -100.0,
                SMOOTH_AUTOMATABLE,
                0,
            ),
            param(
                P_PEAK_DECAY,
                "Peak Decay",
                "dB/s",
                0.0,
                60.0,
                12.0,
                LOG_SMOOTH,
                0,
            ),
        ];
        for i in 0..BAND_COUNT {
            params.push(readonly(
                P_BAND_BASE + i as u32,
                &format!("Band {}", i + 1),
                "dB",
                -120.0,
                60.0,
                -120.0,
            ));
        }
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.spectrum"),
                name: String::from("Spectrum"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through spectrum analyser with tilt, smoothing, peak hold and 16 band energies.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for SpectrumPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SpectrumProcessor::new())
    }
}

/// Live spectrum analyser.
pub struct SpectrumProcessor {
    fft_size: usize,
    window: WindowKind,
    smoothing: f32,
    tilt: f32,
    floor_db: f32,
    peak_decay: f32,
    sample_rate: f32,
    ring: Vec<f32>,
    ring_pos: usize,
    ring_len: usize,
    re: Vec<f32>,
    im: Vec<f32>,
    window_buf: Vec<f32>,
    window_gain: f32,
    peak_db: Vec<f32>,
    spec: Spectrum,
    band_edges: Vec<f32>,
    band_energies: Vec<f32>,
}

impl Default for SpectrumProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SpectrumProcessor {
    /// Builds an unprepared processor with default settings.
    pub fn new() -> Self {
        Self {
            fft_size: 2048,
            window: WindowKind::Hann,
            smoothing: 0.5,
            tilt: 0.0,
            floor_db: -100.0,
            peak_decay: 12.0,
            sample_rate: 48_000.0,
            ring: Vec::new(),
            ring_pos: 0,
            ring_len: 0,
            re: Vec::new(),
            im: Vec::new(),
            window_buf: Vec::new(),
            window_gain: 1.0,
            peak_db: Vec::new(),
            spec: Spectrum {
                bins: Vec::new(),
                sample_rate: 48_000,
            },
            band_edges: Vec::new(),
            band_energies: Vec::new(),
        }
    }

    /// Most recent analysed frame.
    pub fn spectrum(&self) -> &Spectrum {
        &self.spec
    }

    fn rebuild_window(&mut self) {
        if self.window_buf.len() < self.fft_size {
            self.window_buf.resize(MAX_FFT, 0.0);
        }
        fft::window(self.window, self.fft_size, &mut self.window_buf);
        self.window_gain = self.window_buf[..self.fft_size]
            .iter()
            .sum::<f32>()
            .max(1e-6);
    }

    fn resize_display(&mut self) {
        let half = self.fft_size / 2;
        self.spec.bins.clear();
        self.spec.bins.resize(half, 0.0);
        self.peak_db.clear();
        self.peak_db.resize(half, -120.0);
        self.spec.sample_rate = self.sample_rate.max(1.0) as u32;
    }

    fn apply_fft_size(&mut self, size: f32) {
        let clamped = size.clamp(MIN_FFT as f32, MAX_FFT as f32);
        let log2 = (clamped.log2().round() as u32).clamp(9, 13);
        let n = 1usize << log2;
        if n != self.fft_size {
            self.fft_size = n;
            self.rebuild_window();
            self.resize_display();
        }
    }
}

impl Processor for SpectrumProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.ring = vec![0.0f32; MAX_FFT];
        self.ring_pos = 0;
        self.ring_len = 0;
        self.re = vec![0.0f32; MAX_FFT];
        self.im = vec![0.0f32; MAX_FFT];
        self.window_buf = vec![0.0f32; MAX_FFT];
        self.rebuild_window();
        self.resize_display();
        self.band_edges = log_edges(20.0, (self.sample_rate * 0.5).min(20_000.0), BAND_COUNT);
        self.band_energies = vec![0.0f32; BAND_COUNT];
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if self.ring.is_empty() {
            return;
        }
        let cap = self.ring.len();
        for i in 0..frames {
            let s = 0.5 * (buffer.left[i] + buffer.right[i]);
            self.ring[self.ring_pos] = if s.is_finite() { s } else { 0.0 };
            self.ring_pos = (self.ring_pos + 1) % cap;
            if self.ring_len < cap {
                self.ring_len += 1;
            }
        }

        let n = self.fft_size;
        if self.ring_len < n || self.spec.bins.len() != n / 2 || self.re.len() < n {
            return;
        }

        let start = (self.ring_pos + cap - n) % cap;
        for i in 0..n {
            let idx = (start + i) % cap;
            self.re[i] = self.ring[idx] * self.window_buf[i];
            self.im[i] = 0.0;
        }
        fft::fft(&mut self.re[..n], &mut self.im[..n]);

        let half = n / 2;
        let bh = self.sample_rate / n as f32;
        let dt = frames as f32 / self.sample_rate;
        let smooth = self.smoothing.clamp(0.0, 1.0);
        let decay = self.peak_decay.max(0.0) * dt;

        for k in 0..half {
            let mag = (self.re[k] * self.re[k] + self.im[k] * self.im[k]).sqrt();
            let scale = if k == 0 || k + 1 == half {
                1.0 / self.window_gain
            } else {
                2.0 / self.window_gain
            };
            let lin = (mag * scale).max(1e-12);
            let db = 20.0 * lin.log10();
            let f = (k as f32 * bh).max(1.0);
            let tilted = db - self.tilt * (f / 1000.0).log2();
            let floored = tilted.max(self.floor_db);
            let new_lin = 10f32.powf(floored / 20.0);
            let prev = self.spec.bins[k];
            let smoothed = smooth * prev + (1.0 - smooth) * new_lin;
            let sm_db = 20.0 * smoothed.max(1e-12).log10();
            let held = (self.peak_db[k] - decay).max(sm_db).max(self.floor_db);
            self.peak_db[k] = held;
            let out = held.max(sm_db);
            self.spec.bins[k] = 10f32.powf(out / 20.0);
        }

        if self.band_energies.len() == BAND_COUNT && self.band_edges.len() == BAND_COUNT + 1 {
            self.spec
                .accumulate_bands(&self.band_edges, &mut self.band_energies);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = finite_or(value, 0.0);
        match id {
            P_FFT_SIZE => self.apply_fft_size(v),
            P_WINDOW => {
                let idx = v.round().clamp(0.0, 2.0) as usize;
                self.window = WindowKind::ALL[idx];
                self.rebuild_window();
            }
            P_SMOOTHING => self.smoothing = v.clamp(0.0, 1.0),
            P_TILT => self.tilt = v.clamp(-6.0, 6.0),
            P_FLOOR => self.floor_db = v.clamp(-140.0, -20.0),
            P_PEAK_DECAY => self.peak_decay = v.clamp(0.0, 60.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_FFT_SIZE => self.fft_size as f32,
            P_WINDOW => match self.window {
                WindowKind::Hann => 0.0,
                WindowKind::Hamming => 1.0,
                WindowKind::Blackman => 2.0,
            },
            P_SMOOTHING => self.smoothing,
            P_TILT => self.tilt,
            P_FLOOR => self.floor_db,
            P_PEAK_DECAY => self.peak_decay,
            _ => {
                let band = id.checked_sub(P_BAND_BASE).map(|b| b as usize);
                match band {
                    Some(b) if b < self.band_energies.len() => {
                        let e = self.band_energies[b];
                        if e > 0.0 {
                            (10.0 * e.log10()).clamp(-120.0, 60.0)
                        } else {
                            -120.0
                        }
                    }
                    _ => 0.0,
                }
            }
        }
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.ring_pos = 0;
        self.ring_len = 0;
        self.spec.bins.fill(0.0);
        self.peak_db.fill(-120.0);
        self.band_energies.fill(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::ProcessContext;

    #[test]
    fn fft_size_param_maps_to_powers_of_two() {
        let mut p = SpectrumProcessor::new();
        p.prepare(48_000.0, 512);
        for size in [512.0f32, 1024.0, 2048.0, 4096.0, 8192.0] {
            p.set_param(P_FFT_SIZE, size);
            assert_eq!(p.fft_size, size as usize);
            assert_eq!(p.spec.bins.len(), size as usize / 2);
            assert_eq!(p.get_param(P_FFT_SIZE), size);
        }
        p.set_param(P_FFT_SIZE, 1000.0);
        assert_eq!(p.fft_size, 1024);
    }

    #[test]
    fn analyser_sees_a_sine() {
        let mut p = SpectrumProcessor::new();
        p.prepare(48_000.0, 512);
        p.set_param(P_FFT_SIZE, 2048.0);
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 512,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        for b in 0..8 {
            for i in 0..512 {
                let n = b * 512 + i;
                let s = 0.5 * (2.0 * std::f32::consts::PI * 1000.0 * n as f32 / 48_000.0).sin();
                l[i] = s;
                r[i] = s;
            }
            p.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &ctx,
            );
        }
        let peak = p
            .spectrum()
            .bins
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        let bh = p.spectrum().bin_hz();
        assert!((peak as f32 * bh - 1000.0).abs() < 2.0 * bh);
        for b in 0..BAND_COUNT {
            assert!(p.get_param(P_BAND_BASE + b as u32).is_finite());
        }
    }
}
