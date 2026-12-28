//! `studio.ferrous.splitter` — a Linkwitz-Riley fourth-order band splitter.
//!
//! Splits the stereo input into 2, 3 or 4 bands using cascaded Butterworth
//! biquads (two per Linkwitz-Riley section). Each band has its own gain, solo
//! and mute. Band audio is published through
//! [`SplitterProcessor::band_outputs`] so the host can route it elsewhere.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    MAX_BLOCK, PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

/// Parameter id: number of active bands, 2..4.
pub const BAND_COUNT: u32 = 15;
/// Parameter id of the first crossover frequency.
pub const CROSSOVER_BASE: u32 = 0;
/// Parameter id of the first band gain.
pub const BAND_GAIN_BASE: u32 = 3;
/// Parameter id of the first band solo switch.
pub const BAND_SOLO_BASE: u32 = 7;
/// Parameter id of the first band mute switch.
pub const BAND_MUTE_BASE: u32 = 11;

/// Largest number of bands the splitter can produce.
pub const MAX_BANDS: usize = 4;

/// Butterworth Q used by each second-order section of an LR4 crossover.
const BUTTERWORTH_Q: f32 = std::f32::consts::FRAC_1_SQRT_2;

/// Transposed direct-form II biquad.
#[derive(Debug, Clone, Copy, Default)]
struct Biquad {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
    z1: f32,
    z2: f32,
}

impl Biquad {
    fn set_lowpass(&mut self, cutoff: f32, sample_rate: f32, q: f32) {
        let (b0, b1, b2, a0, a1, a2) = lowpass_coeffs(cutoff, sample_rate, q);
        self.b0 = b0 / a0;
        self.b1 = b1 / a0;
        self.b2 = b2 / a0;
        self.a1 = a1 / a0;
        self.a2 = a2 / a0;
    }

    fn set_highpass(&mut self, cutoff: f32, sample_rate: f32, q: f32) {
        let (b0, b1, b2, a0, a1, a2) = highpass_coeffs(cutoff, sample_rate, q);
        self.b0 = b0 / a0;
        self.b1 = b1 / a0;
        self.b2 = b2 / a0;
        self.a1 = a1 / a0;
        self.a2 = a2 / a0;
    }

    fn process(&mut self, x: f32) -> f32 {
        let y = self.b0 * x + self.z1;
        self.z1 = self.b1 * x - self.a1 * y + self.z2;
        self.z2 = self.b2 * x - self.a2 * y;
        y
    }

    fn reset(&mut self) {
        self.z1 = 0.0;
        self.z2 = 0.0;
    }
}

fn clamp_cutoff(cutoff: f32, sample_rate: f32) -> f32 {
    cutoff.clamp(10.0, sample_rate * 0.49)
}

fn lowpass_coeffs(cutoff: f32, sample_rate: f32, q: f32) -> (f32, f32, f32, f32, f32, f32) {
    let fc = clamp_cutoff(cutoff, sample_rate);
    let w0 = 2.0 * std::f32::consts::PI * fc / sample_rate;
    let cos = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let b0 = (1.0 - cos) * 0.5;
    let b1 = 1.0 - cos;
    let b2 = b0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos;
    let a2 = 1.0 - alpha;
    (b0, b1, b2, a0, a1, a2)
}

fn highpass_coeffs(cutoff: f32, sample_rate: f32, q: f32) -> (f32, f32, f32, f32, f32, f32) {
    let fc = clamp_cutoff(cutoff, sample_rate);
    let w0 = 2.0 * std::f32::consts::PI * fc / sample_rate;
    let cos = w0.cos();
    let alpha = w0.sin() / (2.0 * q);
    let b0 = (1.0 + cos) * 0.5;
    let b1 = -(1.0 + cos);
    let b2 = b0;
    let a0 = 1.0 + alpha;
    let a1 = -2.0 * cos;
    let a2 = 1.0 - alpha;
    (b0, b1, b2, a0, a1, a2)
}

/// Plugin descriptor for `studio.ferrous.splitter`.
pub struct SplitterPlugin {
    info: PluginInfo,
}

impl Default for SplitterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl SplitterPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        let mut params = Vec::new();
        let defaults = [200.0, 2_000.0, 8_000.0];
        for (index, default) in defaults.iter().enumerate() {
            params.push(ParamInfo {
                id: CROSSOVER_BASE + index as u32,
                name: format!("Crossover {}", index + 1),
                unit: String::from("Hz"),
                min: 20.0,
                max: 20_000.0,
                default: *default,
                flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
                steps: 0,
            });
        }
        for band in 0..MAX_BANDS {
            params.push(ParamInfo {
                id: BAND_GAIN_BASE + band as u32,
                name: format!("Band {} Gain", band + 1),
                unit: String::from("dB"),
                min: -60.0,
                max: 12.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            });
        }
        for band in 0..MAX_BANDS {
            params.push(ParamInfo {
                id: BAND_SOLO_BASE + band as u32,
                name: format!("Band {} Solo", band + 1),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: 2,
            });
        }
        for band in 0..MAX_BANDS {
            params.push(ParamInfo {
                id: BAND_MUTE_BASE + band as u32,
                name: format!("Band {} Mute", band + 1),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: 2,
            });
        }
        params.push(ParamInfo {
            id: BAND_COUNT,
            name: String::from("Bands"),
            unit: String::new(),
            min: 2.0,
            max: 4.0,
            default: 2.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 3,
        });

        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.splitter"),
                name: String::from("Splitter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Two-, three- or four-band Linkwitz-Riley fourth-order splitter with per-band gain, solo and mute.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for SplitterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SplitterProcessor::new())
    }
}

/// Live splitter instance.
pub struct SplitterProcessor {
    sample_rate: f32,
    bands: usize,
    crossovers: [f32; 3],
    gains_db: [f32; MAX_BANDS],
    solo: [bool; MAX_BANDS],
    mute: [bool; MAX_BANDS],
    filters: [[[Biquad; 4]; 2]; MAX_BANDS],
    band_buffers: Vec<Vec<f32>>,
}

impl Default for SplitterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SplitterProcessor {
    /// Creates a splitter with default parameters.
    pub fn new() -> Self {
        let mut processor = Self {
            sample_rate: 48_000.0,
            bands: 2,
            crossovers: [200.0, 2_000.0, 8_000.0],
            gains_db: [0.0; MAX_BANDS],
            solo: [false; MAX_BANDS],
            mute: [false; MAX_BANDS],
            filters: [[[Biquad::default(); 4]; 2]; MAX_BANDS],
            band_buffers: (0..MAX_BANDS).map(|_| vec![0.0; MAX_BLOCK]).collect(),
        };
        processor.rebuild_filters();
        processor
    }

    /// Band audio for the last processed block. Only the first
    /// `ProcessContext::frames` samples are valid.
    pub fn band_outputs(&self) -> &[Vec<f32>] {
        &self.band_buffers
    }

    /// Number of active bands.
    pub fn band_count(&self) -> usize {
        self.bands
    }

    fn rebuild_filters(&mut self) {
        let sr = self.sample_rate;
        let [f0, f1, f2] = self.crossovers;
        for channel in 0..2 {
            // Band 0: LP(f0), two cascaded Butterworth sections.
            self.filters[0][channel][0].set_lowpass(f0, sr, BUTTERWORTH_Q);
            self.filters[0][channel][1].set_lowpass(f0, sr, BUTTERWORTH_Q);
            // Band 1: HP(f0) then LP(f1).
            self.filters[1][channel][0].set_highpass(f0, sr, BUTTERWORTH_Q);
            self.filters[1][channel][1].set_highpass(f0, sr, BUTTERWORTH_Q);
            self.filters[1][channel][2].set_lowpass(f1, sr, BUTTERWORTH_Q);
            self.filters[1][channel][3].set_lowpass(f1, sr, BUTTERWORTH_Q);
            // Band 2: HP(f1) then LP(f2).
            self.filters[2][channel][0].set_highpass(f1, sr, BUTTERWORTH_Q);
            self.filters[2][channel][1].set_highpass(f1, sr, BUTTERWORTH_Q);
            self.filters[2][channel][2].set_lowpass(f2, sr, BUTTERWORTH_Q);
            self.filters[2][channel][3].set_lowpass(f2, sr, BUTTERWORTH_Q);
            // Band 3: HP(f2).
            self.filters[3][channel][0].set_highpass(f2, sr, BUTTERWORTH_Q);
            self.filters[3][channel][1].set_highpass(f2, sr, BUTTERWORTH_Q);
        }
    }

    fn active_stages(&self, band: usize) -> usize {
        match band {
            0 => 2,
            1 => {
                if self.bands <= 2 {
                    2
                } else {
                    4
                }
            }
            2 => {
                if self.bands <= 3 {
                    2
                } else {
                    4
                }
            }
            _ => 2,
        }
    }

    fn band_is_audible(&self, band: usize) -> bool {
        if self.mute[band] {
            return false;
        }
        let any_solo = self.solo[..self.bands].iter().any(|&s| s);
        !any_solo || self.solo[band]
    }
}

impl Processor for SplitterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate;
        self.rebuild_filters();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames().min(MAX_BLOCK);
        let active = self.bands.clamp(2, MAX_BANDS);

        for band in 0..MAX_BANDS {
            self.band_buffers[band][..frames].fill(0.0);
        }

        for i in 0..frames {
            let xl = buffer.left[i];
            let xr = buffer.right[i];
            let mut sum_l = 0.0;
            let mut sum_r = 0.0;
            for band in 0..active {
                let stages = self.active_stages(band);
                let mut yl = xl;
                let mut yr = xr;
                for stage in 0..stages {
                    yl = self.filters[band][0][stage].process(yl);
                    yr = self.filters[band][1][stage].process(yr);
                }
                let gain = if self.band_is_audible(band) {
                    10f32.powf(self.gains_db[band] / 20.0)
                } else {
                    0.0
                };
                let out_l = yl * gain;
                let out_r = yr * gain;
                self.band_buffers[band][i] = out_l;
                sum_l += out_l;
                sum_r += out_r;
            }
            buffer.left[i] = sum_l;
            buffer.right[i] = sum_r;
        }
        let _ = ctx;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            CROSSOVER_BASE..=2 => {
                let index = (id - CROSSOVER_BASE) as usize;
                self.crossovers[index] = value.clamp(20.0, 20_000.0);
                self.rebuild_filters();
            }
            3..=6 => {
                let index = (id - BAND_GAIN_BASE) as usize;
                self.gains_db[index] = value.clamp(-60.0, 12.0);
            }
            7..=10 => {
                let index = (id - BAND_SOLO_BASE) as usize;
                self.solo[index] = value >= 0.5;
            }
            11..=14 => {
                let index = (id - BAND_MUTE_BASE) as usize;
                self.mute[index] = value >= 0.5;
            }
            BAND_COUNT => {
                self.bands = (value.round() as usize).clamp(2, MAX_BANDS);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            CROSSOVER_BASE..=2 => self.crossovers[(id - CROSSOVER_BASE) as usize],
            3..=6 => self.gains_db[(id - BAND_GAIN_BASE) as usize],
            7..=10 => {
                if self.solo[(id - BAND_SOLO_BASE) as usize] {
                    1.0
                } else {
                    0.0
                }
            }
            11..=14 => {
                if self.mute[(id - BAND_MUTE_BASE) as usize] {
                    1.0
                } else {
                    0.0
                }
            }
            BAND_COUNT => self.bands as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for band in 0..MAX_BANDS {
            for channel in 0..2 {
                for stage in 0..4 {
                    self.filters[band][channel][stage].reset();
                }
            }
            self.band_buffers[band].fill(0.0);
        }
    }
}
