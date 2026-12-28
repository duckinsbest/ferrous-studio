//! `studio.ferrous.param_eq` — eight-band parametric EQ.
//!
//! Two shelf bands bracket six peaking bands, each independently switchable to
//! any of the eight cookbook shapes. The whole chain runs through a mid/side
//! matrix so the same settings can be applied to the stereo sum, the difference,
//! or both channels independently.
//!
//! The signal path is deliberately plain: eight biquads in series, per channel,
//! with coefficients recomputed once per block. That is cheap enough for a
//! block-based host and keeps the frequency response exactly predictable —
//! [`ParamEqProcessor::magnitude_response`] sums the analytic responses of the
//! same designs the audio path uses, so the drawn curve and the audible curve
//! are the same object.

use core::f32::consts::PI;

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::biquad::{design, Biquad, FilterType};

/// Bands in the parametric EQ.
pub const BAND_COUNT: usize = 8;

/// First parameter id of the per-band block.
const BAND_ID_BASE: u32 = 10;
/// Parameters per band.
const BAND_STRIDE: u32 = 5;

/// Global parameter ids.
mod gid {
    /// Input trim in dB.
    pub const INPUT_GAIN: u32 = 0;
    /// Output trim in dB.
    pub const OUTPUT_GAIN: u32 = 1;
    /// Polarity flip.
    pub const INVERT: u32 = 2;
    /// Stereo / mid / side processing mode.
    pub const MID_SIDE: u32 = 3;
}

/// Default corner or centre frequency per band, in Hz.
const DEFAULT_FREQ: [f32; BAND_COUNT] = [
    100.0, 200.0, 450.0, 1_000.0, 2_200.0, 4_800.0, 10_000.0, 12_000.0,
];

/// One EQ band: parameters plus the two filter states it owns.
#[derive(Debug, Clone, Copy)]
struct Band {
    kind: FilterType,
    freq: f32,
    gain_db: f32,
    q: f32,
    enabled: bool,
    /// `false` when the band is bypassed and its coefficients are identity.
    active: bool,
    filters: [Biquad; 2],
}

impl Band {
    fn new(kind: FilterType, freq: f32, q: f32) -> Self {
        Self {
            kind,
            freq,
            gain_db: 0.0,
            q,
            enabled: true,
            active: false,
            filters: [Biquad::default(); 2],
        }
    }

    /// A band whose magnitude is exactly unity can be skipped entirely.
    fn refresh(&mut self, sample_rate: f32) {
        self.active = self.enabled && !(self.kind.uses_gain() && self.gain_db.abs() < 1e-6);
        let coeffs = if self.active {
            design(self.kind, self.freq, self.q, self.gain_db, sample_rate)
        } else {
            Default::default()
        };
        self.filters[0].set_coeffs(coeffs);
        self.filters[1].set_coeffs(coeffs);
    }

    fn reset(&mut self) {
        self.filters[0].reset();
        self.filters[1].reset();
    }
}

/// Descriptor for the eight-band parametric EQ.
#[derive(Debug)]
pub struct ParamEqPlugin {
    info: PluginInfo,
}

impl Default for ParamEqPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl ParamEqPlugin {
    /// Builds the descriptor and its full parameter table.
    pub fn new() -> Self {
        let mut params = Vec::with_capacity(4 + BAND_COUNT * BAND_STRIDE as usize);
        params.push(ParamInfo {
            id: gid::INPUT_GAIN,
            name: String::from("Input"),
            unit: String::from("dB"),
            min: -24.0,
            max: 24.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
            steps: 0,
        });
        params.push(ParamInfo {
            id: gid::OUTPUT_GAIN,
            name: String::from("Output"),
            unit: String::from("dB"),
            min: -24.0,
            max: 24.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
            steps: 0,
        });
        params.push(ParamInfo {
            id: gid::INVERT,
            name: String::from("Phase Invert"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        });
        params.push(ParamInfo {
            id: gid::MID_SIDE,
            name: String::from("Mode"),
            unit: String::new(),
            min: 0.0,
            max: 2.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 3,
        });

        let defaults = ParamEqProcessor::default_bands();
        for (i, band) in defaults.iter().enumerate() {
            let base = BAND_ID_BASE + i as u32 * BAND_STRIDE;
            let n = i + 1;
            params.push(ParamInfo {
                id: base,
                name: format!("Band {n} Type"),
                unit: String::new(),
                min: 0.0,
                max: 7.0,
                default: band.kind.index() as f32,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: 8,
            });
            params.push(ParamInfo {
                id: base + 1,
                name: format!("Band {n} Freq"),
                unit: String::from("Hz"),
                min: 20.0,
                max: 20_000.0,
                default: band.freq,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 2,
                name: format!("Band {n} Gain"),
                unit: String::from("dB"),
                min: -24.0,
                max: 24.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 3,
                name: format!("Band {n} Q"),
                unit: String::new(),
                min: 0.1,
                max: 18.0,
                default: band.q,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 4,
                name: format!("Band {n} On"),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default: 1.0,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: 2,
            });
        }

        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.param_eq"),
                name: String::from("Parametric EQ"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("EQ"),
                description: String::from(
                    "Eight bands of cookbook EQ with selectable shapes, mid/side and a live curve.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for ParamEqPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(ParamEqProcessor::new())
    }
}

/// Live instance of the eight-band parametric EQ.
///
/// The struct is public so the UI can hold one directly and call
/// [`ParamEqProcessor::magnitude_response`] to draw the response curve without
/// going through a trait object.
#[derive(Debug, Clone, Copy)]
pub struct ParamEqProcessor {
    bands: [Band; BAND_COUNT],
    input_gain_db: f32,
    output_gain_db: f32,
    invert: bool,
    mid_side: u32,
    sample_rate: f32,
}

impl Default for ParamEqProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl ParamEqProcessor {
    /// Factory defaults: low shelf, six bells, high shelf, all at 0 dB.
    fn default_bands() -> [Band; BAND_COUNT] {
        let mut bands = [Band::new(FilterType::Peaking, 1_000.0, 1.0); BAND_COUNT];
        for (i, band) in bands.iter_mut().enumerate() {
            band.freq = DEFAULT_FREQ[i];
        }
        bands[0] = Band::new(
            FilterType::LowShelf,
            DEFAULT_FREQ[0],
            std::f32::consts::FRAC_1_SQRT_2,
        );
        bands[BAND_COUNT - 1] = Band::new(
            FilterType::HighShelf,
            DEFAULT_FREQ[BAND_COUNT - 1],
            std::f32::consts::FRAC_1_SQRT_2,
        );
        bands
    }

    /// Fresh instance at the factory defaults.
    pub fn new() -> Self {
        let bands = Self::default_bands();
        let mut this = Self {
            bands,
            input_gain_db: 0.0,
            output_gain_db: 0.0,
            invert: false,
            mid_side: 0,
            sample_rate: 48_000.0,
        };
        this.refresh_all();
        this
    }

    /// Analytic magnitude response in dB, for drawing the EQ curve.
    ///
    /// This sums the response of every active band at `freq_hz` using the same
    /// cookbook designs the audio path runs, so the drawn line is the truth.
    /// Input and output trims are excluded — they are not part of the shape.
    pub fn magnitude_response(&self, freq_hz: f32, sample_rate: f32) -> f32 {
        let sr = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        let nyquist = sr * 0.5;
        let f = if freq_hz.is_finite() {
            freq_hz.clamp(1.0, nyquist * 0.999)
        } else {
            1_000.0
        };
        let w = 2.0 * PI * f / sr;

        let mut db = 0.0f32;
        for band in &self.bands {
            if !band.active {
                continue;
            }
            let c = design(band.kind, band.freq, band.q, band.gain_db, sr);
            db += 20.0 * c.magnitude_at(w).max(1e-12).log10();
        }
        db
    }

    /// Frequency of one band, or `None` when the index is out of range.
    pub fn band_frequency(&self, index: usize) -> Option<f32> {
        self.bands.get(index).map(|b| b.freq)
    }

    fn refresh_all(&mut self) {
        for band in self.bands.iter_mut() {
            band.refresh(self.sample_rate);
        }
    }

    fn input_gain(&self) -> f32 {
        10f32.powf(self.input_gain_db / 20.0)
    }

    fn output_gain(&self) -> f32 {
        10f32.powf(self.output_gain_db / 20.0)
    }
}

impl Processor for ParamEqProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.refresh_all();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = if ctx.sample_rate.is_finite() && ctx.sample_rate >= 8_000.0 {
            ctx.sample_rate
        } else {
            self.sample_rate
        };
        if (sr - self.sample_rate).abs() > 0.5 {
            self.sample_rate = sr;
            self.refresh_all();
        }

        let in_gain = self.input_gain();
        let out_gain = if self.invert {
            -self.output_gain()
        } else {
            self.output_gain()
        };

        for i in 0..frames {
            let mut l = buffer.left[i] * in_gain;
            let mut r = buffer.right[i] * in_gain;

            if self.mid_side == 0 {
                for band in self.bands.iter_mut() {
                    if band.active {
                        l = band.filters[0].process(l);
                        r = band.filters[1].process(r);
                    }
                }
            } else {
                let mid = (l + r) * 0.5;
                let side = (l - r) * 0.5;
                let mut mid_f = mid;
                let mut side_f = side;
                for band in self.bands.iter_mut() {
                    if band.active {
                        mid_f = band.filters[0].process(mid_f);
                        side_f = band.filters[1].process(side_f);
                    }
                }
                let (out_mid, out_side) = if self.mid_side == 1 {
                    (mid_f, side)
                } else {
                    (mid, side_f)
                };
                l = out_mid + out_side;
                r = out_mid - out_side;
            }

            buffer.left[i] = l * out_gain;
            buffer.right[i] = r * out_gain;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            gid::INPUT_GAIN => self.input_gain_db = v.clamp(-24.0, 24.0),
            gid::OUTPUT_GAIN => self.output_gain_db = v.clamp(-24.0, 24.0),
            gid::INVERT => self.invert = v >= 0.5,
            gid::MID_SIDE => self.mid_side = v.clamp(0.0, 2.0).round() as u32,
            BAND_ID_BASE..=49 => {
                let index = ((id - BAND_ID_BASE) / BAND_STRIDE) as usize;
                let slot = (id - BAND_ID_BASE) % BAND_STRIDE;
                if let Some(band) = self.bands.get_mut(index) {
                    match slot {
                        0 => band.kind = FilterType::from_index(v.clamp(0.0, 7.0).round() as u32),
                        1 => band.freq = v.clamp(20.0, 20_000.0),
                        2 => band.gain_db = v.clamp(-24.0, 24.0),
                        3 => band.q = v.clamp(0.1, 18.0),
                        _ => band.enabled = v >= 0.5,
                    }
                    band.refresh(self.sample_rate);
                }
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            gid::INPUT_GAIN => self.input_gain_db,
            gid::OUTPUT_GAIN => self.output_gain_db,
            gid::INVERT => {
                if self.invert {
                    1.0
                } else {
                    0.0
                }
            }
            gid::MID_SIDE => self.mid_side as f32,
            BAND_ID_BASE..=49 => {
                let index = ((id - BAND_ID_BASE) / BAND_STRIDE) as usize;
                let slot = (id - BAND_ID_BASE) % BAND_STRIDE;
                match self.bands.get(index) {
                    Some(band) => match slot {
                        0 => band.kind.index() as f32,
                        1 => band.freq,
                        2 => band.gain_db,
                        3 => band.q,
                        _ => {
                            if band.enabled {
                                1.0
                            } else {
                                0.0
                            }
                        }
                    },
                    None => 0.0,
                }
            }
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for band in self.bands.iter_mut() {
            band.reset();
        }
    }
}

/// Registers the parametric EQ, returning how many plugins were added.
pub fn register(registry: &mut Registry) -> usize {
    if registry.register(std::sync::Arc::new(ParamEqPlugin::new())) {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{measure_gain_db, passthrough_error, run_silent_and_sine};

    const SR: f32 = 48_000.0;

    fn fresh() -> ParamEqProcessor {
        let mut p = ParamEqProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn plugin_metadata_is_complete() {
        let p = ParamEqPlugin::new();
        let info = p.info();
        assert_eq!(info.id, "studio.ferrous.param_eq");
        assert_eq!(info.category, "EQ");
        assert_eq!(info.kind, PluginKind::Effect);
        assert_eq!(info.params.len(), 4 + BAND_COUNT * 5);

        let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), info.params.len(), "duplicate parameter ids");

        for band in 0..BAND_COUNT {
            let base = BAND_ID_BASE + band as u32 * BAND_STRIDE;
            let f = info.param(base + 1).expect("freq param");
            assert_eq!(f.unit, "Hz");
            assert!(f.flags & PARAM_LOG != 0, "band {band} freq must be log");
            assert_eq!(f.min, 20.0);
            assert_eq!(f.max, 20_000.0);
            let q = info.param(base + 3).expect("q param");
            assert!(q.flags & PARAM_LOG != 0, "band {band} q must be log");
            assert_eq!(q.min, 0.1);
            assert_eq!(q.max, 18.0);
            let t = info.param(base).expect("type param");
            assert!(t.is_stepped());
            assert_eq!(t.steps, 8);
            let on = info.param(base + 4).expect("enable param");
            assert!(on.is_stepped());
            assert_eq!(on.steps, 2);
        }

        let mode = info.param(gid::MID_SIDE).expect("mode");
        assert!(mode.is_stepped());
        assert_eq!(mode.steps, 3);
    }

    #[test]
    fn default_bands_are_shelf_shelf_and_bells_between() {
        let p = fresh();
        assert_eq!(
            p.get_param(BAND_ID_BASE),
            FilterType::LowShelf.index() as f32
        );
        assert_eq!(
            p.get_param(BAND_ID_BASE + (BAND_COUNT as u32 - 1) * BAND_STRIDE),
            FilterType::HighShelf.index() as f32
        );
        for band in 1..BAND_COUNT - 1 {
            let base = BAND_ID_BASE + band as u32 * BAND_STRIDE;
            assert_eq!(p.get_param(base), FilterType::Peaking.index() as f32);
        }
    }

    #[test]
    fn neutral_settings_are_a_passthrough() {
        let mut p = fresh();
        let err = passthrough_error(&mut p, SR);
        assert!(err < 1e-4, "neutral passthrough error {err}");
    }

    #[test]
    fn peak_boost_lifts_one_kilohertz() {
        let mut p = fresh();
        let base = BAND_ID_BASE + 3 * BAND_STRIDE; // band 4, 1 kHz
        p.set_param(base, FilterType::Peaking.index() as f32);
        p.set_param(base + 1, 1_000.0);
        p.set_param(base + 3, 1.0);
        p.set_param(base + 2, 12.0);

        let gain_1k = measure_gain_db(&mut p, 1_000.0, SR, 0.25);
        assert!((gain_1k - 12.0).abs() < 1.5, "1 kHz gain {gain_1k}");

        p.reset();
        let gain_100 = measure_gain_db(&mut p, 100.0, SR, 0.25);
        assert!(gain_100.abs() < 1.0, "100 Hz gain {gain_100}");
    }

    #[test]
    fn lowpass_band_attenuates_five_kilohertz() {
        let mut p = fresh();
        let base = BAND_ID_BASE + 3 * BAND_STRIDE;
        p.set_param(base, FilterType::LowPass.index() as f32);
        p.set_param(base + 1, 500.0);
        p.set_param(base + 3, std::f32::consts::FRAC_1_SQRT_2);

        let gain = measure_gain_db(&mut p, 5_000.0, SR, 0.25);
        assert!(gain < -20.0, "5 kHz gain {gain}");
    }

    #[test]
    fn magnitude_response_matches_measured_gain() {
        let mut p = fresh();
        let base = BAND_ID_BASE + 3 * BAND_STRIDE;
        p.set_param(base + 1, 1_000.0);
        p.set_param(base + 3, 1.0);
        p.set_param(base + 2, 12.0);

        let predicted = p.magnitude_response(1_000.0, SR);
        let measured = measure_gain_db(&mut p, 1_000.0, SR, 0.25);
        assert!(
            (predicted - measured).abs() < 1.5,
            "predicted {predicted} measured {measured}"
        );
        assert!((predicted - 12.0).abs() < 0.5, "predicted {predicted}");
    }

    #[test]
    fn magnitude_response_is_flat_when_neutral() {
        let p = fresh();
        for f in [20.0, 100.0, 1_000.0, 5_000.0, 20_000.0] {
            assert!(p.magnitude_response(f, SR).abs() < 1e-4, "{f} Hz");
        }
    }

    #[test]
    fn magnitude_response_handles_hostile_input() {
        let p = fresh();
        assert!(p.magnitude_response(f32::NAN, SR).is_finite());
        assert!(p.magnitude_response(f32::INFINITY, SR).is_finite());
        assert!(p.magnitude_response(1_000.0, f32::NAN).is_finite());
        assert!(p.magnitude_response(1_000.0, 0.0).is_finite());
    }

    #[test]
    fn output_stays_finite_over_forty_eight_thousand_samples() {
        let mut p = fresh();
        for band in 0..BAND_COUNT {
            let base = BAND_ID_BASE + band as u32 * BAND_STRIDE;
            p.set_param(base + 2, 24.0);
            p.set_param(base + 3, 18.0);
        }
        assert!(run_silent_and_sine(&mut p, SR, 48_000));
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let plugin = ParamEqPlugin::new();
        let info = plugin.info().clone();
        for param in &info.params {
            for value in [param.min, param.max] {
                let mut p = fresh();
                p.set_param(param.id, value);
                let got = p.get_param(param.id);
                assert!(got.is_finite(), "{} = {value} -> {got}", param.name);
                assert!(
                    run_silent_and_sine(&mut p, SR, 4_096),
                    "{} = {value}",
                    param.name
                );
            }
        }
    }

    #[test]
    fn high_q_never_self_oscillates() {
        let mut p = fresh();
        let base = BAND_ID_BASE + 3 * BAND_STRIDE;
        p.set_param(base, FilterType::Peaking.index() as f32);
        p.set_param(base + 2, 24.0);
        p.set_param(base + 3, 18.0);
        p.reset();

        assert!(run_silent_and_sine(&mut p, SR, 8_192));
        p.reset();
        assert!(
            crate::testutil::impulse_decays(&mut p, SR, 48_000),
            "band kept ringing after the impulse"
        );
    }

    #[test]
    fn mid_side_modes_stay_finite_and_neutral_passthrough() {
        for mode in 0..3 {
            let mut p = fresh();
            p.set_param(gid::MID_SIDE, mode as f32);
            let err = passthrough_error(&mut p, SR);
            assert!(err < 1e-4, "mode {mode} error {err}");
        }
    }

    #[test]
    fn side_mode_only_touches_the_difference() {
        let mut p = fresh();
        p.set_param(gid::MID_SIDE, 2.0); // side only
        let base = BAND_ID_BASE + 3 * BAND_STRIDE;
        p.set_param(base + 2, 12.0);

        // Identical channels carry no side energy, so the boost must vanish.
        let mut l = vec![0.0f32; 256];
        let mut r = vec![0.0f32; 256];
        let ctx = ProcessContext {
            sample_rate: SR,
            frames: 256,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let mut peak = 0.0f32;
        for i in 0..200 {
            for k in 0..256 {
                let n = (i * 256 + k) as f32;
                let s = (2.0 * PI * 1_000.0 * n / SR).sin() * 0.25;
                l[k] = s;
                r[k] = s;
            }
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx);
            if i > 100 {
                peak = peak.max(l[255].abs());
            }
        }
        assert!(
            (peak - 0.25).abs() < 0.02,
            "side mode leaked into mid: {peak}"
        );
    }

    #[test]
    fn input_and_output_trim_compose() {
        let mut p = fresh();
        p.set_param(gid::INPUT_GAIN, 6.0206);
        p.set_param(gid::OUTPUT_GAIN, -6.0206);
        let err = passthrough_error(&mut p, SR);
        assert!(err < 1e-3, "trim roundtrip error {err}");
    }

    #[test]
    fn phase_invert_flips_polarity() {
        let mut p = fresh();
        p.set_param(gid::INVERT, 1.0);
        let mut l = [0.5f32; 64];
        let mut r = [0.5f32; 64];
        let ctx = ProcessContext {
            sample_rate: SR,
            frames: 64,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx);
        assert!(l[63] < 0.0, "got {}", l[63]);
    }

    #[test]
    fn register_adds_exactly_one() {
        let mut reg = Registry::new();
        assert_eq!(register(&mut reg), 1);
        assert_eq!(register(&mut reg), 0);
        assert!(reg.find("studio.ferrous.param_eq").is_some());
    }
}
