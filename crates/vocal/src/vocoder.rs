//! `studio.ferrous.vocoder` — band-split vocoder with an external modulator.
//!
//! The main input is the carrier. The modulator is copied into an internal
//! buffer by the host through [`VocoderProcessor::set_modulator`]; when none
//! has been supplied the carrier modulates itself.

use fs_plugin_api::{
    AudioBuffer, BusInfo, BusWidth, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext,
    Processor, SmoothedParam, MAX_BLOCK, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH,
    PARAM_STEPPED,
};

use crate::util::{BiquadCoeffs, BiquadState, EnvFollower, Rng};

const MAX_BANDS: usize = 32;

const P_BANDS: u32 = 0;
const P_ATTACK: u32 = 1;
const P_RELEASE: u32 = 2;
const P_FORMANT: u32 = 3;
const P_BANDWIDTH: u32 = 4;
const P_HIGHPASS: u32 = 5;
const P_MIX: u32 = 6;
const P_NOISE: u32 = 7;

/// Factory for the vocoder effect.
pub struct VocoderPlugin {
    info: PluginInfo,
}

impl VocoderPlugin {
    /// Builds the plugin descriptor and parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vocoder"),
                name: String::from("Vocoder"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Vocal"),
                description: String::from(
                    "32-band analysis/synthesis vocoder with an internal modulator bus.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_BANDS,
                        name: String::from("Bands"),
                        unit: String::new(),
                        min: 8.0,
                        max: 32.0,
                        default: 24.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 25,
                    },
                    ParamInfo {
                        id: P_ATTACK,
                        name: String::from("Attack"),
                        unit: String::from("ms"),
                        min: 0.5,
                        max: 100.0,
                        default: 8.0,
                        flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_RELEASE,
                        name: String::from("Release"),
                        unit: String::from("ms"),
                        min: 5.0,
                        max: 500.0,
                        default: 80.0,
                        flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_FORMANT,
                        name: String::from("Formant"),
                        unit: String::from("st"),
                        min: -12.0,
                        max: 12.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_BANDWIDTH,
                        name: String::from("Bandwidth"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.45,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_HIGHPASS,
                        name: String::from("Mod HP"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                    ParamInfo {
                        id: P_MIX,
                        name: String::from("Mix"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_NOISE,
                        name: String::from("Unvoiced"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                ],
                inputs: vec![
                    BusInfo::stereo_main(),
                    BusInfo {
                        name: String::from("modulator"),
                        width: BusWidth::Mono,
                        optional: true,
                    },
                ],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for VocoderPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for VocoderPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(VocoderProcessor::new())
    }
}

/// Live vocoder instance. The host fills the modulator with
/// [`VocoderProcessor::set_modulator`] before each block.
pub struct VocoderProcessor {
    sample_rate: f32,
    max_block: usize,
    bands: usize,
    attack_ms: f32,
    release_ms: f32,
    formant: f32,
    bandwidth: f32,
    hp_on: bool,
    mix: SmoothedParam,
    mix_target: f32,
    noise: f32,
    mod_buf: Vec<f32>,
    mod_len: usize,
    has_mod: bool,
    hp_coeffs: BiquadCoeffs,
    hp_state: BiquadState,
    mod_coeffs: [BiquadCoeffs; MAX_BANDS],
    car_coeffs: [BiquadCoeffs; MAX_BANDS],
    mod_state: [BiquadState; MAX_BANDS],
    car_state_l: [BiquadState; MAX_BANDS],
    car_state_r: [BiquadState; MAX_BANDS],
    env: [EnvFollower; MAX_BANDS],
    rng: Rng,
}

impl VocoderProcessor {
    /// Builds a processor with the default parameter values.
    pub fn new() -> Self {
        let mut p = Self {
            sample_rate: 48_000.0,
            max_block: MAX_BLOCK,
            bands: 24,
            attack_ms: 8.0,
            release_ms: 80.0,
            formant: 0.0,
            bandwidth: 0.45,
            hp_on: true,
            mix: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_target: 1.0,
            noise: 0.0,
            mod_buf: vec![0.0; MAX_BLOCK],
            mod_len: 0,
            has_mod: false,
            hp_coeffs: BiquadCoeffs::default(),
            hp_state: BiquadState::default(),
            mod_coeffs: [BiquadCoeffs::default(); MAX_BANDS],
            car_coeffs: [BiquadCoeffs::default(); MAX_BANDS],
            mod_state: [BiquadState::default(); MAX_BANDS],
            car_state_l: [BiquadState::default(); MAX_BANDS],
            car_state_r: [BiquadState::default(); MAX_BANDS],
            env: [EnvFollower::default(); MAX_BANDS],
            rng: Rng::new(0x1234_5678),
        };
        p.update_env();
        p.update_coeffs();
        p
    }

    /// Copies a modulator block into the preallocated sidechain buffer.
    ///
    /// The copy is truncated to the prepared block size and never allocates.
    pub fn set_modulator(&mut self, data: &[f32]) {
        if self.mod_buf.is_empty() {
            return;
        }
        let n = data.len().min(self.mod_buf.len());
        self.mod_buf[..n].copy_from_slice(&data[..n]);
        self.mod_len = n;
        self.has_mod = n > 0;
    }

    /// True once a non-empty modulator block has been supplied.
    pub fn has_modulator(&self) -> bool {
        self.has_mod
    }

    fn update_env(&mut self) {
        for e in self.env.iter_mut() {
            e.set_times(self.sample_rate, self.attack_ms, self.release_ms);
        }
    }

    fn update_coeffs(&mut self) {
        let n = self.bands.clamp(2, MAX_BANDS);
        let q = 16.0f32.powf(1.0 - self.bandwidth.clamp(0.0, 1.0));
        let sr = self.sample_rate;
        let shift = 2.0f32.powf(self.formant / 12.0);
        let span = 12_000.0f32 / 60.0;
        for k in 0..MAX_BANDS {
            let t = if n > 1 {
                (k as f32 / (n - 1) as f32).min(1.0)
            } else {
                0.0
            };
            let f = 60.0 * span.powf(t);
            self.mod_coeffs[k] = BiquadCoeffs::bandpass(sr, f, q);
            let fc = (f * shift).clamp(30.0, sr * 0.45);
            self.car_coeffs[k] = BiquadCoeffs::bandpass(sr, fc, q);
        }
        self.hp_coeffs = BiquadCoeffs::highpass(sr, 120.0, 0.707);
    }
}

impl Default for VocoderProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for VocoderProcessor {
    fn prepare(&mut self, sample_rate: f32, max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 1.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.max_block = max_block.max(1);
        if self.mod_buf.len() < self.max_block {
            self.mod_buf.resize(self.max_block, 0.0);
        }
        self.mod_len = 0;
        self.has_mod = false;
        self.mix = SmoothedParam::new(self.mix_target, self.sample_rate, 15.0);
        self.update_env();
        self.update_coeffs();
        self.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let n = self.bands.clamp(1, MAX_BANDS);
        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            let raw_mod = if self.has_mod && self.mod_len > 0 {
                self.mod_buf[i % self.mod_len]
            } else {
                0.5 * (l + r)
            };
            let filtered = self.hp_state.process(&self.hp_coeffs, raw_mod);
            let m = if self.hp_on { filtered } else { raw_mod };
            let mut wet_l = 0.0;
            let mut wet_r = 0.0;
            let mut env_sum = 0.0;
            for k in 0..n {
                let band = self.mod_state[k].process(&self.mod_coeffs[k], m);
                let env = self.env[k].process(band);
                env_sum += env;
                let bl = self.car_state_l[k].process(&self.car_coeffs[k], l);
                let br = self.car_state_r[k].process(&self.car_coeffs[k], r);
                wet_l += bl * env;
                wet_r += br * env;
            }
            wet_l *= 1.6;
            wet_r *= 1.6;
            if self.noise > 0.0 {
                let level = self.noise * (env_sum / n as f32);
                let nz = self.rng.next_f32() * level;
                wet_l += nz;
                wet_r += nz;
            }
            let mix = self.mix.next();
            buffer.left[i] = l * (1.0 - mix) + wet_l * mix;
            buffer.right[i] = r * (1.0 - mix) + wet_r * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_BANDS => {
                self.bands = value.clamp(8.0, 32.0).round() as usize;
                self.update_coeffs();
            }
            P_ATTACK => {
                self.attack_ms = value.clamp(0.5, 100.0);
                self.update_env();
            }
            P_RELEASE => {
                self.release_ms = value.clamp(5.0, 500.0);
                self.update_env();
            }
            P_FORMANT => {
                self.formant = value.clamp(-12.0, 12.0);
                self.update_coeffs();
            }
            P_BANDWIDTH => {
                self.bandwidth = value.clamp(0.0, 1.0);
                self.update_coeffs();
            }
            P_HIGHPASS => self.hp_on = value >= 0.5,
            P_MIX => {
                self.mix_target = value.clamp(0.0, 1.0);
                self.mix.set_target(self.mix_target);
            }
            P_NOISE => self.noise = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_BANDS => self.bands as f32,
            P_ATTACK => self.attack_ms,
            P_RELEASE => self.release_ms,
            P_FORMANT => self.formant,
            P_BANDWIDTH => self.bandwidth,
            P_HIGHPASS => {
                if self.hp_on {
                    1.0
                } else {
                    0.0
                }
            }
            P_MIX => self.mix_target,
            P_NOISE => self.noise,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.hp_state.reset();
        for k in 0..MAX_BANDS {
            self.mod_state[k].reset();
            self.car_state_l[k].reset();
            self.car_state_r[k].reset();
            self.env[k].reset();
        }
    }

    fn latency_samples(&self) -> usize {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{ctx, finite, probe_signal, rms, run, sine, sweep_params};

    #[test]
    fn modulator_changes_output() {
        let mut p = VocoderProcessor::new();
        p.prepare(48_000.0, 512);
        assert!(!p.has_modulator());

        let n = 16_384;
        let mut carrier = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f32 / 48_000.0;
            carrier.push(
                0.35 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
                    + 0.2 * (2.0 * std::f32::consts::PI * 440.0 * t).sin()
                    + 0.1 * (2.0 * std::f32::consts::PI * 880.0 * t).sin(),
            );
        }
        let modulator = sine(440.0, 0.8, n);

        let block = 512;
        let mut out = Vec::with_capacity(n);
        let mut l = vec![0.0f32; block];
        let mut r = vec![0.0f32; block];
        let mut pos = 0;
        while pos < n {
            let m = block.min(n - pos);
            l[..m].copy_from_slice(&carrier[pos..pos + m]);
            r[..m].copy_from_slice(&carrier[pos..pos + m]);
            p.set_modulator(&modulator[pos..pos + m]);
            p.process(
                AudioBuffer {
                    left: &mut l[..m],
                    right: &mut r[..m],
                },
                &ctx(m),
            );
            out.extend_from_slice(&l[..m]);
            pos += m;
        }

        assert!(p.has_modulator());
        assert!(rms(&out) > 1.0e-3, "output is silent: {}", rms(&out));
        let diff: Vec<f32> = out.iter().zip(carrier.iter()).map(|(a, b)| a - b).collect();
        assert!(rms(&diff) > 1.0e-3, "output matches the dry carrier");
        assert!(finite(&out));
    }

    #[test]
    fn nan_free_and_param_extremes() {
        let info = VocoderPlugin::new().info().clone();
        let mut p = VocoderProcessor::new();
        p.prepare(48_000.0, 512);
        let input = probe_signal(48_000);
        let out = run(&mut p, &input, 512);
        assert!(finite(&out), "non-finite sample in 48k block");
        sweep_params(&mut p, &info);
    }
}
