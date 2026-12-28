//! `studio.ferrous.deesser` — split-band sibilance compressor.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{BiquadCoeffs, BiquadState, EnvFollower};

const P_FREQ: u32 = 0;
const P_THRESHOLD: u32 = 1;
const P_RATIO: u32 = 2;
const P_ATTACK: u32 = 3;
const P_RELEASE: u32 = 4;
const P_RANGE: u32 = 5;
const P_LISTEN: u32 = 6;
const P_MIX: u32 = 7;

/// Factory for the de-esser.
pub struct DeEsserPlugin {
    info: PluginInfo,
}

impl DeEsserPlugin {
    /// Builds the plugin descriptor and parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.deesser"),
                name: String::from("De-esser"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Vocal"),
                description: String::from(
                    "Split-band de-esser that compresses only the 4–12 kHz sibilance band.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_FREQ,
                        name: String::from("Frequency"),
                        unit: String::from("Hz"),
                        min: 4_000.0,
                        max: 12_000.0,
                        default: 7_000.0,
                        flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_THRESHOLD,
                        name: String::from("Threshold"),
                        unit: String::from("dB"),
                        min: -60.0,
                        max: 0.0,
                        default: -32.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_RATIO,
                        name: String::from("Ratio"),
                        unit: String::from(":1"),
                        min: 1.0,
                        max: 20.0,
                        default: 4.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_ATTACK,
                        name: String::from("Attack"),
                        unit: String::from("ms"),
                        min: 0.1,
                        max: 50.0,
                        default: 2.0,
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
                        id: P_RANGE,
                        name: String::from("Range"),
                        unit: String::from("dB"),
                        min: 0.0,
                        max: 30.0,
                        default: 24.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_LISTEN,
                        name: String::from("Listen"),
                        unit: String::new(),
                        min: 0.0,
                        max: 2.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 3,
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
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for DeEsserPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for DeEsserPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(DeEsserProcessor::new())
    }
}

/// Live de-esser instance.
pub struct DeEsserProcessor {
    sample_rate: f32,
    frequency: f32,
    threshold: f32,
    ratio: f32,
    attack_ms: f32,
    release_ms: f32,
    range: f32,
    listen: usize,
    mix: SmoothedParam,
    mix_target: f32,
    band_coeffs: BiquadCoeffs,
    band_l: BiquadState,
    band_r: BiquadState,
    env_l: EnvFollower,
    env_r: EnvFollower,
    gain_l: f32,
    gain_r: f32,
}

impl DeEsserProcessor {
    /// Builds a processor with the default parameter values.
    pub fn new() -> Self {
        let mut p = Self {
            sample_rate: 48_000.0,
            frequency: 7_000.0,
            threshold: -32.0,
            ratio: 4.0,
            attack_ms: 2.0,
            release_ms: 80.0,
            range: 24.0,
            listen: 0,
            mix: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_target: 1.0,
            band_coeffs: BiquadCoeffs::default(),
            band_l: BiquadState::default(),
            band_r: BiquadState::default(),
            env_l: EnvFollower::default(),
            env_r: EnvFollower::default(),
            gain_l: 1.0,
            gain_r: 1.0,
        };
        p.update_coeffs();
        p.update_env();
        p
    }

    fn update_coeffs(&mut self) {
        let f = self.frequency.clamp(4_000.0, 12_000.0);
        self.band_coeffs = BiquadCoeffs::bandpass(self.sample_rate, f, 1.2);
    }

    fn update_env(&mut self) {
        self.env_l
            .set_times(self.sample_rate, self.attack_ms, self.release_ms);
        self.env_r
            .set_times(self.sample_rate, self.attack_ms, self.release_ms);
    }

    fn gain_for(&self, env: f32) -> f32 {
        let level = 20.0 * (env + 1.0e-9).log10();
        let over = (level - self.threshold).max(0.0);
        let ratio = self.ratio.max(1.0);
        let reduction = (over * (1.0 - 1.0 / ratio)).min(self.range.max(0.0));
        10f32.powf(-reduction / 20.0)
    }
}

impl Default for DeEsserProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for DeEsserProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 1.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.mix = SmoothedParam::new(self.mix_target, self.sample_rate, 15.0);
        self.update_coeffs();
        self.update_env();
        self.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            let bl = self.band_l.process(&self.band_coeffs, l);
            let br = self.band_r.process(&self.band_coeffs, r);
            let el = self.env_l.process(bl);
            let er = self.env_r.process(br);
            let gl = self.gain_for(el);
            let gr = self.gain_for(er);
            self.gain_l += (gl - self.gain_l) * 0.02;
            self.gain_r += (gr - self.gain_r) * 0.02;
            let (wl, wr) = match self.listen {
                0 => (l - bl + bl * self.gain_l, r - br + br * self.gain_r),
                1 => (bl, br),
                _ => (bl - bl * self.gain_l, br - br * self.gain_r),
            };
            let mix = self.mix.next();
            buffer.left[i] = l * (1.0 - mix) + wl * mix;
            buffer.right[i] = r * (1.0 - mix) + wr * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_FREQ => {
                self.frequency = value.clamp(4_000.0, 12_000.0);
                self.update_coeffs();
            }
            P_THRESHOLD => self.threshold = value.clamp(-60.0, 0.0),
            P_RATIO => self.ratio = value.clamp(1.0, 20.0),
            P_ATTACK => {
                self.attack_ms = value.clamp(0.1, 50.0);
                self.update_env();
            }
            P_RELEASE => {
                self.release_ms = value.clamp(5.0, 500.0);
                self.update_env();
            }
            P_RANGE => self.range = value.clamp(0.0, 30.0),
            P_LISTEN => self.listen = value.round().clamp(0.0, 2.0) as usize,
            P_MIX => {
                self.mix_target = value.clamp(0.0, 1.0);
                self.mix.set_target(self.mix_target);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_FREQ => self.frequency,
            P_THRESHOLD => self.threshold,
            P_RATIO => self.ratio,
            P_ATTACK => self.attack_ms,
            P_RELEASE => self.release_ms,
            P_RANGE => self.range,
            P_LISTEN => self.listen as f32,
            P_MIX => self.mix_target,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.band_l.reset();
        self.band_r.reset();
        self.env_l.reset();
        self.env_r.reset();
        self.gain_l = 1.0;
        self.gain_r = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{finite, probe_signal, rms, run, sine, sweep_params};

    fn tone_ratio(freq: f32) -> f32 {
        let mut p = DeEsserProcessor::new();
        p.prepare(48_000.0, 512);
        let input = sine(freq, 0.5, 24_000);
        let out = run(&mut p, &input, 512);
        let tail_in = rms(&input[12_000..]);
        let tail_out = rms(&out[12_000..]);
        tail_out / tail_in.max(1.0e-9)
    }

    #[test]
    fn attenuates_sibilance_only() {
        let r7 = tone_ratio(7_000.0);
        let r2 = tone_ratio(200.0);
        assert!(r7 < r2 * 0.6, "7 kHz ratio {r7}, 200 Hz ratio {r2}");
        assert!(r7 < 0.5, "7 kHz was not compressed: {r7}");
    }

    #[test]
    fn nan_free_and_param_extremes() {
        let info = DeEsserPlugin::new().info().clone();
        let mut p = DeEsserProcessor::new();
        p.prepare(48_000.0, 512);
        let input = probe_signal(48_000);
        let out = run(&mut p, &input, 512);
        assert!(finite(&out), "non-finite sample in 48k block");
        sweep_params(&mut p, &info);
    }
}
