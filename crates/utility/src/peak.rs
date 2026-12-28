//! `studio.ferrous.peak_controller` — envelope follower used as a modulation source.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_LOG, PARAM_SMOOTH,
};

use crate::util::{finite_or_zero, one_pole_coeff, param, readonly, stepped};

/// Parameter id: attack time in milliseconds.
pub const P_ATTACK: u32 = 0;
/// Parameter id: release time in milliseconds.
pub const P_RELEASE: u32 = 1;
/// Parameter id: input gain before detection.
pub const P_GAIN: u32 = 2;
/// Parameter id: output floor.
pub const P_FLOOR: u32 = 3;
/// Parameter id: response curve exponent.
pub const P_CURVE: u32 = 4;
/// Parameter id: detector mode, 0 = peak, 1 = RMS.
pub const P_MODE: u32 = 5;
/// Parameter id: current control value, `0..1`, read-only.
pub const P_VALUE: u32 = 6;

/// Descriptor for the Peak Controller plugin.
pub struct PeakControllerPlugin {
    info: PluginInfo,
}

impl Default for PeakControllerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl PeakControllerPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            param(
                P_ATTACK,
                "Attack",
                "ms",
                0.1,
                500.0,
                10.0,
                PARAM_LOG | PARAM_SMOOTH,
                0,
            ),
            param(
                P_RELEASE,
                "Release",
                "ms",
                1.0,
                2000.0,
                200.0,
                PARAM_LOG | PARAM_SMOOTH,
                0,
            ),
            param(P_GAIN, "Gain", "", 0.0, 4.0, 1.0, PARAM_SMOOTH, 0),
            param(P_FLOOR, "Floor", "", 0.0, 1.0, 0.0, PARAM_SMOOTH, 0),
            param(P_CURVE, "Curve", "", 0.1, 4.0, 1.0, PARAM_SMOOTH, 0),
            stepped(P_MODE, "Mode", 0.0, 1.0, 0.0, 2),
            readonly(P_VALUE, "Value", "", 0.0, 1.0),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.peak_controller"),
                name: String::from("Peak Controller"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Envelope follower that turns program level into a smooth 0..1 control signal for parameter linking.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for PeakControllerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(PeakControllerProcessor::new(48_000.0))
    }
}

/// Live Peak Controller instance. Audio is passed through untouched.
pub struct PeakControllerProcessor {
    attack_ms: f32,
    release_ms: f32,
    gain: f32,
    floor: f32,
    curve: f32,
    mode: u8,
    value: f32,
    env: f32,
    rms: f32,
    atk_coeff: f32,
    rel_coeff: f32,
    rms_coeff: f32,
    sample_rate: f32,
}

impl PeakControllerProcessor {
    /// Builds a follower at the default 10 ms attack / 200 ms release.
    pub fn new(sample_rate: f32) -> Self {
        let mut p = Self {
            attack_ms: 10.0,
            release_ms: 200.0,
            gain: 1.0,
            floor: 0.0,
            curve: 1.0,
            mode: 0,
            value: 0.0,
            env: 0.0,
            rms: 0.0,
            atk_coeff: 0.0,
            rel_coeff: 0.0,
            rms_coeff: 0.0,
            sample_rate: 48_000.0,
        };
        p.configure(sample_rate);
        p
    }

    /// Current control value in `0..1`.
    pub fn value(&self) -> f32 {
        self.value
    }

    fn configure(&mut self, sample_rate: f32) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.atk_coeff = one_pole_coeff(self.attack_ms, self.sample_rate);
        self.rel_coeff = one_pole_coeff(self.release_ms, self.sample_rate);
        self.rms_coeff = one_pole_coeff(50.0, self.sample_rate);
    }
}

impl Processor for PeakControllerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.configure(sample_rate);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        for i in 0..frames {
            let l = finite_or_zero(buffer.left[i]);
            let r = finite_or_zero(buffer.right[i]);
            let inst = if self.mode == 0 {
                l.abs().max(r.abs())
            } else {
                let sq = (l * l + r * r) * 0.5;
                self.rms += (sq - self.rms) * self.rms_coeff;
                self.rms.max(0.0).sqrt()
            };

            let target = (inst * self.gain).clamp(0.0, 1.0);
            let coeff = if target > self.env {
                self.atk_coeff
            } else {
                self.rel_coeff
            };
            self.env += (target - self.env) * coeff;
            self.env = self.env.clamp(0.0, 1.0);

            let shaped = self.env.max(0.0).powf(self.curve.clamp(0.1, 4.0));
            let out = self.floor + (1.0 - self.floor) * shaped;
            self.value = out.clamp(0.0, 1.0);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_ATTACK => {
                self.attack_ms = value.clamp(0.1, 500.0);
                self.atk_coeff = one_pole_coeff(self.attack_ms, self.sample_rate);
            }
            P_RELEASE => {
                self.release_ms = value.clamp(1.0, 2000.0);
                self.rel_coeff = one_pole_coeff(self.release_ms, self.sample_rate);
            }
            P_GAIN => self.gain = value.clamp(0.0, 4.0),
            P_FLOOR => self.floor = value.clamp(0.0, 1.0),
            P_CURVE => self.curve = value.clamp(0.1, 4.0),
            P_MODE => self.mode = if value >= 0.5 { 1 } else { 0 },
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_ATTACK => self.attack_ms,
            P_RELEASE => self.release_ms,
            P_GAIN => self.gain,
            P_FLOOR => self.floor,
            P_CURVE => self.curve,
            P_MODE => self.mode as f32,
            P_VALUE => self.value,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.env = 0.0;
        self.rms = 0.0;
        self.value = 0.0;
    }

    fn latency_samples(&self) -> usize {
        0
    }
}
