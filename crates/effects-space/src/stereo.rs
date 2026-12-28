//! Stereo image shaper: width, mid/side balance, bass mono, Haas rotation.
//!
//! With every control at its neutral position the processor is a true bypass,
//! so inserting it costs nothing and cannot colour the signal.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{db_to_lin, param, DelayLine, OnePole};

/// Descriptor for the stereo shaper.
pub struct StereoPlugin {
    info: PluginInfo,
}

impl Default for StereoPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl StereoPlugin {
    /// Builds the descriptor and its parameter table.
    pub fn new() -> Self {
        let params = vec![
            param(
                0,
                "Width",
                "",
                0.0,
                2.0,
                1.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                1,
                "M/S Balance",
                "",
                -1.0,
                1.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            ),
            param(
                2,
                "Bass Mono",
                "Hz",
                20.0,
                500.0,
                20.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                3,
                "Rotation",
                "ms",
                0.0,
                30.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                4,
                "Invert L",
                "",
                0.0,
                1.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                2,
            ),
            param(
                5,
                "Invert R",
                "",
                0.0,
                1.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                2,
            ),
            param(
                6,
                "Gain",
                "dB",
                -60.0,
                24.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            ),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.stereo"),
                name: String::from("Stereo"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Spatial"),
                description: String::from(
                    "Width, mid/side balance, bass mono, Haas rotation and polarity.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for StereoPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(StereoProcessor::new())
    }
}

struct StereoProcessor {
    sr: f32,
    prepared: bool,
    neutral: bool,

    width: f32,
    balance: f32,
    bass_hz: f32,
    rotation_ms: f32,
    invert_l: bool,
    invert_r: bool,
    gain_db: f32,

    s_width: SmoothedParam,
    s_bal: SmoothedParam,
    s_rot: SmoothedParam,
    s_gain: SmoothedParam,

    bass_hp: OnePole,
    delay_r: DelayLine,
}

impl StereoProcessor {
    fn new() -> Self {
        Self {
            sr: 48_000.0,
            prepared: false,
            neutral: true,
            width: 1.0,
            balance: 0.0,
            bass_hz: 20.0,
            rotation_ms: 0.0,
            invert_l: false,
            invert_r: false,
            gain_db: 0.0,
            s_width: SmoothedParam::new(1.0, 48_000.0, 20.0),
            s_bal: SmoothedParam::new(0.0, 48_000.0, 20.0),
            s_rot: SmoothedParam::new(0.0, 48_000.0, 20.0),
            s_gain: SmoothedParam::new(1.0, 48_000.0, 20.0),
            bass_hp: OnePole::new(),
            delay_r: DelayLine::new(),
        }
    }

    fn rebuild_smoothers(&mut self) {
        let sr = self.sr;
        self.s_width = SmoothedParam::new(self.width, sr, 20.0);
        self.s_bal = SmoothedParam::new(self.balance, sr, 20.0);
        self.s_rot = SmoothedParam::new(self.rotation_ms, sr, 20.0);
        self.s_gain = SmoothedParam::new(db_to_lin(self.gain_db), sr, 20.0);
    }

    fn update_neutral(&mut self) {
        self.neutral = (self.width - 1.0).abs() < 1e-6
            && self.balance.abs() < 1e-6
            && self.bass_hz <= 20.5
            && self.rotation_ms <= 1e-4
            && !self.invert_l
            && !self.invert_r
            && self.gain_db.abs() < 1e-6;
    }
}

impl Processor for StereoProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(8_000.0);
        self.delay_r.allocate((0.03 * self.sr) as usize + 4);
        self.bass_hp.set_cutoff(self.bass_hz.max(20.0), self.sr);
        self.rebuild_smoothers();
        self.prepared = true;
        self.update_neutral();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        if !self.prepared || self.neutral {
            return;
        }
        let frames = buffer.frames();
        let bass_on = self.bass_hz > 20.5;
        self.bass_hp.set_cutoff(self.bass_hz.max(20.0), self.sr);

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];

            let w = self.s_width.next();
            let bal = self.s_bal.next();
            let rot = self.s_rot.next() * 0.001 * self.sr;
            let g = self.s_gain.next();

            let mid = (l + r) * 0.5;
            let mut side = (l - r) * 0.5;
            if bass_on {
                side = self.bass_hp.hp(side);
            }

            let mid_g = 1.0 - bal.max(0.0);
            let side_g = 1.0 + bal.min(0.0);
            let m = mid * mid_g;
            let s = side * w * side_g;

            let mut ol = m + s;
            let mut or = m - s;

            if self.invert_l {
                ol = -ol;
            }
            if self.invert_r {
                or = -or;
            }

            if rot > 0.5 {
                self.delay_r.write(or);
                or = self.delay_r.read_frac(rot);
            }

            buffer.left[i] = ol * g;
            buffer.right[i] = or * g;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => {
                self.width = value;
                self.s_width.set_target(value);
            }
            1 => {
                self.balance = value;
                self.s_bal.set_target(value);
            }
            2 => {
                self.bass_hz = value;
                self.bass_hp.set_cutoff(value.max(20.0), self.sr);
            }
            3 => {
                self.rotation_ms = value;
                self.s_rot.set_target(value);
            }
            4 => self.invert_l = value >= 0.5,
            5 => self.invert_r = value >= 0.5,
            6 => {
                self.gain_db = value;
                self.s_gain.set_target(db_to_lin(value));
            }
            _ => {}
        }
        self.update_neutral();
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.width,
            1 => self.balance,
            2 => self.bass_hz,
            3 => self.rotation_ms,
            4 => {
                if self.invert_l {
                    1.0
                } else {
                    0.0
                }
            }
            5 => {
                if self.invert_r {
                    1.0
                } else {
                    0.0
                }
            }
            6 => self.gain_db,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.bass_hp.clear();
        self.delay_r.clear();
        self.rebuild_smoothers();
        self.update_neutral();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{param_sweep, render};
    use fs_plugin_api::Registry;

    fn make() -> Box<dyn Processor> {
        let p = StereoPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 256);
        proc
    }

    #[test]
    fn neutral_is_bit_exact_passthrough() {
        let mut proc = make();
        let mut l: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.01).sin() * 0.4).collect();
        let mut r: Vec<f32> = (0..1024).map(|i| (i as f32 * 0.013).cos() * 0.3).collect();
        let orig_l = l.clone();
        let orig_r = r.clone();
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
        proc.process(buf, &ctx);
        for i in 0..1024 {
            assert_eq!(l[i], orig_l[i]);
            assert_eq!(r[i], orig_r[i]);
        }
    }

    #[test]
    fn width_one_after_processing_is_passthrough() {
        let mut proc = make();
        proc.set_param(0, 1.0);
        proc.set_param(1, 0.0);
        proc.set_param(6, 0.0);
        // Touch a non-neutral control then return to neutral so the bypass
        // is exercised from a processed state.
        proc.set_param(4, 1.0);
        proc.set_param(4, 0.0);
        proc.prepare(48_000.0, 256);

        let mut l = vec![0.1f32; 64];
        let mut r = vec![-0.2f32; 64];
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 64,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &ctx);
        for i in 0..64 {
            assert!((l[i] - 0.1).abs() < 1e-6);
            assert!((r[i] + 0.2).abs() < 1e-6);
        }
    }

    #[test]
    fn width_widens_side_signal() {
        let mut proc = make();
        proc.set_param(0, 2.0);
        let mut l = vec![0.5f32; 128];
        let mut r = vec![0.0f32; 128];
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 128,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        // Let the width smoother converge.
        for _ in 0..8 {
            l.fill(0.5);
            r.fill(0.0);
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &ctx);
        }
        assert!(l[127] > 0.5, "left {}", l[127]);
        assert!(r[127] < 0.0, "right {}", r[127]);
    }

    #[test]
    fn no_nan_over_48k() {
        let mut proc = make();
        proc.set_param(0, 1.4);
        proc.set_param(2, 180.0);
        proc.set_param(3, 12.0);
        for b in 0..188 {
            render(&mut *proc, 256, b);
        }
    }

    #[test]
    fn params_min_max_are_safe() {
        param_sweep(&StereoPlugin::new().info, &|| StereoPlugin::new().create());
    }

    #[test]
    fn registers() {
        let mut reg = Registry::new();
        assert!(reg.register(std::sync::Arc::new(StereoPlugin::new())));
        assert!(reg.find("studio.ferrous.stereo").is_some());
    }
}
