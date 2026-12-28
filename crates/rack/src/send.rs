//! `studio.ferrous.send` — a transparent routing tap.
//!
//! The main path is passed through untouched. Two independent send levels are
//! exposed to the host through [`SendProcessor::send_level`], optionally taken
//! pre or post the module's own gain fader.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_STEPPED,
};

/// Parameter id: send A level, 0..1.
pub const SEND_A: u32 = 0;
/// Parameter id: send B level, 0..1.
pub const SEND_B: u32 = 1;
/// Parameter id: pre/post fader selector, 0 = pre, 1 = post.
pub const SEND_PRE_POST: u32 = 2;
/// Parameter id: fader gain in dB.
pub const SEND_GAIN: u32 = 3;
/// Parameter id: mute, 0 = off, 1 = on.
pub const SEND_MUTE: u32 = 4;

/// Plugin descriptor for `studio.ferrous.send`.
pub struct SendPlugin {
    info: PluginInfo,
}

impl Default for SendPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl SendPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.send"),
                name: String::from("Send"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Transparent send tap with two pre/post fader sends and mute.",
                ),
                params: vec![
                    ParamInfo::unit_norm(SEND_A, "Send A", 0.5),
                    ParamInfo::unit_norm(SEND_B, "Send B", 0.5),
                    ParamInfo {
                        id: SEND_PRE_POST,
                        name: String::from("Pre/Post"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                    ParamInfo {
                        id: SEND_GAIN,
                        name: String::from("Gain"),
                        unit: String::from("dB"),
                        min: -60.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | fs_plugin_api::PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: SEND_MUTE,
                        name: String::from("Mute"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for SendPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SendProcessor::new())
    }
}

/// Live send instance. The main path is bit-exact passthrough.
pub struct SendProcessor {
    send_a: f32,
    send_b: f32,
    post_fader: bool,
    gain_db: f32,
    mute: bool,
}

impl Default for SendProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SendProcessor {
    /// Creates a send with default parameters.
    pub fn new() -> Self {
        Self {
            send_a: 0.5,
            send_b: 0.5,
            post_fader: true,
            gain_db: 0.0,
            mute: false,
        }
    }

    /// Current `(A, B)` send levels, already scaled by the fader when in post
    /// mode and zeroed by mute.
    pub fn send_level(&self) -> (f32, f32) {
        if self.mute {
            return (0.0, 0.0);
        }
        let fader = if self.post_fader {
            10f32.powf(self.gain_db / 20.0)
        } else {
            1.0
        };
        (self.send_a * fader, self.send_b * fader)
    }
}

impl Processor for SendProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {}

    fn process(&mut self, _buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {}

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            SEND_A => self.send_a = value.clamp(0.0, 1.0),
            SEND_B => self.send_b = value.clamp(0.0, 1.0),
            SEND_PRE_POST => self.post_fader = value >= 0.5,
            SEND_GAIN => self.gain_db = value.clamp(-60.0, 24.0),
            SEND_MUTE => self.mute = value >= 0.5,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            SEND_A => self.send_a,
            SEND_B => self.send_b,
            SEND_PRE_POST => {
                if self.post_fader {
                    1.0
                } else {
                    0.0
                }
            }
            SEND_GAIN => self.gain_db,
            SEND_MUTE => {
                if self.mute {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }
}
