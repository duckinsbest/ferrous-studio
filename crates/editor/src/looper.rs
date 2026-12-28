//! `studio.ferrous.looper` — a live loop pedal.
//!
//! First pass records input into a fixed loop buffer. On wrap the pedal starts
//! playing back while folding new input in at the overdub level and decaying
//! the existing layer by the feedback amount.

use std::sync::Arc;

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

/// Parameter id: loop length in seconds.
pub const P_LOOP_LEN: u32 = 0;
/// Parameter id: feedback amount.
pub const P_FEEDBACK: u32 = 1;
/// Parameter id: overdub level.
pub const P_OVERDUB: u32 = 2;
/// Parameter id: clear-and-restart switch.
pub const P_CLEAR: u32 = 3;

/// Descriptor for the looper utility.
pub struct LooperPlugin {
    info: PluginInfo,
}

impl Default for LooperPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl LooperPlugin {
    /// Builds the static metadata.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.looper"),
                name: String::from("Looper"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from("Live loop pedal with feedback and overdub."),
                params: vec![
                    ParamInfo {
                        id: P_LOOP_LEN,
                        name: String::from("Loop Length"),
                        unit: String::from("s"),
                        min: 0.1,
                        max: 30.0,
                        default: 4.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_FEEDBACK,
                        name: String::from("Feedback"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.6,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_OVERDUB,
                        name: String::from("Overdub"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.8,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_CLEAR,
                        name: String::from("Clear"),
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

impl Plugin for LooperPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(LooperProcessor::new())
    }
}

/// Live looper instance.
pub struct LooperProcessor {
    loop_secs: f32,
    feedback: f32,
    overdub: f32,
    clear: bool,
    sample_rate: f32,
    buf: Vec<f32>,
    pos: usize,
    recording: bool,
}

impl Default for LooperProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LooperProcessor {
    /// Creates an idle looper with a four-second loop.
    pub fn new() -> Self {
        Self {
            loop_secs: 4.0,
            feedback: 0.6,
            overdub: 0.8,
            clear: false,
            sample_rate: 48_000.0,
            buf: Vec::new(),
            pos: 0,
            recording: true,
        }
    }

    /// `(recording, position)` where position is `0.0..=1.0` through the loop.
    pub fn loop_state(&self) -> (bool, f32) {
        let len = self.buf.len();
        let p = if len == 0 {
            0.0
        } else {
            self.pos as f32 / len as f32
        };
        (self.recording, p.clamp(0.0, 1.0))
    }

    /// Number of frames in the loop buffer.
    pub fn loop_frames(&self) -> usize {
        self.buf.len()
    }

    /// Clears the loop and re-arms the first pass.
    pub fn clear_loop(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.recording = true;
    }

    fn allocate(&mut self) {
        let want = ((self.loop_secs.max(0.01) * self.sample_rate.max(1.0)) as usize).max(1);
        if self.buf.len() != want {
            self.buf = vec![0.0; want];
            self.pos = 0;
            self.recording = true;
        }
    }
}

impl Processor for LooperProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.allocate();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let len = self.buf.len();
        if len == 0 {
            return;
        }
        for i in 0..buffer.frames() {
            let x = 0.5 * (buffer.left[i] + buffer.right[i]);
            let x = if x.is_finite() {
                x.clamp(-8.0, 8.0)
            } else {
                0.0
            };

            let out = if self.recording {
                self.buf[self.pos] = x;
                x
            } else {
                let y = self.buf[self.pos];
                self.buf[self.pos] = (y * self.feedback + x * self.overdub).clamp(-8.0, 8.0);
                y
            };
            buffer.left[i] = out;
            buffer.right[i] = out;

            self.pos += 1;
            if self.pos >= len {
                self.pos = 0;
                if self.recording {
                    self.recording = false;
                }
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            P_LOOP_LEN => {
                let s = v.clamp(0.1, 30.0);
                if (s - self.loop_secs).abs() > 1e-4 {
                    self.loop_secs = s;
                    self.allocate();
                }
            }
            P_FEEDBACK => self.feedback = v.clamp(0.0, 1.0),
            P_OVERDUB => self.overdub = v.clamp(0.0, 1.0),
            P_CLEAR => {
                let want = v >= 0.5;
                if want && !self.clear {
                    self.clear_loop();
                }
                self.clear = want;
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_LOOP_LEN => self.loop_secs,
            P_FEEDBACK => self.feedback,
            P_OVERDUB => self.overdub,
            P_CLEAR => {
                if self.clear {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.buf.fill(0.0);
        self.pos = 0;
        self.recording = true;
    }
}

/// Registers the looper into `registry`, returning `1` on success.
pub fn register(registry: &mut Registry) -> usize {
    if registry.register(Arc::new(LooperPlugin::new())) {
        1
    } else {
        0
    }
}
