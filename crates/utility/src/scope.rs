//! `studio.ferrous.scope` — trigger-stabilised waveform capture.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_LOG, PARAM_SMOOTH,
};

use crate::util::{finite_or_zero, param, stepped};

/// Parameter id: displayed time window in milliseconds.
pub const P_TIME: u32 = 0;
/// Parameter id: trigger level in linear amplitude.
pub const P_TRIGGER: u32 = 1;
/// Parameter id: captured channel selector (0 = L, 1 = R, 2 = mid).
pub const P_CHANNEL: u32 = 2;
/// Parameter id: freeze switch.
pub const P_FREEZE: u32 = 3;

/// Ring capacity in samples; 65 536 covers 500 ms at 131 kHz.
pub const CAPACITY: usize = 65_536;

/// Descriptor for the Scope plugin.
pub struct ScopePlugin {
    info: PluginInfo,
}

impl Default for ScopePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl ScopePlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            param(
                P_TIME,
                "Window",
                "ms",
                10.0,
                500.0,
                50.0,
                PARAM_LOG | PARAM_SMOOTH,
                0,
            ),
            param(P_TRIGGER, "Trigger", "", -1.0, 1.0, 0.0, PARAM_SMOOTH, 0),
            stepped(P_CHANNEL, "Channel", 0.0, 2.0, 0.0, 3),
            stepped(P_FREEZE, "Freeze", 0.0, 1.0, 0.0, 2),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.scope"),
                name: String::from("Scope"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through oscilloscope with rising/falling trigger, L/R/mid source and freeze.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for ScopePlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(ScopeProcessor::new(48_000.0))
    }
}

/// Live Scope instance. Audio is passed through untouched.
pub struct ScopeProcessor {
    ring: Vec<f32>,
    out: Vec<f32>,
    write: usize,
    window: usize,
    trigger: f32,
    rising: bool,
    channel: u8,
    freeze: bool,
    armed: bool,
    capturing: bool,
    captured: usize,
    prev: f32,
    time_ms: f32,
    sample_rate: f32,
}

impl ScopeProcessor {
    /// Builds a scope with the default 50 ms window.
    pub fn new(sample_rate: f32) -> Self {
        let sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let window = window_samples(50.0, sr);
        Self {
            ring: vec![0.0; CAPACITY],
            out: vec![0.0; CAPACITY],
            write: 0,
            window,
            trigger: 0.0,
            rising: true,
            channel: 0,
            freeze: false,
            armed: true,
            capturing: false,
            captured: 0,
            prev: 0.0,
            time_ms: 50.0,
            sample_rate: sr,
        }
    }

    /// The most recent captured window, oldest sample first.
    pub fn capture(&self) -> &[f32] {
        &self.out[..self.window.min(self.out.len())]
    }

    /// Sets the trigger level and slope.
    pub fn set_trigger(&mut self, level: f32, rising: bool) {
        self.trigger = level.clamp(-1.0, 1.0);
        self.rising = rising;
        self.armed = true;
    }

    /// True while the display is frozen.
    pub fn is_frozen(&self) -> bool {
        self.freeze
    }

    fn resize(&mut self) {
        self.window = window_samples(self.time_ms, self.sample_rate);
        self.captured = 0;
        self.capturing = false;
        self.armed = true;
    }
}

impl Processor for ScopeProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.resize();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        for i in 0..frames {
            let l = finite_or_zero(buffer.left[i]);
            let r = finite_or_zero(buffer.right[i]);
            let s = match self.channel {
                0 => l,
                1 => r,
                _ => (l + r) * 0.5,
            };

            self.ring[self.write] = s;
            self.write = (self.write + 1) % CAPACITY;

            let crossed = if self.rising {
                self.prev < self.trigger && s >= self.trigger
            } else {
                self.prev > self.trigger && s <= self.trigger
            };
            self.prev = s;

            if !self.freeze {
                if crossed && self.armed {
                    self.armed = false;
                    self.capturing = true;
                    self.captured = 0;
                }
                if self.capturing {
                    if self.captured < self.window {
                        self.out[self.captured] = s;
                        self.captured += 1;
                    }
                    if self.captured >= self.window {
                        self.capturing = false;
                    }
                }
            }
        }

        if !self.freeze && !self.capturing && self.captured == 0 {
            self.fill_from_ring();
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_TIME => {
                self.time_ms = value.clamp(10.0, 500.0);
                self.resize();
            }
            P_TRIGGER => {
                self.trigger = value.clamp(-1.0, 1.0);
                self.armed = true;
            }
            P_CHANNEL => self.channel = value.round().clamp(0.0, 2.0) as u8,
            P_FREEZE => {
                self.freeze = value >= 0.5;
                if !self.freeze {
                    self.armed = true;
                }
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_TIME => self.time_ms,
            P_TRIGGER => self.trigger,
            P_CHANNEL => self.channel as f32,
            P_FREEZE => {
                if self.freeze {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.out.fill(0.0);
        self.write = 0;
        self.captured = 0;
        self.capturing = false;
        self.armed = true;
        self.prev = 0.0;
    }

    fn latency_samples(&self) -> usize {
        0
    }
}

impl ScopeProcessor {
    /// Mirrors the newest `window` samples of the ring into `out`, oldest first.
    fn fill_from_ring(&mut self) {
        let start = (self.write + CAPACITY - self.window) % CAPACITY;
        for k in 0..self.window {
            self.out[k] = self.ring[(start + k) % CAPACITY];
        }
    }
}

fn window_samples(ms: f32, sample_rate: f32) -> usize {
    let n = (ms * 0.001 * sample_rate).round() as usize;
    n.clamp(16, CAPACITY)
}
