//! `studio.ferrous.scope_plugin` — pass-through triggered oscilloscope.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::plugins::{finite_or, param, stepped, BIPOLAR_SMOOTH, LOG_SMOOTH};
use crate::scope::ScopeCapture;

/// Parameter id: trigger level, linear amplitude.
pub const P_TRIGGER: u32 = 0;
/// Parameter id: edge selector (`0` rising, `1` falling).
pub const P_EDGE: u32 = 1;
/// Parameter id: displayed window in milliseconds.
pub const P_WINDOW: u32 = 2;
/// Parameter id: source channel (`0` L, `1` R, `2` mid).
pub const P_CHANNEL: u32 = 3;

/// Ring capacity in samples.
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
            param(P_TRIGGER, "Trigger", "", -1.0, 1.0, 0.0, BIPOLAR_SMOOTH, 0),
            stepped(P_EDGE, "Edge", 0.0, 1.0, 0.0, 2),
            param(P_WINDOW, "Window", "ms", 10.0, 500.0, 50.0, LOG_SMOOTH, 0),
            stepped(P_CHANNEL, "Channel", 0.0, 2.0, 0.0, 3),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.scope_plugin"),
                name: String::from("Scope"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through oscilloscope with rising/falling trigger, hold-off, channel select and time window.",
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
        Box::new(ScopeProcessor::new())
    }
}

/// Live triggered capture.
pub struct ScopeProcessor {
    trigger: f32,
    rising: bool,
    window_ms: f32,
    channel: usize,
    sample_rate: f32,
    ring: Vec<f32>,
    ring_pos: usize,
    ring_len: usize,
    capture: ScopeCapture,
}

impl Default for ScopeProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl ScopeProcessor {
    /// Builds an unprepared processor.
    pub fn new() -> Self {
        Self {
            trigger: 0.0,
            rising: true,
            window_ms: 50.0,
            channel: 0,
            sample_rate: 48_000.0,
            ring: Vec::new(),
            ring_pos: 0,
            ring_len: 0,
            capture: ScopeCapture {
                samples: Vec::new(),
                triggered: false,
            },
        }
    }

    /// Most recent capture.
    pub fn capture(&self) -> &ScopeCapture {
        &self.capture
    }

    fn window_samples(&self) -> usize {
        let w = (self.window_ms.max(1.0) * 0.001 * self.sample_rate) as usize;
        w.clamp(2, CAPACITY)
    }

    fn sample_at(&self, logical: usize) -> f32 {
        let cap = self.ring.len();
        if cap == 0 {
            return 0.0;
        }
        let start = (self.ring_pos + cap - self.ring_len) % cap;
        self.ring[(start + logical) % cap]
    }
}

impl Processor for ScopeProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.ring = vec![0.0f32; CAPACITY];
        self.ring_pos = 0;
        self.ring_len = 0;
        self.capture = ScopeCapture {
            samples: vec![0.0f32; CAPACITY],
            triggered: false,
        };
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if self.ring.is_empty() {
            return;
        }
        let cap = self.ring.len();
        for i in 0..frames {
            let s = match self.channel {
                1 => buffer.right[i],
                2 => 0.5 * (buffer.left[i] + buffer.right[i]),
                _ => buffer.left[i],
            };
            self.ring[self.ring_pos] = if s.is_finite() { s } else { 0.0 };
            self.ring_pos = (self.ring_pos + 1) % cap;
            if self.ring_len < cap {
                self.ring_len += 1;
            }
        }

        let w = self.window_samples();
        let mut start = 0usize;
        let mut triggered = false;
        if self.ring_len >= 2 && w >= 2 {
            let mut prev = self.sample_at(0);
            for i in 1..self.ring_len {
                let cur = self.sample_at(i);
                let hit = if self.rising {
                    prev < self.trigger && cur >= self.trigger
                } else {
                    prev > self.trigger && cur <= self.trigger
                };
                if hit {
                    start = i;
                    triggered = true;
                    break;
                }
                prev = cur;
            }
        }

        let avail = self.ring_len.saturating_sub(start);
        let count = w.min(avail).max(1);
        if self.capture.samples.capacity() < count {
            return;
        }
        self.capture.samples.resize(count, 0.0);
        let cap = self.ring.len();
        let ring_start = (self.ring_pos + cap - self.ring_len) % cap;
        let ring = &self.ring;
        for k in 0..count {
            self.capture.samples[k] = ring[(ring_start + start + k) % cap];
        }
        self.capture.triggered = triggered;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = finite_or(value, 0.0);
        match id {
            P_TRIGGER => self.trigger = v.clamp(-1.0, 1.0),
            P_EDGE => self.rising = v.round() < 0.5,
            P_WINDOW => self.window_ms = v.clamp(10.0, 500.0),
            P_CHANNEL => self.channel = v.round().clamp(0.0, 2.0) as usize,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_TRIGGER => self.trigger,
            P_EDGE => {
                if self.rising {
                    0.0
                } else {
                    1.0
                }
            }
            P_WINDOW => self.window_ms,
            P_CHANNEL => self.channel as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.ring_pos = 0;
        self.ring_len = 0;
        self.capture.triggered = false;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trigger_finds_the_rising_edge() {
        let mut p = ScopeProcessor::new();
        p.prepare(48_000.0, 512);
        p.set_param(P_TRIGGER, 0.4);
        p.set_param(P_WINDOW, 10.0);
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 64,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let mut l = vec![0.0f32; 64];
        let mut r = vec![0.0f32; 64];
        for i in 32..64 {
            l[i] = 0.8;
            r[i] = 0.8;
        }
        p.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &ctx,
        );
        let cap = p.capture();
        assert!(cap.triggered);
        assert!(!cap.samples.is_empty());
        assert!((cap.samples[0] - 0.8).abs() < 1e-6);
    }
}
