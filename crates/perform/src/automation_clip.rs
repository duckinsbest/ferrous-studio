//! `studio.ferrous.automation_clip` — a re-usable automation source.
//!
//! Thirty-two breakpoints describe a shape over one cycle. The clip can follow
//! the host transport (`ctx.position_beats` at `ctx.bpm`) or free-run, can loop
//! or clamp, and publishes its current value as a read-only parameter. Audio
//! passes through untouched.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH,
};

use crate::{one_pole, param, readonly, stepped, unit, unit_norm};

/// Number of breakpoints.
pub const POINTS: usize = 32;

/// Parameter id of the first breakpoint time.
pub const P_TIME0: u32 = 0;
/// Parameter id of the first breakpoint value.
pub const P_VALUE0: u32 = POINTS as u32;
/// Parameter id: loop switch.
pub const P_LOOP: u32 = (POINTS * 2) as u32;
/// Parameter id: transport sync switch.
pub const P_SYNC: u32 = P_LOOP + 1;
/// Parameter id: cycle length in beats.
pub const P_LENGTH: u32 = P_SYNC + 1;
/// Parameter id: output smoothing.
pub const P_SMOOTHING: u32 = P_LENGTH + 1;
/// Parameter id: read-only current value.
pub const P_VALUE_OUT: u32 = P_SMOOTHING + 1;

/// Descriptor for the Automation Clip plugin.
pub struct AutomationClipPlugin {
    info: PluginInfo,
}

impl Default for AutomationClipPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl AutomationClipPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let mut params: Vec<ParamInfo> = Vec::with_capacity(POINTS * 2 + 5);
        for i in 0..POINTS {
            params.push(unit_norm(
                P_TIME0 + i as u32,
                &format!("Point {} Time", i + 1),
                i as f32 / (POINTS - 1) as f32,
            ));
        }
        for i in 0..POINTS {
            params.push(unit_norm(
                P_VALUE0 + i as u32,
                &format!("Point {} Value", i + 1),
                i as f32 / (POINTS - 1) as f32,
            ));
        }
        params.push(stepped(P_LOOP, "Loop", 0.0, 1.0, 1.0, 2));
        params.push(stepped(P_SYNC, "Sync", 0.0, 1.0, 1.0, 2));
        params.push(param(
            P_LENGTH,
            "Length",
            "beats",
            0.25,
            64.0,
            4.0,
            PARAM_AUTOMATABLE | PARAM_LOG,
            0,
        ));
        params.push(param(
            P_SMOOTHING,
            "Smoothing",
            "ms",
            0.0,
            200.0,
            10.0,
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
            0,
        ));
        params.push(readonly(P_VALUE_OUT, "Value", "", 0.0, 1.0));
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.automation_clip"),
                name: String::from("Automation Clip"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Thirty-two-point automation source with looping, transport sync and smoothing. Audio passes through unchanged.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for AutomationClipPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        let mut p = AutomationClipProcessor::new();
        p.prepare(48_000.0, fs_plugin_api::MAX_BLOCK);
        Box::new(p)
    }
}

/// Live Automation Clip instance.
pub struct AutomationClipProcessor {
    times: [f32; POINTS],
    values: [f32; POINTS],
    looping: bool,
    sync: bool,
    length_beats: f32,
    smoothing: f32,
    value: f32,
    coef: f32,
    free_beats: f64,
    sr: f32,
}

impl Default for AutomationClipProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl AutomationClipProcessor {
    /// Builds a linear-ramp clip.
    pub fn new() -> Self {
        let mut times = [0.0f32; POINTS];
        let mut values = [0.0f32; POINTS];
        for i in 0..POINTS {
            times[i] = i as f32 / (POINTS - 1) as f32;
            values[i] = i as f32 / (POINTS - 1) as f32;
        }
        Self {
            times,
            values,
            looping: true,
            sync: true,
            length_beats: 4.0,
            smoothing: 10.0,
            value: 0.0,
            coef: 1.0,
            free_beats: 0.0,
            sr: 48_000.0,
        }
    }

    /// The clip's current output value, `0..1`.
    pub fn value(&self) -> f32 {
        self.value
    }

    /// Returns the breakpoints as model automation points, sorted as authored.
    pub fn breakpoints(&self) -> Vec<fs_model::AutomationPoint> {
        (0..POINTS)
            .map(|i| fs_model::AutomationPoint {
                time: self.times[i],
                value: self.values[i],
                tension: 0.0,
            })
            .collect()
    }

    /// Evaluates the breakpoint shape at a normalised phase `0..1`.
    pub fn eval(&self, phase: f32) -> f32 {
        let p = phase.clamp(0.0, 1.0);
        if p <= self.times[0] {
            return self.values[0];
        }
        if p >= self.times[POINTS - 1] {
            return self.values[POINTS - 1];
        }
        for i in 0..POINTS - 1 {
            let a = self.times[i];
            let b = self.times[i + 1];
            if p >= a && p <= b {
                let span = (b - a).max(1e-6);
                let f = (p - a) / span;
                return self.values[i] + (self.values[i + 1] - self.values[i]) * f;
            }
        }
        self.values[POINTS - 1]
    }
}

impl Processor for AutomationClipProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.coef = one_pole(self.smoothing, self.sr);
        self.value = self.eval(0.0);
    }

    fn process(&mut self, _buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = ctx.frames.max(1);
        let len = self.length_beats.max(0.25) as f64;
        let inc = (ctx.bpm.max(1.0) as f64 / 60.0) / self.sr as f64;
        let mut beat = if self.sync {
            ctx.position_beats
        } else {
            self.free_beats
        };

        for _ in 0..frames {
            let phase = if self.looping {
                let r = (beat / len).rem_euclid(1.0);
                if r < 0.0 {
                    0.0
                } else {
                    r as f32
                }
            } else {
                ((beat / len).clamp(0.0, 1.0)) as f32
            };
            let target = self.eval(phase);
            self.value += (target - self.value) * self.coef;
            if !self.value.is_finite() {
                self.value = 0.0;
            }
            beat += inc;
        }

        if !self.sync {
            self.free_beats = beat;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (P_TIME0..P_TIME0 + POINTS as u32).contains(&id) {
            self.times[(id - P_TIME0) as usize] = unit(value);
        } else if (P_VALUE0..P_VALUE0 + POINTS as u32).contains(&id) {
            self.values[(id - P_VALUE0) as usize] = unit(value);
        } else {
            match id {
                P_LOOP => self.looping = value >= 0.5,
                P_SYNC => self.sync = value >= 0.5,
                P_LENGTH => self.length_beats = value.clamp(0.25, 64.0),
                P_SMOOTHING => {
                    self.smoothing = value.clamp(0.0, 200.0);
                    self.coef = one_pole(self.smoothing, self.sr);
                }
                _ => {}
            }
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (P_TIME0..P_TIME0 + POINTS as u32).contains(&id) {
            self.times[(id - P_TIME0) as usize]
        } else if (P_VALUE0..P_VALUE0 + POINTS as u32).contains(&id) {
            self.values[(id - P_VALUE0) as usize]
        } else {
            match id {
                P_LOOP => bool_f32(self.looping),
                P_SYNC => bool_f32(self.sync),
                P_LENGTH => self.length_beats,
                P_SMOOTHING => self.smoothing,
                P_VALUE_OUT => self.value,
                _ => 0.0,
            }
        }
    }

    fn reset(&mut self) {
        self.free_beats = 0.0;
        self.value = self.eval(0.0);
    }
}

fn bool_f32(b: bool) -> f32 {
    if b {
        1.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, ProcessContext};

    const SR: f32 = 48_000.0;

    fn ctx(frames: usize, beats: f64) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: beats,
            playing: true,
        }
    }

    fn build() -> AutomationClipProcessor {
        let mut p = AutomationClipProcessor::new();
        p.prepare(SR, 512);
        p.set_param(P_SMOOTHING, 0.0);
        p.set_param(P_LENGTH, 4.0);
        p.set_param(P_LOOP, 1.0);
        p
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut p = build();
        let mut l: Vec<f32> = (0..256).map(|i| (i as f32 * 0.11).sin()).collect();
        let mut r: Vec<f32> = (0..256).map(|i| (i as f32 * 0.29).cos()).collect();
        let l0 = l.clone();
        let r0 = r.clone();
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(256, 0.0));
        assert_eq!(l, l0);
        assert_eq!(r, r0);
    }

    #[test]
    fn value_follows_breakpoints() {
        let mut p = build();
        let mut l = vec![0.0f32; 64];
        let mut r = vec![0.0f32; 64];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(64, 2.0));
        assert!((p.value() - 0.5).abs() < 1e-3, "phase 0.5 -> {}", p.value());
        assert!((p.get_param(P_VALUE_OUT) - p.value()).abs() < 1e-6);

        let mut l = vec![0.0f32; 64];
        let mut r = vec![0.0f32; 64];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(64, 1.0));
        assert!(
            (p.value() - 0.25).abs() < 1e-3,
            "phase 0.25 -> {}",
            p.value()
        );
    }

    #[test]
    fn loop_wraps() {
        let mut p = build();
        let mut l = vec![0.0f32; 32];
        let mut r = vec![0.0f32; 32];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(32, 4.0));
        assert!(
            (p.value() - 0.0).abs() < 1e-3,
            "loop to start -> {}",
            p.value()
        );

        let mut l = vec![0.0f32; 32];
        let mut r = vec![0.0f32; 32];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(32, 12.5));
        assert!(
            (p.value() - 0.125).abs() < 1e-3,
            "3 cycles + 0.5 beats -> {}",
            p.value()
        );
    }

    #[test]
    fn breakpoints_are_exposed() {
        let p = build();
        let pts = p.breakpoints();
        assert_eq!(pts.len(), POINTS);
        assert!((pts[0].time).abs() < 1e-6);
        assert!((pts[POINTS - 1].time - 1.0).abs() < 1e-6);
    }
}
