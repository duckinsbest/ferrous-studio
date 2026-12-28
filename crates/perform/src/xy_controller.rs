//! `studio.ferrous.xy_controller` — a two-axis modulation source.
//!
//! Audio passes through untouched. The plugin exists to publish a smoothed X/Y
//! pair that other plugins can bind to, optionally snapping to a grid.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::{one_pole, param, readonly, stepped, unit, unit_norm};

/// Parameter id: X axis input.
pub const P_X: u32 = 0;
/// Parameter id: Y axis input.
pub const P_Y: u32 = 1;
/// Parameter id: smoothing time.
pub const P_SMOOTHING: u32 = 2;
/// Parameter id: snap-to-grid switch.
pub const P_SNAP: u32 = 3;
/// Parameter id: grid divisions.
pub const P_DIVISIONS: u32 = 4;
/// Parameter id: read-only X output.
pub const P_X_OUT: u32 = 5;
/// Parameter id: read-only Y output.
pub const P_Y_OUT: u32 = 6;

/// Descriptor for the X/Y Controller plugin.
pub struct XyControllerPlugin {
    info: PluginInfo,
}

impl Default for XyControllerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl XyControllerPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            unit_norm(P_X, "X", 0.5),
            unit_norm(P_Y, "Y", 0.5),
            param(
                P_SMOOTHING,
                "Smoothing",
                "ms",
                0.0,
                500.0,
                15.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            stepped(P_SNAP, "Snap", 0.0, 1.0, 0.0, 2),
            param(
                P_DIVISIONS,
                "Divisions",
                "",
                2.0,
                32.0,
                8.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                31,
            ),
            readonly(P_X_OUT, "X Out", "", 0.0, 1.0),
            readonly(P_Y_OUT, "Y Out", "", 0.0, 1.0),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.xy_controller"),
                name: String::from("X/Y Controller"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Two-axis modulation source with smoothing, optional grid snapping and read-only axis outputs. Audio passes through unchanged.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for XyControllerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        let mut p = XyControllerProcessor {
            x: 0.5,
            y: 0.5,
            smoothing: 15.0,
            snap: false,
            divisions: 8.0,
            out_x: 0.5,
            out_y: 0.5,
            coef: 1.0,
            sr: 48_000.0,
        };
        p.prepare(48_000.0, fs_plugin_api::MAX_BLOCK);
        Box::new(p)
    }
}

/// Live X/Y Controller instance.
pub struct XyControllerProcessor {
    x: f32,
    y: f32,
    smoothing: f32,
    snap: bool,
    divisions: f32,
    out_x: f32,
    out_y: f32,
    coef: f32,
    sr: f32,
}

impl XyControllerProcessor {
    /// Returns the current smoothed (and possibly snapped) axes.
    pub fn axes(&self) -> (f32, f32) {
        (self.out_x, self.out_y)
    }

    #[inline]
    fn snap_value(&self, v: f32) -> f32 {
        if self.snap {
            let d = self.divisions.max(2.0) - 1.0;
            let q = (v * d).round() / d;
            q.clamp(0.0, 1.0)
        } else {
            v
        }
    }
}

impl Processor for XyControllerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.coef = one_pole(self.smoothing, self.sr);
        self.out_x = self.snap_value(self.x);
        self.out_y = self.snap_value(self.y);
    }

    fn process(&mut self, _buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let tx = self.snap_value(self.x);
        let ty = self.snap_value(self.y);
        self.out_x += (tx - self.out_x) * self.coef;
        self.out_y += (ty - self.out_y) * self.coef;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_X => self.x = unit(value),
            P_Y => self.y = unit(value),
            P_SMOOTHING => {
                self.smoothing = value.clamp(0.0, 500.0);
                self.coef = one_pole(self.smoothing, self.sr);
            }
            P_SNAP => self.snap = value >= 0.5,
            P_DIVISIONS => self.divisions = value.clamp(2.0, 32.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_X => self.x,
            P_Y => self.y,
            P_SMOOTHING => self.smoothing,
            P_SNAP => {
                if self.snap {
                    1.0
                } else {
                    0.0
                }
            }
            P_DIVISIONS => self.divisions,
            P_X_OUT => self.out_x,
            P_Y_OUT => self.out_y,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.out_x = self.snap_value(self.x);
        self.out_y = self.snap_value(self.y);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, ProcessContext};

    const SR: f32 = 48_000.0;

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn build() -> XyControllerProcessor {
        let mut p = XyControllerProcessor {
            x: 0.5,
            y: 0.5,
            smoothing: 15.0,
            snap: false,
            divisions: 8.0,
            out_x: 0.5,
            out_y: 0.5,
            coef: 1.0,
            sr: SR,
        };
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut p = build();
        let mut l: Vec<f32> = (0..256).map(|i| (i as f32 * 0.137).sin()).collect();
        let mut r: Vec<f32> = (0..256).map(|i| (i as f32 * 0.211).cos()).collect();
        let l0 = l.clone();
        let r0 = r.clone();
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(256));
        assert_eq!(l, l0);
        assert_eq!(r, r0);
    }

    #[test]
    fn axes_track_inputs() {
        let mut p = build();
        p.set_param(P_SMOOTHING, 0.0);
        p.set_param(P_X, 0.25);
        p.set_param(P_Y, 0.8);
        let mut l = vec![0.0f32; 8];
        let mut r = vec![0.0f32; 8];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(8));
        let (x, y) = p.axes();
        assert!((x - 0.25).abs() < 1e-4, "x {x}");
        assert!((y - 0.8).abs() < 1e-4, "y {y}");
    }

    #[test]
    fn snapping_quantises() {
        let mut p = build();
        p.set_param(P_SMOOTHING, 0.0);
        p.set_param(P_SNAP, 1.0);
        p.set_param(P_DIVISIONS, 4.0);
        p.set_param(P_X, 0.28);
        let mut l = vec![0.0f32; 8];
        let mut r = vec![0.0f32; 8];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(8));
        assert!((p.axes().0 - 1.0 / 3.0).abs() < 1e-4, "got {}", p.axes().0);
    }
}
