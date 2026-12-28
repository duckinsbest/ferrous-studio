//! `studio.ferrous.xyz_controller` — a three-axis modulation source.
//!
//! Three unit parameters (X, Y, Z) drive three read-only outputs. A one-pole
//! smoother removes the staircase from a mouse-dragged axis, and an optional
//! snap grid quantises the smoothed result so an axis lands on musical
//! divisions instead of free-floating values.
//!
//! The smoother advances at [`crate::util::CONTROL_PERIOD`] frames, so the cost
//! is one multiply per 64 samples regardless of block size.
//!
//! Audio is a bit-exact passthrough.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam,
};

use crate::util::{norm, quantise, stepped, unit, CONTROL_PERIOD};

/// Parameter id: X axis, `0..1`.
pub const P_X: u32 = 0;
/// Parameter id: Y axis, `0..1`.
pub const P_Y: u32 = 1;
/// Parameter id: Z axis, `0..1`.
pub const P_Z: u32 = 2;
/// Parameter id: smoothing time in milliseconds.
pub const P_SMOOTH: u32 = 3;
/// Parameter id: snap grid selector.
pub const P_SNAP: u32 = 4;
/// Parameter id: snap division count.
pub const P_DIVISIONS: u32 = 5;
/// Parameter id: read-only smoothed X output.
pub const P_OUT_X: u32 = 6;
/// Parameter id: read-only smoothed Y output.
pub const P_OUT_Y: u32 = 7;
/// Parameter id: read-only smoothed Z output.
pub const P_OUT_Z: u32 = 8;

/// Snap grids offered by [`P_SNAP`].
pub const SNAP_LABELS: [&str; 5] = ["off", "1/4", "1/8", "1/16", "1/32"];

/// Builds the parameter table.
pub fn params() -> Vec<ParamInfo> {
    vec![
        norm(P_X, "X", 0.5),
        norm(P_Y, "Y", 0.5),
        norm(P_Z, "Z", 0.5),
        norm(P_SMOOTH, "Smoothing", 0.15),
        stepped(P_SNAP, "Snap", 0.0, 4.0, 0.0, 5),
        stepped(P_DIVISIONS, "Divisions", 1.0, 64.0, 16.0, 64),
        crate::util::param(
            P_OUT_X,
            "X Out",
            "",
            0.0,
            1.0,
            0.0,
            fs_plugin_api::PARAM_READONLY,
            0,
        ),
        crate::util::param(
            P_OUT_Y,
            "Y Out",
            "",
            0.0,
            1.0,
            0.0,
            fs_plugin_api::PARAM_READONLY,
            0,
        ),
        crate::util::param(
            P_OUT_Z,
            "Z Out",
            "",
            0.0,
            1.0,
            0.0,
            fs_plugin_api::PARAM_READONLY,
            0,
        ),
    ]
}

/// Descriptor for the three-axis controller.
pub struct XyzControllerPlugin {
    info: PluginInfo,
}

impl Default for XyzControllerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl XyzControllerPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.xyz_controller"),
                name: String::from("X-Y-Z Controller"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Three smoothed, optionally snapped modulation axes with read-only outputs.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for XyzControllerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(XyzControllerProcessor::new())
    }
}

/// Live three-axis controller.
pub struct XyzControllerProcessor {
    target: [f32; 3],
    smooth: [SmoothedParam; 3],
    axes: [f32; 3],
    smooth_ms: f32,
    snap: u32,
    divisions: u32,
    phase: usize,
    sample_rate: f32,
}

impl Default for XyzControllerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl XyzControllerProcessor {
    /// Builds an instance centred at `0.5` on every axis.
    pub fn new() -> Self {
        Self {
            target: [0.5; 3],
            smooth: [SmoothedParam::new(0.5, 48_000.0, 150.0); 3],
            axes: [0.5; 3],
            smooth_ms: 150.0,
            snap: 0,
            divisions: 16,
            phase: 0,
            sample_rate: 48_000.0,
        }
    }

    /// The three smoothed output axes.
    pub fn axes(&self) -> (f32, f32, f32) {
        (self.axes[0], self.axes[1], self.axes[2])
    }

    /// Sets an axis target directly, bypassing the parameter table.
    ///
    /// The smoother still applies, so this is safe to call from a UI drag.
    pub fn set_axis(&mut self, axis: usize, v: f32) {
        if axis < 3 {
            self.target[axis] = unit(v);
            self.smooth[axis].set_target(self.target[axis]);
        }
    }

    /// Advances the control clock by `frames` audio frames.
    ///
    /// Public so the UI can tick the controller while the transport is stopped
    /// and no audio is flowing.
    pub fn advance(&mut self, frames: usize) {
        self.phase += frames;
        while self.phase >= CONTROL_PERIOD {
            self.phase -= CONTROL_PERIOD;
            for a in 0..3 {
                let raw = self.smooth[a].next();
                self.axes[a] = self.snap_value(raw);
            }
        }
    }

    fn snap_value(&self, v: f32) -> f32 {
        if self.snap == 0 {
            unit(v)
        } else {
            quantise(v, 0.0, 1.0, self.divisions.max(1))
        }
    }

    fn rebuild(&mut self) {
        for a in 0..3 {
            self.smooth[a] =
                SmoothedParam::new(self.smooth[a].value(), self.sample_rate, self.smooth_ms);
            self.smooth[a].set_target(self.target[a]);
        }
    }
}

impl Processor for XyzControllerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.smooth_ms = 0.5 + 999.5 * unit(self.smooth_ms / 1000.0);
        self.rebuild();
        self.phase = 0;
    }

    fn process(&mut self, _buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = ctx.frames.min(1 << 20);
        self.advance(frames);
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_X | P_Y | P_Z => {
                let a = (id - P_X) as usize;
                self.target[a] = unit(value);
                self.smooth[a].set_target(self.target[a]);
            }
            P_SMOOTH => {
                let v = unit(value);
                self.smooth_ms = 0.5 + 999.5 * v;
                self.rebuild();
            }
            P_SNAP => self.snap = (value.round().clamp(0.0, 4.0)) as u32,
            P_DIVISIONS => self.divisions = (value.round().clamp(1.0, 64.0)) as u32,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_X | P_Y | P_Z => self.target[(id - P_X) as usize],
            P_SMOOTH => ((self.smooth_ms - 0.5) / 999.5).clamp(0.0, 1.0),
            P_SNAP => self.snap as f32,
            P_DIVISIONS => self.divisions as f32,
            P_OUT_X => self.axes[0],
            P_OUT_Y => self.axes[1],
            P_OUT_Z => self.axes[2],
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for a in 0..3 {
            self.smooth[a].set_immediate(self.target[a]);
            self.axes[a] = self.snap_value(self.target[a]);
        }
        self.phase = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::Registry;

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    #[test]
    fn registered() {
        let mut r = Registry::new();
        assert_eq!(crate::register_all(&mut r), 9);
        assert!(r.find("studio.ferrous.xyz_controller").is_some());
    }

    #[test]
    fn param_table_has_readonly_outputs() {
        let p = XyzControllerPlugin::new();
        assert_eq!(p.info().params.len(), 9);
        for id in [P_OUT_X, P_OUT_Y, P_OUT_Z] {
            let info = p.info().param(id).expect("output param");
            assert!(info.flags & fs_plugin_api::PARAM_READONLY != 0);
        }
        assert!(p.info().param(P_SNAP).unwrap().is_stepped());
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut proc = XyzControllerPlugin::new().create();
        proc.prepare(48_000.0, 256);
        proc.set_param(P_X, 0.9);
        proc.set_param(P_Y, 0.1);
        proc.set_param(P_SNAP, 3.0);
        let mut l: Vec<f32> = (0..256).map(|i| (i as f32 * 0.01).sin()).collect();
        let mut r: Vec<f32> = (0..256).map(|i| (i as f32 * 0.02).sin()).collect();
        let (lb, rb) = (l.clone(), r.clone());
        let c = ctx(256);
        for _ in 0..8 {
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            assert_eq!(l, lb);
            assert_eq!(r, rb);
        }
    }

    #[test]
    fn axes_converge_to_target() {
        let mut proc = XyzControllerProcessor::new();
        proc.prepare(48_000.0, 512);
        proc.set_param(P_SMOOTH, 0.0);
        proc.set_param(P_X, 1.0);
        proc.set_param(P_Y, 0.0);
        proc.set_param(P_Z, 0.75);
        for _ in 0..400 {
            proc.advance(64);
        }
        let (x, y, z) = proc.axes();
        assert!((x - 1.0).abs() < 1e-3, "x {x}");
        assert!(y < 1e-3, "y {y}");
        assert!((z - 0.75).abs() < 1e-3, "z {z}");
    }

    #[test]
    fn snap_quantises() {
        let mut proc = XyzControllerProcessor::new();
        proc.prepare(48_000.0, 64);
        proc.set_param(P_SMOOTH, 0.0);
        proc.set_param(P_DIVISIONS, 4.0);
        proc.set_param(P_SNAP, 1.0);
        proc.set_param(P_X, 0.3);
        for _ in 0..200 {
            proc.advance(64);
        }
        let (x, _, _) = proc.axes();
        // 4 divisions across 0..1 -> nearest legal value to 0.3 is 1/3.
        assert!((x - 1.0 / 3.0).abs() < 1e-3, "x {x}");
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc = XyzControllerProcessor::new();
        proc.prepare(48_000.0, 512);
        proc.set_param(P_SNAP, 4.0);
        for i in 0..94 {
            proc.set_param(P_X, i as f32 / 93.0);
            proc.set_param(P_Y, 1.0 - i as f32 / 93.0);
            proc.advance(512);
            let (x, y, z) = proc.axes();
            assert!(x.is_finite() && y.is_finite() && z.is_finite());
            assert!((0.0..=1.0).contains(&x));
        }
    }
}
