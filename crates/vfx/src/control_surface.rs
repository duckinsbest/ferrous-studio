//! `studio.ferrous.control_surface` — a virtual control panel.
//!
//! Sixteen named knobs or sliders exposed as ordinary parameters, plus a layout
//! mode that tells the UI how to draw them. The panel is a routing convenience:
//! an automation lane or a link target can point at "Filter Cutoff" on the
//! surface instead of hunting for the parameter deep inside a device.
//!
//! Audio is a bit-exact passthrough — [`ControlSurfaceProcessor::process`] never
//! touches the buffer.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::util::{norm, stepped};

/// Number of slots on the surface.
pub const SLOTS: usize = 16;

/// Parameter id of the layout selector.
pub const P_LAYOUT: u32 = SLOTS as u32;

/// Layout the host should draw.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Layout {
    /// Sixteen rotary knobs.
    Knobs,
    /// Sixteen vertical faders.
    Faders,
    /// Eight knobs above eight faders.
    Mixed,
}

impl Layout {
    /// All layouts, in parameter order.
    pub const ALL: [Layout; 3] = [Layout::Knobs, Layout::Faders, Layout::Mixed];

    /// Human label for the browser and the panel header.
    pub fn label(self) -> &'static str {
        match self {
            Layout::Knobs => "knobs",
            Layout::Faders => "faders",
            Layout::Mixed => "mixed",
        }
    }

    /// Maps a raw stepped parameter value onto a layout.
    pub fn from_value(v: f32) -> Self {
        match v.round() as i32 {
            1 => Layout::Faders,
            2 => Layout::Mixed,
            _ => Layout::Knobs,
        }
    }
}

/// Builds the parameter table: sixteen unit sliders then the layout selector.
pub fn params() -> Vec<ParamInfo> {
    let mut v: Vec<ParamInfo> = (0..SLOTS)
        .map(|i| norm(i as u32, &format!("Slot {}", i + 1), 0.0))
        .collect();
    v.push(stepped(P_LAYOUT, "Layout", 0.0, 2.0, 0.0, 3));
    v
}

/// Descriptor for the control surface.
pub struct ControlSurfacePlugin {
    info: PluginInfo,
}

impl Default for ControlSurfacePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlSurfacePlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.control_surface"),
                name: String::from("Control Surface"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Sixteen named knobs or faders exposed as parameters for linking and automation.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for ControlSurfacePlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(ControlSurfaceProcessor::new())
    }
}

/// Live control surface instance.
pub struct ControlSurfaceProcessor {
    values: [f32; SLOTS],
    labels: [String; SLOTS],
    layout: Layout,
}

impl Default for ControlSurfaceProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl ControlSurfaceProcessor {
    /// Builds an instance with default labels (`Slot 1` … `Slot 16`).
    pub fn new() -> Self {
        Self {
            values: [0.0; SLOTS],
            labels: std::array::from_fn(|i| format!("Slot {}", i + 1)),
            layout: Layout::Knobs,
        }
    }

    /// Renames one slot. Out-of-range indices are ignored.
    ///
    /// Names are display-only and never reach the audio path; the call may
    /// allocate.
    pub fn set_label(&mut self, index: usize, name: &str) {
        if let Some(slot) = self.labels.get_mut(index) {
            slot.clear();
            slot.push_str(name);
        }
    }

    /// The sixteen slot names.
    pub fn labels(&self) -> &[String; SLOTS] {
        &self.labels
    }

    /// The sixteen current slot values, `0..1` each.
    pub fn values(&self) -> &[f32; SLOTS] {
        &self.values
    }

    /// Current layout mode.
    pub fn layout(&self) -> Layout {
        self.layout
    }
}

impl Processor for ControlSurfaceProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {}

    fn process(&mut self, _buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {}

    fn set_param(&mut self, id: u32, value: f32) {
        if id < SLOTS as u32 {
            self.values[id as usize] = value.clamp(0.0, 1.0);
        } else if id == P_LAYOUT {
            self.layout = Layout::from_value(value);
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_LAYOUT => self.layout as u32 as f32,
            _ => self.values.get(id as usize).copied().unwrap_or(0.0),
        }
    }

    fn reset(&mut self) {
        // Slot values are user state, not transient audio state: keep them.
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
        assert!(r.find("studio.ferrous.control_surface").is_some());
    }

    #[test]
    fn param_table_complete() {
        let p = ControlSurfacePlugin::new();
        assert_eq!(p.info().params.len(), 17);
        for i in 0..SLOTS {
            let info = p.info().param(i as u32).expect("slot param");
            assert_eq!(info.min, 0.0);
            assert_eq!(info.max, 1.0);
        }
        let layout = p.info().param(P_LAYOUT).expect("layout param");
        assert!(layout.is_stepped());
        assert_eq!(layout.steps, 3);
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut proc = ControlSurfacePlugin::new().create();
        proc.prepare(48_000.0, 512);
        for i in 0..SLOTS as u32 {
            proc.set_param(i, i as f32 / 15.0);
        }
        proc.set_param(P_LAYOUT, 2.0);
        let mut l: Vec<f32> = (0..512).map(|i| (i as f32 * 0.017).sin()).collect();
        let mut r: Vec<f32> = (0..512).map(|i| (i as f32 * 0.031).cos()).collect();
        let (lb, rb) = (l.clone(), r.clone());
        let c = ctx(512);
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

    #[test]
    fn labels_roundtrip() {
        let mut proc = ControlSurfaceProcessor::new();
        assert_eq!(proc.labels()[0], "Slot 1");
        proc.set_label(0, "Cutoff");
        proc.set_label(15, "Drive");
        proc.set_label(99, "ignored");
        assert_eq!(proc.labels()[0], "Cutoff");
        assert_eq!(proc.labels()[15], "Drive");
        assert_eq!(proc.labels().len(), 16);
    }

    #[test]
    fn layout_selector() {
        let mut proc = ControlSurfaceProcessor::new();
        assert_eq!(proc.layout(), Layout::Knobs);
        proc.set_param(P_LAYOUT, 1.0);
        assert_eq!(proc.layout(), Layout::Faders);
        proc.set_param(P_LAYOUT, 2.0);
        assert_eq!(proc.layout(), Layout::Mixed);
        assert_eq!(proc.get_param(P_LAYOUT), 2.0);
    }
}
