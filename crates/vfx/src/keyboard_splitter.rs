//! `studio.ferrous.vfx_keyboard_splitter` — four-zone keyboard split.
//!
//! Each zone owns an inclusive `low..high` key range, a transpose and an output
//! channel. Zones are evaluated in index order, so overlapping ranges resolve
//! to the lowest-numbered zone — a deliberate, documented tie-break rather than
//! an accident of iteration order.
//!
//! Audio is a bit-exact passthrough.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::util::{param, toggle};

/// Number of zones.
pub const ZONES: usize = 4;

/// Parameter id of the first zone's low key; each zone occupies four ids.
pub const P_ZONE0: u32 = 0;
/// Parameter id of the first zone gain; occupies `16..20`.
pub const P_GAIN0: u32 = 16;

/// Field offsets inside a zone's four parameters.
pub const F_LOW: u32 = 0;
/// Field offset for the zone's high key.
pub const F_HIGH: u32 = 1;
/// Field offset for the zone's transpose.
pub const F_TRANSPOSE: u32 = 2;
/// Field offset for the zone's enable switch.
pub const F_ENABLE: u32 = 3;

/// One zone's editable state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Zone {
    /// Lowest key in the zone, inclusive.
    pub low: u8,
    /// Highest key in the zone, inclusive.
    pub high: u8,
    /// Transpose in semitones applied to notes in this zone.
    pub transpose: i8,
    /// When false the zone is skipped entirely.
    pub enabled: bool,
    /// Output channel this zone feeds.
    pub output: u8,
}

impl Zone {
    /// Builds a zone.
    pub fn new(low: u8, high: u8, transpose: i8, output: u8) -> Self {
        Self {
            low,
            high,
            transpose,
            enabled: true,
            output,
        }
    }

    /// True when `note` falls inside the inclusive range.
    pub fn contains(&self, note: u8) -> bool {
        self.enabled && note >= self.low && note <= self.high
    }

    /// Applies this zone's transpose, clamped to a legal MIDI note.
    pub fn transpose(&self, note: u8) -> u8 {
        (note as i32 + self.transpose as i32).clamp(0, 127) as u8
    }
}

/// Builds the parameter table: four zones of four fields, then four gains.
pub fn params() -> Vec<ParamInfo> {
    let mut v = Vec::with_capacity(ZONES * 5);
    for z in 0..ZONES {
        let base = P_ZONE0 + (z as u32) * 4;
        v.push(param(
            base + F_LOW,
            &format!("Zone {} Low", z + 1),
            "",
            0.0,
            127.0,
            0.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_STEPPED,
            128,
        ));
        v.push(param(
            base + F_HIGH,
            &format!("Zone {} High", z + 1),
            "",
            0.0,
            127.0,
            127.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_STEPPED,
            128,
        ));
        v.push(param(
            base + F_TRANSPOSE,
            &format!("Zone {} Transpose", z + 1),
            "st",
            -48.0,
            48.0,
            0.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_STEPPED,
            97,
        ));
        v.push(toggle(base + F_ENABLE, &format!("Zone {} On", z + 1), 0.0));
    }
    for z in 0..ZONES {
        v.push(param(
            P_GAIN0 + z as u32,
            &format!("Zone {} Gain", z + 1),
            "dB",
            -60.0,
            6.0,
            0.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_SMOOTH,
            0,
        ));
    }
    v
}

/// Descriptor for the keyboard splitter.
pub struct KeyboardSplitterPlugin {
    info: PluginInfo,
}

impl Default for KeyboardSplitterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyboardSplitterPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vfx_keyboard_splitter"),
                name: String::from("VFX Keyboard Splitter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Splits the keyboard into four transposing zones, each routed to its own output.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for KeyboardSplitterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(KeyboardSplitterProcessor::new())
    }
}

/// Live keyboard splitter.
pub struct KeyboardSplitterProcessor {
    zones: [Zone; ZONES],
    gain_db: [f32; ZONES],
}

impl Default for KeyboardSplitterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyboardSplitterProcessor {
    /// Builds four disabled zones covering the whole keyboard.
    pub fn new() -> Self {
        Self {
            zones: [
                Zone {
                    low: 0,
                    high: 31,
                    transpose: 0,
                    enabled: false,
                    output: 0,
                },
                Zone {
                    low: 32,
                    high: 63,
                    transpose: 0,
                    enabled: false,
                    output: 1,
                },
                Zone {
                    low: 64,
                    high: 95,
                    transpose: 0,
                    enabled: false,
                    output: 2,
                },
                Zone {
                    low: 96,
                    high: 127,
                    transpose: 0,
                    enabled: false,
                    output: 3,
                },
            ],
            gain_db: [0.0; ZONES],
        }
    }

    /// Zone that owns `note`, or `None` when every zone is disabled or misses.
    pub fn zone_for(&self, note: u8) -> Option<usize> {
        self.zones.iter().position(|z| z.contains(note))
    }

    /// Reads one zone.
    pub fn zone(&self, index: usize) -> Option<&Zone> {
        self.zones.get(index)
    }

    /// All four zones.
    pub fn zones(&self) -> &[Zone; ZONES] {
        &self.zones
    }

    /// Resolves a note to `(zone index, transposed note, linear gain)`.
    ///
    /// Returns `None` when no enabled zone covers the note.
    pub fn route(&self, note: u8) -> Option<(usize, u8, f32)> {
        let z = self.zone_for(note)?;
        let zone = self.zones.get(z)?;
        Some((
            z,
            zone.transpose(note),
            crate::util::db_to_lin(self.gain_db[z]),
        ))
    }

    /// Enables a zone and sets its range in one call.
    pub fn set_zone(&mut self, index: usize, low: u8, high: u8) {
        if let Some(z) = self.zones.get_mut(index) {
            z.low = low;
            z.high = high;
            z.enabled = true;
        }
    }

    /// Reads a zone's gain in decibels.
    pub fn gain_db(&self, index: usize) -> f32 {
        self.gain_db.get(index).copied().unwrap_or(-120.0)
    }
}

impl Processor for KeyboardSplitterProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {}

    fn process(&mut self, _buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {}

    fn set_param(&mut self, id: u32, value: f32) {
        if (P_ZONE0..P_GAIN0).contains(&id) {
            let z = ((id - P_ZONE0) / 4) as usize;
            let field = (id - P_ZONE0) % 4;
            if let Some(zone) = self.zones.get_mut(z) {
                match field {
                    F_LOW => zone.low = (value.round().clamp(0.0, 127.0)) as u8,
                    F_HIGH => zone.high = (value.round().clamp(0.0, 127.0)) as u8,
                    F_TRANSPOSE => zone.transpose = (value.round() as i32).clamp(-48, 48) as i8,
                    F_ENABLE => zone.enabled = value >= 0.5,
                    _ => {}
                }
            }
        } else if (P_GAIN0..P_GAIN0 + 4).contains(&id) {
            let z = (id - P_GAIN0) as usize;
            if let Some(g) = self.gain_db.get_mut(z) {
                *g = value.clamp(-60.0, 6.0);
            }
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (P_ZONE0..P_GAIN0).contains(&id) {
            let z = ((id - P_ZONE0) / 4) as usize;
            let field = (id - P_ZONE0) % 4;
            let Some(zone) = self.zones.get(z) else {
                return 0.0;
            };
            return match field {
                F_LOW => zone.low as f32,
                F_HIGH => zone.high as f32,
                F_TRANSPOSE => zone.transpose as f32,
                F_ENABLE => u8::from(zone.enabled) as f32,
                _ => 0.0,
            };
        }
        if (P_GAIN0..P_GAIN0 + 4).contains(&id) {
            return self
                .gain_db
                .get((id - P_GAIN0) as usize)
                .copied()
                .unwrap_or(0.0);
        }
        0.0
    }

    fn reset(&mut self) {
        // Zone geometry is user state: keep it.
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
        assert!(r.find("studio.ferrous.vfx_keyboard_splitter").is_some());
    }

    #[test]
    fn param_table_complete() {
        let p = KeyboardSplitterPlugin::new();
        assert_eq!(p.info().params.len(), 20);
        assert!(p.info().param(P_ZONE0 + F_LOW).unwrap().is_stepped());
        assert!(p.info().param(P_ZONE0 + F_ENABLE).unwrap().is_stepped());
        assert_eq!(p.info().param(P_GAIN0).unwrap().min, -60.0);
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut proc = KeyboardSplitterPlugin::new().create();
        proc.prepare(48_000.0, 192);
        proc.set_param(P_ZONE0 + F_ENABLE, 1.0);
        proc.set_param(P_GAIN0, -12.0);
        let mut l: Vec<f32> = (0..192).map(|i| (i as f32 * 0.02).sin()).collect();
        let mut r: Vec<f32> = (0..192).map(|i| (i as f32 * 0.04).cos()).collect();
        let (lb, rb) = (l.clone(), r.clone());
        let c = ctx(192);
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
    fn zones_are_disabled_by_default() {
        let proc = KeyboardSplitterProcessor::new();
        for n in [0u8, 64, 127] {
            assert_eq!(proc.zone_for(n), None);
        }
    }

    #[test]
    fn zone_resolution_at_edges() {
        let mut proc = KeyboardSplitterProcessor::new();
        proc.set_zone(0, 0, 47);
        proc.set_zone(1, 48, 95);
        proc.set_zone(2, 96, 127);
        assert_eq!(proc.zone_for(0), Some(0), "lowest key belongs to zone 0");
        assert_eq!(proc.zone_for(47), Some(0), "upper bound is inclusive");
        assert_eq!(proc.zone_for(48), Some(1), "next key crosses the boundary");
        assert_eq!(proc.zone_for(95), Some(1));
        assert_eq!(proc.zone_for(96), Some(2));
        assert_eq!(proc.zone_for(127), Some(2), "highest key belongs to zone 2");
        assert_eq!(proc.zone_for(127), Some(2));
    }

    #[test]
    fn disabled_zone_is_skipped() {
        let mut proc = KeyboardSplitterProcessor::new();
        proc.set_zone(0, 0, 63);
        proc.set_zone(1, 0, 63);
        proc.set_param(P_ZONE0 + F_ENABLE, 0.0);
        assert_eq!(proc.zone_for(10), Some(1), "zone 0 is off, zone 1 wins");
    }

    #[test]
    fn overlap_prefers_lowest_index() {
        let mut proc = KeyboardSplitterProcessor::new();
        proc.set_zone(0, 40, 80);
        proc.set_zone(1, 60, 100);
        assert_eq!(proc.zone_for(70), Some(0));
    }

    #[test]
    fn transpose_clamps() {
        let mut proc = KeyboardSplitterProcessor::new();
        proc.set_zone(0, 0, 127);
        proc.set_param(P_ZONE0 + F_TRANSPOSE, 48.0);
        let (_, note, _) = proc.route(127).expect("routed");
        assert_eq!(note, 127, "transposed note must not wrap");
        proc.set_param(P_ZONE0 + F_TRANSPOSE, -48.0);
        let (_, note, _) = proc.route(0).expect("routed");
        assert_eq!(note, 0);
    }

    #[test]
    fn route_reports_gain() {
        let mut proc = KeyboardSplitterProcessor::new();
        proc.set_zone(2, 96, 127);
        proc.set_param(P_GAIN0 + 2, 0.0);
        let (z, note, g) = proc.route(100).expect("routed");
        assert_eq!(z, 2);
        assert_eq!(note, 100);
        assert!((g - 1.0).abs() < 1e-6);
        assert_eq!(proc.gain_db(2), 0.0);
    }
}
