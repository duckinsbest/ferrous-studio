//! `studio.ferrous.vfx_key_mapper` — MIDI note remapping.
//!
//! A full 128-entry lookup table plus a transpose offset and an optional scale
//! lock. Order of operations is deliberate:
//!
//! 1. the note indexes the table ([`KeyMapperProcessor::set_mapping`]),
//! 2. transpose is added ([`KeyMapperProcessor::set_transpose`]),
//! 3. the scale lock quantises the result to the nearest degree of a mode.
//!
//! Scale lock runs last so a chromatic table can still be forced into key at
//! the output, which is what a live set needs when the table came from a
//! hardware controller.
//!
//! Audio is a bit-exact passthrough.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::util::{param, stepped};

/// Parameter id: transpose in semitones, `-48..48`.
pub const P_TRANSPOSE: u32 = 0;
/// Parameter id of the first mapping source note; occupies `1..9`.
pub const P_MAP_FROM0: u32 = 1;
/// Parameter id of the first mapping destination note; occupies `9..17`.
pub const P_MAP_TO0: u32 = 9;
/// Parameter id: scale lock on/off.
pub const P_SCALE_LOCK: u32 = 17;
/// Parameter id: scale root, `0..11`.
pub const P_ROOT: u32 = 18;
/// Parameter id: scale type selector.
pub const P_SCALE_TYPE: u32 = 19;

/// Number of editable mapping pairs.
pub const PAIRS: usize = 8;

/// Interval patterns, in semitones from the root.
pub const SCALES: [(&str, &[i32]); 6] = [
    ("chromatic", &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11]),
    ("major", &[0, 2, 4, 5, 7, 9, 11]),
    ("minor", &[0, 2, 3, 5, 7, 8, 10]),
    ("dorian", &[0, 2, 3, 5, 7, 9, 10]),
    ("mixolydian", &[0, 2, 4, 5, 7, 9, 10]),
    ("pentatonic", &[0, 2, 4, 7, 9]),
];

/// Builds the parameter table.
pub fn params() -> Vec<ParamInfo> {
    let mut v = vec![param(
        P_TRANSPOSE,
        "Transpose",
        "st",
        -48.0,
        48.0,
        0.0,
        fs_plugin_api::PARAM_AUTOMATABLE
            | fs_plugin_api::PARAM_STEPPED
            | fs_plugin_api::PARAM_BIPOLAR,
        97,
    )];
    v.extend((0..PAIRS).map(|i| {
        param(
            P_MAP_FROM0 + i as u32,
            &format!("Map {} From", i + 1),
            "",
            0.0,
            127.0,
            0.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_STEPPED,
            128,
        )
    }));
    v.extend((0..PAIRS).map(|i| {
        param(
            P_MAP_TO0 + i as u32,
            &format!("Map {} To", i + 1),
            "",
            0.0,
            127.0,
            0.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_STEPPED,
            128,
        )
    }));
    v.push(stepped(P_SCALE_LOCK, "Scale Lock", 0.0, 1.0, 0.0, 2));
    v.push(stepped(P_ROOT, "Root", 0.0, 11.0, 0.0, 12));
    v.push(stepped(P_SCALE_TYPE, "Scale", 0.0, 5.0, 1.0, 6));
    v
}

/// Descriptor for the key mapper.
pub struct KeyMapperPlugin {
    info: PluginInfo,
}

impl Default for KeyMapperPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyMapperPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vfx_key_mapper"),
                name: String::from("VFX Key Mapper"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "128-entry note table with transpose and a quantising scale lock.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for KeyMapperPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(KeyMapperProcessor::new())
    }
}

/// Live key mapper.
pub struct KeyMapperProcessor {
    table: [u8; 128],
    /// The eight editable pairs surfaced as parameters, `(from, to)`.
    pairs: [(u8, u8); PAIRS],
    /// Round-robin cursor used when a fresh source note joins the pair list.
    pair_cursor: usize,
    transpose: i32,
    scale_lock: bool,
    root: u8,
    scale: usize,
}

impl Default for KeyMapperProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl KeyMapperProcessor {
    /// Builds an identity mapping at zero transpose.
    pub fn new() -> Self {
        Self {
            table: std::array::from_fn(|i| i as u8),
            pairs: std::array::from_fn(|i| (i as u8, i as u8)),
            pair_cursor: 0,
            transpose: 0,
            scale_lock: false,
            root: 0,
            scale: 1,
        }
    }

    /// Points source note `from` at destination note `to`.
    ///
    /// Also keeps the eight editable pairs in sync: an existing pair for
    /// `from` is updated, otherwise the next pair slot is recycled.
    pub fn set_mapping(&mut self, from: u8, to: u8) {
        let to = to.min(127);
        self.table[from as usize] = to;
        if let Some(p) = self.pairs.iter_mut().find(|p| p.0 == from) {
            p.1 = to;
            return;
        }
        if let Some(p) = self.pairs.get_mut(self.pair_cursor) {
            *p = (from, to);
        }
        self.pair_cursor = (self.pair_cursor + 1) % PAIRS;
    }

    /// The eight editable `(from, to)` pairs.
    pub fn pairs(&self) -> &[(u8, u8); PAIRS] {
        &self.pairs
    }

    /// Clears every mapping back to identity.
    pub fn clear_mapping(&mut self) {
        self.table = std::array::from_fn(|i| i as u8);
    }

    /// Reads the table entry for one note, before transpose and scale lock.
    pub fn mapping(&self, note: u8) -> u8 {
        self.table[note as usize]
    }

    /// Sets the transpose offset. Values outside `-48..48` are clamped.
    pub fn set_transpose(&mut self, semitones: i8) {
        self.transpose = (semitones as i32).clamp(-48, 48);
    }

    /// Current transpose in semitones.
    pub fn transpose(&self) -> i32 {
        self.transpose
    }

    /// Applies table, transpose and scale lock to one note.
    ///
    /// The result is always a legal MIDI note, so callers can send it straight
    /// to a synth without a second clamp.
    pub fn map(&self, note: u8) -> u8 {
        let base = self.table[note as usize] as i32 + self.transpose;
        let clamped = base.clamp(0, 127);
        if self.scale_lock {
            self.snap_to_scale(clamped)
        } else {
            clamped as u8
        }
    }

    fn snap_to_scale(&self, note: i32) -> u8 {
        let degrees = SCALES[self.scale.min(SCALES.len() - 1)].1;
        let root = self.root as i32;
        let rel = note - root;
        let octave = rel.div_euclid(12);
        let pc = rel.rem_euclid(12);
        let mut best = degrees[0];
        let mut best_dist = 12;
        for d in degrees {
            let dist = (pc - d).abs();
            if dist < best_dist {
                best_dist = dist;
                best = *d;
            }
        }
        (root + octave * 12 + best).clamp(0, 127) as u8
    }

    /// Quantises a raw note to the current scale without touching the table.
    pub fn snap(&self, note: u8) -> u8 {
        self.snap_to_scale(note as i32)
    }

    /// The active scale name.
    pub fn scale_name(&self) -> &'static str {
        SCALES[self.scale.min(SCALES.len() - 1)].0
    }
}

impl Processor for KeyMapperProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {}

    fn process(&mut self, _buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {}

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_TRANSPOSE => self.transpose = (value.round() as i32).clamp(-48, 48),
            P_MAP_FROM0..=8 => {
                // Pair `i` is atomic: writing the source re-points its table
                // entry at the pair's current destination.
                let i = (id - P_MAP_FROM0) as usize;
                let from = value.round().clamp(0.0, 127.0) as u8;
                if let Some(p) = self.pairs.get_mut(i) {
                    p.0 = from;
                    self.table[from as usize] = p.1;
                }
            }
            P_MAP_TO0..=16 => {
                let i = (id - P_MAP_TO0) as usize;
                let to = value.round().clamp(0.0, 127.0) as u8;
                if let Some(p) = self.pairs.get_mut(i) {
                    p.1 = to;
                    self.table[p.0 as usize] = to;
                }
            }
            P_SCALE_LOCK => self.scale_lock = value >= 0.5,
            P_ROOT => self.root = (value.round().clamp(0.0, 11.0)) as u8,
            P_SCALE_TYPE => {
                self.scale = (value.round().clamp(0.0, 5.0)) as usize;
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_TRANSPOSE => self.transpose as f32,
            P_MAP_FROM0..=8 => {
                let i = (id - P_MAP_FROM0) as usize;
                self.pairs.get(i).map(|p| p.0 as f32).unwrap_or(0.0)
            }
            P_MAP_TO0..=16 => {
                let i = (id - P_MAP_TO0) as usize;
                self.pairs.get(i).map(|p| p.1 as f32).unwrap_or(0.0)
            }
            P_SCALE_LOCK => {
                if self.scale_lock {
                    1.0
                } else {
                    0.0
                }
            }
            P_ROOT => self.root as f32,
            P_SCALE_TYPE => self.scale as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        // The table is user state, not transient: keep it.
    }

    fn save_state(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(128 + 8 + 2 * PAIRS);
        out.extend_from_slice(&self.table);
        out.extend_from_slice(&(self.transpose as i32).to_le_bytes());
        out.push(self.root);
        out.push(self.scale as u8);
        out.push(u8::from(self.scale_lock));
        for (from, to) in self.pairs {
            out.push(from);
            out.push(to);
        }
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        if data.len() < 128 + 4 {
            return;
        }
        self.table.copy_from_slice(&data[..128]);
        let mut b = [0u8; 4];
        b.copy_from_slice(&data[128..132]);
        self.transpose = i32::from_le_bytes(b).clamp(-48, 48);
        if let Some(root) = data.get(132) {
            self.root = (*root).min(11);
        }
        if let Some(scale) = data.get(133) {
            self.scale = (*scale as usize).min(SCALES.len() - 1);
        }
        if let Some(lock) = data.get(134) {
            self.scale_lock = *lock != 0;
        }
        for (i, chunk) in data[135..].chunks_exact(2).take(PAIRS).enumerate() {
            if let Some(p) = self.pairs.get_mut(i) {
                *p = (chunk[0].min(127), chunk[1].min(127));
            }
        }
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
        assert!(r.find("studio.ferrous.vfx_key_mapper").is_some());
    }

    #[test]
    fn param_table_complete() {
        let p = KeyMapperPlugin::new();
        assert_eq!(p.info().params.len(), 20);
        assert!(p.info().param(P_TRANSPOSE).unwrap().is_stepped());
        assert_eq!(p.info().param(P_TRANSPOSE).unwrap().min, -48.0);
        assert_eq!(p.info().param(P_TRANSPOSE).unwrap().max, 48.0);
        assert!(p.info().param(P_SCALE_TYPE).unwrap().is_stepped());
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut proc = KeyMapperPlugin::new().create();
        proc.prepare(48_000.0, 128);
        proc.set_param(P_TRANSPOSE, 7.0);
        proc.set_param(P_SCALE_LOCK, 1.0);
        let mut l: Vec<f32> = (0..128).map(|i| (i as f32 * 0.05).sin()).collect();
        let mut r: Vec<f32> = (0..128).map(|i| (i as f32 * 0.09).cos()).collect();
        let (lb, rb) = (l.clone(), r.clone());
        let c = ctx(128);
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
    fn identity_by_default() {
        let proc = KeyMapperProcessor::new();
        for n in [0u8, 1, 60, 127] {
            assert_eq!(proc.map(n), n);
        }
    }

    #[test]
    fn mapping_and_transpose_compose() {
        let mut proc = KeyMapperProcessor::new();
        proc.set_mapping(60, 72);
        assert_eq!(proc.map(60), 72);
        proc.set_transpose(12);
        assert_eq!(proc.map(60), 84);
        assert_eq!(proc.transpose(), 12);
        proc.clear_mapping();
        assert_eq!(proc.map(60), 72);
    }

    #[test]
    fn edge_notes_clamp() {
        let mut proc = KeyMapperProcessor::new();
        proc.set_transpose(-48);
        assert_eq!(proc.map(0), 0, "note 0 must not wrap");
        proc.set_transpose(48);
        assert_eq!(proc.map(127), 127, "note 127 must not wrap");
        proc.set_mapping(127, 127);
        proc.set_transpose(0);
        assert_eq!(proc.map(127), 127);
        proc.set_mapping(0, 0);
        assert_eq!(proc.map(0), 0);
    }

    #[test]
    fn scale_lock_keeps_c_major() {
        let mut proc = KeyMapperProcessor::new();
        proc.set_param(P_SCALE_LOCK, 1.0);
        proc.set_param(P_SCALE_TYPE, 1.0);
        proc.set_param(P_ROOT, 0.0);
        assert_eq!(proc.scale_name(), "major");
        // 61 is C#, nearest C major degree is 60 or 62; 60 wins on distance 1
        // only if it is checked first, so accept either neighbour.
        let mapped = proc.map(61);
        assert!(mapped == 60 || mapped == 62, "got {mapped}");
        for n in [60u8, 62, 64, 65, 67, 69, 71] {
            assert_eq!(proc.map(n), n, "diatonic note {n} must stay put");
        }
    }

    #[test]
    fn scale_lock_respects_root() {
        let mut proc = KeyMapperProcessor::new();
        proc.set_param(P_SCALE_LOCK, 1.0);
        proc.set_param(P_SCALE_TYPE, 2.0); // minor
        proc.set_param(P_ROOT, 9.0); // A minor
        for n in [57u8, 59, 60, 62, 64, 65, 67] {
            assert_eq!(proc.map(n), n, "A minor degree {n}");
        }
    }

    #[test]
    fn state_roundtrip() {
        let mut a = KeyMapperProcessor::new();
        a.set_mapping(10, 20);
        a.set_transpose(5);
        a.set_param(P_SCALE_LOCK, 1.0);
        let bytes = a.save_state();
        let mut b = KeyMapperProcessor::new();
        b.load_state(&bytes);
        assert_eq!(b.map(10), a.map(10));
        assert_eq!(b.transpose(), 5);
        // Truncated state must be ignored, not panic.
        let mut c = KeyMapperProcessor::new();
        c.load_state(&bytes[..4]);
        assert_eq!(c.map(10), 10);
    }
}
