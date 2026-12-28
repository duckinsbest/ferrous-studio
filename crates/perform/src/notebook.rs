//! `studio.ferrous.notebook` — a text note stored inside the project.
//!
//! Audio passes through untouched. The note is metadata the host reads and
//! writes through [`NotebookProcessor::set_text`] and
//! [`NotebookProcessor::text`]; it is capped at 4096 bytes and preallocated so
//! saving a note never reallocates during playback.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_SMOOTH,
};

use crate::{param, stepped, unit};

/// Parameter id: editor opacity.
pub const P_OPACITY: u32 = 0;
/// Parameter id: pinned switch.
pub const P_PINNED: u32 = 1;

/// Maximum bytes a note may hold.
pub const MAX_TEXT_BYTES: usize = 4096;

/// Descriptor for the Notebook plugin.
pub struct NotebookPlugin {
    info: PluginInfo,
}

impl Default for NotebookPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl NotebookPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            param(
                P_OPACITY,
                "Opacity",
                "",
                0.0,
                1.0,
                0.85,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            stepped(P_PINNED, "Pinned", 0.0, 1.0, 0.0, 2),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.notebook"),
                name: String::from("Notebook"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Text note storage with opacity and pin controls. Audio passes through unchanged.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for NotebookPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(NotebookProcessor::new())
    }
}

/// Live Notebook instance.
pub struct NotebookProcessor {
    text: String,
    opacity: f32,
    pinned: bool,
}

impl Default for NotebookProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl NotebookProcessor {
    /// Builds an empty note with the 4096-byte buffer preallocated.
    pub fn new() -> Self {
        Self {
            text: String::with_capacity(MAX_TEXT_BYTES),
            opacity: 0.85,
            pinned: false,
        }
    }

    /// Replaces the note, truncating to 4096 bytes on a UTF-8 boundary.
    ///
    /// The buffer is preallocated, so a note within the cap never allocates.
    pub fn set_text(&mut self, s: &str) {
        let mut end = s.len().min(MAX_TEXT_BYTES);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        self.text.clear();
        self.text.push_str(&s[..end]);
    }

    /// Returns the current note.
    pub fn text(&self) -> &str {
        &self.text
    }

    /// Appends to the note, honouring the byte cap.
    pub fn push_text(&mut self, s: &str) {
        if self.text.len() >= MAX_TEXT_BYTES {
            return;
        }
        let room = MAX_TEXT_BYTES - self.text.len();
        let mut end = s.len().min(room);
        while end > 0 && !s.is_char_boundary(end) {
            end -= 1;
        }
        self.text.push_str(&s[..end]);
    }

    /// True when the note is pinned open.
    pub fn pinned(&self) -> bool {
        self.pinned
    }
}

impl Processor for NotebookProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {}

    fn process(&mut self, _buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {}

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_OPACITY => self.opacity = unit(value),
            P_PINNED => self.pinned = value >= 0.5,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_OPACITY => self.opacity,
            P_PINNED => {
                if self.pinned {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }

    fn save_state(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.text.len() + 2);
        out.push(if self.pinned { 1 } else { 0 });
        out.push((self.opacity * 255.0) as u8);
        out.extend_from_slice(self.text.as_bytes());
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        if data.len() < 2 {
            return;
        }
        self.pinned = data[0] != 0;
        self.opacity = data[1] as f32 / 255.0;
        if let Ok(s) = std::str::from_utf8(&data[2..]) {
            self.set_text(s);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, ProcessContext};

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
    fn passthrough_is_bit_exact() {
        let mut p = NotebookProcessor::new();
        let mut l: Vec<f32> = (0..128).map(|i| (i as f32 * 0.31).sin()).collect();
        let mut r: Vec<f32> = (0..128).map(|i| (i as f32 * 0.17).cos()).collect();
        let l0 = l.clone();
        let r0 = r.clone();
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(128));
        assert_eq!(l, l0);
        assert_eq!(r, r0);
    }

    #[test]
    fn text_round_trips_and_truncates() {
        let mut p = NotebookProcessor::new();
        p.set_text("hello studio");
        assert_eq!(p.text(), "hello studio");
        let big = "x".repeat(MAX_TEXT_BYTES + 500);
        p.set_text(&big);
        assert_eq!(p.text().len(), MAX_TEXT_BYTES);
    }

    #[test]
    fn text_truncates_on_char_boundary() {
        let mut p = NotebookProcessor::new();
        let mut s = "a".repeat(MAX_TEXT_BYTES - 1);
        s.push('€');
        p.set_text(&s);
        assert!(p.text().len() <= MAX_TEXT_BYTES);
        assert!(std::str::from_utf8(p.text().as_bytes()).is_ok());
    }

    #[test]
    fn state_round_trips() {
        let mut p = NotebookProcessor::new();
        p.set_text("note");
        p.set_param(P_PINNED, 1.0);
        p.set_param(P_OPACITY, 0.5);
        let data = p.save_state();
        let mut q = NotebookProcessor::new();
        q.load_state(&data);
        assert_eq!(q.text(), "note");
        assert!(q.pinned());
        assert!((q.get_param(P_OPACITY) - 0.5).abs() < 0.01);
    }
}
