//! `studio.ferrous.html_notebook` — rich-text notes attached to the song.
//!
//! A single HTML document, capped at [`MAX_HTML`] bytes and held in a
//! pre-allocated buffer so a save-and-reload cycle never reallocates during a
//! render. The text lives outside the parameter system because parameters are
//! floats; it is carried by [`Processor::save_state`] instead.
//!
//! Audio is a bit-exact passthrough.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::util::{norm, stepped, toggle, unit};

/// Hard cap on stored HTML, in bytes.
pub const MAX_HTML: usize = 16_384;

/// Parameter id: panel opacity.
pub const P_OPACITY: u32 = 0;
/// Parameter id: pin the note to the window.
pub const P_PINNED: u32 = 1;
/// Parameter id: font size in points.
pub const P_FONT_SIZE: u32 = 2;

/// Smallest font size the editor allows.
pub const MIN_FONT: f32 = 8.0;
/// Largest font size the editor allows.
pub const MAX_FONT: f32 = 48.0;

/// Builds the parameter table.
pub fn params() -> Vec<ParamInfo> {
    vec![
        norm(P_OPACITY, "Opacity", 1.0),
        toggle(P_PINNED, "Pinned", 0.0),
        stepped(P_FONT_SIZE, "Font Size", MIN_FONT, MAX_FONT, 14.0, 41),
    ]
}

/// Descriptor for the notebook.
pub struct HtmlNotebookPlugin {
    info: PluginInfo,
}

impl Default for HtmlNotebookPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl HtmlNotebookPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.html_notebook"),
                name: String::from("HTML NoteBook"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Rich-text and HTML notes for the song, capped at 16 KiB and saved with the project.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for HtmlNotebookPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(HtmlNotebookProcessor::new())
    }
}

/// Live notebook.
pub struct HtmlNotebookProcessor {
    html: String,
    opacity: f32,
    pinned: bool,
    font_size: f32,
}

impl Default for HtmlNotebookProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl HtmlNotebookProcessor {
    /// Builds an empty notebook with a pre-allocated 16 KiB buffer.
    pub fn new() -> Self {
        Self {
            html: String::with_capacity(MAX_HTML),
            opacity: 1.0,
            pinned: false,
            font_size: 14.0,
        }
    }

    /// Replaces the stored document.
    ///
    /// Input longer than [`MAX_HTML`] is truncated on a character boundary, so
    /// the result is always valid UTF-8. This call may allocate (once, on the
    /// first growth past the pre-allocated capacity); it is never reached from
    /// the audio path.
    pub fn set_html(&mut self, s: &str) {
        self.html.clear();
        if s.len() <= MAX_HTML {
            self.html.push_str(s);
            return;
        }
        let mut cut = MAX_HTML;
        while cut > 0 && !s.is_char_boundary(cut) {
            cut -= 1;
        }
        self.html.push_str(&s[..cut]);
    }

    /// The stored document.
    pub fn html(&self) -> &str {
        &self.html
    }

    /// True when the note is pinned open in the window.
    pub fn pinned(&self) -> bool {
        self.pinned
    }

    /// Panel opacity, `0..1`.
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    /// Font size in points.
    pub fn font_size(&self) -> f32 {
        self.font_size
    }

    /// Byte length of the stored document.
    pub fn len(&self) -> usize {
        self.html.len()
    }

    /// True when nothing has been written yet.
    pub fn is_empty(&self) -> bool {
        self.html.is_empty()
    }
}

impl Processor for HtmlNotebookProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {}

    fn process(&mut self, _buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {}

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_OPACITY => self.opacity = unit(value),
            P_PINNED => self.pinned = value >= 0.5,
            P_FONT_SIZE => {
                self.font_size = value.clamp(MIN_FONT, MAX_FONT);
            }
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
            P_FONT_SIZE => self.font_size,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        // Notes are user data, not transient state: keep them.
    }

    fn save_state(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.html.len() + 4);
        out.extend_from_slice(&(self.html.len() as u32).to_le_bytes());
        out.extend_from_slice(self.html.as_bytes());
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        let Some(len) = crate::util::get_u32(data, 0) else {
            return;
        };
        let len = (len as usize).min(MAX_HTML);
        let Some(body) = data.get(4..4usize.saturating_add(len)) else {
            return;
        };
        // Reject invalid UTF-8 instead of guessing: a corrupt note should not
        // become a corrupt document.
        if let Ok(text) = std::str::from_utf8(body) {
            self.html.clear();
            self.html.push_str(text);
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
        assert!(r.find("studio.ferrous.html_notebook").is_some());
    }

    #[test]
    fn param_table_complete() {
        let p = HtmlNotebookPlugin::new();
        assert_eq!(p.info().params.len(), 3);
        assert!(p.info().param(P_PINNED).unwrap().is_stepped());
        assert!(p.info().param(P_FONT_SIZE).unwrap().is_stepped());
        assert_eq!(p.info().param(P_FONT_SIZE).unwrap().min, MIN_FONT);
        assert_eq!(p.info().param(P_FONT_SIZE).unwrap().max, MAX_FONT);
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut proc = HtmlNotebookPlugin::new().create();
        proc.prepare(48_000.0, 128);
        proc.set_param(P_OPACITY, 0.4);
        proc.set_param(P_FONT_SIZE, 32.0);
        let mut l: Vec<f32> = (0..128).map(|i| (i as f32 * 0.03).sin()).collect();
        let mut r: Vec<f32> = (0..128).map(|i| (i as f32 * 0.06).cos()).collect();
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
    fn html_roundtrip() {
        let mut proc = HtmlNotebookProcessor::new();
        assert!(proc.is_empty());
        proc.set_html("<p>Chorus: <b>lift</b></p>");
        assert_eq!(proc.html(), "<p>Chorus: <b>lift</b></p>");
        assert_eq!(proc.len(), 26);
        proc.set_html("short");
        assert_eq!(proc.html(), "short", "set replaces, never appends");
    }

    #[test]
    fn html_is_truncated_at_cap() {
        let mut proc = HtmlNotebookProcessor::new();
        let big = "a".repeat(MAX_HTML * 2);
        proc.set_html(&big);
        assert_eq!(proc.html().len(), MAX_HTML);
        assert_eq!(proc.html(), "a".repeat(MAX_HTML));
    }

    #[test]
    fn truncation_respects_utf8_boundaries() {
        let mut proc = HtmlNotebookProcessor::new();
        // Two-byte characters straddling the cap must not split.
        let s = "é".repeat(MAX_HTML);
        proc.set_html(&s);
        assert!(proc.html().len() <= MAX_HTML);
        assert!(std::str::from_utf8(proc.html().as_bytes()).is_ok());
        // Round-trip through String proves the slice landed on a boundary.
        assert_eq!(proc.html(), &s[..proc.html().len()]);
    }

    #[test]
    fn params_round_trip() {
        let mut proc = HtmlNotebookProcessor::new();
        assert_eq!(proc.get_param(P_OPACITY), 1.0);
        proc.set_param(P_OPACITY, 0.5);
        proc.set_param(P_PINNED, 1.0);
        proc.set_param(P_FONT_SIZE, 22.0);
        assert_eq!(proc.get_param(P_OPACITY), 0.5);
        assert_eq!(proc.get_param(P_PINNED), 1.0);
        assert_eq!(proc.get_param(P_FONT_SIZE), 22.0);
        assert!(proc.pinned());
        assert_eq!(proc.font_size(), 22.0);
        assert_eq!(proc.opacity(), 0.5);
        // Out-of-range font sizes clamp instead of panicking.
        proc.set_param(P_FONT_SIZE, -99.0);
        assert_eq!(proc.font_size(), MIN_FONT);
        proc.set_param(P_FONT_SIZE, 999.0);
        assert_eq!(proc.font_size(), MAX_FONT);
    }

    #[test]
    fn state_roundtrip() {
        let mut a = HtmlNotebookProcessor::new();
        a.set_html("<h1>Verse</h1>");
        let bytes = a.save_state();
        let mut b = HtmlNotebookProcessor::new();
        b.load_state(&bytes);
        assert_eq!(b.html(), "<h1>Verse</h1>");
        // Truncated or corrupt state is ignored, not fatal.
        let mut c = HtmlNotebookProcessor::new();
        c.set_html("keep me");
        c.load_state(&bytes[..2]);
        assert_eq!(c.html(), "keep me");
        let mut d = HtmlNotebookProcessor::new();
        d.load_state(&[0xFF, 0xFF, 0xFF, 0xFF, 0x00]);
        assert!(d.is_empty());
    }
}
