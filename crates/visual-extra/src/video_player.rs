//! `studio.ferrous.video_player` — timeline-sync video data model.
//!
//! This is not a decoder. It is the model the app asks "which frame of which
//! clip should be on screen right now?", and it answers by mapping transport
//! position through offset, playback rate and looping.
//!
//! Audio passes through untouched.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::{bipolar, log_smooth, smooth, stepped};

/// Parameter id: timeline offset in seconds, `-60..=60`.
pub const P_OFFSET: u32 = 0;
/// Parameter id: playback rate, `0.25..=4`.
pub const P_RATE: u32 = 1;
/// Parameter id: loop the clip (`0` off, `1` on).
pub const P_LOOP: u32 = 2;
/// Parameter id: mute the clip's own audio (`0` off, `1` on).
pub const P_MUTED: u32 = 3;
/// Parameter id: video opacity `0..1`.
pub const P_OPACITY: u32 = 4;

/// One video clip on the timeline.
#[derive(Debug, Clone, PartialEq)]
pub struct VideoTrack {
    /// Source path, `None` when no clip is loaded.
    pub path: Option<String>,
    /// Clip length in seconds; `0` when unknown.
    pub duration_secs: f32,
    /// Timeline offset in seconds, positive means the clip starts later.
    pub offset_secs: f32,
    /// Playback speed multiplier.
    pub rate: f32,
    /// Wrap around at the end of the clip.
    pub loop_enabled: bool,
    /// Suppress the clip's embedded audio.
    pub muted: bool,
}

impl Default for VideoTrack {
    fn default() -> Self {
        Self {
            path: None,
            duration_secs: 0.0,
            offset_secs: 0.0,
            rate: 1.0,
            loop_enabled: false,
            muted: true,
        }
    }
}

impl VideoTrack {
    /// True when a clip with a positive duration is loaded.
    pub fn has_source(&self) -> bool {
        self.path.is_some() && self.duration_secs > 0.0
    }

    /// Maps a transport position in seconds to a time inside the clip.
    ///
    /// `t = transport * rate + offset`, then wrapped when looping or clamped to
    /// the clip when not. A track with no duration returns the raw mapped time.
    pub fn frame_time_at(&self, transport_secs: f64) -> f32 {
        let rate = if self.rate.is_finite() && self.rate > 0.0 {
            self.rate
        } else {
            1.0
        };
        let offset = if self.offset_secs.is_finite() {
            self.offset_secs
        } else {
            0.0
        };
        let transport = if transport_secs.is_finite() {
            transport_secs
        } else {
            0.0
        };

        let mut t = (transport * rate as f64) as f32 + offset;
        if !t.is_finite() {
            t = 0.0;
        }

        let dur = if self.duration_secs.is_finite() {
            self.duration_secs.max(0.0)
        } else {
            0.0
        };

        if dur <= 0.0 {
            return t.max(0.0);
        }
        if self.loop_enabled {
            let wrapped = t.rem_euclid(dur);
            if wrapped.is_finite() {
                wrapped
            } else {
                0.0
            }
        } else {
            t.clamp(0.0, dur)
        }
    }

    /// Frame index at `fps` for a given clip time.
    pub fn frame_index(&self, clip_secs: f32, fps: f32) -> u64 {
        let fps = if fps.is_finite() && fps > 0.0 {
            fps
        } else {
            30.0
        };
        let t = if clip_secs.is_finite() {
            clip_secs.max(0.0)
        } else {
            0.0
        };
        (t * fps).floor().max(0.0) as u64
    }
}

/// Descriptor for the Video Player.
pub struct VideoPlayerPlugin {
    info: PluginInfo,
}

impl Default for VideoPlayerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoPlayerPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.video_player"),
                name: String::from("Video Player"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Timeline sync model for video playback: offset, rate, loop, mute and opacity.",
                ),
                params: vec![
                    bipolar(P_OFFSET, "Offset", "s", -60.0, 60.0, 0.0),
                    log_smooth(P_RATE, "Rate", "x", 0.25, 4.0, 1.0),
                    stepped(P_LOOP, "Loop", 0.0, 1.0, 0.0, 2),
                    stepped(P_MUTED, "Muted", 0.0, 1.0, 1.0, 2),
                    smooth(P_OPACITY, "Opacity", "", 0.0, 1.0, 1.0),
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for VideoPlayerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(VideoPlayerProcessor::new())
    }
}

/// Live video-sync model. Pass-through for audio.
pub struct VideoPlayerProcessor {
    track: VideoTrack,
    opacity: f32,
    transport_secs: f64,
    bpm: f32,
}

impl Default for VideoPlayerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl VideoPlayerProcessor {
    /// Empty player at unity rate, no clip.
    pub fn new() -> Self {
        Self {
            track: VideoTrack::default(),
            opacity: 1.0,
            transport_secs: 0.0,
            bpm: 120.0,
        }
    }

    /// Loads a clip.
    pub fn set_source(&mut self, path: &str, duration_secs: f32) {
        let dur = if duration_secs.is_finite() {
            duration_secs.max(0.0)
        } else {
            0.0
        };
        self.track.path = Some(String::from(path));
        self.track.duration_secs = dur;
    }

    /// Unloads the clip.
    pub fn clear_source(&mut self) {
        self.track.path = None;
        self.track.duration_secs = 0.0;
    }

    /// The clip model the app draws against.
    pub fn track(&self) -> &VideoTrack {
        &self.track
    }

    /// Mutable access for the app's file browser.
    pub fn track_mut(&mut self) -> &mut VideoTrack {
        &mut self.track
    }

    /// Clip opacity the app should composite at.
    pub fn opacity(&self) -> f32 {
        self.opacity
    }

    /// Clip time for the transport carried by `ctx`.
    pub fn current_frame_time(&self, ctx: &ProcessContext) -> f32 {
        self.track.frame_time_at(transport_secs(ctx))
    }

    /// Clip time for the last processed block.
    pub fn frame_time_now(&self) -> f32 {
        self.track.frame_time_at(self.transport_secs)
    }

    /// Seconds into the clip at which the transport currently sits, or `None`
    /// when nothing is loaded.
    pub fn progress(&self, ctx: &ProcessContext) -> Option<f32> {
        if !self.track.has_source() {
            return None;
        }
        let t = self.current_frame_time(ctx);
        Some((t / self.track.duration_secs).clamp(0.0, 1.0))
    }
}

/// Converts a transport position in beats to seconds.
fn transport_secs(ctx: &ProcessContext) -> f64 {
    let bpm = if ctx.bpm.is_finite() && ctx.bpm > 0.0 {
        ctx.bpm as f64
    } else {
        120.0
    };
    let pos = if ctx.position_beats.is_finite() {
        ctx.position_beats.max(0.0)
    } else {
        0.0
    };
    pos * 60.0 / bpm
}

impl Processor for VideoPlayerProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {}

    fn process(&mut self, _buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        if ctx.bpm.is_finite() && ctx.bpm > 0.0 {
            self.bpm = ctx.bpm;
        }
        self.transport_secs = transport_secs(ctx);
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_OFFSET => self.track.offset_secs = crate::finite_or(value, 0.0).clamp(-60.0, 60.0),
            P_RATE => {
                let v = crate::finite_or(value, 1.0).clamp(0.25, 4.0);
                self.track.rate = v;
            }
            P_LOOP => self.track.loop_enabled = value >= 0.5,
            P_MUTED => self.track.muted = value >= 0.5,
            P_OPACITY => self.opacity = crate::finite_or(value, 1.0).clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_OFFSET => self.track.offset_secs,
            P_RATE => self.track.rate,
            P_LOOP => {
                if self.track.loop_enabled {
                    1.0
                } else {
                    0.0
                }
            }
            P_MUTED => {
                if self.track.muted {
                    1.0
                } else {
                    0.0
                }
            }
            P_OPACITY => self.opacity,
            _ => 0.0,
        }
    }

    fn save_state(&self) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some(p) = &self.track.path {
            out.extend_from_slice(p.as_bytes());
        }
        out.push(0);
        out.extend_from_slice(&self.track.duration_secs.to_le_bytes());
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        if let Some(nul) = data.iter().position(|b| *b == 0) {
            if let Ok(s) = std::str::from_utf8(&data[..nul]) {
                if !s.is_empty() {
                    self.track.path = Some(String::from(s));
                }
            }
            if data.len() >= nul + 5 {
                let mut b = [0u8; 4];
                b.copy_from_slice(&data[nul + 1..nul + 5]);
                let d = f32::from_le_bytes(b);
                self.track.duration_secs = if d.is_finite() { d.max(0.0) } else { 0.0 };
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_bpm_beats(bpm: f32, beats: f64) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames: 64,
            bpm,
            position_beats: beats,
            playing: true,
        }
    }

    fn player() -> VideoPlayerProcessor {
        let mut p = VideoPlayerProcessor::new();
        p.prepare(48_000.0, 64);
        p
    }

    #[test]
    fn offset_shifts_frame_time_at_transport_zero() {
        let mut p = player();
        p.set_source("clip.mp4", 10.0);
        p.set_param(P_OFFSET, 2.0);
        let c = ctx_bpm_beats(120.0, 0.0);
        assert_eq!(p.current_frame_time(&c), 2.0);
    }

    #[test]
    fn loop_wraps_a_five_second_clip_at_seven_seconds() {
        let mut p = player();
        p.set_source("clip.mp4", 5.0);
        p.set_param(P_LOOP, 1.0);
        // 120 BPM -> 1 beat = 0.5 s, so 14 beats = 7 s.
        let c = ctx_bpm_beats(120.0, 14.0);
        let t = p.current_frame_time(&c);
        assert!((t - 2.0).abs() < 1e-4, "got {t}");
    }

    #[test]
    fn without_loop_the_clip_clamps_at_the_end() {
        let mut p = player();
        p.set_source("clip.mp4", 5.0);
        p.set_param(P_LOOP, 0.0);
        let c = ctx_bpm_beats(120.0, 40.0);
        assert_eq!(p.current_frame_time(&c), 5.0);
    }

    #[test]
    fn rate_scales_transport() {
        let mut p = player();
        p.set_source("clip.mp4", 100.0);
        p.set_param(P_RATE, 2.0);
        let c = ctx_bpm_beats(120.0, 8.0); // 4 s
        assert!((p.current_frame_time(&c) - 8.0).abs() < 1e-4);
    }

    #[test]
    fn no_source_reports_none_progress() {
        let p = player();
        assert!(!p.track().has_source());
        assert!(p.progress(&ctx_bpm_beats(120.0, 0.0)).is_none());
    }

    #[test]
    fn state_roundtrips() {
        let mut p = player();
        p.set_source("a/b.mp4", 12.5);
        let saved = p.save_state();
        let mut q = player();
        q.load_state(&saved);
        assert_eq!(q.track().path.as_deref(), Some("a/b.mp4"));
        assert_eq!(q.track().duration_secs, 12.5);
    }

    #[test]
    fn params_roundtrip() {
        let mut p = player();
        p.set_param(P_OFFSET, -12.0);
        p.set_param(P_RATE, 0.5);
        p.set_param(P_LOOP, 1.0);
        p.set_param(P_MUTED, 0.0);
        p.set_param(P_OPACITY, 0.25);
        assert_eq!(p.get_param(P_OFFSET), -12.0);
        assert_eq!(p.get_param(P_RATE), 0.5);
        assert_eq!(p.get_param(P_LOOP), 1.0);
        assert_eq!(p.get_param(P_MUTED), 0.0);
        assert_eq!(p.get_param(P_OPACITY), 0.25);
    }

    #[test]
    fn frame_index_is_floor_of_seconds_times_fps() {
        let t = VideoTrack::default();
        assert_eq!(t.frame_index(2.5, 30.0), 75);
        assert_eq!(t.frame_index(-1.0, 30.0), 0);
    }
}
