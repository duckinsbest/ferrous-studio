//! `studio.ferrous.big_clock` — transport readout.
//!
//! Audio passes through untouched. The processor remembers the transport
//! position and tempo of the last block and turns them into musical and
//! wall-clock time on demand, so the app can draw a large, readable clock.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::{param, stepped};

/// Parameter id: beats per bar, `1..=16`.
pub const P_BEATS_PER_BAR: u32 = 0;
/// Parameter id: display format (`0` bars, `1` seconds, `2` samples, `3` SMPTE).
pub const P_FORMAT: u32 = 1;
/// Parameter id: font size in points.
pub const P_FONT_SIZE: u32 = 2;
/// Parameter id: show milliseconds (`0` off, `1` on).
pub const P_SHOW_MS: u32 = 3;

/// Pulses per quarter note used by [`TimeCode::ticks`].
pub const TICKS_PER_BEAT: u32 = 960;

/// How the clock is rendered.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ClockFormat {
    /// `bar.beat.tick`.
    Bars,
    /// `mm:ss.mmm`.
    Seconds,
    /// Raw sample counter.
    Samples,
    /// `hh:mm:ss:ff` at a nominal frame rate.
    Smpte,
}

impl ClockFormat {
    /// Maps a stepped parameter value onto a format.
    pub fn from_index(index: u32) -> Self {
        match index {
            1 => ClockFormat::Seconds,
            2 => ClockFormat::Samples,
            3 => ClockFormat::Smpte,
            _ => ClockFormat::Bars,
        }
    }

    /// Inverse of [`ClockFormat::from_index`].
    pub fn index(self) -> u32 {
        match self {
            ClockFormat::Bars => 0,
            ClockFormat::Seconds => 1,
            ClockFormat::Samples => 2,
            ClockFormat::Smpte => 3,
        }
    }

    /// Human-readable label for the browser and the clock face.
    pub fn label(self) -> &'static str {
        match self {
            ClockFormat::Bars => "bars",
            ClockFormat::Seconds => "seconds",
            ClockFormat::Samples => "samples",
            ClockFormat::Smpte => "smpte",
        }
    }

    /// Every supported format, in display order.
    pub const ALL: [ClockFormat; 4] = [
        ClockFormat::Bars,
        ClockFormat::Seconds,
        ClockFormat::Samples,
        ClockFormat::Smpte,
    ];
}

/// One instant of transport time, resolved into every unit at once.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TimeCode {
    /// One-based bar number.
    pub bars: u32,
    /// One-based beat inside the bar.
    pub beats: u32,
    /// Tick inside the beat, `0..TICKS_PER_BEAT`.
    pub ticks: u32,
    /// Elapsed seconds since the transport origin.
    pub seconds: f64,
    /// Elapsed samples at the current device rate.
    pub samples: u64,
}

impl TimeCode {
    /// `mm:ss.mmm` rendering, honouring the millisecond switch.
    pub fn seconds_label(&self, show_ms: bool) -> String {
        let total = if self.seconds.is_finite() {
            self.seconds.max(0.0)
        } else {
            0.0
        };
        let minutes = (total / 60.0).floor();
        let secs = total - minutes * 60.0;
        if show_ms {
            format!("{:02}:{:06.3}", minutes as u64, secs)
        } else {
            format!("{:02}:{:02}", minutes as u64, secs.floor() as u64)
        }
    }

    /// `hh:mm:ss:ff` at `fps` frames per second.
    pub fn smpte(&self, fps: f32) -> [u32; 4] {
        let fps = if fps.is_finite() && fps > 0.0 {
            fps
        } else {
            30.0
        };
        let total = if self.seconds.is_finite() {
            self.seconds.max(0.0)
        } else {
            0.0
        };
        let total_frames = (total * fps as f64).floor() as u64;
        let per_frame = fps.max(1.0) as u64;
        let f = (total_frames % per_frame) as u32;
        let total_secs = total_frames / per_frame;
        let s = (total_secs % 60) as u32;
        let m = ((total_secs / 60) % 60) as u32;
        let h = (total_secs / 3600) as u32;
        [h, m, s, f]
    }
}

/// Descriptor for the Big Clock.
pub struct BigClockPlugin {
    info: PluginInfo,
}

impl Default for BigClockPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl BigClockPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.big_clock"),
                name: String::from("Big Clock"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through transport clock: bars, beats, ticks, seconds, samples and SMPTE.",
                ),
                params: vec![
                    stepped(P_BEATS_PER_BAR, "Beats per Bar", 1.0, 16.0, 4.0, 16),
                    stepped(P_FORMAT, "Format", 0.0, 3.0, 0.0, 4),
                    param(
                        P_FONT_SIZE,
                        "Font Size",
                        "pt",
                        8.0,
                        96.0,
                        48.0,
                        fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_SMOOTH,
                        0,
                    ),
                    stepped(P_SHOW_MS, "Show Milliseconds", 0.0, 1.0, 1.0, 2),
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for BigClockPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(BigClockProcessor::new())
    }
}

/// Live transport clock. Pure observer: it never writes to the buffer.
pub struct BigClockProcessor {
    bpm: f32,
    position_beats: f64,
    sample_rate: f32,
    beats_per_bar: u32,
    format: ClockFormat,
    font_size: f32,
    show_ms: bool,
}

impl Default for BigClockProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl BigClockProcessor {
    /// Fresh clock at 120 BPM, 4/4, stopped at the origin.
    pub fn new() -> Self {
        Self {
            bpm: 120.0,
            position_beats: 0.0,
            sample_rate: 48_000.0,
            beats_per_bar: 4,
            format: ClockFormat::Bars,
            font_size: 48.0,
            show_ms: true,
        }
    }

    /// Resolves the current transport position into every unit.
    ///
    /// `beats_per_bar` is clamped to `1..=16`. A stopped transport (`position_beats < 0`)
    /// reads as the origin.
    pub fn time_code(&self, beats_per_bar: u32) -> TimeCode {
        let bpb = beats_per_bar.clamp(1, 16) as f64;
        let pos = if self.position_beats.is_finite() {
            self.position_beats.max(0.0)
        } else {
            0.0
        };
        let bpm = if self.bpm.is_finite() && self.bpm > 0.0 {
            self.bpm as f64
        } else {
            120.0
        };

        let bar_index = (pos / bpb).floor();
        let bars = bar_index as u64 + 1;
        let beat_in_bar = pos - bar_index * bpb;
        let whole = beat_in_bar.floor();
        let frac = beat_in_bar - whole;
        let beats = whole as u64 + 1;
        let ticks = (frac * TICKS_PER_BEAT as f64).round() as u64;

        let seconds = pos * 60.0 / bpm;
        let sr = if self.sample_rate.is_finite() && self.sample_rate > 0.0 {
            self.sample_rate as f64
        } else {
            48_000.0
        };
        let samples = (seconds * sr).round().max(0.0) as u64;

        TimeCode {
            bars: bars.min(u32::MAX as u64) as u32,
            beats: beats.min(u32::MAX as u64) as u32,
            ticks: ticks.min(TICKS_PER_BEAT as u64) as u32,
            seconds,
            samples,
        }
    }

    /// [`BigClockProcessor::time_code`] using the stored beats-per-bar value.
    pub fn time_code_now(&self) -> TimeCode {
        self.time_code(self.beats_per_bar)
    }

    /// Transport position of the last block, in beats.
    pub fn position_beats(&self) -> f64 {
        self.position_beats
    }

    /// Tempo of the last block.
    pub fn bpm(&self) -> f32 {
        self.bpm
    }

    /// Selected display format.
    pub fn format(&self) -> ClockFormat {
        self.format
    }

    /// Font size the app should draw at.
    pub fn font_size(&self) -> f32 {
        self.font_size
    }

    /// Whether the seconds readout shows milliseconds.
    pub fn show_milliseconds(&self) -> bool {
        self.show_ms
    }

    /// Text the app should draw for the current format.
    pub fn display_text(&self) -> String {
        let tc = self.time_code_now();
        match self.format {
            ClockFormat::Bars => format!("{}.{}.{:03}", tc.bars, tc.beats, tc.ticks),
            ClockFormat::Seconds => tc.seconds_label(self.show_ms),
            ClockFormat::Samples => format!("{}", tc.samples),
            ClockFormat::Smpte => {
                let [h, m, s, f] = tc.smpte(30.0);
                format!("{h:02}:{m:02}:{s:02}:{f:02}")
            }
        }
    }
}

impl Processor for BigClockProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
    }

    fn process(&mut self, _buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        if ctx.bpm.is_finite() && ctx.bpm > 0.0 {
            self.bpm = ctx.bpm;
        }
        self.position_beats = if ctx.position_beats.is_finite() {
            ctx.position_beats
        } else {
            0.0
        };
        if ctx.sample_rate.is_finite() && ctx.sample_rate > 0.0 {
            self.sample_rate = ctx.sample_rate;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_BEATS_PER_BAR => {
                let v = crate::finite_or(value, 4.0).clamp(1.0, 16.0).round();
                self.beats_per_bar = v as u32;
            }
            P_FORMAT => self.format = ClockFormat::from_index(value.max(0.0) as u32),
            P_FONT_SIZE => self.font_size = crate::finite_or(value, 48.0).clamp(8.0, 96.0),
            P_SHOW_MS => self.show_ms = value >= 0.5,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_BEATS_PER_BAR => self.beats_per_bar as f32,
            P_FORMAT => self.format.index() as f32,
            P_FONT_SIZE => self.font_size,
            P_SHOW_MS => {
                if self.show_ms {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx_at(bpm: f32, beats: f64) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames: 128,
            bpm,
            position_beats: beats,
            playing: true,
        }
    }

    fn run(bpm: f32, beats: f64) -> BigClockProcessor {
        let mut p = BigClockProcessor::new();
        p.prepare(48_000.0, 128);
        let mut l = vec![0.0f32; 128];
        let mut r = vec![0.0f32; 128];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx_at(bpm, beats));
        p
    }

    #[test]
    fn four_beats_at_120_bpm_is_two_seconds() {
        let p = run(120.0, 4.0);
        let tc = p.time_code(4);
        assert_eq!(tc.seconds, 2.0, "got {}", tc.seconds);
        assert_eq!(tc.samples, 96_000);
    }

    #[test]
    fn eight_beats_at_four_four_is_bar_three_beat_one() {
        let p = run(120.0, 8.0);
        let tc = p.time_code(4);
        assert_eq!(tc.bars, 3);
        assert_eq!(tc.beats, 1);
        assert_eq!(tc.ticks, 0);
    }

    #[test]
    fn ticks_resolve_fractions_of_a_beat() {
        let p = run(120.0, 1.5);
        let tc = p.time_code(4);
        assert_eq!(tc.bars, 1);
        assert_eq!(tc.beats, 2);
        assert_eq!(tc.ticks, TICKS_PER_BEAT / 2);
    }

    #[test]
    fn stopped_transport_reads_origin() {
        let p = run(120.0, -1.0);
        let tc = p.time_code(4);
        assert_eq!(tc.bars, 1);
        assert_eq!(tc.beats, 1);
        assert_eq!(tc.seconds, 0.0);
    }

    #[test]
    fn beats_per_bar_changes_bar_numbering() {
        let p = run(120.0, 8.0);
        assert_eq!(p.time_code(3).bars, 3);
        assert_eq!(p.time_code(8).bars, 2);
        assert_eq!(p.time_code(1).bars, 9);
    }

    #[test]
    fn smpte_and_labels_are_stable() {
        let p = run(120.0, 4.0);
        let tc = p.time_code(4);
        assert_eq!(tc.smpte(30.0), [0, 0, 2, 0]);
        assert_eq!(tc.seconds_label(true), "00:02.000");
        assert_eq!(tc.seconds_label(false), "00:02");
    }

    #[test]
    fn params_roundtrip() {
        let mut p = BigClockProcessor::new();
        p.set_param(P_BEATS_PER_BAR, 7.0);
        assert_eq!(p.get_param(P_BEATS_PER_BAR), 7.0);
        p.set_param(P_FORMAT, 3.0);
        assert_eq!(p.format(), ClockFormat::Smpte);
        p.set_param(P_FONT_SIZE, 12.0);
        assert_eq!(p.get_param(P_FONT_SIZE), 12.0);
        p.set_param(P_SHOW_MS, 0.0);
        assert!(!p.show_milliseconds());
        assert!(p.display_text().contains(':'));
    }
}
