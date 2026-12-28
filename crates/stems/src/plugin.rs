//! The two host-facing plugins.
//!
//! * [`StemSeparatorPlugin`] — `studio.ferrous.stem_separator`, a pass-through
//!   analyser that captures up to 30 seconds of audio and separates it on
//!   demand.
//! * [`StemPlayerPlugin`] — `studio.ferrous.stem_player`, which holds the four
//!   stems and plays them back with per-stem gain and mute, locked to the
//!   transport position.
//!
//! Both are `Utility` plugins: they do not sit in a mixer insert chain and
//! neither modifies the audio passing through it. The separator is a pure tap.
//!
//! # Honest quality note
//!
//! Everything here is driven by [`crate::separator::separate_stereo`], which is
//! **classical DSP separation; below neural-network quality;
//! energy-conserving**. The plugin wrapper adds no intelligence of its own.

use std::sync::Arc;

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::separator::{separate_stereo, Separation, SeparationOptions, Stem};

/// Longest capture the separator holds, in seconds.
pub const MAX_CAPTURE_SECONDS: f32 = 30.0;

/* ───────────────────────── stem separator ───────────────────────────── */

/// Parameter ids for [`StemSeparatorPlugin`].
pub mod sep_param {
    /// `0` = two stems (vocals / instrumental), `1` = four stems.
    pub const STEM_COUNT: u32 = 0;
    /// Bass crossover in Hz.
    pub const BASS_CROSSOVER: u32 = 1;
    /// Centre-pull depth, `0..1`.
    pub const CENTER_STRENGTH: u32 = 2;
    /// `0` = fast, `1` = normal, `2` = best.
    pub const QUALITY: u32 = 3;
}

/// Factory for the Stem Separator.
pub struct StemSeparatorPlugin {
    info: PluginInfo,
}

impl Default for StemSeparatorPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl StemSeparatorPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.stem_separator"),
                name: String::from("Stem Separator"),
                vendor: String::from("Ferrous Studio"),
                version: (0, 1, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Captures up to 30 s of stereo and splits it into 2 or 4 stems with \
                     classical DSP (HPSS + centre pull + LR4 bass). Below neural-network \
                     quality, but energy-conserving.",
                ),
                params: vec![
                    ParamInfo {
                        id: sep_param::STEM_COUNT,
                        name: String::from("Stems"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                    ParamInfo {
                        id: sep_param::BASS_CROSSOVER,
                        name: String::from("Bass Xover"),
                        unit: String::from("Hz"),
                        min: 40.0,
                        max: 400.0,
                        default: 180.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: sep_param::CENTER_STRENGTH,
                        name: String::from("Centre"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: sep_param::QUALITY,
                        name: String::from("Quality"),
                        unit: String::new(),
                        min: 0.0,
                        max: 2.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 3,
                    },
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// Maps the quality parameter to DSP settings.
    ///
    /// Values outside `0..2` snap to the nearest end rather than falling through
    /// to the default.
    pub fn quality_options(quality: f32) -> SeparationOptions {
        let q = if quality.is_finite() {
            quality.round().clamp(0.0, 2.0) as i32
        } else {
            1
        };
        match q {
            0 => SeparationOptions::fast(),
            2 => SeparationOptions::best(),
            _ => SeparationOptions::default(),
        }
    }
}

impl Plugin for StemSeparatorPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(StemSeparatorProcessor::new())
    }
}

/// Live instance of the Stem Separator.
pub struct StemSeparatorProcessor {
    sample_rate: f32,
    capacity: usize,
    left: Vec<f32>,
    right: Vec<f32>,
    written: usize,
    stem_count_4: bool,
    bass_crossover: f32,
    center_strength: f32,
    quality: f32,
    result: Option<Separation>,
}

impl Default for StemSeparatorProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl StemSeparatorProcessor {
    /// Builds an empty instance. Call [`Processor::prepare`] before use.
    pub fn new() -> Self {
        let mut s = Self {
            sample_rate: 48_000.0,
            capacity: 0,
            left: Vec::new(),
            right: Vec::new(),
            written: 0,
            stem_count_4: true,
            bass_crossover: 180.0,
            center_strength: 1.0,
            quality: 1.0,
            result: None,
        };
        s.prepare(48_000.0, 512);
        s
    }

    /// DSP settings implied by the current parameter values.
    pub fn options(&self) -> SeparationOptions {
        let mut o = StemSeparatorPlugin::quality_options(self.quality);
        o.bass_crossover_hz = self.bass_crossover;
        o.center_strength = self.center_strength;
        o
    }

    /// Seconds of audio captured so far.
    pub fn captured_seconds(&self) -> f32 {
        if self.sample_rate <= 0.0 {
            0.0
        } else {
            self.written as f32 / self.sample_rate
        }
    }

    /// Fraction of the capture buffer filled, or `1.0` once a separation exists.
    pub fn progress(&self) -> f32 {
        if self.result.is_some() {
            return 1.0;
        }
        if self.capacity == 0 {
            return 0.0;
        }
        (self.written as f32 / self.capacity as f32).clamp(0.0, 1.0)
    }

    /// Runs the separation over whatever has been captured.
    ///
    /// Returns `None` when nothing has been captured yet. The result is cached
    /// and also returned by value; call again after more audio is captured to
    /// refresh it.
    pub fn separate(&mut self) -> Option<Separation> {
        if self.written == 0 {
            return None;
        }
        let sr = if self.sample_rate > 0.0 {
            self.sample_rate as u32
        } else {
            48_000
        };
        let opts = self.options();
        let mut sep = separate_stereo(
            &self.left[..self.written],
            &self.right[..self.written],
            sr,
            &opts,
        );

        if !self.stem_count_4 {
            // Two-stem mode: vocals / instrumental. Drums, bass and other fold
            // into the instrumental so nothing is lost.
            let n = sep.frames();
            let mut instrumental = vec![0.0f32; n];
            for i in 0..n {
                instrumental[i] = sep.stems[Stem::Drums.index()][i]
                    + sep.stems[Stem::Bass.index()][i]
                    + sep.stems[Stem::Other.index()][i];
            }
            sep.stems[Stem::Drums.index()] = vec![0.0; n];
            sep.stems[Stem::Bass.index()] = vec![0.0; n];
            sep.stems[Stem::Other.index()] = instrumental;
        }

        self.result = Some(sep.clone());
        Some(sep)
    }

    /// The most recent separation, if any.
    pub fn separation(&self) -> Option<&Separation> {
        self.result.as_ref()
    }

    /// Drops the captured audio and the cached result.
    pub fn clear(&mut self) {
        self.written = 0;
        self.result = None;
    }
}

impl Processor for StemSeparatorProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let cap = (sr * MAX_CAPTURE_SECONDS).ceil() as usize;
        if self.capacity != cap {
            self.left = vec![0.0; cap];
            self.right = vec![0.0; cap];
            self.capacity = cap;
        }
        self.sample_rate = sr;
        self.written = 0;
        self.result = None;
    }

    fn process(&mut self, mut buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 || self.capacity == 0 {
            return;
        }
        let room = self.capacity - self.written;
        let take = frames.min(room);
        if take == 0 {
            return;
        }
        self.left[self.written..self.written + take].copy_from_slice(&buffer.left[..take]);
        self.right[self.written..self.written + take].copy_from_slice(&buffer.right[..take]);
        self.written += take;

        // Pass-through: this plugin is a tap, not an insert. The host's audio
        // leaves exactly as it arrived.
        let _ = &mut buffer;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            sep_param::STEM_COUNT => self.stem_count_4 = value >= 0.5,
            sep_param::BASS_CROSSOVER => self.bass_crossover = value.clamp(40.0, 400.0),
            sep_param::CENTER_STRENGTH => self.center_strength = value.clamp(0.0, 1.0),
            sep_param::QUALITY => self.quality = value.clamp(0.0, 2.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            sep_param::STEM_COUNT => {
                if self.stem_count_4 {
                    1.0
                } else {
                    0.0
                }
            }
            sep_param::BASS_CROSSOVER => self.bass_crossover,
            sep_param::CENTER_STRENGTH => self.center_strength,
            sep_param::QUALITY => self.quality,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.clear();
    }

    fn save_state(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(16);
        for x in [
            self.get_param(sep_param::STEM_COUNT),
            self.bass_crossover,
            self.center_strength,
            self.quality,
        ] {
            v.extend_from_slice(&x.to_le_bytes());
        }
        v
    }

    fn load_state(&mut self, data: &[u8]) {
        let ids = [
            sep_param::STEM_COUNT,
            sep_param::BASS_CROSSOVER,
            sep_param::CENTER_STRENGTH,
            sep_param::QUALITY,
        ];
        for (i, id) in ids.iter().enumerate() {
            let off = i * 4;
            if off + 4 <= data.len() {
                let mut b = [0u8; 4];
                b.copy_from_slice(&data[off..off + 4]);
                let v = f32::from_le_bytes(b);
                if v.is_finite() {
                    self.set_param(*id, v);
                }
            }
        }
    }
}

/* ──────────────────────────── stem player ───────────────────────────── */

/// Parameter ids for [`StemPlayerPlugin`].
pub mod player_param {
    /// First per-stem gain id; `GAIN + Stem::index()`.
    pub const GAIN: u32 = 0;
    /// First per-stem mute id; `MUTE + Stem::index()`.
    pub const MUTE: u32 = 4;
}

/// Factory for the Stem Player.
pub struct StemPlayerPlugin {
    info: PluginInfo,
}

impl Default for StemPlayerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl StemPlayerPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        let mut params = Vec::with_capacity(8);
        for (i, stem) in Stem::ALL.iter().enumerate() {
            params.push(ParamInfo {
                id: player_param::GAIN + i as u32,
                name: format!("{} Gain", capitalize(stem.label())),
                unit: String::new(),
                min: 0.0,
                max: 1.5,
                default: 1.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            });
        }
        for (i, stem) in Stem::ALL.iter().enumerate() {
            params.push(ParamInfo {
                id: player_param::MUTE + i as u32,
                name: format!("{} Mute", capitalize(stem.label())),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: 2,
            });
        }

        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.stem_player"),
                name: String::from("Stem Player"),
                vendor: String::from("Ferrous Studio"),
                version: (0, 1, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Holds four stems and plays them back with per-stem gain and mute, \
                     locked to the transport position.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for StemPlayerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(StemPlayerProcessor::new())
    }
}

fn capitalize(s: &str) -> String {
    let mut c = s.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// Live instance of the Stem Player.
pub struct StemPlayerProcessor {
    device_rate: f32,
    stem_rate: u32,
    stems: [Vec<f32>; 4],
    gains: [f32; 4],
    mutes: [bool; 4],
}

impl Default for StemPlayerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl StemPlayerProcessor {
    /// Builds an empty player with unity gains and nothing muted.
    pub fn new() -> Self {
        Self {
            device_rate: 48_000.0,
            stem_rate: 48_000,
            stems: [Vec::new(), Vec::new(), Vec::new(), Vec::new()],
            gains: [1.0; 4],
            mutes: [false; 4],
        }
    }

    /// Loads a separation. Replaces anything already loaded.
    pub fn load_stems(&mut self, s: Separation) {
        self.stem_rate = s.sample_rate;
        self.stems = s.stems;
    }

    /// Borrows the loaded stems.
    pub fn stems(&self) -> &[Vec<f32>; 4] {
        &self.stems
    }

    /// True when at least one stem has samples.
    pub fn is_loaded(&self) -> bool {
        self.stems.iter().any(|s| !s.is_empty())
    }

    /// Number of frames in the longest loaded stem.
    pub fn frames(&self) -> usize {
        self.stems.iter().map(|s| s.len()).max().unwrap_or(0)
    }

    /// Per-stem gain.
    pub fn gain(&self, stem: Stem) -> f32 {
        self.gains[stem.index()]
    }

    /// Per-stem mute state.
    pub fn is_muted(&self, stem: Stem) -> bool {
        self.mutes[stem.index()]
    }

    /// Position in stem frames for a transport beat, or `None` when stopped.
    pub fn frame_for_beats(&self, position_beats: f64, bpm: f32) -> Option<usize> {
        if !position_beats.is_finite() || position_beats < 0.0 {
            return None;
        }
        let bpm = if bpm.is_finite() && bpm > 0.0 {
            bpm
        } else {
            120.0
        };
        let rate = if self.stem_rate > 0 {
            self.stem_rate as f64
        } else {
            48_000.0
        };
        let seconds = position_beats / bpm as f64 * 60.0;
        let frame = (seconds * rate).round();
        if frame < 0.0 {
            None
        } else {
            Some(frame as usize)
        }
    }
}

impl Processor for StemPlayerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.device_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
    }

    fn process(&mut self, mut buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }

        let start = if ctx.playing {
            self.frame_for_beats(ctx.position_beats, ctx.bpm)
        } else {
            None
        };

        let start = match start {
            Some(s) if self.is_loaded() => s,
            _ => {
                buffer.clear();
                return;
            }
        };

        // Gain per stem, honouring mutes. Sample-rate mismatch between the stems
        // and the device is resolved by nearest-neighbour indexing; a real
        // resampler belongs in the host, not here.
        let ratio = if self.stem_rate > 0 {
            self.stem_rate as f64 / self.device_rate as f64
        } else {
            1.0
        };
        let mut g = [0.0f32; 4];
        for (i, _stem) in Stem::ALL.iter().enumerate() {
            g[i] = if self.mutes[i] { 0.0 } else { self.gains[i] };
        }
        let len = self.frames();

        for i in 0..frames {
            let pos = start as f64 + i as f64 * ratio;
            let idx = pos as usize;
            let mut acc = 0.0f32;
            if idx < len {
                for (s, gain) in self.stems.iter().zip(g.iter()) {
                    if idx < s.len() {
                        acc += s[idx] * *gain;
                    }
                }
            }
            buffer.left[i] = acc;
            buffer.right[i] = acc;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (player_param::GAIN..player_param::GAIN + 4).contains(&id) {
            self.gains[(id - player_param::GAIN) as usize] = if value.is_finite() {
                value.clamp(0.0, 1.5)
            } else {
                0.0
            };
        } else if (player_param::MUTE..player_param::MUTE + 4).contains(&id) {
            self.mutes[(id - player_param::MUTE) as usize] = value >= 0.5;
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (player_param::GAIN..player_param::GAIN + 4).contains(&id) {
            self.gains[(id - player_param::GAIN) as usize]
        } else if (player_param::MUTE..player_param::MUTE + 4).contains(&id) {
            if self.mutes[(id - player_param::MUTE) as usize] {
                1.0
            } else {
                0.0
            }
        } else {
            0.0
        }
    }

    fn reset(&mut self) {
        // Keep the stems; only the transport-dependent state would be cleared,
        // and there is none.
    }

    fn tail_seconds(&self) -> f32 {
        0.0
    }

    fn save_state(&self) -> Vec<u8> {
        let mut v = Vec::with_capacity(32);
        for x in self.gains {
            v.extend_from_slice(&x.to_le_bytes());
        }
        for m in self.mutes {
            v.extend_from_slice(&(m as u8).to_le_bytes());
            v.extend_from_slice(&[0u8; 3]);
        }
        v
    }

    fn load_state(&mut self, data: &[u8]) {
        if data.len() < 16 {
            return;
        }
        for i in 0..4 {
            let mut b = [0u8; 4];
            b.copy_from_slice(&data[i * 4..i * 4 + 4]);
            let v = f32::from_le_bytes(b);
            if v.is_finite() {
                self.gains[i] = v.clamp(0.0, 1.5);
            }
        }
        for i in 0..4 {
            let off = 16 + i * 4;
            if off < data.len() {
                self.mutes[i] = data[off] != 0;
            }
        }
    }
}

/* ─────────────────────────────── registry ───────────────────────────── */

/// Registers both stem plugins into `registry`. Returns the number accepted.
///
/// Registering twice is a no-op: the registry rejects duplicate ids, so the
/// return value is `0` on a second call.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut n = 0;
    if registry.register(Arc::new(StemSeparatorPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(StemPlayerPlugin::new())) {
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    const SR: f32 = 48_000.0;

    fn ctx(frames: usize, beats: f64, playing: bool) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: beats,
            playing,
        }
    }

    fn drive_separator(p: &mut dyn Processor, blocks: usize, frames: usize) {
        for b in 0..blocks {
            let mut l = vec![0.0f32; frames];
            let mut r = vec![0.0f32; frames];
            for i in 0..frames {
                let t = (b * frames + i) as f32 / SR;
                let v = 0.35 * (2.0 * PI * 110.0 * t).sin() + 0.2 * (2.0 * PI * 700.0 * t).sin();
                l[i] = v + 0.1 * (2.0 * PI * 3000.0 * t).sin();
                r[i] = v;
            }
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx(frames, -1.0, false));
        }
    }

    #[test]
    fn registers_two_plugins() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 2);
        assert_eq!(reg.len(), 2);
        assert!(reg.find("studio.ferrous.stem_separator").is_some());
        assert!(reg.find("studio.ferrous.stem_player").is_some());
        assert_eq!(reg.categories(), vec![String::from("Utility")]);
        assert_eq!(reg.by_kind(PluginKind::Utility).len(), 2);

        // Idempotent on a second call.
        assert_eq!(register_all(&mut reg), 0);
        assert_eq!(reg.len(), 2);
    }

    #[test]
    fn plugin_metadata_is_sane() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        let sep = reg.find("studio.ferrous.stem_separator").unwrap();
        assert_eq!(sep.info().name, "Stem Separator");
        assert_eq!(sep.info().category, "Utility");
        assert_eq!(sep.info().version_string(), "0.1.0");
        assert_eq!(sep.info().params.len(), 4);
        assert!(sep
            .info()
            .param(sep_param::STEM_COUNT)
            .unwrap()
            .is_stepped());

        let pl = reg.find("studio.ferrous.stem_player").unwrap();
        assert_eq!(pl.info().name, "Stem Player");
        assert_eq!(pl.info().params.len(), 8);
        assert_eq!(
            pl.info().param(player_param::GAIN).unwrap().name,
            "Vocals Gain"
        );
        assert_eq!(
            pl.info().param(player_param::MUTE + 3).unwrap().name,
            "Other Mute"
        );
    }

    #[test]
    fn separator_captures_and_separates() {
        let mut p = StemSeparatorProcessor::new();
        p.prepare(SR, 512);

        // 0.5 s of audio.
        drive_separator(&mut p, 47, 512);
        assert!((p.captured_seconds() - 47.0 * 512.0 / SR).abs() < 1e-3);

        let progress_before = p.progress();
        assert!(
            progress_before > 0.0 && progress_before < 1.0,
            "progress {progress_before}"
        );

        let sep = p.separate().expect("separation");
        assert_eq!(p.progress(), 1.0);
        assert!(p.separation().is_some());
        assert_eq!(sep.frames(), 47 * 512);
        assert!(sep.is_finite());
        assert!(sep.peak() > 0.0);

        // A second call re-runs and returns the same shape.
        let again = p.separate().expect("separation");
        assert_eq!(again.frames(), sep.frames());
    }

    #[test]
    fn separator_two_stem_mode_folds_stems() {
        let mut p = StemSeparatorProcessor::new();
        p.prepare(SR, 512);
        p.set_param(sep_param::STEM_COUNT, 0.0);
        assert_eq!(p.get_param(sep_param::STEM_COUNT), 0.0);

        let n = 8_000usize;
        for _ in 0..(n / 512 + 1) {
            let mut l = vec![0.0f32; 512];
            let mut r = vec![0.0f32; 512];
            for i in 0..512 {
                let v = 0.3 * (i as f32 * 0.05).sin();
                l[i] = v;
                r[i] = v;
            }
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx(512, -1.0, false));
        }

        let sep = p.separate().expect("separation");
        assert!(sep.stem(Stem::Drums).iter().all(|v| *v == 0.0));
        assert!(sep.stem(Stem::Bass).iter().all(|v| *v == 0.0));
        assert!(sep.stem(Stem::Other).iter().any(|v| v.abs() > 1e-9));
    }

    #[test]
    fn separator_returns_none_when_empty() {
        let mut p = StemSeparatorProcessor::new();
        p.prepare(SR, 512);
        assert!(p.separate().is_none());
        assert_eq!(p.progress(), 0.0);
        assert_eq!(p.captured_seconds(), 0.0);
    }

    #[test]
    fn separator_is_pass_through() {
        let mut p = StemSeparatorProcessor::new();
        p.prepare(SR, 64);
        let mut l = vec![0.25f32; 64];
        let mut r = vec![-0.25f32; 64];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(64, 0.0, true));
        assert!(l.iter().all(|v| (*v - 0.25).abs() < 1e-9));
        assert!(r.iter().all(|v| (*v + 0.25).abs() < 1e-9));
    }

    #[test]
    fn separator_handles_zero_frames_and_overflow() {
        let mut p = StemSeparatorProcessor::new();
        p.prepare(SR, 64);
        let mut l: Vec<f32> = Vec::new();
        let mut r: Vec<f32> = Vec::new();
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(0, 0.0, true));
        assert!(p.separate().is_none());

        // More audio than the 30 s buffer: silently truncated, never panics.
        let big = 4096;
        let blocks = (MAX_CAPTURE_SECONDS as usize * SR as usize / big) + 4;
        for _ in 0..blocks {
            let mut l = vec![0.01f32; big];
            let mut r = vec![0.01f32; big];
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx(big, -1.0, false));
        }
        assert!(p.captured_seconds() <= MAX_CAPTURE_SECONDS + 0.01);
        assert!(p.captured_seconds() > MAX_CAPTURE_SECONDS - 1.0);
    }

    #[test]
    fn separator_every_param_at_min_and_max() {
        let plugin = StemSeparatorPlugin::new();
        let params = plugin.info().params.clone();
        for p in &params {
            for v in [p.min, p.max] {
                let mut proc = plugin.create();
                proc.prepare(SR, 128);
                proc.set_param(p.id, v);
                let got = proc.get_param(p.id);
                assert!(got.is_finite(), "{} at {v} -> {got}", p.name);

                // Run audio through at the extreme setting.
                for _ in 0..4 {
                    let mut l = vec![0.0f32; 128];
                    let mut r = vec![0.0f32; 128];
                    for i in 0..128 {
                        let t = i as f32 / SR;
                        l[i] = 0.4 * (2.0 * PI * 60.0 * t).sin();
                        r[i] = 0.4 * (2.0 * PI * 60.0 * t).sin();
                    }
                    let buf = AudioBuffer {
                        left: &mut l,
                        right: &mut r,
                    };
                    proc.process(buf, &ctx(128, -1.0, false));
                    assert!(l.iter().all(|v| v.is_finite()), "{} produced NaN", p.name);
                }
            }
        }
    }

    #[test]
    fn separator_quality_mapping() {
        assert_eq!(StemSeparatorPlugin::quality_options(0.0).fft_size, 2048);
        assert_eq!(StemSeparatorPlugin::quality_options(1.0).fft_size, 4096);
        assert_eq!(StemSeparatorPlugin::quality_options(2.0).fft_size, 8192);
        // Out-of-range values fall to the nearest step.
        assert_eq!(StemSeparatorPlugin::quality_options(-3.0).fft_size, 2048);
        assert_eq!(StemSeparatorPlugin::quality_options(99.0).fft_size, 8192);
    }

    #[test]
    fn separator_state_roundtrip() {
        let mut a = StemSeparatorProcessor::new();
        a.set_param(sep_param::BASS_CROSSOVER, 250.0);
        a.set_param(sep_param::CENTER_STRENGTH, 0.25);
        a.set_param(sep_param::QUALITY, 2.0);
        a.set_param(sep_param::STEM_COUNT, 0.0);
        let state = a.save_state();

        let mut b = StemSeparatorProcessor::new();
        b.load_state(&state);
        assert_eq!(b.get_param(sep_param::BASS_CROSSOVER), 250.0);
        assert_eq!(b.get_param(sep_param::CENTER_STRENGTH), 0.25);
        assert_eq!(b.get_param(sep_param::QUALITY), 2.0);
        assert_eq!(b.get_param(sep_param::STEM_COUNT), 0.0);

        // Truncated state is ignored rather than panicking.
        b.load_state(&[1, 2]);
        assert_eq!(b.get_param(sep_param::BASS_CROSSOVER), 250.0);
    }

    #[test]
    fn separator_reset_clears_capture() {
        let mut p = StemSeparatorProcessor::new();
        p.prepare(SR, 64);
        drive_separator(&mut p, 2, 64);
        assert!(p.captured_seconds() > 0.0);
        p.reset();
        assert_eq!(p.captured_seconds(), 0.0);
        assert!(p.separate().is_none());
    }

    #[test]
    fn player_plays_loaded_stems() {
        let mut p = StemPlayerProcessor::new();
        p.prepare(SR, 256);

        // Nothing loaded: silence, no panic.
        let mut l = vec![1.0f32; 256];
        let mut r = vec![1.0f32; 256];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(256, 0.0, true));
        assert!(l.iter().all(|v| *v == 0.0));

        let n = 4_800usize;
        let mut sep = Separation::silent(SR as u32, n);
        for i in 0..n {
            sep.stems[Stem::Vocals.index()][i] = 0.5;
            sep.stems[Stem::Bass.index()][i] = 0.25;
        }
        p.load_stems(sep);
        assert!(p.is_loaded());
        assert_eq!(p.frames(), n);
        assert_eq!(p.stem_rate, SR as u32);

        // position 0 beat, 120 bpm -> frame 0.
        let mut l = vec![0.0f32; 64];
        let mut r = vec![0.0f32; 64];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(64, 0.0, true));
        assert!((l[0] - 0.75).abs() < 1e-6, "got {}", l[0]);

        // 1 beat at 120 bpm = 0.5 s = 24000 frames, past the end -> silence.
        let mut l = vec![0.0f32; 64];
        let mut r = vec![0.0f32; 64];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(64, 1.0, true));
        assert!(l.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn player_mute_and_gain() {
        let mut p = StemPlayerProcessor::new();
        p.prepare(SR, 64);
        let n = 1_000usize;
        let mut sep = Separation::silent(SR as u32, n);
        sep.stems[Stem::Drums.index()][0] = 1.0;
        sep.stems[Stem::Other.index()][0] = 0.5;
        p.load_stems(sep);

        let render = |p: &mut StemPlayerProcessor| -> f32 {
            let mut l = vec![0.0f32; 8];
            let mut r = vec![0.0f32; 8];
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx(8, 0.0, true));
            l[0]
        };

        assert!((render(&mut p) - 1.5).abs() < 1e-6);

        p.set_param(player_param::MUTE + Stem::Drums.index() as u32, 1.0);
        assert!(p.is_muted(Stem::Drums));
        assert!((render(&mut p) - 0.5).abs() < 1e-6);

        p.set_param(player_param::GAIN + Stem::Other.index() as u32, 0.5);
        assert!((p.gain(Stem::Other) - 0.5).abs() < 1e-6);
        assert!((render(&mut p) - 0.25).abs() < 1e-6);
    }

    #[test]
    fn player_stopped_transport_is_silent() {
        let mut p = StemPlayerProcessor::new();
        p.prepare(SR, 64);
        let mut sep = Separation::silent(SR as u32, 1_000);
        sep.stems[Stem::Vocals.index()][0] = 1.0;
        p.load_stems(sep);

        for beats in [-1.0f64, 0.0] {
            let mut l = vec![9.0f32; 32];
            let mut r = vec![9.0f32; 32];
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx(32, beats, false));
            assert!(l.iter().all(|v| *v == 0.0), "beats {beats}");
        }
    }

    #[test]
    fn player_every_param_at_min_and_max() {
        let plugin = StemPlayerPlugin::new();
        let params = plugin.info().params.clone();
        for prm in &params {
            for v in [prm.min, prm.max] {
                let mut proc = plugin.create();
                proc.prepare(SR, 128);
                proc.set_param(prm.id, v);
                let got = proc.get_param(prm.id);
                assert!(got.is_finite(), "{} at {v}", prm.name);
                assert!(got >= prm.min - 1e-6 && got <= prm.max + 1e-6);

                let mut l = vec![0.0f32; 128];
                let mut r = vec![0.0f32; 128];
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &ctx(128, 0.0, true));
                assert!(l.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn player_zero_frames_is_safe() {
        let mut p = StemPlayerProcessor::new();
        p.prepare(SR, 64);
        let mut l: Vec<f32> = Vec::new();
        let mut r: Vec<f32> = Vec::new();
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(0, 0.0, true));
        assert!(l.is_empty());
    }

    #[test]
    fn player_state_roundtrip() {
        let mut a = StemPlayerProcessor::new();
        a.set_param(player_param::GAIN + 2, 0.3);
        a.set_param(player_param::MUTE + 1, 1.0);
        let s = a.save_state();

        let mut b = StemPlayerProcessor::new();
        b.load_state(&s);
        assert!((b.gain(Stem::Bass) - 0.3).abs() < 1e-6);
        assert!(b.is_muted(Stem::Drums));

        b.load_state(&[]);
        assert!(b.is_muted(Stem::Drums));
    }

    #[test]
    fn frame_for_beats_is_sane() {
        let mut p = StemPlayerProcessor::new();
        p.prepare(SR, 64);
        assert_eq!(p.frame_for_beats(0.0, 120.0), Some(0));
        assert_eq!(p.frame_for_beats(1.0, 120.0), Some(24_000));
        assert_eq!(p.frame_for_beats(2.0, 120.0), Some(48_000));
        assert_eq!(p.frame_for_beats(1.0, 60.0), Some(48_000));
        assert_eq!(p.frame_for_beats(-1.0, 120.0), None);
        assert_eq!(p.frame_for_beats(f64::NAN, 120.0), None);
        // Bad bpm falls back to 120.
        assert_eq!(p.frame_for_beats(1.0, 0.0), Some(24_000));
        assert_eq!(p.frame_for_beats(1.0, f32::NAN), Some(24_000));
    }

    #[test]
    fn end_to_end_separate_then_play() {
        let mut sep_proc = StemSeparatorProcessor::new();
        sep_proc.prepare(SR, 512);
        drive_separator(&mut sep_proc, 24, 512);
        let sep = sep_proc.separate().expect("separation");

        let mut player = StemPlayerProcessor::new();
        player.prepare(SR, 512);
        player.load_stems(sep);

        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        player.process(buf, &ctx(512, 0.0, true));
        assert!(l.iter().all(|v| v.is_finite()));
        assert!(l.iter().any(|v| v.abs() > 1e-6), "player produced silence");
    }
}
