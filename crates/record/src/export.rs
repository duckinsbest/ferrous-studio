//! Stem and master export.
//!
//! Everything here renders through [`fs_engine::Engine`], so what you hear is
//! what lands in the file: same voice pools, same mixer, same automation.
//!
//! * [`export`] — master, all stems, or a chosen subset of channels.
//! * [`export_stems_from_separation`] — the four files produced by
//!   [`fs_stems::separator::Separation`].
//!
//! # How a stem is rendered
//!
//! Stems are not a post-mix split. Each channel is rendered **in isolation**:
//! the song is cloned, every channel except the target is muted, and the engine
//! renders the full arrangement from bar one. Insert effects, sends and master
//! processing still apply, so a stem carries its own reverb tail — the same
//! thing every DAW does when you ask for "stems with FX".

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use fs_engine::Engine;
use fs_format::wav::write_wav;
use fs_model::Song;
use fs_stems::separator::{write_stem_wav, Separation, Stem};

/// What [`export`] should write.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ExportScope {
    /// One stereo file containing the whole mix.
    Master,
    /// One file per channel, each rendered in isolation.
    Stems,
    /// One file per listed channel id, each rendered in isolation.
    ///
    /// Ids that are not in the song are skipped; the returned vector only
    /// contains files that were actually written.
    SelectedChannels(Vec<u32>),
}

/// Knobs for [`export`].
#[derive(Debug, Clone, PartialEq)]
pub struct ExportOptions {
    /// Requested output sample rate. When it differs from the engine's rate the
    /// render is resampled linearly before writing. `0` means "use the engine's
    /// rate".
    pub sample_rate: u32,
    /// Output bit depth: 8, 16, 24 or 32. Anything else falls back to 16.
    pub bit_depth: u16,
    /// Peak-normalise to 0 dBFS before writing.
    pub normalize: bool,
    /// Extra seconds rendered after the last bar, so reverb and release tails
    /// are not cut off. Negative values are treated as zero.
    pub tail_secs: f32,
    /// Which files to write.
    pub scope: ExportScope,
}

impl Default for ExportOptions {
    fn default() -> Self {
        Self {
            sample_rate: 0,
            bit_depth: 24,
            normalize: false,
            tail_secs: 1.0,
            scope: ExportScope::Master,
        }
    }
}

impl ExportOptions {
    /// Options for a normalised 24-bit stereo master at the engine's rate.
    pub fn master() -> Self {
        Self::default()
    }

    /// Options for one normalised 24-bit file per channel.
    pub fn stems() -> Self {
        Self {
            scope: ExportScope::Stems,
            ..Self::default()
        }
    }
}

/// Renders `opts.scope` to `out_dir` and returns the files written.
///
/// The engine's song is restored to its original state before returning, so an
/// export never leaves the session muted or rewound.
///
/// # Errors
///
/// Fails when the output directory cannot be created, when a file cannot be
/// written, or when the engine reports a render error.
pub fn export(engine: &mut Engine, out_dir: &Path, opts: &ExportOptions) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("create export directory {out_dir:?}"))?;

    let original = engine.song().clone();
    let base = sanitize_name(&original.name);
    let out_rate = if opts.sample_rate == 0 {
        engine.sample_rate()
    } else {
        opts.sample_rate
    };
    let seconds = render_seconds(&original, opts.tail_secs);
    let engine_rate = engine.sample_rate();

    let mut written = Vec::new();

    match &opts.scope {
        ExportScope::Master => {
            let song = isolated(&original, None);
            engine.set_song(song);
            engine.seek(0.0);
            let audio = engine.render_offline(seconds);
            let audio = finish(audio, engine_rate, out_rate, opts.normalize);
            let path = out_dir.join(format!("{base}.wav"));
            write_file(&path, &audio, 2, out_rate, opts.bit_depth)?;
            written.push(path);
        }
        ExportScope::Stems | ExportScope::SelectedChannels(_) => {
            let ids: Vec<u32> = match &opts.scope {
                ExportScope::Stems => original.channels.iter().map(|c| c.id).collect(),
                ExportScope::SelectedChannels(v) => v.clone(),
                ExportScope::Master => unreachable!("handled above"),
            };
            for id in ids {
                let Some(channel) = original.channel(id) else {
                    continue;
                };
                let song = isolated(&original, Some(id));
                engine.set_song(song);
                engine.seek(0.0);
                let audio = engine.render_offline(seconds);
                let audio = finish(audio, engine_rate, out_rate, opts.normalize);
                let path = out_dir.join(format!("{base}_{}.wav", sanitize_name(&channel.name)));
                write_file(&path, &audio, 2, out_rate, opts.bit_depth)?;
                written.push(path);
            }
        }
    }

    engine.set_song(original);
    Ok(written)
}

/// Writes the four stems of a separation as mono WAVs.
///
/// Order and names are fixed: `drums.wav`, `bass.wav`, `other.wav`,
/// `vocals.wav`. Each file is 16-bit PCM mono at `sample_rate`.
///
/// # Errors
///
/// Fails when the directory cannot be created or a file cannot be written.
pub fn export_stems_from_separation(
    stems: &Separation,
    out_dir: &Path,
    sample_rate: u32,
) -> Result<Vec<PathBuf>> {
    std::fs::create_dir_all(out_dir)
        .with_context(|| format!("create stem directory {out_dir:?}"))?;

    let order = [Stem::Drums, Stem::Bass, Stem::Other, Stem::Vocals];
    let mut written = Vec::with_capacity(order.len());
    for stem in order {
        let path = out_dir.join(format!("{}.wav", stem.label()));
        write_stem_wav(stems.stem(stem), sample_rate.max(1), &path)
            .with_context(|| format!("write stem {path:?}"))?;
        written.push(path);
    }
    Ok(written)
}

/* ─────────────────────────────── helpers ────────────────────────────────── */

/// Copies `song` with the arrangement loop off and only `solo` audible.
///
/// `None` means "everything audible" (the master render).
fn isolated(song: &Song, solo: Option<u32>) -> Song {
    let mut out = song.clone();
    out.loop_enabled = false;
    for c in &mut out.channels {
        c.solo = false;
        c.mute = match solo {
            Some(id) => c.id != id,
            None => false,
        };
    }
    out
}

/// Seconds to render: the arrangement length plus tail.
fn render_seconds(song: &Song, tail_secs: f32) -> f32 {
    let bpm = if song.bpm.is_finite() && song.bpm > 1.0 {
        song.bpm
    } else {
        120.0
    };
    let mut beats = if song.length.is_finite() {
        song.length.max(0.0)
    } else {
        0.0
    };
    if song.loop_enabled && song.loop_end.is_finite() {
        beats = beats.max(song.loop_end);
    }
    for clip in &song.clips {
        if clip.length.is_finite() {
            beats = beats.max(clip.start + clip.length);
        }
    }
    let tail = if tail_secs.is_finite() {
        tail_secs.max(0.0)
    } else {
        0.0
    };
    (beats * 60.0 / bpm + tail).max(0.0)
}

/// Applies optional resampling and normalisation.
fn finish(mut audio: Vec<f32>, from: u32, to: u32, normalize: bool) -> Vec<f32> {
    if from != to && from > 0 && to > 0 {
        audio = resample(&audio, 2, from, to);
    }
    if normalize {
        normalize_peak(&mut audio);
    }
    audio
}

/// Scales `audio` so its loudest sample sits at exactly 0 dBFS.
///
/// The peak is found in a first pass and the gain applied in a second, so the
/// result is not iterative and cannot overshoot. Silent input is left alone.
fn normalize_peak(audio: &mut [f32]) {
    let peak = audio
        .iter()
        .filter(|s| s.is_finite())
        .fold(0.0f32, |a, s| a.max(s.abs()));
    if peak <= 0.0 {
        return;
    }
    let gain = 1.0 / peak;
    for s in audio.iter_mut() {
        if s.is_finite() {
            *s = (*s * gain).clamp(-1.0, 1.0);
        } else {
            *s = 0.0;
        }
    }
}

/// Linear-interpolation resampler for interleaved audio.
fn resample(interleaved: &[f32], channels: usize, from: u32, to: u32) -> Vec<f32> {
    let ch = channels.max(1);
    let in_frames = interleaved.len() / ch;
    if in_frames == 0 || from == 0 {
        return Vec::new();
    }
    let ratio = to as f64 / from as f64;
    let out_frames = ((in_frames as f64) * ratio).round().max(1.0) as usize;
    let mut out = Vec::with_capacity(out_frames * ch);
    for i in 0..out_frames {
        let src = i as f64 / ratio;
        let i0 = (src.floor() as usize).min(in_frames - 1);
        let i1 = (i0 + 1).min(in_frames - 1);
        let frac = (src - i0 as f64) as f32;
        for c in 0..ch {
            let a = interleaved.get(i0 * ch + c).copied().unwrap_or(0.0);
            let b = interleaved.get(i1 * ch + c).copied().unwrap_or(0.0);
            out.push(a + (b - a) * frac);
        }
    }
    out
}

/// Writes interleaved audio as a RIFF/WAVE file.
fn write_file(
    path: &Path,
    interleaved: &[f32],
    channels: u16,
    sample_rate: u32,
    bit_depth: u16,
) -> Result<()> {
    let bytes = write_wav(interleaved, channels, sample_rate.max(1), bit_depth);
    std::fs::write(path, bytes).with_context(|| format!("write {path:?}"))
}

/// Makes a song or channel name safe for a file name.
fn sanitize_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for c in name.chars() {
        if c.is_ascii_alphanumeric() || c == '-' || c == '_' {
            out.push(c.to_ascii_lowercase());
        } else if c.is_whitespace() || c == '/' || c == '\\' || c == ':' {
            if !out.ends_with('_') {
                out.push('_');
            }
        }
    }
    let trimmed = out.trim_matches('_').to_string();
    if trimmed.is_empty() {
        String::from("song")
    } else {
        trimmed
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_format::wav::read_wav;

    fn temp_dir(tag: &str) -> PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "fs-record-{}-{}-{}",
            std::process::id(),
            tag,
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map(|d| d.subsec_nanos())
                .unwrap_or(0)
        ));
        let _ = std::fs::remove_dir_all(&p);
        p
    }

    fn cleanup(dir: &Path) {
        let _ = std::fs::remove_dir_all(dir);
    }

    fn peak_db(bytes: &[u8]) -> f32 {
        let audio = read_wav(bytes).expect("parse");
        let peak = audio
            .frames
            .iter()
            .flat_map(|c| c.iter())
            .fold(0.0f32, |a, s| a.max(s.abs()));
        if peak <= 0.0 {
            f32::NEG_INFINITY
        } else {
            20.0 * peak.log10()
        }
    }

    /// A song where every channel owns its own material.
    ///
    /// `Song::demo()` cannot be used for the stem test: it puts every pattern
    /// note in one pattern whose only step rows belong to drum channels, so
    /// [`fs_engine::note_owner`] resolves every note to the first synth and the
    /// bass channel renders silent when isolated. That is a property of the
    /// demo project, not of the export path.
    fn audible_song() -> Song {
        use fs_model::{
            Channel, ChannelKind, Clip, DrumKind, DrumSettings, Note, OscSettings, Pattern,
            SynthSettings, Waveform,
        };

        let mut song = Song::new_empty();
        song.name = String::from("stemtest");
        song.bpm = 120.0;
        song.length = 4.0;
        song.loop_enabled = false;
        song.channels.clear();
        song.patterns.clear();
        song.clips.clear();

        let lead_id = song.alloc_id();
        let mut lead = Channel::new(
            lead_id,
            "lead",
            ChannelKind::Synth(SynthSettings::default()),
        );
        lead.mixer_track = 0;
        song.channels.push(lead);

        let bass_id = song.alloc_id();
        let mut bass = Channel::new(
            bass_id,
            "bass",
            ChannelKind::Synth(SynthSettings {
                osc: [
                    OscSettings {
                        wave: Waveform::Sine,
                        coarse: -12,
                        level: 0.9,
                        ..Default::default()
                    },
                    OscSettings {
                        wave: Waveform::Sine,
                        coarse: -24,
                        level: 0.5,
                        ..Default::default()
                    },
                ],
                ..Default::default()
            }),
        );
        bass.mixer_track = 1;
        song.channels.push(bass);

        let kick_id = song.alloc_id();
        let mut kick = Channel::new(
            kick_id,
            "kick",
            ChannelKind::Drum(DrumSettings {
                kind: DrumKind::Kick,
                ..Default::default()
            }),
        );
        kick.mixer_track = 2;
        song.channels.push(kick);

        let hat_id = song.alloc_id();
        let mut hat = Channel::new(
            hat_id,
            "hat",
            ChannelKind::Drum(DrumSettings {
                kind: DrumKind::HatClosed,
                gain: 0.6,
                ..Default::default()
            }),
        );
        hat.mixer_track = 3;
        song.channels.push(hat);

        // One pattern per sounding channel, so note ownership is unambiguous.
        for (channel_id, pitch, velocity) in [(lead_id, 72u8, 100u8), (bass_id, 40, 110)] {
            let pattern_id = song.alloc_id();
            let mut pat = Pattern::new(pattern_id, format!("ch {channel_id}"));
            pat.length = 4.0;
            pat.row_mut(channel_id).data[0] = velocity;
            for i in 0..8 {
                pat.notes.push(Note {
                    pitch,
                    start: i as f32 * 0.5,
                    length: 0.45,
                    velocity,
                });
            }
            song.patterns.push(pat);
            let clip_id = song.alloc_id();
            song.clips.push(Clip {
                id: clip_id,
                pattern_id,
                start: 0.0,
                length: 4.0,
                track: 0,
            });
        }

        for channel_id in [kick_id, hat_id] {
            let pattern_id = song.alloc_id();
            let mut pat = Pattern::new(pattern_id, format!("drum {channel_id}"));
            pat.length = 4.0;
            let row = pat.row_mut(channel_id);
            for i in (0..8).step_by(2) {
                row.data[i] = 120;
            }
            song.patterns.push(pat);
            let clip_id = song.alloc_id();
            song.clips.push(Clip {
                id: clip_id,
                pattern_id,
                start: 0.0,
                length: 4.0,
                track: 0,
            });
        }

        song
    }

    #[test]
    fn master_export_writes_parsable_riff() {
        let dir = temp_dir("master");
        let mut engine = Engine::new(Song::demo(), 48_000);
        let opts = ExportOptions {
            tail_secs: 0.0,
            ..ExportOptions::default()
        };
        let files = export(&mut engine, &dir, &opts).expect("export");
        assert_eq!(files.len(), 1, "master must write exactly one file");

        let bytes = std::fs::read(&files[0]).expect("read back");
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let audio = read_wav(&bytes).expect("RIFF header parses back");
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.sample_rate, 48_000);
        assert!(audio.frame_count() > 0);
        assert!(audio.frames.iter().flatten().all(|s| s.is_finite()));
        cleanup(&dir);
    }

    #[test]
    fn stems_export_writes_one_non_silent_file_per_channel() {
        let dir = temp_dir("stems");
        let song = audible_song();
        let channel_count = song.channels.len();
        let mut engine = Engine::new(song, 48_000);

        let opts = ExportOptions {
            tail_secs: 0.0,
            scope: ExportScope::Stems,
            ..ExportOptions::default()
        };
        let files = export(&mut engine, &dir, &opts).expect("export");
        assert_eq!(
            files.len(),
            channel_count,
            "expected one file per channel, got {files:?}"
        );

        for path in &files {
            let bytes = std::fs::read(path).expect("read back");
            let audio = read_wav(&bytes).expect("parse");
            let peak = audio
                .frames
                .iter()
                .flat_map(|c| c.iter())
                .fold(0.0f32, |a, s| a.max(s.abs()));
            assert!(peak > 1e-4, "{path:?} is silent (peak {peak})");
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            assert!(name.starts_with("stemtest_"), "unexpected name {name}");
            assert!(name.ends_with(".wav"), "unexpected name {name}");
        }
        cleanup(&dir);
    }

    #[test]
    fn selected_channels_export_only_the_listed_ones() {
        let dir = temp_dir("selected");
        let song = Song::demo();
        let ids: Vec<u32> = song.channels.iter().take(2).map(|c| c.id).collect();
        let mut engine = Engine::new(song, 48_000);
        let opts = ExportOptions {
            tail_secs: 0.0,
            scope: ExportScope::SelectedChannels(ids.clone()),
            ..ExportOptions::default()
        };
        let files = export(&mut engine, &dir, &opts).expect("export");
        assert_eq!(files.len(), ids.len());
        cleanup(&dir);
    }

    #[test]
    fn normalisation_reaches_zero_dbfs() {
        let dir = temp_dir("normalize");
        let mut engine = Engine::new(Song::demo(), 48_000);
        let opts = ExportOptions {
            tail_secs: 0.0,
            normalize: true,
            bit_depth: 16,
            ..ExportOptions::default()
        };
        let files = export(&mut engine, &dir, &opts).expect("export");
        let bytes = std::fs::read(&files[0]).expect("read back");
        let db = peak_db(&bytes);
        assert!(
            db.abs() <= 0.1,
            "normalised peak is {db:.3} dBFS, expected 0 ±0.1"
        );
        cleanup(&dir);
    }

    #[test]
    fn export_restores_the_song() {
        let dir = temp_dir("restore");
        let mut engine = Engine::new(Song::demo(), 48_000);
        let before = engine.song().clone();
        let opts = ExportOptions {
            tail_secs: 0.0,
            scope: ExportScope::Stems,
            ..ExportOptions::default()
        };
        let _ = export(&mut engine, &dir, &opts).expect("export");
        assert_eq!(engine.song(), &before, "export mutated the session");
        cleanup(&dir);
    }

    #[test]
    fn export_resamples_when_asked() {
        let dir = temp_dir("resample");
        let mut engine = Engine::new(Song::demo(), 48_000);
        let opts = ExportOptions {
            tail_secs: 0.0,
            sample_rate: 44_100,
            ..ExportOptions::default()
        };
        let files = export(&mut engine, &dir, &opts).expect("export");
        let bytes = std::fs::read(&files[0]).expect("read back");
        let audio = read_wav(&bytes).expect("parse");
        assert_eq!(audio.sample_rate, 44_100);
        cleanup(&dir);
    }

    #[test]
    fn separation_export_writes_four_named_files() {
        let dir = temp_dir("sep");
        let n = 4_800usize;
        let sr = 48_000u32;
        let mut left = vec![0.0f32; n];
        for (i, s) in left.iter_mut().enumerate() {
            let t = i as f32 / sr as f32;
            *s = 0.3 * (std::f32::consts::TAU * 220.0 * t).sin();
        }
        let right = left.clone();
        let sep = fs_stems::separator::separate_stereo(
            &left,
            &right,
            sr,
            &fs_stems::separator::SeparationOptions::fast(),
        );

        let files = export_stems_from_separation(&sep, &dir, sr).expect("write stems");
        assert_eq!(files.len(), 4);
        let names: Vec<String> = files
            .iter()
            .map(|p| p.file_name().unwrap().to_string_lossy().to_string())
            .collect();
        assert_eq!(
            names,
            vec!["drums.wav", "bass.wav", "other.wav", "vocals.wav"]
        );
        for path in &files {
            let bytes = std::fs::read(path).expect("read back");
            let audio = read_wav(&bytes).expect("parse");
            assert_eq!(audio.channels, 1);
            assert_eq!(audio.sample_rate, sr);
        }
        cleanup(&dir);
    }

    #[test]
    fn normalize_peak_is_exact() {
        let mut audio = vec![0.1f32, -0.25, 0.05, 0.0];
        normalize_peak(&mut audio);
        assert!((audio[1] - (-1.0)).abs() < 1e-6);
        assert!((audio[0] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn normalize_silence_is_a_noop() {
        let mut audio = vec![0.0f32; 8];
        normalize_peak(&mut audio);
        assert!(audio.iter().all(|s| *s == 0.0));
    }

    #[test]
    fn sanitize_strips_path_separators() {
        assert_eq!(sanitize_name("My Song"), "my_song");
        assert_eq!(sanitize_name("a/b:c"), "a_b_c");
        assert_eq!(sanitize_name(""), "song");
        assert_eq!(sanitize_name("   "), "song");
        assert_eq!(sanitize_name("bass-2"), "bass-2");
    }

    #[test]
    fn resample_preserves_length_ratio() {
        let n = 100usize;
        let src: Vec<f32> = (0..n * 2).map(|i| (i % 7) as f32 / 7.0).collect();
        let out = resample(&src, 2, 48_000, 24_000);
        assert_eq!(out.len() / 2, n / 2);
        let out = resample(&src, 2, 24_000, 48_000);
        assert_eq!(out.len() / 2, n * 2);
    }

    #[test]
    fn render_seconds_covers_clips_and_tail() {
        let mut song = Song::new_empty();
        song.bpm = 120.0;
        song.length = 4.0;
        song.loop_enabled = false;
        song.clips.clear();
        song.clips.push(fs_model::Clip {
            id: 1,
            pattern_id: 1,
            start: 0.0,
            length: 8.0,
            track: 0,
        });
        // 8 beats at 120 BPM = 4 s, plus 0.5 s tail.
        let secs = render_seconds(&song, 0.5);
        assert!((secs - 4.5).abs() < 1e-4, "got {secs}");
    }
}
