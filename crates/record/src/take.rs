//! Turning a recording into project data.
//!
//! * [`audio_to_clip`] — a recorded take becomes a sampler channel plus one
//!   arrangement clip, so it can be played, looped and exported like any other
//!   channel.
//! * [`detect_tempo`] — onset envelope + autocorrelation, over 60..200 BPM.
//! * [`snap_take`] — trims leading silence and lands the first onset on a grid
//!   line.
//!
//! Everything here is pure data: no device, no engine, no I/O.

use fs_format::wav::Audio;
use fs_model::{
    Channel, ChannelKind, Clip, Note, Pattern, SamplerSettings, Song, MAX_MIXER_TRACKS,
};

/// Envelope frame rate used by [`detect_tempo`], in frames per second.
///
/// 200 Hz gives a 5 ms frame, which is fine enough that parabolic refinement
/// resolves tempo to well under a BPM at 120 BPM. Coarser frames (10 ms) would
/// put the integer-lag grid ~2.6 BPM apart at 120 BPM, which is outside the
/// tolerance the detector is expected to hold.
pub const ENVELOPE_RATE_HZ: u32 = 200;

/// Lowest tempo [`detect_tempo`] will report.
pub const MIN_BPM: f32 = 60.0;

/// Highest tempo [`detect_tempo`] will report.
pub const MAX_BPM: f32 = 200.0;

/// Root note a converted take plays back at, matching
/// [`SamplerSettings::default`].
pub const TAKE_ROOT_NOTE: u8 = 60;

/// Palette used to colour successive take channels.
const TAKE_COLORS: [[u8; 3]; 6] = [
    [212, 170, 116],
    [156, 178, 148],
    [198, 132, 118],
    [136, 158, 196],
    [186, 158, 196],
    [196, 190, 138],
];

/* ────────────────────────────── recording → clip ─────────────────────────── */

/// Adds `audio` to `song` as a sampler channel with one arrangement clip.
///
/// The take is stored as a [`ChannelKind::Sampler`] channel named
/// `channel_name`, playing from its own start at unity rate. The channel gets a
/// pattern holding a single full-length note, and one [`Clip`] on track 0 that
/// spans exactly the audio's duration converted to beats at the song's tempo.
///
/// Returns the new channel's id. Both the channel and the clip are appended to
/// the end of their vectors; ids come from [`Song::alloc_id`] so they never
/// collide with existing data.
///
/// A zero-length take still produces a channel and a clip; the clip length is
/// clamped to a 16th note so the arrangement stays sane.
pub fn audio_to_clip(audio: &Audio, song: &mut Song, channel_name: &str) -> u32 {
    let bpm = sanitized_bpm(song.bpm);
    let dur_secs = audio.duration_secs().max(0.0);
    let beats = (dur_secs * bpm / 60.0).max(0.25);

    let channel_id = song.alloc_id();
    let pattern_id = song.alloc_id();
    let clip_id = song.alloc_id();

    let mut channel = Channel::new(
        channel_id,
        channel_name,
        ChannelKind::Sampler(SamplerSettings {
            path: None,
            root_note: TAKE_ROOT_NOTE,
            amp_env: fs_model::Envelope::perc(),
            gain: 0.9,
            start: 0.0,
            end: 1.0,
            reverse: false,
        }),
    );
    channel.volume = 0.8;
    channel.pan = 0.0;
    channel.mixer_track = song.channels.len() % MAX_MIXER_TRACKS;
    channel.color = TAKE_COLORS[song.channels.len() % TAKE_COLORS.len()];
    song.channels.push(channel);

    let mut pattern = Pattern::new(pattern_id, format!("{channel_name} take"));
    pattern.length = beats;
    pattern.notes.push(Note {
        pitch: TAKE_ROOT_NOTE,
        start: 0.0,
        length: beats,
        velocity: 100,
    });
    // A step row is deliberately *not* added: the note above already triggers
    // the sampler, and a row would fire it a second time.
    song.patterns.push(pattern);

    song.clips.push(Clip {
        id: clip_id,
        pattern_id,
        start: 0.0,
        length: beats,
        track: 0,
    });

    channel_id
}

/* ──────────────────────────────── tempo ─────────────────────────────────── */

/// Estimates the tempo of `audio` in BPM, constrained to [`MIN_BPM`]..[`MAX_BPM`].
///
/// # Method
///
/// 1. Collapse to mono and build an onset envelope at
///    [`ENVELOPE_RATE_HZ`]: per-frame RMS, rectified first difference, peak
///    normalised. Transients become spikes, sustains flatten out.
/// 2. Autocorrelate the envelope (overlap-normalised, so lag bias does not
///    decide the answer) over lags spanning 60..200 BPM.
/// 3. Score each candidate lag with a four-term comb — `r(τ) + ½r(2τ) + ¼r(3τ)
///    + ⅛r(4τ)` — so a lag that is consistent with its own multiples beats one
///    that is only locally strong. The decaying weights make the shortest
///    consistent period win, which is the beat a listener taps.
/// 4. Refine the winning lag by sampling the comb at fractional lags with
///    linear interpolation, so the answer is not quantised to the frame grid.
///
/// # Octave ambiguity
///
/// A click train at 120 BPM is also a click train at 60 BPM with silent
/// off-beats. When two candidates score within 2 % of each other the *faster*
/// one wins, because that is the tactus a listener hears. Material that is
/// genuinely at 60 BPM can therefore be reported as 120; that is a property of
/// autocorrelation tempo tracking, not a bug, and it is why the result is
/// clamped to a single octave.
///
/// Returns `0.0` when the input is silent, shorter than one frame, or has no
/// usable onsets.
pub fn detect_tempo(audio: &Audio) -> f32 {
    let mono = audio.mono();
    let env = onset_envelope(&mono, audio.sample_rate);
    if env.len() < 8 {
        return 0.0;
    }
    let rate = envelope_rate(audio.sample_rate);

    let lag_min = ((rate * 60.0 / MAX_BPM).floor() as usize).max(2);
    let lag_max = ((rate * 60.0 / MIN_BPM).ceil() as usize).min(env.len().saturating_sub(2));
    if lag_max <= lag_min {
        return 0.0;
    }

    let mut best_lag = lag_min;
    let mut best_score = f32::MIN;
    let mut scores = Vec::with_capacity(lag_max - lag_min + 1);
    for lag in lag_min..=lag_max {
        let s = comb_score(&env, lag as f32);
        scores.push(s);
        if s > best_score {
            best_score = s;
            best_lag = lag;
        }
    }
    if !(best_score > 0.0) {
        return 0.0;
    }

    // Prefer the fastest candidate that is statistically as good as the best:
    // resolves the 60 / 120 / 240 octave tie in favour of the tactus.
    let threshold = best_score * 0.98;
    let mut chosen = best_lag;
    for (i, s) in scores.iter().enumerate() {
        if *s >= threshold {
            chosen = lag_min + i;
            break;
        }
    }

    // Fractional refinement around the chosen lag.
    let mut refined = chosen as f32;
    let mut refined_score = comb_score(&env, refined);
    let mut l = (chosen as f32 - 1.0).max(2.0);
    let end = chosen as f32 + 1.0;
    while l <= end {
        let s = comb_score(&env, l);
        if s > refined_score {
            refined_score = s;
            refined = l;
        }
        l += 0.02;
    }

    let bpm = 60.0 * rate / refined.max(1.0);
    if !bpm.is_finite() {
        return 0.0;
    }
    bpm.clamp(MIN_BPM, MAX_BPM)
}

/// Builds the normalised onset envelope.
fn onset_envelope(mono: &[f32], sample_rate: u32) -> Vec<f32> {
    let sr = sample_rate.max(1) as usize;
    let hop = (sr / ENVELOPE_RATE_HZ as usize).max(1);
    let win = (hop * 2).max(2);
    let frames = mono.len() / hop;
    if frames == 0 {
        return Vec::new();
    }
    let mut env = Vec::with_capacity(frames);
    let mut prev = 0.0f32;
    for i in 0..frames {
        let s = i * hop;
        let e = (s + win).min(mono.len());
        if e <= s {
            env.push(0.0);
            continue;
        }
        let mut sum = 0.0f64;
        for x in &mono[s..e] {
            sum += (*x as f64) * (*x as f64);
        }
        let rms = (sum / (e - s) as f64).sqrt() as f32;
        let flux = (rms - prev).max(0.0);
        prev = rms;
        env.push(flux);
    }
    let peak = env.iter().fold(0.0f32, |a, v| a.max(*v));
    if peak > 0.0 {
        for v in &mut env {
            *v /= peak;
        }
    }
    env
}

/// Envelope frames per second for a given audio rate.
fn envelope_rate(sample_rate: u32) -> f32 {
    let sr = sample_rate.max(1) as usize;
    let hop = (sr / ENVELOPE_RATE_HZ as usize).max(1);
    sr as f32 / hop as f32
}

/// Overlap-normalised autocorrelation at a fractional lag.
fn autocorr(env: &[f32], lag: f32) -> f32 {
    if lag < 1.0 {
        return 0.0;
    }
    let lo = lag.floor() as usize;
    let frac = lag - lo as f32;
    let a = autocorr_int(env, lo);
    if frac <= 1e-4 {
        return a;
    }
    let b = autocorr_int(env, lo + 1);
    a * (1.0 - frac) + b * frac
}

/// Overlap-normalised autocorrelation at an integer lag.
fn autocorr_int(env: &[f32], lag: usize) -> f32 {
    if lag == 0 || lag >= env.len() {
        return 0.0;
    }
    let n = env.len() - lag;
    let mut num = 0.0f64;
    let mut e0 = 0.0f64;
    let mut e1 = 0.0f64;
    for i in 0..n {
        let a = env[i] as f64;
        let b = env[i + lag] as f64;
        num += a * b;
        e0 += a * a;
        e1 += b * b;
    }
    let den = (e0 * e1).sqrt();
    if den <= 1e-12 {
        0.0
    } else {
        (num / den) as f32
    }
}

/// Four-term comb score for a candidate lag, weighted `1, ½, ¼, ⅛`.
fn comb_score(env: &[f32], lag: f32) -> f32 {
    let weights = [1.0f32, 0.5, 0.25, 0.125];
    let mut sum = 0.0f32;
    let mut norm = 0.0f32;
    for (k, w) in weights.iter().enumerate() {
        let l = lag * (k + 1) as f32;
        if l as usize >= env.len() {
            break;
        }
        sum += w * autocorr(env, l);
        norm += w;
    }
    if norm <= 0.0 {
        0.0
    } else {
        sum / norm
    }
}

/* ──────────────────────────────── snapping ──────────────────────────────── */

/// Trims leading silence and lands the first onset on a grid line.
///
/// `grid_secs` is the grid spacing in seconds — `60.0 / bpm / 4.0` for a 16th
/// note at `bpm`. The take is shifted by whole samples so that its first onset
/// sits exactly on the last grid line at or before it. Silence before that line
/// is discarded; silence is never *added*, so the take can only get shorter.
///
/// The shift is identical on every channel, so the stereo image is untouched.
/// When the audio is silent, shorter than one sample, or `grid_secs` is zero,
/// non-finite or negative, the take is left exactly as it was.
///
/// Onset detection is a sample-exact threshold scan at 2 % of the take's peak,
/// run against the per-frame peak across all channels so out-of-phase stereo is
/// still detected. For impulsive material the aligned onset is accurate to the
/// sample.
pub fn snap_take(audio: &mut Audio, grid_secs: f32) {
    if !(grid_secs > 0.0) || !grid_secs.is_finite() {
        return;
    }
    let sr = audio.sample_rate.max(1) as f32;
    let grid = (grid_secs * sr).round() as usize;
    if grid == 0 {
        return;
    }
    let onset = match first_onset_multi(audio) {
        Some(o) => o,
        None => return,
    };
    let target = (onset / grid) * grid;
    if target == onset {
        return;
    }
    let shift = onset - target;

    for buf in audio.frames.iter_mut() {
        if shift >= buf.len() {
            buf.clear();
            continue;
        }
        buf.drain(0..shift);
    }
}

/// Index of the first sample that crosses the onset threshold.
///
/// Test helper for single-channel fixtures; the shipping path uses
/// [`first_onset_multi`], which cannot be fooled by out-of-phase stereo.
#[cfg(test)]
fn first_onset(mono: &[f32]) -> Option<usize> {
    let peak = mono.iter().fold(0.0f32, |a, s| a.max(s.abs()));
    if !(peak > 0.0) {
        return None;
    }
    let threshold = (peak * 0.02).max(1e-6);
    mono.iter().position(|s| s.abs() >= threshold)
}

/// Index of the first frame where **any** channel crosses the onset threshold.
///
/// Uses the per-frame peak across channels rather than the mono sum, so
/// out-of-phase stereo (which cancels in a mono mixdown) is still detected.
fn first_onset_multi(audio: &Audio) -> Option<usize> {
    let n = audio.frame_count();
    if n == 0 {
        return None;
    }
    let peak = audio
        .frames
        .iter()
        .flat_map(|b| b.iter())
        .fold(
            0.0f32,
            |a, s| {
                if s.is_finite() {
                    a.max(s.abs())
                } else {
                    a
                }
            },
        );
    if !(peak > 0.0) {
        return None;
    }
    let threshold = (peak * 0.02).max(1e-6);
    for i in 0..n {
        let mut frame_peak = 0.0f32;
        for buf in &audio.frames {
            if let Some(s) = buf.get(i) {
                if s.is_finite() {
                    frame_peak = frame_peak.max(s.abs());
                }
            }
        }
        if frame_peak >= threshold {
            return Some(i);
        }
    }
    None
}

/// Song tempo with the model's degenerate values replaced by 120 BPM.
fn sanitized_bpm(bpm: f32) -> f32 {
    if bpm.is_finite() && bpm > 1.0 {
        bpm
    } else {
        120.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SR: u32 = 48_000;

    /// A click track: 2 ms of decaying 1 kHz tone every `interval` seconds.
    fn click_track(bpm: f32, secs: f32) -> Audio {
        let n = (SR as f32 * secs) as usize;
        let mut buf = vec![0.0f32; n];
        let interval = 60.0 / bpm;
        let click_len = (SR as f32 * 0.002) as usize;
        let mut t = 0.0f32;
        while t < secs {
            let start = (t * SR as f32) as usize;
            for i in 0..click_len {
                let idx = start + i;
                if idx >= n {
                    break;
                }
                let env = (-(i as f32) / (click_len as f32 * 0.25)).exp();
                let phase = std::f32::consts::TAU * 1000.0 * (i as f32 / SR as f32);
                buf[idx] += 0.8 * env * phase.sin();
            }
            t += interval;
        }
        Audio {
            sample_rate: SR,
            channels: 1,
            frames: vec![buf],
        }
    }

    fn rms(a: &[f32]) -> f32 {
        if a.is_empty() {
            return 0.0;
        }
        (a.iter().map(|v| (*v as f64) * (*v as f64)).sum::<f64>() / a.len() as f64).sqrt() as f32
    }

    #[test]
    fn detects_120_bpm() {
        let audio = click_track(120.0, 6.0);
        let bpm = detect_tempo(&audio);
        assert!((bpm - 120.0).abs() <= 2.0, "expected 120 ±2 BPM, got {bpm}");
    }

    #[test]
    fn detects_90_bpm() {
        let audio = click_track(90.0, 6.0);
        let bpm = detect_tempo(&audio);
        assert!((bpm - 90.0).abs() <= 2.0, "expected 90 ±2 BPM, got {bpm}");
    }

    #[test]
    fn detects_140_bpm() {
        let audio = click_track(140.0, 6.0);
        let bpm = detect_tempo(&audio);
        assert!((bpm - 140.0).abs() <= 2.0, "expected 140 ±2 BPM, got {bpm}");
    }

    #[test]
    fn silence_has_no_tempo() {
        let audio = Audio {
            sample_rate: SR,
            channels: 1,
            frames: vec![vec![0.0; SR as usize]],
        };
        assert_eq!(detect_tempo(&audio), 0.0);
    }

    #[test]
    fn audio_to_clip_adds_one_channel_and_one_clip() {
        let audio = click_track(120.0, 2.0);
        let mut song = Song::demo();
        let channels_before = song.channels.len();
        let clips_before = song.clips.len();

        let id = audio_to_clip(&audio, &mut song, "vox take");

        assert_eq!(song.channels.len(), channels_before + 1);
        assert_eq!(song.clips.len(), clips_before + 1);

        let channel = song.channel(id).expect("channel exists");
        assert_eq!(channel.name, "vox take");
        assert!(matches!(channel.kind, ChannelKind::Sampler(_)));

        let clip = song.clips.last().expect("clip exists");
        let expected = audio.duration_secs() * song.bpm / 60.0;
        assert!(
            (clip.length - expected).abs() < 1e-3,
            "clip length {} does not match audio duration {} beats",
            clip.length,
            expected
        );
        assert!(song.pattern(clip.pattern_id).is_some());
    }

    #[test]
    fn audio_to_clip_keeps_ids_unique() {
        let audio = click_track(120.0, 0.5);
        let mut song = Song::demo();
        let a = audio_to_clip(&audio, &mut song, "a");
        let b = audio_to_clip(&audio, &mut song, "b");
        assert_ne!(a, b);
        assert_eq!(song.channels.iter().filter(|c| c.id == a).count(), 1);
        assert_eq!(song.channels.iter().filter(|c| c.id == b).count(), 1);
    }

    #[test]
    fn snap_take_moves_first_onset_onto_grid() {
        // 137 ms of silence then a click; a 0.5 s grid means the onset should
        // land on 0.0.
        let mut audio = click_track(120.0, 1.0);
        let lead = (SR as f32 * 0.137) as usize;
        let mut padded = vec![0.0f32; lead];
        padded.extend_from_slice(&audio.frames[0]);
        audio.frames[0] = padded;

        let grid = 0.5f32;
        snap_take(&mut audio, grid);

        let onset = first_onset(&audio.frames[0]).expect("onset still present");
        let onset_secs = onset as f32 / SR as f32;
        let grid_pos = (onset_secs / grid).round() * grid;
        assert!(
            (onset_secs - grid_pos).abs() <= 0.001,
            "onset at {onset_secs}s is not on the {grid}s grid"
        );
        assert_eq!(onset, 0, "leading silence should have been trimmed");
    }

    #[test]
    fn snap_take_lands_on_the_previous_grid_line() {
        // Onset at 0.62 s with a 0.5 s grid -> nearest grid line at or before is
        // 0.5 s, so 0.12 s of silence is trimmed and the onset sits on 0.5 s.
        let mut audio = click_track(120.0, 2.0);
        let lead = (SR as f32 * 0.62) as usize;
        let mut padded = vec![0.0f32; lead];
        padded.extend_from_slice(&audio.frames[0]);
        audio.frames[0] = padded;

        let grid = 0.5f32;
        snap_take(&mut audio, grid);

        let onset = first_onset(&audio.frames[0]).expect("onset present");
        let onset_secs = onset as f32 / SR as f32;
        assert!(
            (onset_secs - grid).abs() <= 0.001,
            "expected onset at {grid}s, got {onset_secs}s"
        );
    }

    #[test]
    fn snap_take_is_channel_locked() {
        let mut audio = Audio {
            sample_rate: SR,
            channels: 2,
            frames: vec![vec![0.0; 1000], vec![0.0; 1000]],
        };
        audio.frames[0][600] = 0.9;
        audio.frames[1][600] = -0.9;
        let grid = 0.01f32; // 480 samples at 48 kHz
        snap_take(&mut audio, grid);
        assert_eq!(audio.frames[0].len(), audio.frames[1].len());
        let l = first_onset(&audio.frames[0]).unwrap();
        let r = first_onset(&audio.frames[1]).unwrap();
        assert_eq!(l, r, "channels drifted apart");
        let grid_samples = (grid * SR as f32) as usize;
        assert_eq!(l, grid_samples, "onset did not land on the grid line");
    }

    #[test]
    fn snap_take_ignores_degenerate_grid() {
        let mut audio = click_track(120.0, 0.5);
        let before = audio.frames[0].len();
        for bad in [0.0f32, -1.0, f32::NAN, f32::INFINITY] {
            snap_take(&mut audio, bad);
        }
        assert_eq!(audio.frames[0].len(), before);
    }

    #[test]
    fn snap_take_on_silence_is_a_noop() {
        let mut audio = Audio {
            sample_rate: SR,
            channels: 1,
            frames: vec![vec![0.0; 100]],
        };
        snap_take(&mut audio, 0.1);
        assert_eq!(audio.frames[0].len(), 100);
    }

    #[test]
    fn click_track_is_audible() {
        // Guards the fixtures the tempo tests rely on.
        let a = click_track(120.0, 1.0);
        assert!(rms(&a.frames[0]) > 1e-3);
    }
}
