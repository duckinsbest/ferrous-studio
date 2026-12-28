//! Unit tests for the editor crate.

use std::f32::consts::PI;

use crate::buffer::EditBuffer;
use crate::looper::{LooperProcessor, P_LOOP_LEN};
use crate::pitch::{detect_notes, detect_pitch, snap_to_scale, Scale};
use crate::recorder::{RecorderProcessor, P_ARMED, P_LENGTH, P_THRESHOLD};
use crate::register_all;
use crate::stretch::{pitch_shift, reverse_reverb, time_stretch};
use fs_plugin_api::{AudioBuffer, PluginKind, ProcessContext, Processor, Registry};

const SR: u32 = 48_000;

fn sine(hz: f32, secs: f32, sr: u32) -> Vec<f32> {
    let n = (secs * sr as f32).round() as usize;
    (0..n)
        .map(|i| (2.0 * PI * hz * i as f32 / sr as f32).sin())
        .collect()
}

fn zcr_hz(s: &[f32], sr: u32) -> f32 {
    if s.len() < 8 {
        return 0.0;
    }
    let skip = 64.min(s.len() / 4);
    let body = &s[skip..s.len() - skip];
    if body.len() < 4 {
        return 0.0;
    }
    let mut crossings = 0usize;
    for w in body.windows(2) {
        if (w[0] < 0.0) != (w[1] < 0.0) {
            crossings += 1;
        }
    }
    crossings as f32 * sr as f32 / (2.0 * body.len() as f32)
}

fn ctx(frames: usize) -> ProcessContext {
    ProcessContext {
        sample_rate: SR as f32,
        frames,
        bpm: 120.0,
        position_beats: 0.0,
        playing: true,
    }
}

/* ──────────────────────────── buffer: basics ─────────────────────────── */

#[test]
fn construct_and_measure() {
    let b = EditBuffer::new(44_100);
    assert_eq!(b.sample_rate, 44_100);
    assert_eq!(b.len(), 0);
    assert!(b.is_empty());
    assert_eq!(b.duration_secs(), 0.0);
    assert_eq!(b.channel_count(), 1);

    let b = EditBuffer::from_mono(&[0.0; 441], 44_100);
    assert_eq!(b.len(), 441);
    assert!((b.duration_secs() - 0.01).abs() < 1e-6);
}

#[test]
fn undo_redo_restores_exactly() {
    let mut b = EditBuffer::from_mono(&[0.1, -0.2, 0.3, -0.4], SR);
    let original = b.channels.clone();
    b.amplify(6.0);
    let after = b.channels.clone();
    assert_ne!(original, after);

    assert!(b.undo());
    assert_eq!(b.channels, original);
    assert!(b.redo());
    assert_eq!(b.channels, after);
    assert!(!b.redo());

    assert!(b.undo());
    assert_eq!(b.channels, original);
    assert!(!b.undo());
}

/* ───────────────────────────── buffer: gain ──────────────────────────── */

#[test]
fn normalize_reaches_requested_peak() {
    let mut b = EditBuffer::from_mono(&sine(440.0, 0.05, SR), SR);
    for target in [-6.0f32, -12.0, -1.0, -24.0] {
        b.normalize(target);
        let got = b.peak_db();
        assert!((got - target).abs() < 0.1, "target {target} got {got}");
    }
}

#[test]
fn amplify_scales_by_db() {
    let mut b = EditBuffer::from_mono(&[0.25; 100], SR);
    b.amplify(6.0206);
    assert!((b.channels[0][0] - 0.5).abs() < 1e-3);
    b.amplify(-6.0206);
    assert!((b.channels[0][0] - 0.25).abs() < 1e-3);
}

#[test]
fn normalize_of_silence_is_a_noop() {
    let mut b = EditBuffer::from_mono(&[0.0; 64], SR);
    b.normalize(-3.0);
    assert!(b.channels[0].iter().all(|v| *v == 0.0));
}

/* ───────────────────────────── buffer: fades ─────────────────────────── */

#[test]
fn fades_hit_zero() {
    let mut b = EditBuffer::from_mono(&vec![1.0; 1000], 1000);
    b.fade_in(0.1);
    assert_eq!(b.channels[0][0], 0.0);
    assert!((b.channels[0][99] - 0.99).abs() < 0.02);
    assert!((b.channels[0][500] - 1.0).abs() < 1e-6);

    let mut b = EditBuffer::from_mono(&vec![1.0; 1000], 1000);
    b.fade_out(0.1);
    assert_eq!(b.channels[0][999], 0.0);
    assert!((b.channels[0][900] - 0.99).abs() < 0.02);
    assert!((b.channels[0][500] - 1.0).abs() < 1e-6);
}

#[test]
fn fades_respect_selection() {
    let mut b = EditBuffer::from_mono(&vec![1.0; 1000], 1000);
    b.selection = Some((100, 200));
    b.fade_in(0.01); // 10 frames
    assert_eq!(b.channels[0][100], 0.0);
    assert_eq!(b.channels[0][99], 1.0);
    assert!((b.channels[0][150] - 1.0).abs() < 1e-6);
}

/* ─────────────────────── buffer: destructive edits ───────────────────── */

#[test]
fn reverse_twice_is_identity() {
    let src: Vec<f32> = (0..512).map(|i| (i as f32 * 0.017).sin()).collect();
    let mut b = EditBuffer::from_mono(&src, SR);
    b.reverse();
    assert_ne!(b.channels[0], src);
    assert_eq!(b.channels[0][0], src[511]);
    b.reverse();
    assert_eq!(b.channels[0], src);
}

#[test]
fn silence_zeroes_only_selection() {
    let mut b = EditBuffer::from_mono(&vec![1.0; 100], 1000);
    b.selection = Some((10, 20));
    b.silence();
    assert_eq!(b.channels[0][9], 1.0);
    assert_eq!(b.channels[0][10], 0.0);
    assert_eq!(b.channels[0][19], 0.0);
    assert_eq!(b.channels[0][20], 1.0);
}

#[test]
fn crop_to_selection_truncates() {
    let mut b = EditBuffer::from_mono(&[0.0, 1.0, 2.0, 3.0, 4.0], 1000);
    b.selection = Some((1, 4));
    b.crop_to_selection();
    assert_eq!(b.channels[0], vec![1.0, 2.0, 3.0]);
    assert_eq!(b.selection, None);

    // No selection: unchanged.
    let mut b = EditBuffer::from_mono(&[0.0, 1.0], 1000);
    b.crop_to_selection();
    assert_eq!(b.len(), 2);
}

#[test]
fn insert_silence_grows_every_channel() {
    let mut b = EditBuffer::from_mono(&[1.0, 2.0, 3.0], 1000);
    b.insert_silence(1, 2);
    assert_eq!(b.channels[0], vec![1.0, 0.0, 0.0, 2.0, 3.0]);
    assert_eq!(b.len(), 5);
}

#[test]
fn cut_copy_paste_lengths_and_content() {
    let mut b = EditBuffer::from_mono(&[0.0, 1.0, 2.0, 3.0, 4.0], 1000);
    b.selection = Some((1, 3));

    let copied = b.copy();
    assert_eq!(copied[0], vec![1.0, 2.0]);
    assert_eq!(b.len(), 5);

    let cut = b.cut();
    assert_eq!(cut[0], vec![1.0, 2.0]);
    assert_eq!(b.channels[0], vec![0.0, 3.0, 4.0]);
    assert_eq!(b.len(), 3);

    b.paste(1, &[vec![9.0, 8.0]]);
    assert_eq!(b.channels[0], vec![0.0, 9.0, 8.0, 3.0, 4.0]);
    assert_eq!(b.len(), 5);

    // Empty paste is a no-op.
    b.paste(0, &[]);
    assert_eq!(b.len(), 5);
}

#[test]
fn paste_into_stereo_from_mono_replicates() {
    let mut b = EditBuffer::new(1000);
    b.channels = vec![vec![0.0; 2], vec![0.0; 2]];
    b.paste(1, &[vec![5.0]]);
    assert_eq!(b.channels[0], vec![0.0, 5.0, 0.0]);
    assert_eq!(b.channels[1], vec![0.0, 5.0, 0.0]);
}

#[test]
fn dc_offset_removal_centres_signal() {
    let mut b = EditBuffer::from_mono(&[1.5, 1.5, 1.5, 1.5], 1000);
    b.dc_offset_remove();
    assert!(b.channels[0].iter().all(|v| v.abs() < 1e-6));

    let mut b = EditBuffer::from_mono(&[0.5, 1.5, 0.5, 1.5], 1000);
    b.dc_offset_remove();
    assert!(b.channels[0].iter().all(|v| (v.abs() - 0.5).abs() < 1e-6));
}

#[test]
fn trim_silence_keeps_the_body() {
    let mut b = EditBuffer::from_mono(&[0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0], 1000);
    b.trim_silence(-20.0);
    assert_eq!(b.len(), 2);
    assert_eq!(b.channels[0], vec![1.0, 1.0]);
}

#[test]
fn trim_silence_of_silence_empties() {
    let mut b = EditBuffer::from_mono(&[0.0; 10], 1000);
    b.trim_silence(-20.0);
    assert_eq!(b.len(), 0);
}

#[test]
fn crossfade_loop_shortens_and_blends() {
    let mut b = EditBuffer::from_mono(&vec![1.0; 1000], 1000);
    b.crossfade_loop(0.1);
    assert_eq!(b.len(), 900);
    assert!((b.channels[0][0] - 1.0).abs() < 1e-6);

    let ramp: Vec<f32> = (0..1000).map(|i| i as f32 / 1000.0).collect();
    let tail0 = ramp[900];
    b = EditBuffer::from_mono(&ramp, 1000);
    b.crossfade_loop(0.1);
    assert_eq!(b.len(), 900);
    assert!((b.channels[0][0] - tail0).abs() < 0.01);
}

/* ───────────────────────────── buffer: meters ────────────────────────── */

#[test]
fn meters_report_levels() {
    let b = EditBuffer::from_mono(&[0.5; 100], SR);
    assert!((b.peak_db() + 6.0206).abs() < 0.01);
    assert!((b.rms_db() + 6.0206).abs() < 0.01);

    let b = EditBuffer::from_mono(&[0.0; 100], SR);
    assert!(b.peak_db().is_infinite());
    assert!(b.rms_db().is_infinite());
}

/* ────────────────────────────── buffer: resample ─────────────────────── */

#[test]
fn resample_halves_length_and_keeps_tone() {
    let mut b = EditBuffer::from_mono(&sine(1000.0, 1.0, SR), SR);
    b.resample(24_000);
    assert_eq!(b.sample_rate, 24_000);
    assert_eq!(b.len(), 24_000);
    let hz = detect_pitch(&b.channels[0], 24_000).expect("pitch");
    assert!((hz - 1000.0).abs() < 5.0, "got {hz}");
}

#[test]
fn resample_is_a_noop_at_the_same_rate() {
    let mut b = EditBuffer::from_mono(&sine(440.0, 0.01, SR), SR);
    let before = b.channels.clone();
    b.resample(SR);
    assert_eq!(b.channels, before);
}

/* ──────────────────────────── malformed input ────────────────────────── */

#[test]
fn malformed_input_never_panics() {
    let mut b = EditBuffer::new(0);
    b.normalize(f32::NAN);
    b.amplify(f32::INFINITY);
    b.fade_in(-1.0);
    b.fade_out(f32::NAN);
    b.reverse();
    b.silence();
    b.crop_to_selection();
    b.insert_silence(usize::MAX, 3);
    b.cut();
    b.copy();
    b.paste(usize::MAX, &[vec![1.0]]);
    b.dc_offset_remove();
    b.trim_silence(f32::NAN);
    b.crossfade_loop(f32::NAN);
    let _ = b.peak_db();
    let _ = b.rms_db();
    b.resample(0);
    b.undo();
    b.redo();
    assert!(b.sample_rate >= 1);

    assert!(detect_pitch(&[], SR).is_none());
    assert!(detect_pitch(&[0.0; 4096], SR).is_none());
    assert!(detect_notes(&[], SR, 0).is_empty());
    assert!(time_stretch(&[], SR, 2.0).is_empty());
    assert!(pitch_shift(&[], SR, 12.0).is_empty());
    assert!(reverse_reverb(&[], 0, 1.0).is_empty());
}

/* ──────────────────────────────── pitch ──────────────────────────────── */

#[test]
fn detects_synthetic_sines() {
    for hz in [110.0f32, 440.0, 1000.0] {
        let s = sine(hz, 0.5, SR);
        let got = detect_pitch(&s, SR).expect("pitch");
        assert!((got - hz).abs() < 1.0, "expected {hz} got {got}");
    }
}

#[test]
fn detects_sines_at_other_rates() {
    let s = sine(440.0, 0.5, 44_100);
    let got = detect_pitch(&s, 44_100).expect("pitch");
    assert!((got - 440.0).abs() < 1.0, "got {got}");
}

#[test]
fn segments_notes_with_hop() {
    let s = sine(440.0, 0.5, SR);
    let notes = detect_notes(&s, SR, 1024);
    assert!(!notes.is_empty());
    assert_eq!(notes[0].midi, 69);
    assert!(notes[0].cents.abs() < 10.0);
    assert!(notes[0].end_sample > notes[0].start_sample);
    let total: usize = notes.iter().map(|n| n.end_sample - n.start_sample).sum();
    assert!(total > 0);
    assert!(notes.iter().all(|n| n.hz.is_finite() && n.hz > 0.0));
}

#[test]
fn snap_c_sharp_to_c_in_c_major() {
    let out = snap_to_scale(61, 0.0, 0, Scale::Major);
    assert!((out - 60.0).abs() < 1e-6, "got {out}");

    // A note already in scale stays put.
    let out = snap_to_scale(64, 5.0, 0, Scale::Major);
    assert!((out - 64.0).abs() < 1e-6, "got {out}");

    // Chromatic leaves everything alone.
    let out = snap_to_scale(61, 0.0, 0, Scale::Chromatic);
    assert!((out - 61.0).abs() < 1e-6, "got {out}");
}

#[test]
fn scale_masks_have_the_right_degrees() {
    assert_eq!(Scale::Chromatic.notes().iter().filter(|v| **v).count(), 12);
    assert_eq!(Scale::Major.notes().iter().filter(|v| **v).count(), 7);
    assert_eq!(Scale::Minor.notes().iter().filter(|v| **v).count(), 7);
    assert_eq!(
        Scale::HarmonicMinor.notes().iter().filter(|v| **v).count(),
        7
    );
    assert_eq!(Scale::Pentatonic.notes().iter().filter(|v| **v).count(), 5);
    assert_eq!(Scale::Blues.notes().iter().filter(|v| **v).count(), 6);
    assert_eq!(Scale::Dorian.notes().iter().filter(|v| **v).count(), 7);

    let major = Scale::Major.notes();
    assert!(major[0] && major[2] && major[4] && major[5] && major[7] && major[9] && major[11]);
    assert!(!major[1] && !major[3] && !major[6] && !major[8] && !major[10]);
}

/* ─────────────────────────────── stretch ─────────────────────────────── */

#[test]
fn stretch_by_two_doubles_length_and_keeps_pitch() {
    let s = sine(440.0, 1.0, SR);
    let out = time_stretch(&s, SR, 2.0);
    assert!(
        (out.len() as f32 - 96_000.0).abs() <= 2.0,
        "len {}",
        out.len()
    );
    let hz = zcr_hz(&out, SR);
    assert!((hz - 440.0).abs() < 10.0, "got {hz}");
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(out.iter().any(|v| v.abs() > 0.5));
}

#[test]
fn stretch_by_half_halves_length() {
    let s = sine(440.0, 1.0, SR);
    let out = time_stretch(&s, SR, 0.5);
    assert!(
        (out.len() as f32 - 24_000.0).abs() <= 2.0,
        "len {}",
        out.len()
    );
    let hz = zcr_hz(&out, SR);
    assert!((hz - 440.0).abs() < 10.0, "got {hz}");
}

#[test]
fn pitch_shift_octave_up_doubles_frequency() {
    let s = sine(220.0, 1.0, SR);
    let out = pitch_shift(&s, SR, 12.0);
    assert!(
        (out.len() as f32 - 48_000.0).abs() < 100.0,
        "len {}",
        out.len()
    );
    let hz = detect_pitch(&out, SR).expect("pitch");
    assert!((hz - 440.0).abs() < 5.0, "got {hz}");
    let z = zcr_hz(&out, SR);
    assert!((z - 440.0).abs() < 15.0, "zcr {z}");
}

#[test]
fn pitch_shift_octave_down_halves_frequency() {
    let s = sine(440.0, 1.0, SR);
    let out = pitch_shift(&s, SR, -12.0);
    let hz = detect_pitch(&out, SR).expect("pitch");
    assert!((hz - 220.0).abs() < 5.0, "got {hz}");
}

#[test]
fn reverse_reverb_is_finite_and_matches_length() {
    let s = sine(440.0, 0.2, SR);
    let out = reverse_reverb(&s, SR, 0.3);
    assert_eq!(out.len(), s.len());
    assert!(out.iter().all(|v| v.is_finite()));
    assert!(out.iter().any(|v| v.abs() > 0.1));
}

/* ─────────────────────────────── plugins ─────────────────────────────── */

#[test]
fn registers_exactly_two_utilities() {
    let mut reg = Registry::new();
    assert_eq!(register_all(&mut reg), 2);
    assert_eq!(reg.len(), 2);
    assert!(reg.find("studio.ferrous.recorder").is_some());
    assert!(reg.find("studio.ferrous.looper").is_some());
    assert_eq!(reg.by_kind(PluginKind::Utility).len(), 2);
    assert_eq!(reg.in_category("Utility").len(), 2);
    assert_eq!(register_all(&mut reg), 0);
}

#[test]
fn plugins_process_every_param_extreme() {
    let mut reg = Registry::new();
    register_all(&mut reg);

    for id in ["studio.ferrous.recorder", "studio.ferrous.looper"] {
        let plugin = reg.find(id).expect("registered").clone();
        let params = plugin.info().params.clone();
        assert!(!params.is_empty());
        for p in &params {
            for v in [p.min, p.max] {
                let mut proc = plugin.create();
                proc.prepare(SR as f32, 512);
                for q in &params {
                    proc.set_param(q.id, q.default);
                }
                proc.set_param(p.id, v);

                let mut l = vec![0.0f32; 512];
                let mut r = vec![0.0f32; 512];
                for blk in 0..4 {
                    for i in 0..512 {
                        let t = (blk * 512 + i) as f32 * 0.01;
                        l[i] = t.sin() * 0.5;
                        r[i] = l[i];
                    }
                    let buf = AudioBuffer {
                        left: &mut l,
                        right: &mut r,
                    };
                    proc.process(buf, &ctx(512));
                    assert!(
                        l.iter().all(|x| x.is_finite()),
                        "{id} param {} left NaN",
                        p.id
                    );
                    assert!(
                        r.iter().all(|x| x.is_finite()),
                        "{id} param {} right NaN",
                        p.id
                    );
                }
            }
        }
    }
}

#[test]
fn recorder_captures_a_take() {
    let mut p = RecorderProcessor::new();
    p.prepare(SR as f32, 256);
    p.set_param(P_ARMED, 1.0);
    p.set_param(P_LENGTH, 0.1);
    p.set_param(P_THRESHOLD, -60.0);

    let mut l = vec![0.5f32; 256];
    let mut r = vec![0.5f32; 256];
    for _ in 0..40 {
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(256));
    }

    assert!(!p.is_recording());
    assert!(p.level() > 0.0);
    assert_eq!(p.captured_frames(), 4_800);

    let take = p.take().expect("take");
    assert_eq!(take.len(), 4_800);
    assert_eq!(take.sample_rate, SR);
    assert!(take.channels[0].iter().all(|v| (*v - 0.5).abs() < 1e-6));
    assert!(p.take().is_none());
}

#[test]
fn looper_records_then_plays_and_clears() {
    let mut p = LooperProcessor::new();
    p.prepare(SR as f32, 512);
    p.set_param(P_LOOP_LEN, 0.1);

    assert!(p.loop_state().0);
    assert_eq!(p.loop_frames(), 4_800);

    let mut l = vec![0.25f32; 512];
    let mut r = vec![0.25f32; 512];
    for _ in 0..20 {
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(512));
    }

    let (rec, pos) = p.loop_state();
    assert!(!rec);
    assert!((0.0..=1.0).contains(&pos));
    assert!(l.iter().all(|v| v.is_finite()));

    p.clear_loop();
    assert!(p.loop_state().0);
    assert!((p.loop_state().1).abs() < 1e-6);
}
