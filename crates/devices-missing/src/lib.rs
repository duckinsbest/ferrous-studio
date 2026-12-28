//! Ferrous Studio — missing device pack.
//!
//! Eight instruments that were absent from the other device crates:
//!
//! | id | name | category | character |
//! |---|---|---|---|
//! | `studio.ferrous.boobass` | BooBass | Synth | monophonic Karplus-Strong bass guitar |
//! | `studio.ferrous.flkeys` | FL Keys | Synth | piano with three string partials and a hammer |
//! | `studio.ferrous.flex` | FLEX | Synth | 32 procedural wavetable presets |
//! | `studio.ferrous.soundfont` | SoundFont Player | Sampler | full SF2 parser and player |
//! | `studio.ferrous.speech` | Speech Synthesizer | Synth | formant speech from typed text |
//! | `studio.ferrous.kepler` | Kepler | Synth | dual-VCO analog with unison and ladder filter |
//! | `studio.ferrous.kepler_exo` | Kepler Exo | Synth | expanded Kepler with mod matrix and phaser |
//! | `studio.ferrous.directwave` | DirectWave | Sampler | multi-layer, multi-zone WAV sampler |
//!
//! ## Note input
//!
//! [`fs_plugin_api::Processor`] carries no event queue, so every instrument
//! exposes the same three doors:
//!
//! 1. an inherent `note_on` / `note_off` on the concrete processor type,
//! 2. parameter id `100` (trigger; value = `note + velocity * 0.001`),
//! 3. parameter id `101` (all notes off).
//!
//! A host that keeps a factory table can hold the concrete type and call the
//! inherent methods; a host that only speaks the trait uses 100 and 101.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod boobass;
mod common;
mod directwave;
mod flex;
mod flkeys;
mod kepler;
mod kepler_exo;
mod soundfont;
mod speech;

pub use boobass::{BooBassPlugin, BooBassProcessor};
pub use directwave::{DirectWavePlugin, DirectWaveProcessor};
pub use flex::{FlexPlugin, FlexProcessor};
pub use flkeys::{FlKeysPlugin, FlKeysProcessor};
pub use kepler::{KeplerPlugin, KeplerProcessor};
pub use kepler_exo::{KeplerExoPlugin, KeplerExoProcessor};
pub use soundfont::{SoundFontPlugin, SoundFontProcessor};
pub use speech::{SpeechPlugin, SpeechProcessor};

use fs_plugin_api::{Plugin, Registry};
use std::sync::Arc;

// The model crate is part of the device contract even though the DSP path does
// not read project data directly.
use fs_model as _;

/// Registers every device in this crate.
///
/// Returns the number of plugins actually added (eight on a fresh registry,
/// zero when the same ids are already present).
pub fn register_all(registry: &mut Registry) -> usize {
    let plugins: [Arc<dyn Plugin>; 8] = [
        Arc::new(BooBassPlugin::new()),
        Arc::new(FlKeysPlugin::new()),
        Arc::new(FlexPlugin::new()),
        Arc::new(SoundFontPlugin::new()),
        Arc::new(SpeechPlugin::new()),
        Arc::new(KeplerPlugin::new()),
        Arc::new(KeplerExoPlugin::new()),
        Arc::new(DirectWavePlugin::new()),
    ];
    let mut added = 0;
    for p in plugins {
        if registry.register(p) {
            added += 1;
        }
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, PluginInfo, ProcessContext, Processor, Registry};

    const SR: f32 = 48_000.0;

    const IDS: [&str; 8] = [
        "studio.ferrous.boobass",
        "studio.ferrous.flkeys",
        "studio.ferrous.flex",
        "studio.ferrous.soundfont",
        "studio.ferrous.speech",
        "studio.ferrous.kepler",
        "studio.ferrous.kepler_exo",
        "studio.ferrous.directwave",
    ];

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn render(p: &mut dyn Processor, frames: usize) -> Vec<f32> {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let c = ctx(frames);
        {
            let b = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(b, &c);
        }
        l.extend_from_slice(&r);
        l
    }

    fn setup(plugin: &dyn Plugin) -> Box<dyn Processor> {
        let mut p = plugin.create();
        p.prepare(SR, 512);
        p
    }

    fn trigger(p: &mut dyn Processor, note: u8, vel: u8) {
        p.set_param(100, note as f32 + vel as f32 * 0.001);
    }

    fn registry() -> Registry {
        let mut r = Registry::new();
        assert_eq!(
            register_all(&mut r),
            8,
            "register_all must add eight plugins"
        );
        r
    }

    fn plugin_by_id(id: &str) -> Arc<dyn Plugin> {
        registry()
            .find(id)
            .unwrap_or_else(|| panic!("missing plugin {id}"))
            .clone()
    }

    fn assert_finite(samples: &[f32], what: &str) {
        for (i, s) in samples.iter().enumerate() {
            assert!(s.is_finite(), "{what}: non-finite sample {s} at {i}");
        }
    }

    fn check_metadata(id: &str, category: &str) {
        let plugin = plugin_by_id(id);
        let info: &PluginInfo = plugin.info();
        assert_eq!(info.id, id);
        assert_eq!(info.kind, fs_plugin_api::PluginKind::Instrument);
        assert_eq!(info.category, category);
        assert!(info.inputs.is_empty());
        assert_eq!(info.outputs.len(), 1);
        let mut seen = std::collections::HashSet::new();
        for p in &info.params {
            assert!(seen.insert(p.id), "{id}: duplicate param id {}", p.id);
            assert!(p.min <= p.max, "{id}: inverted range on {}", p.id);
            assert!(
                p.default >= p.min && p.default <= p.max,
                "{id}: bad default on {}",
                p.id
            );
            assert!(!p.name.is_empty(), "{id}: unnamed param {}", p.id);
        }
    }

    fn check_silent_when_idle(id: &str) {
        let plugin = plugin_by_id(id);
        let mut p = setup(plugin.as_ref());
        let out = render(p.as_mut(), 512);
        assert!(
            out.iter().all(|s| *s == 0.0),
            "{id}: idle output not silent"
        );
    }

    fn check_sounds_on_note(id: &str) {
        let plugin = plugin_by_id(id);
        let mut p = setup(plugin.as_ref());
        trigger(p.as_mut(), 60, 100);
        let out = render(p.as_mut(), 2048);
        assert!(
            out.iter().any(|s| *s != 0.0),
            "{id}: no output after note-on"
        );
        assert_finite(&out, id);
    }

    fn check_long_run(id: &str) {
        let plugin = plugin_by_id(id);
        let mut p = setup(plugin.as_ref());
        trigger(p.as_mut(), 57, 110);
        let mut total = 0usize;
        let mut peak = 0.0f32;
        while total < 48_000 {
            let out = render(p.as_mut(), 512);
            assert_finite(&out, id);
            for s in &out {
                peak = peak.max(s.abs());
            }
            total += 512;
        }
        assert!(peak <= 4.0, "{id}: peak {peak} above limiter");
    }

    fn check_param_extremes(id: &str) {
        let plugin = plugin_by_id(id);
        let info: &PluginInfo = plugin.info();
        assert!(!info.params.is_empty(), "{id}: empty parameter table");
        for param in &info.params {
            for &value in &[param.min, param.max] {
                let mut p = setup(plugin.as_ref());
                trigger(p.as_mut(), 64, 96);
                p.set_param(param.id, value);
                let a = render(p.as_mut(), 256);
                assert_finite(&a, id);
                let b = render(p.as_mut(), 256);
                assert_finite(&b, id);
                for s in &b {
                    assert!(
                        s.abs() <= 4.0,
                        "{id}: runaway sample {s} at param {}",
                        param.id
                    );
                }
            }
        }
    }

    fn check_state_roundtrip(id: &str) {
        let plugin = plugin_by_id(id);
        let info = plugin.info().clone();
        let mut a = setup(plugin.as_ref());
        trigger(a.as_mut(), 62, 90);
        render(a.as_mut(), 128);
        let blob = a.save_state();
        assert!(!blob.is_empty(), "{id}: empty state blob");
        let mut b = setup(plugin.as_ref());
        b.load_state(&blob);
        for param in &info.params {
            let va = a.get_param(param.id);
            let vb = b.get_param(param.id);
            assert!(
                (va - vb).abs() <= 1e-4,
                "{id}: param {} not restored ({va} vs {vb})",
                param.id
            );
        }
        let out = render(b.as_mut(), 256);
        assert_finite(&out, id);
    }

    #[test]
    fn registers_exactly_eight() {
        let r = registry();
        assert_eq!(r.len(), 8);
        for id in IDS {
            assert!(r.find(id).is_some(), "missing {id}");
        }
        assert_eq!(r.by_kind(fs_plugin_api::PluginKind::Instrument).len(), 8);
        assert!(r.find("studio.ferrous.nope").is_none());
    }

    #[test]
    fn register_all_is_idempotent() {
        let mut r = registry();
        assert_eq!(
            register_all(&mut r),
            0,
            "second registration must add nothing"
        );
        assert_eq!(r.len(), 8);
    }

    #[test]
    fn boobass_suite() {
        check_metadata("studio.ferrous.boobass", "Synth");
        check_silent_when_idle("studio.ferrous.boobass");
        check_sounds_on_note("studio.ferrous.boobass");
        check_long_run("studio.ferrous.boobass");
        check_param_extremes("studio.ferrous.boobass");
        check_state_roundtrip("studio.ferrous.boobass");
    }

    #[test]
    fn boobass_releases() {
        let mut p = BooBassProcessor::new();
        p.prepare(SR, 256);
        p.note_on(40, 120);
        let out = render(&mut p, 1024);
        assert!(out.iter().any(|s| *s != 0.0));
        p.note_off(40);
        p.all_notes_off();
        for _ in 0..600 {
            render(&mut p, 256);
        }
        let tail = render(&mut p, 256);
        let peak = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-3, "bass did not release: {peak}");
    }

    #[test]
    fn flkeys_suite() {
        check_metadata("studio.ferrous.flkeys", "Synth");
        check_silent_when_idle("studio.ferrous.flkeys");
        check_sounds_on_note("studio.ferrous.flkeys");
        check_long_run("studio.ferrous.flkeys");
        check_param_extremes("studio.ferrous.flkeys");
        check_state_roundtrip("studio.ferrous.flkeys");
    }

    #[test]
    fn flex_suite() {
        check_metadata("studio.ferrous.flex", "Synth");
        check_silent_when_idle("studio.ferrous.flex");
        check_sounds_on_note("studio.ferrous.flex");
        check_long_run("studio.ferrous.flex");
        check_param_extremes("studio.ferrous.flex");
        check_state_roundtrip("studio.ferrous.flex");
    }

    #[test]
    fn flex_same_preset_is_identical() {
        for preset in [0.0f32, 5.0, 17.0, 31.0] {
            let mut a = FlexProcessor::new();
            a.prepare(SR, 512);
            a.set_param(0, preset);
            a.set_param(1, 0.3);
            a.set_param(2, 0.4);
            a.set_param(3, 0.6);
            a.set_param(4, 0.5);
            a.note_on(60, 100);
            let out_a = render(&mut a, 1024);

            let mut b = FlexProcessor::new();
            b.prepare(SR, 512);
            b.set_param(0, preset);
            b.set_param(1, 0.3);
            b.set_param(2, 0.4);
            b.set_param(3, 0.6);
            b.set_param(4, 0.5);
            b.note_on(60, 100);
            let out_b = render(&mut b, 1024);

            assert_eq!(out_a.len(), out_b.len());
            for (i, (x, y)) in out_a.iter().zip(out_b.iter()).enumerate() {
                assert!(
                    (x - y).abs() < 1e-6,
                    "preset {preset} diverged at {i}: {x} vs {y}"
                );
            }
        }
    }

    #[test]
    fn flex_all_presets_sound_and_differ() {
        let mut first: Option<Vec<f32>> = None;
        for preset in 0..32 {
            let mut p = FlexProcessor::new();
            p.prepare(SR, 256);
            p.set_param(0, preset as f32);
            p.note_on(57, 100);
            let out = render(&mut p, 512);
            assert!(out.iter().any(|s| *s != 0.0), "preset {preset} silent");
            assert_finite(&out, "flex preset");
            if let Some(f) = &first {
                let same = f.iter().zip(out.iter()).all(|(a, b)| (a - b).abs() < 1e-9);
                assert!(!same, "preset {preset} identical to preset 0");
            } else {
                first = Some(out);
            }
        }
    }

    #[test]
    fn soundfont_suite() {
        check_metadata("studio.ferrous.soundfont", "Sampler");
        check_silent_when_idle("studio.ferrous.soundfont");
        check_param_extremes("studio.ferrous.soundfont");
        check_state_roundtrip("studio.ferrous.soundfont");
    }

    #[test]
    fn speech_suite() {
        check_metadata("studio.ferrous.speech", "Synth");
        check_silent_when_idle("studio.ferrous.speech");
        check_param_extremes("studio.ferrous.speech");
        check_state_roundtrip("studio.ferrous.speech");
    }

    #[test]
    fn speech_speaks_text() {
        let mut p = SpeechProcessor::new();
        p.prepare(SR, 256);
        p.set_text("the quick brown fox");
        p.speak();
        let out = render(&mut p, 4800);
        let peak = out.iter().fold(0.0f32, |m, s| m.max(s.abs()));
        assert!(peak > 0.01, "speech output too quiet: {peak}");
        assert_finite(&out, "speech");
    }

    #[test]
    fn kepler_suite() {
        check_metadata("studio.ferrous.kepler", "Synth");
        check_silent_when_idle("studio.ferrous.kepler");
        check_sounds_on_note("studio.ferrous.kepler");
        check_long_run("studio.ferrous.kepler");
        check_param_extremes("studio.ferrous.kepler");
        check_state_roundtrip("studio.ferrous.kepler");
    }

    #[test]
    fn kepler_exo_suite() {
        check_metadata("studio.ferrous.kepler_exo", "Synth");
        check_silent_when_idle("studio.ferrous.kepler_exo");
        check_sounds_on_note("studio.ferrous.kepler_exo");
        check_long_run("studio.ferrous.kepler_exo");
        check_param_extremes("studio.ferrous.kepler_exo");
        check_state_roundtrip("studio.ferrous.kepler_exo");
    }

    #[test]
    fn directwave_suite() {
        check_metadata("studio.ferrous.directwave", "Sampler");
        check_silent_when_idle("studio.ferrous.directwave");
        check_param_extremes("studio.ferrous.directwave");
        check_state_roundtrip("studio.ferrous.directwave");
    }

    #[test]
    fn directwave_loads_and_maps() {
        let frames: Vec<i16> = (0..1024)
            .map(|i| ((i as f32 * 0.08).sin() * 20000.0) as i16)
            .collect();
        let mut wav = Vec::new();
        wav.extend_from_slice(b"RIFF");
        let dl = frames.len() * 2;
        wav.extend_from_slice(&((36 + dl) as u32).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes());
        wav.extend_from_slice(&44_100u32.to_le_bytes());
        wav.extend_from_slice(&(44_100u32 * 2).to_le_bytes());
        wav.extend_from_slice(&2u16.to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&(dl as u32).to_le_bytes());
        for f in &frames {
            wav.extend_from_slice(&f.to_le_bytes());
        }

        let mut p = DirectWaveProcessor::new();
        p.prepare(SR, 256);
        assert_eq!(p.load_wav(&wav).unwrap(), 1);
        p.add_zone(30, 60, 0, 127, 0);
        p.add_zone(61, 90, 0, 127, 1);
        assert_eq!(p.zone_count(), 2);
        p.set_root(0, 45);
        p.set_root(1, 75);
        p.note_on(45, 100);
        let inside = render(&mut p, 512);
        assert!(inside.iter().any(|s| *s != 0.0), "mapped note silent");
        p.all_notes_off();
        for _ in 0..1200 {
            render(&mut p, 256);
        }
        p.note_on(110, 100);
        let outside = render(&mut p, 512);
        assert!(outside.iter().all(|s| *s == 0.0), "unmapped note sounded");
        assert!(p.load_wav(b"junk").is_err());
    }

    #[test]
    fn every_plugin_has_documented_params() {
        let r = registry();
        for p in r.all() {
            let info = p.info();
            assert!(
                !info.description.is_empty(),
                "{} has no description",
                info.id
            );
            assert!(!info.params.is_empty(), "{} has no params", info.id);
            for param in &info.params {
                assert!(
                    !param.name.is_empty(),
                    "{} param {} has no name",
                    info.id,
                    param.id
                );
                assert!(
                    param.flags & fs_plugin_api::PARAM_AUTOMATABLE != 0
                        || param.flags & fs_plugin_api::PARAM_READONLY != 0,
                    "{} param {} is neither automatable nor read-only",
                    info.id,
                    param.id
                );
            }
        }
    }

    #[test]
    fn note_trigger_and_all_notes_off_work_everywhere() {
        let r = registry();
        for plugin in r.all() {
            let id = plugin.info().id.clone();
            let mut p = setup(plugin.as_ref());
            trigger(p.as_mut(), 60, 100);
            let out = render(p.as_mut(), 2048);
            if id != "studio.ferrous.soundfont" && id != "studio.ferrous.directwave" {
                assert!(out.iter().any(|s| *s != 0.0), "{id}: trigger param silent");
            }
            p.set_param(101, 1.0);
            for _ in 0..800 {
                render(p.as_mut(), 256);
            }
            let tail = render(p.as_mut(), 256);
            let peak = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
            assert!(peak < 1e-3, "{id}: all-notes-off left signal {peak}");
        }
    }
}
