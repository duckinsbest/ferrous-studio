//! Ferrous Studio — synthesiser device pack.
//!
//! Five instruments, each a self-contained [`fs_plugin_api::Plugin`]:
//!
//! | id | name | character |
//! |---|---|---|
//! | `studio.ferrous.triple_osc` | Triple Osc | three oscillators, unison, multimode filter |
//! | `studio.ferrous.fm` | Ferrous FM | four-operator matrix FM |
//! | `studio.ferrous.additive` | Additive | 64-partial wavetable engine |
//! | `studio.ferrous.string` | String | Karplus-Strong plucked string |
//! | `studio.ferrous.analog` | Analog | dual polyBLEP subtractive workhorse |
//!
//! ## Note input
//!
//! [`fs_plugin_api::Processor`] carries no event queue, so every instrument
//! exposes three equivalent doors:
//!
//! 1. inherent `note_on` / `note_off` on the concrete processor type,
//! 2. parameter id `100` (trigger; value = `note + velocity * 0.001`),
//! 3. parameter id `101` (all notes off).
//!
//! A host that keeps its own factory table can hold the concrete processor and
//! call the inherent methods; a host that only speaks the trait uses 100/101.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod additive;
mod analog;
mod common;
mod fm;
mod string;
mod triple_osc;

pub use additive::{AdditivePlugin, AdditiveProcessor};
pub use analog::{AnalogPlugin, AnalogProcessor};
pub use fm::{FmPlugin, FmProcessor};
pub use string::{StringPlugin, StringProcessor};
pub use triple_osc::{TripleOscPlugin, TripleOscProcessor};

use fs_plugin_api::{Plugin, Registry};
use std::sync::Arc;

// The model crate is part of the device contract even though the DSP path does
// not read project data directly.
use fs_model as _;

/// Registers every synthesiser device in this crate.
///
/// Returns the number of plugins actually added (five on a fresh registry,
/// zero when the same ids are already present).
pub fn register_all(registry: &mut Registry) -> usize {
    let plugins: [Arc<dyn Plugin>; 5] = [
        Arc::new(TripleOscPlugin::new()),
        Arc::new(FmPlugin::new()),
        Arc::new(AdditivePlugin::new()),
        Arc::new(StringPlugin::new()),
        Arc::new(AnalogPlugin::new()),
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
            5,
            "register_all must add five plugins"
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

    fn assert_bounded(samples: &[f32], what: &str) {
        for s in samples {
            assert!(s.abs() <= 4.0, "{what}: runaway sample {s}");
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
        let out = render(p.as_mut(), 1024);
        assert!(
            out.iter().any(|s| *s != 0.0),
            "{id}: no output after note-on"
        );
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
                assert_bounded(&b, id);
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

    fn check_metadata(id: &str, category: &str) {
        let plugin = plugin_by_id(id);
        let info = plugin.info();
        assert_eq!(info.id, id);
        assert_eq!(info.kind, fs_plugin_api::PluginKind::Instrument);
        assert_eq!(info.category, category);
        assert!(info.inputs.is_empty());
        assert_eq!(info.outputs.len(), 1);
        let mut seen = std::collections::HashSet::new();
        for p in &info.params {
            assert!(seen.insert(p.id), "{id}: duplicate param id {}", p.id);
            assert!(p.min <= p.max, "{id}: inverted range on {}", p.id);
            assert!(p.default >= p.min && p.default <= p.max);
        }
    }

    #[test]
    fn registers_exactly_five() {
        let r = registry();
        assert_eq!(r.len(), 5);
        assert!(r.find("studio.ferrous.triple_osc").is_some());
        assert!(r.find("studio.ferrous.fm").is_some());
        assert!(r.find("studio.ferrous.additive").is_some());
        assert!(r.find("studio.ferrous.string").is_some());
        assert!(r.find("studio.ferrous.analog").is_some());
        assert_eq!(r.by_kind(fs_plugin_api::PluginKind::Instrument).len(), 5);
    }

    #[test]
    fn triple_osc_suite() {
        check_metadata("studio.ferrous.triple_osc", "Synth");
        check_silent_when_idle("studio.ferrous.triple_osc");
        check_sounds_on_note("studio.ferrous.triple_osc");
        check_long_run("studio.ferrous.triple_osc");
        check_param_extremes("studio.ferrous.triple_osc");
        check_state_roundtrip("studio.ferrous.triple_osc");
    }

    #[test]
    fn triple_osc_inherent_notes() {
        let mut p = TripleOscProcessor::new();
        p.prepare(SR, 256);
        p.note_on(60, 100);
        p.note_on(64, 100);
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        let c = ctx(512);
        p.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert!(l.iter().any(|s| *s != 0.0));
        p.note_off(60);
        p.note_off(64);
        p.all_notes_off();
        for _ in 0..600 {
            render(&mut p, 256);
        }
        let tail = render(&mut p, 256);
        let last = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(last < 1e-4, "voices did not release: {last}");
    }

    #[test]
    fn fm_suite() {
        check_metadata("studio.ferrous.fm", "Synth");
        check_silent_when_idle("studio.ferrous.fm");
        check_sounds_on_note("studio.ferrous.fm");
        check_long_run("studio.ferrous.fm");
        check_param_extremes("studio.ferrous.fm");
        check_state_roundtrip("studio.ferrous.fm");
    }

    #[test]
    fn fm_inherent_notes() {
        let mut p = FmProcessor::new();
        p.prepare(SR, 256);
        p.note_on(69, 90);
        let out = render(&mut p, 512);
        assert!(out.iter().any(|s| *s != 0.0));
        p.note_off(69);
        p.all_notes_off();
        for _ in 0..400 {
            render(&mut p, 256);
        }
        let tail = render(&mut p, 256);
        let peak = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-4, "fm voices did not release: {peak}");
    }

    #[test]
    fn additive_suite() {
        check_metadata("studio.ferrous.additive", "Synth");
        check_silent_when_idle("studio.ferrous.additive");
        check_sounds_on_note("studio.ferrous.additive");
        check_long_run("studio.ferrous.additive");
        check_param_extremes("studio.ferrous.additive");
        check_state_roundtrip("studio.ferrous.additive");
    }

    #[test]
    fn additive_inherent_notes() {
        let mut p = AdditiveProcessor::new();
        p.prepare(SR, 256);
        p.note_on(48, 100);
        let out = render(&mut p, 1024);
        assert!(out.iter().any(|s| *s != 0.0));
        p.note_off(48);
        for _ in 0..600 {
            render(&mut p, 256);
        }
        let tail = render(&mut p, 256);
        let peak = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-4, "additive voice did not release: {peak}");
    }

    #[test]
    fn string_suite() {
        check_metadata("studio.ferrous.string", "Synth");
        check_silent_when_idle("studio.ferrous.string");
        check_sounds_on_note("studio.ferrous.string");
        check_long_run("studio.ferrous.string");
        check_param_extremes("studio.ferrous.string");
        check_state_roundtrip("studio.ferrous.string");
    }

    #[test]
    fn string_inherent_notes() {
        let mut p = StringProcessor::new();
        p.prepare(SR, 256);
        p.note_on(45, 120);
        let out = render(&mut p, 2048);
        assert!(out.iter().any(|s| *s != 0.0));
        p.note_off(45);
        for _ in 0..600 {
            render(&mut p, 256);
        }
        let tail = render(&mut p, 256);
        let peak = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-3, "string voice did not release: {peak}");
    }

    #[test]
    fn analog_suite() {
        check_metadata("studio.ferrous.analog", "Synth");
        check_silent_when_idle("studio.ferrous.analog");
        check_sounds_on_note("studio.ferrous.analog");
        check_long_run("studio.ferrous.analog");
        check_param_extremes("studio.ferrous.analog");
        check_state_roundtrip("studio.ferrous.analog");
    }

    #[test]
    fn analog_inherent_notes() {
        let mut p = AnalogProcessor::new();
        p.prepare(SR, 256);
        p.note_on(52, 110);
        p.note_on(59, 110);
        let out = render(&mut p, 1024);
        assert!(out.iter().any(|s| *s != 0.0));
        p.note_off(52);
        p.note_off(59);
        p.all_notes_off();
        for _ in 0..600 {
            render(&mut p, 256);
        }
        let tail = render(&mut p, 256);
        let peak = tail.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-4, "analog voices did not release: {peak}");
    }

    #[test]
    fn polyphony_resize_is_safe() {
        let plugin = plugin_by_id("studio.ferrous.triple_osc");
        let mut p = setup(plugin.as_ref());
        for n in [1.0f32, 32.0, 7.0, 16.0] {
            p.set_param(35, n);
            trigger(p.as_mut(), 60, 100);
            let out = render(p.as_mut(), 256);
            assert_finite(&out, "polyphony");
        }
    }
}
