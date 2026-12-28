//! Ferrous Studio — modulation effect bundle.
//!
//! Five time-varying effects that share one small DSP toolkit
//! ([`common`]): [`chorus`], [`flanger`], [`phaser`], [`tremolo`] and
//! [`autopan`]. Each plugin implements the [`fs_plugin_api::Plugin`] and
//! [`fs_plugin_api::Processor`] contract, keeps its delay memory allocated in
//! `prepare`, and touches no allocator, lock or panic path inside `process`.
//!
//! ```ignore
//! let mut registry = fs_plugin_api::Registry::new();
//! let added = fs_effects_mod::register_all(&mut registry);
//! assert_eq!(added, 5);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![allow(unused_crate_dependencies)]

pub mod autopan;
pub mod chorus;
pub mod common;
pub mod flanger;
pub mod phaser;
pub mod tremolo;

#[cfg(test)]
pub(crate) mod testutil;

use std::sync::Arc;

use fs_plugin_api::{Plugin, Registry};

/// Registers every modulation effect in this crate and returns how many were added.
///
/// Duplicate ids are rejected by the registry, so a second call on the same
/// registry returns `0`.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut added = 0;
    let plugins: [Arc<dyn Plugin>; 5] = [
        Arc::new(chorus::Chorus::new()),
        Arc::new(flanger::Flanger::new()),
        Arc::new(phaser::Phaser::new()),
        Arc::new(tremolo::Tremolo::new()),
        Arc::new(autopan::AutoPan::new()),
    ];
    for plugin in plugins {
        if registry.register(plugin) {
            added += 1;
        }
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{PluginKind, PARAM_AUTOMATABLE};

    const EXPECTED_IDS: [&str; 5] = [
        "studio.ferrous.chorus",
        "studio.ferrous.flanger",
        "studio.ferrous.phaser",
        "studio.ferrous.tremolo",
        "studio.ferrous.autopan",
    ];

    fn registry() -> Registry {
        let mut r = Registry::new();
        assert_eq!(register_all(&mut r), 5);
        r
    }

    #[test]
    fn register_all_registers_five() {
        let r = registry();
        assert_eq!(r.len(), 5);
        assert_eq!(r.by_kind(PluginKind::Effect).len(), 5);
        assert_eq!(r.by_kind(PluginKind::Instrument).len(), 0);
        assert_eq!(r.categories(), vec![String::from("Modulation")]);
        assert_eq!(r.in_category("Modulation").len(), 5);
    }

    #[test]
    fn register_all_is_idempotent() {
        let mut r = registry();
        assert_eq!(register_all(&mut r), 0);
        assert_eq!(r.len(), 5);
    }

    #[test]
    fn every_expected_id_is_present() {
        let r = registry();
        for id in EXPECTED_IDS {
            assert!(r.find(id).is_some(), "missing {id}");
        }
    }

    #[test]
    fn descriptors_are_well_formed() {
        let r = registry();
        for plugin in r.all() {
            let info = plugin.info();
            assert_eq!(info.vendor, "Ferrous Studio");
            assert_eq!(info.kind, PluginKind::Effect);
            assert_eq!(info.category, "Modulation");
            assert!(!info.description.is_empty());
            assert_eq!(info.inputs.len(), 1);
            assert_eq!(info.outputs.len(), 1);
            assert!(!info.params.is_empty());

            let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(
                ids.len(),
                info.params.len(),
                "duplicate param id in {}",
                info.id
            );

            for p in &info.params {
                assert!(!p.name.is_empty(), "{} param {} has no name", info.id, p.id);
                assert!(p.min < p.max, "{} param {} range is empty", info.id, p.id);
                assert!(
                    (p.min..=p.max).contains(&p.default),
                    "{} param {} default {} outside range",
                    info.id,
                    p.id,
                    p.default
                );
                assert!(
                    p.flags & PARAM_AUTOMATABLE != 0,
                    "{} param {} not automatable",
                    info.id,
                    p.id
                );
                if p.is_stepped() {
                    assert!(
                        p.steps > 1,
                        "{} param {} stepped without steps",
                        info.id,
                        p.id
                    );
                }
                // Sanitising the extremes must always land back inside the range.
                for v in [p.min, p.max, p.default, -1e9, 1e9] {
                    let s = p.sanitize(v);
                    assert!(
                        s.is_finite(),
                        "{} param {} sanitised {v} to {s}",
                        info.id,
                        p.id
                    );
                    assert!(
                        s >= p.min && s <= p.max,
                        "{} param {} sanitised to {s}",
                        info.id,
                        p.id
                    );
                }
            }
        }
    }

    #[test]
    fn every_plugin_creates_a_working_processor() {
        let r = registry();
        for plugin in r.all() {
            let info = plugin.info().clone();
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 512);
            for p in &info.params {
                proc.set_param(p.id, p.default);
                assert_eq!(
                    proc.get_param(p.id),
                    p.default,
                    "{} param {}",
                    info.id,
                    p.id
                );
            }
            let mut l = vec![0.1f32; 512];
            let mut r_buf = vec![0.1f32; 512];
            let ctx = fs_plugin_api::ProcessContext {
                sample_rate: 48_000.0,
                frames: 512,
                bpm: 120.0,
                position_beats: 0.0,
                playing: true,
            };
            for _ in 0..4 {
                l.fill(0.1);
                r_buf.fill(0.1);
                let buf = fs_plugin_api::AudioBuffer {
                    left: &mut l,
                    right: &mut r_buf,
                };
                proc.process(buf, &ctx);
            }
            assert!(
                l.iter().chain(r_buf.iter()).all(|v| v.is_finite()),
                "{}",
                info.id
            );
            assert!(l.iter().any(|v| v.abs() > 1e-6), "{} went silent", info.id);
        }
    }

    #[test]
    fn params_are_reported_after_set() {
        let r = registry();
        for plugin in r.all() {
            let info = plugin.info().clone();
            let mut proc = plugin.create();
            proc.prepare(44_100.0, 256);
            for p in &info.params {
                proc.set_param(p.id, p.max);
                let back = proc.get_param(p.id);
                assert!(
                    back.is_finite(),
                    "{} param {} read back {back}",
                    info.id,
                    p.id
                );
                if p.is_stepped() {
                    assert_eq!(back, p.sanitize(p.max), "{} param {}", info.id, p.id);
                } else {
                    assert!(
                        (back - p.max).abs() < 1e-3,
                        "{} param {} read back {back}",
                        info.id,
                        p.id
                    );
                }
            }
        }
    }

    #[test]
    fn unknown_param_ids_are_ignored() {
        let r = registry();
        for plugin in r.all() {
            let mut proc = plugin.create();
            proc.prepare(48_000.0, 64);
            proc.set_param(9_999, 1.0);
            assert_eq!(proc.get_param(9_999), 0.0);
            proc.reset();
        }
    }
}
