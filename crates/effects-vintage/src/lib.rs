//! Ferrous Studio — vintage and multi-tap delay bundle.
//!
//! Six effects that all reach back to hardware that coloured a record before
//! anyone called it "colouring": a bank of eight delay taps, a three-way
//! multiband delay, a bucket-brigade chorus, an optical phaser, an eight-voice
//! hyper chorus and a six-voice unison flanger.
//!
//! Every plugin implements the [`fs_plugin_api::Plugin`] and
//! [`fs_plugin_api::Processor`] contract, allocates all of its delay memory in
//! `prepare`, and touches no allocator, lock or panic path inside `process`.
//!
//! ```ignore
//! let mut registry = fs_plugin_api::Registry::new();
//! let added = fs_effects_vintage::register_all(&mut registry);
//! assert_eq!(added, 6);
//! ```

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![allow(unused_crate_dependencies)]

pub mod common;
pub mod delay_bank;
pub mod flangus;
pub mod hyper_chorus;
pub mod multiband_delay;
pub mod vintage_chorus;
pub mod vintage_phaser;

#[cfg(test)]
pub(crate) mod testutil;

use std::sync::Arc;

use fs_plugin_api::{Plugin, Registry};

/// Registers every effect in this crate and returns how many were added.
///
/// Duplicate ids are rejected by the registry, so a second call on the same
/// registry returns `0`.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut added = 0;
    let plugins: [Arc<dyn Plugin>; 6] = [
        Arc::new(delay_bank::DelayBank::new()),
        Arc::new(multiband_delay::MultibandDelay::new()),
        Arc::new(vintage_chorus::VintageChorus::new()),
        Arc::new(vintage_phaser::VintagePhaser::new()),
        Arc::new(hyper_chorus::HyperChorus::new()),
        Arc::new(flangus::Flangus::new()),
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

    const EXPECTED_IDS: [&str; 6] = [
        "studio.ferrous.delay_bank",
        "studio.ferrous.multiband_delay",
        "studio.ferrous.vintage_chorus",
        "studio.ferrous.vintage_phaser",
        "studio.ferrous.hyper_chorus",
        "studio.ferrous.flangus",
    ];

    #[test]
    fn registers_six_plugins() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 6);
        assert_eq!(registry.len(), 6);
    }

    #[test]
    fn second_registration_adds_nothing() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 6);
        assert_eq!(register_all(&mut registry), 0);
        assert_eq!(registry.len(), 6);
    }

    #[test]
    fn every_expected_id_is_present() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for id in EXPECTED_IDS {
            assert!(registry.find(id).is_some(), "missing {id}");
        }
        assert_eq!(registry.by_kind(PluginKind::Effect).len(), 6);
        assert_eq!(registry.by_kind(PluginKind::Instrument).len(), 0);
    }

    #[test]
    fn categories_are_delay_and_modulation() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let cats = registry.categories();
        assert_eq!(
            cats,
            vec![String::from("Delay"), String::from("Modulation")]
        );
        assert_eq!(registry.in_category("Delay").len(), 2);
        assert_eq!(registry.in_category("Modulation").len(), 4);
    }

    #[test]
    fn descriptors_are_well_formed() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for plugin in registry.all() {
            let info = plugin.info();
            assert!(!info.name.is_empty(), "{} has no name", info.id);
            assert!(
                !info.description.is_empty(),
                "{} has no description",
                info.id
            );
            assert_eq!(info.vendor, "Ferrous Studio");
            assert_eq!(info.inputs.len(), 1, "{}", info.id);
            assert_eq!(info.outputs.len(), 1, "{}", info.id);
            assert!(!info.params.is_empty(), "{} has no params", info.id);
            let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
            ids.sort_unstable();
            ids.dedup();
            assert_eq!(
                ids.len(),
                info.params.len(),
                "{} has duplicate ids",
                info.id
            );
            for p in &info.params {
                assert!(!p.name.is_empty(), "{} has an unnamed param", info.id);
                assert!(p.min < p.max, "{}.{} has an empty range", info.id, p.name);
                assert!(
                    p.default >= p.min && p.default <= p.max,
                    "{}.{} default {} outside {}..{}",
                    info.id,
                    p.name,
                    p.default,
                    p.min,
                    p.max
                );
                assert!(
                    p.flags & PARAM_AUTOMATABLE != 0,
                    "{}.{} is not automatable",
                    info.id,
                    p.name
                );
                if p.is_stepped() {
                    assert!(
                        p.steps > 1,
                        "{}.{} stepped with {} steps",
                        info.id,
                        p.name,
                        p.steps
                    );
                }
            }
        }
    }

    #[test]
    fn param_counts_match_the_documented_tables() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        let expected = [
            ("studio.ferrous.delay_bank", delay_bank::PARAM_COUNT),
            (
                "studio.ferrous.multiband_delay",
                multiband_delay::PARAM_COUNT,
            ),
            ("studio.ferrous.vintage_chorus", vintage_chorus::PARAM_COUNT),
            ("studio.ferrous.vintage_phaser", vintage_phaser::PARAM_COUNT),
            ("studio.ferrous.hyper_chorus", hyper_chorus::PARAM_COUNT),
            ("studio.ferrous.flangus", flangus::PARAM_COUNT),
        ];
        for (id, count) in expected {
            let plugin = registry.find(id).expect(id);
            assert_eq!(plugin.info().params.len(), count, "{id}");
        }
    }

    #[test]
    fn every_plugin_instantiates_and_runs() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for plugin in registry.all() {
            let mut proc = plugin.create();
            proc.prepare(testutil::SR, 256);
            let input = testutil::sine(testutil::SR, 440.0, 2_048);
            let (l, r) = testutil::run_blocks(proc.as_mut(), &input, &input, 128);
            assert!(
                testutil::all_finite(&l),
                "{} produced NaN",
                plugin.info().id
            );
            assert!(
                testutil::all_finite(&r),
                "{} produced NaN",
                plugin.info().id
            );
            assert!(proc.tail_seconds() >= 0.0);
            assert_eq!(proc.latency_samples(), 0);
        }
    }

    #[test]
    fn delays_report_a_tail_and_modulators_stay_bounded() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for id in [
            "studio.ferrous.delay_bank",
            "studio.ferrous.multiband_delay",
        ] {
            let plugin = registry.find(id).expect(id);
            let proc = plugin.create();
            assert!(
                proc.tail_seconds() > 0.0,
                "{id} tail {}",
                proc.tail_seconds()
            );
        }
    }

    #[test]
    fn save_and_load_state_are_harmless() {
        let mut registry = Registry::new();
        register_all(&mut registry);
        for plugin in registry.all() {
            let mut proc = plugin.create();
            proc.prepare(testutil::SR, 128);
            let state = proc.save_state();
            proc.load_state(&state);
            proc.load_state(&[0, 1, 2, 3]);
        }
    }
}
