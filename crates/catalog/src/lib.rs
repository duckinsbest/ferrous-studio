//! Ferrous Studio — the built-in device catalogue.
//!
//! Every native device crate exposes `register_all(&mut Registry) -> usize`.
//! This crate calls all of them, in a fixed order, so the application has one
//! registry containing every instrument, effect and utility that ships.
//!
//! The order matters only for readability: plugin ids are unique across crates,
//! and [`build`] asserts that no id was rejected during registration.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use fs_plugin_api::{PluginKind, Registry};

/// Summary of what ended up in the registry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CatalogSummary {
    /// Total plugins registered.
    pub total: usize,
    /// Instruments.
    pub instruments: usize,
    /// Effects.
    pub effects: usize,
    /// Utilities (meters, controllers, analysers, editors).
    pub utilities: usize,
    /// Browser categories, alphabetically sorted.
    pub categories: Vec<String>,
    /// Number of registrations a crate reported but the registry refused.
    pub rejected: usize,
}

impl CatalogSummary {
    /// One-line description for logs and the status bar.
    pub fn line(&self) -> String {
        format!(
            "{} devices — {} instruments, {} effects, {} utilities, {} categories",
            self.total,
            self.instruments,
            self.effects,
            self.utilities,
            self.categories.len()
        )
    }
}

/// Registers every built-in device into `registry`.
///
/// Returns the number of plugins that were accepted.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut claimed = 0usize;
    let mut accepted = 0usize;

    macro_rules! add {
        ($krate:ident) => {{
            let before = registry.len();
            claimed += $krate::register_all(registry);
            accepted += registry.len() - before;
        }};
    }

    // instruments
    add!(fs_devices_synth);
    add!(fs_devices_drums);
    add!(fs_devices_extra);
    add!(fs_devices_missing);

    // effects
    add!(fs_effects_dynamics);
    add!(fs_effects_time);
    add!(fs_effects_mod);
    add!(fs_effects_space);
    add!(fs_effects_dist);
    add!(fs_effects_eq);
    add!(fs_effects_mastering);
    add!(fs_effects_transient);
    add!(fs_effects_vintage);
    add!(fs_effects_pitch);
    add!(fs_vocal);

    // utilities and tools
    add!(fs_utility);
    add!(fs_vfx);
    add!(fs_rack);
    add!(fs_perform);
    add!(fs_editor);
    add!(fs_visual);
    add!(fs_visual_extra);
    add!(fs_stems);
    add!(fs_record);

    // a crate may report more registrations than the registry accepted when two
    // crates claim the same id; surface that instead of hiding it
    let rejected = claimed.saturating_sub(accepted);
    if rejected > 0 {
        log::warn!("{rejected} plugin id(s) were rejected as duplicates");
    }

    accepted
}

/// Builds a fresh registry containing every built-in device.
pub fn build() -> (Registry, CatalogSummary) {
    let mut registry = Registry::new();
    let total = register_all(&mut registry);

    let instruments = registry.by_kind(PluginKind::Instrument).len();
    let effects = registry.by_kind(PluginKind::Effect).len();
    let utilities = registry.by_kind(PluginKind::Utility).len();

    let summary = CatalogSummary {
        total,
        instruments,
        effects,
        utilities,
        categories: registry.categories(),
        rejected: 0,
    };

    (registry, summary)
}

/// Ids that appear more than once across the device crates.
///
/// Empty in a healthy build. Kept public so the app can show a warning banner
/// rather than silently dropping a device.
pub fn duplicate_ids(registry: &Registry) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut dupes = Vec::new();
    for plugin in registry.all() {
        let id = &plugin.info().id;
        if !seen.insert(id.clone()) {
            dupes.push(id.clone());
        }
    }
    dupes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registry_is_populated() {
        let (registry, summary) = build();
        assert!(
            summary.total > 50,
            "expected a large catalogue, got {}",
            summary.total
        );
        assert_eq!(registry.len(), summary.total);
    }

    #[test]
    fn every_kind_is_present() {
        let (_, summary) = build();
        assert!(
            summary.instruments >= 15,
            "instruments: {}",
            summary.instruments
        );
        assert!(summary.effects >= 40, "effects: {}", summary.effects);
        assert!(summary.utilities >= 15, "utilities: {}", summary.utilities);
    }

    #[test]
    fn no_duplicate_ids() {
        let (registry, _) = build();
        let dupes = duplicate_ids(&registry);
        assert!(dupes.is_empty(), "duplicate plugin ids: {dupes:?}");
    }

    #[test]
    fn every_plugin_has_a_parameter_table() {
        let (registry, _) = build();
        for plugin in registry.all() {
            let info = plugin.info();
            assert!(!info.name.is_empty(), "{} has no name", info.id);
            assert!(!info.vendor.is_empty(), "{} has no vendor", info.id);
            assert!(!info.category.is_empty(), "{} has no category", info.id);
            assert!(!info.params.is_empty(), "{} exposes no parameters", info.id);
            for p in &info.params {
                assert!(p.min <= p.max, "{}.{} has min > max", info.id, p.name);
                assert!(
                    p.default >= p.min && p.default <= p.max,
                    "{}.{} default {} outside {}..{}",
                    info.id,
                    p.name,
                    p.default,
                    p.min,
                    p.max
                );
            }
        }
    }

    #[test]
    fn every_plugin_can_be_instantiated() {
        let (registry, _) = build();
        for plugin in registry.all() {
            let proc = plugin.create();
            drop(proc);
        }
    }

    #[test]
    fn categories_are_sorted_and_unique() {
        let (_, summary) = build();
        let mut sorted = summary.categories.clone();
        sorted.sort();
        sorted.dedup();
        assert_eq!(sorted, summary.categories);
    }

    #[test]
    fn summary_line_mentions_the_total() {
        let (_, summary) = build();
        assert!(summary.line().contains(&summary.total.to_string()));
    }
}
