//! Ferrous Studio — distortion, saturation and bit-reduction effects.
//!
//! Every nonlinear stage in this crate runs inside a 4x oversampled domain
//! built from a cascaded polyphase half-band FIR, so the harmonics it generates
//! are band-limited before they can fold back under Nyquist. The linear
//! [`cabinet`] stage needs no oversampling and does not use one.
//!
//! All six plugins report the same browser category, `Distortion`, and map onto
//! [`fs_model::EffectKind::Distortion`] in the project model.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod bitcrush;
pub mod cabinet;
pub mod distortion;
pub mod overdrive;
pub mod oversample;
pub mod saturate;
pub mod util;
pub mod waveshaper;

#[cfg(test)]
pub mod testutil;

use std::sync::Arc;

use fs_plugin_api::Registry;

/// Registers every effect in this crate and returns how many were added.
///
/// A plugin whose id is already present in `registry` is skipped and is not
/// counted, so the return value is the number of *new* entries.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut added = 0;
    if registry.register(Arc::new(overdrive::Overdrive::new())) {
        added += 1;
    }
    if registry.register(Arc::new(distortion::Distortion::new())) {
        added += 1;
    }
    if registry.register(Arc::new(waveshaper::WaveShaper::new())) {
        added += 1;
    }
    if registry.register(Arc::new(cabinet::Cabinet::new())) {
        added += 1;
    }
    if registry.register(Arc::new(bitcrush::Bitcrush::new())) {
        added += 1;
    }
    if registry.register(Arc::new(saturate::Saturate::new())) {
        added += 1;
    }
    added
}

/// The project-model effect kind every plugin here reports as.
pub fn model_effect_kind() -> fs_model::EffectKind {
    fs_model::EffectKind::Distortion
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::PluginKind;

    #[test]
    fn registers_six_plugins() {
        let mut r = Registry::new();
        assert_eq!(register_all(&mut r), 6);
        assert_eq!(r.len(), 6);
        assert_eq!(register_all(&mut r), 0);
    }

    #[test]
    fn every_plugin_is_a_distortion_effect() {
        let mut r = Registry::new();
        register_all(&mut r);
        for p in r.all() {
            let info = p.info();
            assert_eq!(info.category, "Distortion", "{}", info.id);
            assert_eq!(info.kind, PluginKind::Effect, "{}", info.id);
            assert!(!info.params.is_empty(), "{}", info.id);
            assert_eq!(info.inputs.len(), 1, "{}", info.id);
            assert_eq!(info.outputs.len(), 1, "{}", info.id);
            assert!(!info.description.is_empty(), "{}", info.id);
        }
        assert_eq!(r.categories(), vec![String::from("Distortion")]);
        assert_eq!(model_effect_kind(), fs_model::EffectKind::Distortion);
    }

    #[test]
    fn param_ids_are_unique_and_stable() {
        let mut r = Registry::new();
        register_all(&mut r);
        for p in r.all() {
            let info = p.info();
            let mut seen = std::collections::BTreeSet::new();
            for param in &info.params {
                assert!(
                    seen.insert(param.id),
                    "{} duplicate id {}",
                    info.id,
                    param.id
                );
                assert!(param.min < param.max, "{} param {}", info.id, param.id);
                let d = param.default;
                assert!(
                    d >= param.min && d <= param.max,
                    "{} param {}",
                    info.id,
                    param.id
                );
            }
        }
    }
}
