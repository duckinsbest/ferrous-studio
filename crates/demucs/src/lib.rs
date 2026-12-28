//! # fs-demucs — HTDemucs (Demucs v4) in pure Rust
//!
//! A faithful re-implementation of Meta's `htdemucs` music source separation
//! model: the safetensors weight loader, the STFT front end, the hybrid
//! time/spectral network with its cross-domain transformer, and the chunked
//! inference loop that stitches 7.8 s segments into a whole track.
//!
//! ```no_run
//! use std::path::Path;
//! use fs_demucs::{separate, DemucsOptions, Weights};
//!
//! # fn main() -> Result<(), Box<dyn std::error::Error>> {
//! let weights = Weights::load(Path::new("htdemucs.safetensors"))?;
//! // `left` and `right` are mono buffers of equal length.
//! # let (left, right): (Vec<f32>, Vec<f32>) = (vec![0.0; 44_100], vec![0.0; 44_100]);
//! let stems = separate(&left, &right, 44_100, &weights, &DemucsOptions::default())?;
//! println!("{} frames of vocals", stems.frames());
//! # Ok(())
//! # }
//! ```
//!
//! ## Weights are not bundled
//!
//! This crate contains **no** model weights and cannot separate anything on its
//! own. The official checkpoint is ~300 MB and carries its own licence, so it
//! is not vendored here. Convert it once with the script in
//! `tools/export_demucs.py`:
//!
//! ```text
//! python tools/export_demucs.py --output htdemucs.safetensors
//! ```
//!
//! The script loads `htdemucs` through `torch.hub`, keeps the state-dict keys
//! verbatim and writes an `F32` safetensors file. [`htdemucs::expected_weight_names`]
//! lists every key and shape the graph asks for, and
//! [`htdemucs::HtDemucs::validate_shapes`] checks a loaded checkpoint against it
//! in one pass.
//!
//! ## What is verified, and what is not
//!
//! The test suite builds the full graph from **random weights of the correct
//! shapes** and asserts that a forward pass returns `[1, 4, 2, T]` with finite
//! values, that every weight key the graph requests exists in the map, and that
//! a missing or mis-shaped key is a typed error rather than a panic. It also
//! verifies the STFT round trip to better than -80 dB, the safetensors parser
//! against hand-built and corrupted files, and the overlap-add against seams.
//!
//! None of that says anything about audio quality. **Numerical equivalence to
//! PyTorch requires the real checkpoint**: only then can the layer-by-layer
//! outputs be compared against `torch.hub.load("demucs", "htdemucs")` and the
//! separation itself be judged.
//!
//! ## Module map
//!
//! - [`safetensors`] — `.safetensors` parser and [`Weights`].
//! - [`stft`] — radix-2 FFT, STFT and iSTFT with COLA normalisation.
//! - [`htdemucs`] — the model graph and its weight-name map.
//! - [`pipeline`] — chunked separation, overlap-add, resampling.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod kernels;

pub mod htdemucs;
pub mod pipeline;
pub mod safetensors;
pub mod stft;

pub use htdemucs::{
    expected_weight_names, synthetic_weights, HtDemucs, HtDemucsConfig, ModelError, MODEL_VERSION,
};
pub use pipeline::{
    separate, separate_with, DemucsOptions, ModelSeparator, SegmentSeparator, Stems,
    MODEL_SAMPLE_RATE, STEM_NAMES,
};
pub use safetensors::{LoadError, Weights};

/// Name of the architecture this crate implements.
pub const MODEL_NAME: &str = "htdemucs";

/// Which model version the graph and weight map correspond to.
///
/// The string names the architecture and the crate release, not the checkpoint:
/// the weights are loaded at runtime and are not part of this crate.
pub fn model_version() -> &'static str {
    MODEL_VERSION
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn version_is_reported() {
        assert_eq!(model_version(), "htdemucs/demucs-v4");
        assert_eq!(MODEL_NAME, "htdemucs");
    }

    #[test]
    fn public_api_is_reachable() {
        // A compile-time check that the re-exports line up with the modules.
        let cfg = HtDemucsConfig::default();
        let model = HtDemucs::new(cfg.clone()).expect("config");
        assert_eq!(model.config().sources, 4);
        let w = synthetic_weights(&cfg);
        assert!(w.len() > 100);
        assert_eq!(expected_weight_names(&cfg).len(), w.len());
        let _: fn(&std::path::Path) -> Result<Weights, LoadError> = Weights::load;
        let _ = model_version();
        assert_eq!(MODEL_SAMPLE_RATE, 44_100);
        assert_eq!(STEM_NAMES.len(), 4);
    }
}
