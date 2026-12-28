//! The optional neural-network path — an interface, not an implementation.
//!
//! # Why this module exists and what it does *not* do
//!
//! Neural source separation (Demucs, Open-Unmix, Spleeter, MDX-Net) needs an
//! inference runtime. The obvious choice is `tract` — pure Rust, no C, no
//! `unsafe` — but it is not available in this build environment, and pulling in
//! `ort`/`onnxruntime` would mean a C++ dependency and `unsafe` FFI, both of
//! which this crate forbids.
//!
//! So instead of shipping a fake or a stub that quietly returns the DSP result
//! under a different name, this module ships the **seam**: a trait the host can
//! implement against any backend it likes, and a [`DemucsModel`] handle that
//! reports honestly that no backend is plugged in.
//!
//! # Plugging in a backend
//!
//! ```no_run
//! use fs_stems::ml::StemModel;
//! use fs_stems::separator::Separation;
//!
//! struct MyTractModel { model: () /* tract SimplePlan<...> */ }
//!
//! impl StemModel for MyTractModel {
//!     fn backend(&self) -> &str { "tract 0.21 / htdemucs.onnx" }
//!
//!     fn separate(&self, left: &[f32], right: &[f32], sample_rate: u32) -> Option<Separation> {
//!         // 1. resample both channels to the model's rate (usually 44.1 kHz)
//!         // 2. window into the model's chunk length, run the plan per chunk
//!         // 3. overlap-add the four outputs, resample back to `sample_rate`
//!         // 4. return Some(Separation { sample_rate, stems })
//!         let _ = (left, right, sample_rate);
//!         None
//!     }
//! }
//! ```
//!
//! The trait is deliberately `&self` and allocation-free in spirit so the host
//! can hold one instance behind an `Arc` and call it from a render thread that
//! is allowed to block (which the DSP path is not).
//!
//! # Honest quality note
//!
//! The DSP path in [`crate::separator`] is **classical DSP separation; below
//! neural-network quality; energy-conserving**. A Demucs backend, when plugged
//! in, would beat it on quality but would *not* be energy-conserving unless the
//! backend explicitly reconstructs the residual.

use std::path::{Path, PathBuf};

use crate::separator::Separation;

/// A source-separation backend.
///
/// Implementations return `None` when they cannot run — missing model file, no
/// inference runtime, unsupported sample rate. Returning `None` is always safe;
/// callers fall back to [`crate::separator::separate_stereo`].
pub trait StemModel: Send + Sync {
    /// Human-readable description of the backend, shown in the UI.
    fn backend(&self) -> &str {
        "unspecified"
    }

    /// Separates a stereo pair into four stems, or `None` if unavailable.
    fn separate(&self, left: &[f32], right: &[f32], sample_rate: u32) -> Option<Separation>;

    /// True when this backend can actually produce stems right now.
    ///
    /// The default asks the backend for a one-frame trial run, which is cheap
    /// for every implementation that returns `None` immediately.
    fn is_available(&self) -> bool {
        self.separate(&[], &[], 44_100).is_some()
    }
}

/// Handle for a Demucs-family ONNX model on disk.
///
/// This type exists so the host can express "I want the neural path, the weights
/// are here" without pretending the weights can be executed. It always returns
/// `None` from [`StemModel::separate`] until a backend is plugged in, and
/// [`DemucsModel::status`] explains why.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DemucsModel {
    /// Path to the `.onnx` weights (for example `htdemucs.onnx`).
    pub path: PathBuf,
}

impl DemucsModel {
    /// Wraps a path to model weights.
    pub fn new(path: impl Into<PathBuf>) -> Self {
        Self { path: path.into() }
    }

    /// True when the weights file exists on disk.
    ///
    /// Existence is necessary but not sufficient — without an inference backend
    /// the file cannot be run.
    pub fn weights_present(&self) -> bool {
        self.path.is_file()
    }

    /// A human-readable explanation of why separation is unavailable.
    pub fn status(&self) -> String {
        let weights = if self.weights_present() {
            format!("weights found at {}", self.path.display())
        } else {
            format!("weights missing at {}", self.path.display())
        };
        format!(
            "{weights}; no inference backend is linked into fs-stems. \
             Implement `ml::StemModel` over tract/ort in the host crate and return \
             `Some(Separation)` — see the module docs for the required steps."
        )
    }
}

impl StemModel for DemucsModel {
    fn backend(&self) -> &str {
        "demucs (onnx, unlinked)"
    }

    fn separate(&self, left: &[f32], right: &[f32], sample_rate: u32) -> Option<Separation> {
        let _ = (left, right, sample_rate);
        None
    }
}

/// Picks the best available backend, falling back to classical DSP.
///
/// Returns the stems and the name of whatever actually ran, so the UI can be
/// honest about which path produced them.
///
/// # Honest quality note
///
/// With no backend linked, this is always the DSP path: classical DSP
/// separation; below neural-network quality; energy-conserving.
pub fn separate_with_fallback(
    model: Option<&dyn StemModel>,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    opts: &crate::separator::SeparationOptions,
) -> (Separation, &'static str) {
    if let Some(m) = model {
        if let Some(sep) = m.separate(left, right, sample_rate) {
            return (sep, "model");
        }
    }
    (crate::separator::separate_stereo(left, right, sample_rate, opts), "dsp")
}

/// True when `path` looks like an ONNX file we could hand to a backend.
pub fn looks_like_onnx(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("onnx"))
        .unwrap_or(false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::separator::{SeparationOptions, Stem};

    #[test]
    fn demucs_returns_none_with_a_clear_message() {
        let m = DemucsModel::new("/models/htdemucs.onnx");
        assert!(m.separate(&[0.0; 16], &[0.0; 16], 44_100).is_none());
        assert!(!m.is_available());
        assert_eq!(m.backend(), "demucs (onnx, unlinked)");
        assert!(!m.weights_present());
        let s = m.status();
        assert!(s.contains("no inference backend"), "{s}");
        assert!(s.contains("StemModel"), "{s}");
    }

    #[test]
    fn demucs_reports_present_weights_but_still_cannot_run() {
        let dir = std::env::temp_dir().join("fs-stems-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let p = dir.join("weights.onnx");
        std::fs::write(&p, b"not really a model").unwrap();

        let m = DemucsModel::new(&p);
        assert!(m.weights_present());
        assert!(m.status().contains("weights found"));
        assert!(m.separate(&[0.1; 8], &[0.1; 8], 48_000).is_none());
        assert!(looks_like_onnx(&p));
        assert!(!looks_like_onnx(Path::new("x.bin")));

        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn fallback_uses_dsp_when_no_model() {
        let n = 4_000;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.03).sin() * 0.4).collect();
        let (sep, who) = separate_with_fallback(
            None,
            &x,
            &x,
            48_000,
            &SeparationOptions::fast(),
        );
        assert_eq!(who, "dsp");
        assert_eq!(sep.frames(), n);
        assert!(sep.is_finite());
        assert!(!sep.stem(Stem::Vocals).is_empty());
    }

    #[test]
    fn fallback_uses_model_when_it_answers() {
        struct Always;
        impl StemModel for Always {
            fn backend(&self) -> &str {
                "always"
            }
            fn separate(&self, l: &[f32], _r: &[f32], sr: u32) -> Option<Separation> {
                Some(Separation::silent(sr, l.len()))
            }
        }
        let m = Always;
        let (sep, who) = separate_with_fallback(
            Some(&m),
            &[0.1; 32],
            &[0.1; 32],
            44_100,
            &SeparationOptions::default(),
        );
        assert_eq!(who, "model");
        assert_eq!(sep.frames(), 32);
        assert_eq!(sep.sample_rate, 44_100);
    }
}
