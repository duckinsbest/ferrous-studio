//! Ferrous Studio — visual analysis.
//!
//! Pure signal-analysis code used by the app's meters and visualisers, plus
//! three pass-through utility plugins that expose the results as parameters.
//!
//! Nothing here touches a GPU or a UI toolkit. Every entry point is plain Rust:
//!
//! * [`fft`] — hand-written radix-2 FFT, inverse, real-input helper and windows.
//! * [`spectrum`] — magnitude spectra, band energies, centroid, roll-off, flatness.
//! * [`loudness`] — ITU-R BS.1770-style K-weighted loudness and true peak.
//! * [`scope`] — trigger-stabilised waveform capture.
//! * [`vector`] — bounded-shape scene geometry for five visual styles.
//! * [`plugins`] — the three utility plugins and [`register_all`].
//!
//! All plugin processors preallocate in `prepare` and never allocate in
//! `process`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![allow(unused_crate_dependencies)]

pub mod fft;
pub mod loudness;
pub mod plugins;
pub mod scope;
pub mod spectrum;
pub mod vector;

pub use plugins::register_all;
