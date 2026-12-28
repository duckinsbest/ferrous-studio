//! Ferrous Studio — recording, takes and stem export.
//!
//! This crate is the bridge between the outside world and the project model:
//! it pulls audio in from a capture device, turns it into arrangement data,
//! and pushes rendered audio back out as files.
//!
//! ## Modules
//!
//! | module | what it does |
//! |---|---|
//! | [`capture`] | CPAL input enumeration and a real-time-safe recorder |
//! | [`take`] | recording → [`fs_model::Song`], tempo detection, grid snapping |
//! | [`export`] | master / stem / per-channel bounce through [`fs_engine::Engine`] |
//! | [`plugin`] | `studio.ferrous.audio_input` and `studio.ferrous.take_recorder` |
//!
//! ## Real-time rules
//!
//! The capture callback never allocates, never locks and never panics. Samples
//! land in a preallocated buffer of [`std::sync::atomic::AtomicU32`] cells, so
//! the audio thread and the UI thread share memory without a mutex and without
//! `unsafe`.
//!
//! ## No hardware required
//!
//! Every function in [`take`] and [`export`] is pure data work, and
//! [`capture::list_inputs`] returns an empty vector on a machine with no
//! capture device instead of failing. Only [`capture::Recorder::start`] needs
//! real hardware, and it reports the absence as an error rather than a panic.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod capture;
pub mod export;
pub mod plugin;
pub mod take;

pub use capture::{list_inputs, InputDevice, Recorder};
pub use export::{export, export_stems_from_separation, ExportOptions, ExportScope};
pub use plugin::{register_all, AudioInputPlugin, TakeRecorderPlugin};
pub use take::{audio_to_clip, detect_tempo, snap_take};

/// Crate version, mirrored from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    #[test]
    fn version_matches_manifest() {
        assert_eq!(super::VERSION, env!("CARGO_PKG_VERSION"));
    }
}
