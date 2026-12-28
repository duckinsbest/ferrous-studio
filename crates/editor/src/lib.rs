//! Ferrous Studio — offline audio editor and pitch/time analysis.
//!
//! This crate is a library first: [`buffer`] holds the editable document,
//! [`pitch`] the detection and correction analysis, and [`stretch`] the WSOLA
//! time/pitch engine. It also ships two utility plugins ([`recorder`],
//! [`looper`]) that surface editor state to the host.
//!
//! Everything is pure safe Rust: the crate forbids `unsafe` and every public
//! entry point is panic-free on malformed input.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

// The crate is allowed to reach into the shared song model for future
// integration work; keep the dependency wired even while unused.
#[allow(unused_imports)]
use fs_model as _;

pub mod buffer;
pub mod looper;
pub mod pitch;
pub mod recorder;
pub mod stretch;

pub use buffer::EditBuffer;
pub use looper::{LooperPlugin, LooperProcessor};
pub use pitch::{detect_notes, detect_pitch, snap_to_scale, NoteSegment, Scale};
pub use recorder::{RecorderPlugin, RecorderProcessor};
pub use stretch::{pitch_shift, reverse_reverb, time_stretch};

/// Registers the editor's utility plugins into `registry`.
///
/// Returns the number of plugins that were accepted (duplicates are rejected
/// by [`fs_plugin_api::Registry::register`] and not counted).
pub fn register_all(registry: &mut fs_plugin_api::Registry) -> usize {
    recorder::register(registry) + looper::register(registry)
}

#[cfg(test)]
mod tests;
