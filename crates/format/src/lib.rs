//! # fs-format — foreign file import/export
//!
//! Converts foreign audio and project formats into [`fs_model::Song`] and
//! back where the source format allows it.
//!
//! ## Modules
//! * [`wav`]  — RIFF/WAVE PCM & IEEE-float reader and writer.
//! * [`midi`] — Standard MIDI File reader/writer and note extraction.
//! * [`flp`]  — FL Studio project (`.flp`) container reader.
//!
//! Every parser in this crate is bounds-checked and returns [`FormatError`]
//! on malformed input. No parser panics.
//!
//! ## Honesty
//! WAV and MIDI are round-tripped with quantisation-level fidelity. FLP is a
//! *best-effort* importer: only a documented subset of events is decoded and
//! full fidelity is explicitly **not** claimed. See [`flp`] for the list.

#![forbid(unsafe_code)]

pub mod flp;
pub mod midi;
pub mod wav;

use std::fmt;

/// Errors produced by every parser in this crate.
///
/// All variants are non-panicking: malformed input surfaces here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FormatError {
    /// The buffer ended before the structure was complete.
    Truncated,
    /// A magic/ident field did not match the expected value.
    BadMagic,
    /// The file is structurally valid but uses a feature not supported.
    Unsupported(String),
    /// An FLP event id with no known payload length was encountered.
    UnknownEvent(u16),
    /// An I/O or allocation-level failure.
    Io(String),
}

impl fmt::Display for FormatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FormatError::Truncated => write!(f, "unexpected end of file"),
            FormatError::BadMagic => write!(f, "bad magic / ident"),
            FormatError::Unsupported(s) => write!(f, "unsupported format: {s}"),
            FormatError::UnknownEvent(id) => write!(f, "unknown FLP event id {id}"),
            FormatError::Io(s) => write!(f, "io error: {s}"),
        }
    }
}

impl std::error::Error for FormatError {}

/// Convenience alias used throughout the crate.
pub type Result<T> = std::result::Result<T, FormatError>;

/* ───────────────────────── small checked readers ─────────────────────── */

/// Read a little-endian `u16` at `off`, bounds-checked.
pub(crate) fn le_u16(b: &[u8], off: usize) -> Result<u16> {
    let s = b.get(off..off + 2).ok_or(FormatError::Truncated)?;
    Ok(u16::from_le_bytes([s[0], s[1]]))
}

/// Read a little-endian `u32` at `off`, bounds-checked.
pub(crate) fn le_u32(b: &[u8], off: usize) -> Result<u32> {
    let s = b.get(off..off + 4).ok_or(FormatError::Truncated)?;
    Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
}

/// Read a big-endian `u16` at `off`, bounds-checked.
pub(crate) fn be_u16(b: &[u8], off: usize) -> Result<u16> {
    let s = b.get(off..off + 2).ok_or(FormatError::Truncated)?;
    Ok(u16::from_be_bytes([s[0], s[1]]))
}

/// Read a big-endian `u32` at `off`, bounds-checked.
pub(crate) fn be_u32(b: &[u8], off: usize) -> Result<u32> {
    let s = b.get(off..off + 4).ok_or(FormatError::Truncated)?;
    Ok(u32::from_be_bytes([s[0], s[1], s[2], s[3]]))
}
