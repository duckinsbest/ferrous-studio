//! FL Studio project (`.flp`) container reader — **best effort**.
//!
//! ## What this module actually does
//!
//! The `.flp` container is only informally documented (PyFLP / FLParser /
//! monad.fm notes). This module implements the parts that are verifiable and
//! **explicitly does not claim full fidelity**.
//!
//! ### Container
//! A file begins with `FLhd` (header: `format u16`, `n_channels u16`,
//! `ppq u16`) followed by `FLdt` (the event stream). Both chunks carry a
//! little-endian `u32` length.
//!
//! ### Event framing
//! Each event is: a variable-length id, a type byte, then a payload.
//! * Id: one byte when the high bit is clear; otherwise two bytes where
//!   `id = (b0 & 0x7F) | (b1 << 7)` (the standard community encoding).
//! * Type byte: consumed, then the payload length is taken from the known
//!   length table below (the type byte alone is not trusted).
//! * Text payloads are NUL-terminated and word-aligned.
//! * `FLP_Notes` payloads are length-prefixed data blobs.
//!
//! Ids absent from the table have an unknown length, so the iterator stops
//! cleanly with [`FormatError::UnknownEvent`] — it never guesses.
//!
//! ### Events decoded into [`fs_model::Song`]
//! | id  | name          | decode                                   |
//! |-----|---------------|------------------------------------------|
//! | 156 | `FLP_Tempo`   | BPM (word; ≤1000 read as-is, else ÷1000) |
//! | 21  | `FLP_ChanType`| channel type                             |
//! | 64  | `FLP_NewChan` | channel creation                         |
//! | 28  | `FLP_ChanName`| channel name (text)                      |
//! | 203 | `FLP_PatName` | pattern name (text)                      |
//! | 202 | `FLP_PatLength`| pattern length (ticks → beats)          |
//! | 224 | `FLP_Notes`   | note records (12 bytes each)             |
//! | 66  | `FLP_Color`   | channel colour (0x00BBGGRR)              |
//! | 204 | `FLP_PatNum`  | active pattern index                     |
//! | 9   | `FLP_LoopActive` | loop enabled                          |
//! | 10  | `FLP_LoopBegin`  | loop start (ticks → beats)            |
//! | 11  | `FLP_LoopEnd`    | loop end (ticks → beats)              |
//! | 199 | `FLP_Version` | file version                             |
//!
//! Every other table entry (generic `0`, `1`, `2`, `3`, `4`) is skipped and,
//! with [`read_flp_with_unknowns`], preserved verbatim in
//! [`FlpUnknowns::events`].

use crate::{le_u16, le_u32, FormatError, Result};
use fs_model::{Channel, ChannelKind, Note, Pattern, Song, SynthSettings};

/* ─────────────────────────── event id constants ──────────────────────── */

/// Loop-active flag (byte).
pub const FLP_LOOP_ACTIVE: u16 = 9;
/// Loop start, ticks (dword).
pub const FLP_LOOP_BEGIN: u16 = 10;
/// Loop end, ticks (dword).
pub const FLP_LOOP_END: u16 = 11;
/// Channel type (byte).
pub const FLP_CHAN_TYPE: u16 = 21;
/// Channel name (text).
pub const FLP_CHAN_NAME: u16 = 28;
/// New channel (byte index).
pub const FLP_NEW_CHAN: u16 = 64;
/// Channel colour, `0x00BBGGRR` (dword).
pub const FLP_COLOR: u16 = 66;
/// Tempo (word).
pub const FLP_TEMPO: u16 = 156;
/// File version (dword).
pub const FLP_VERSION: u16 = 199;
/// Pattern length, ticks (word).
pub const FLP_PAT_LENGTH: u16 = 202;
/// Pattern name (text).
pub const FLP_PAT_NAME: u16 = 203;
/// Active pattern index (word).
pub const FLP_PAT_NUM: u16 = 204;
/// Note data blob (length-prefixed).
pub const FLP_NOTES: u16 = 224;

/* ───────────────────────────── event model ───────────────────────────── */

/// Payload shape for a known event id.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Spec {
    /// Fixed payload length in bytes.
    Fixed(usize),
    /// NUL-terminated, word-aligned text.
    Text,
    /// `u32` length prefix followed by that many bytes.
    Data,
}

/// Length table for the event ids this module understands or can skip.
fn spec_for(id: u16) -> Option<Spec> {
    Some(match id {
        FLP_LOOP_ACTIVE => Spec::Fixed(1),
        FLP_LOOP_BEGIN | FLP_LOOP_END => Spec::Fixed(4),
        FLP_CHAN_TYPE => Spec::Fixed(1),
        FLP_CHAN_NAME => Spec::Text,
        FLP_NEW_CHAN => Spec::Fixed(1),
        FLP_COLOR => Spec::Fixed(4),
        FLP_TEMPO => Spec::Fixed(2),
        FLP_VERSION => Spec::Fixed(4),
        FLP_PAT_LENGTH => Spec::Fixed(2),
        FLP_PAT_NAME => Spec::Text,
        FLP_PAT_NUM => Spec::Fixed(2),
        FLP_NOTES => Spec::Data,
        // generic, preserved-but-undecoded
        0 | 1 => Spec::Fixed(1),
        2 | 4 => Spec::Fixed(4),
        3 => Spec::Text,
        _ => return None,
    })
}

/// Reads a variable-length event id at `pos`.
fn read_event_id(b: &[u8], pos: usize) -> Result<(u16, usize)> {
    let b0 = *b.get(pos).ok_or(FormatError::Truncated)?;
    if b0 & 0x80 != 0 {
        let b1 = *b.get(pos + 1).ok_or(FormatError::Truncated)?;
        let id = ((b0 & 0x7F) as u16) | ((b1 as u16) << 7);
        Ok((id, pos + 2))
    } else {
        Ok((b0 as u16, pos + 1))
    }
}

/// Iterator over `(id, payload)` pairs in an `FLdt` event stream.
///
/// Yields [`FormatError`] once on malformed input or an unknown id, then
/// terminates. Never panics.
pub struct EventIter<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> EventIter<'a> {
    /// Creates an iterator over the given event-stream bytes.
    pub fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// Byte offset consumed so far.
    pub fn position(&self) -> usize {
        self.pos
    }

    /// Pulls the next event, if any.
    pub fn next_event(&mut self) -> Option<Result<(u16, &'a [u8])>> {
        if self.pos >= self.data.len() {
            return None;
        }
        match self.step() {
            Ok(v) => Some(Ok(v)),
            Err(e) => {
                self.pos = self.data.len();
                Some(Err(e))
            }
        }
    }

    fn step(&mut self) -> Result<(u16, &'a [u8])> {
        let (id, after_id) = read_event_id(self.data, self.pos)?;
        // type byte
        let _type = *self.data.get(after_id).ok_or(FormatError::Truncated)?;
        let mut p = after_id + 1;

        let spec = spec_for(id).ok_or(FormatError::UnknownEvent(id))?;
        let payload: &'a [u8] = match spec {
            Spec::Fixed(n) => {
                let end = p.checked_add(n).ok_or(FormatError::Truncated)?;
                let s = self.data.get(p..end).ok_or(FormatError::Truncated)?;
                p = end;
                s
            }
            Spec::Text => {
                let start = p;
                let mut i = start;
                while i < self.data.len() && self.data[i] != 0 {
                    i += 1;
                }
                let s = self.data.get(start..i).ok_or(FormatError::Truncated)?;
                // consume terminator + word alignment
                let mut end = i;
                if end < self.data.len() {
                    end += 1; // NUL
                }
                if (end - start) % 2 == 1 {
                    end = end.saturating_add(1).min(self.data.len());
                }
                p = end;
                s
            }
            Spec::Data => {
                let len = le_u32(self.data, p)? as usize;
                p += 4;
                let end = p.checked_add(len).ok_or(FormatError::Truncated)?;
                let s = self.data.get(p..end).ok_or(FormatError::Truncated)?;
                p = end;
                s
            }
        };
        self.pos = p;
        Ok((id, payload))
    }
}

impl<'a> Iterator for EventIter<'a> {
    type Item = Result<(u16, &'a [u8])>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_event()
    }
}

/* ─────────────────────────────── header ──────────────────────────────── */

/// Parsed `FLhd` header fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlpHeader {
    /// File format version group (the `format` field).
    pub format: u16,
    /// Number of channels declared by the header.
    pub channels: u16,
    /// Pulses (ticks) per quarter note.
    pub ppq: u16,
}

/// Summary information about an `.flp` file.
#[derive(Debug, Clone, PartialEq)]
pub struct FlpInfo {
    /// `FLP_Version` event value, or the header format if absent.
    pub version: u32,
    /// Channel count from the header.
    pub channels: u16,
    /// Pulses per quarter note from the header.
    pub ppq: u16,
    /// Number of events successfully walked in the `FLdt` stream.
    pub event_count: usize,
    /// Tempo in BPM, or `120.0` if no tempo event was found.
    pub tempo: f32,
}

/// Events the decoder walked but did not interpret, preserved verbatim.
#[derive(Debug, Clone, PartialEq)]
pub struct FlpUnknowns {
    /// `(event id, raw payload bytes)` in stream order.
    pub events: Vec<(u16, Vec<u8>)>,
}

/// Splits an `.flp` buffer into header and `FLdt` body.
fn split_container(bytes: &[u8]) -> Result<(FlpHeader, &[u8])> {
    if bytes.len() < 8 {
        return Err(FormatError::Truncated);
    }
    if &bytes[0..4] != b"FLhd" {
        return Err(FormatError::BadMagic);
    }
    let hlen = le_u32(bytes, 4)? as usize;
    if hlen < 6 {
        return Err(FormatError::Truncated);
    }
    let fmt = le_u16(bytes, 8)?;
    let channels = le_u16(bytes, 10)?;
    let ppq = le_u16(bytes, 12)?;
    let header = FlpHeader {
        format: fmt,
        channels,
        ppq,
    };

    let dt = 8usize.checked_add(hlen).ok_or(FormatError::Truncated)?;
    if dt + 8 > bytes.len() {
        return Err(FormatError::Truncated);
    }
    if &bytes[dt..dt + 4] != b"FLdt" {
        return Err(FormatError::BadMagic);
    }
    let dlen = le_u32(bytes, dt + 4)? as usize;
    let body_start = dt + 8;
    let body_end = body_start.checked_add(dlen).ok_or(FormatError::Truncated)?;
    if body_end > bytes.len() {
        return Err(FormatError::Truncated);
    }
    Ok((header, &bytes[body_start..body_end]))
}

/// Decodes a tempo word into BPM.
fn decode_tempo(raw: u16) -> f32 {
    let v = raw as f32;
    if v <= 1000.0 {
        v
    } else {
        v / 1000.0
    }
}

/// Decodes note records: 12 bytes each — `pos u32, len u32, key u8, vel u8,
/// flags u16`, positions/lengths in ticks.
fn decode_notes(data: &[u8], ppq: u16) -> Vec<Note> {
    let tpb = ppq.max(1) as f32;
    let mut out = Vec::new();
    let mut i = 0usize;
    while i + 12 <= data.len() {
        let pos = u32::from_le_bytes([data[i], data[i + 1], data[i + 2], data[i + 3]]);
        let len = u32::from_le_bytes([data[i + 4], data[i + 5], data[i + 6], data[i + 7]]);
        let key = data[i + 8];
        let vel = data[i + 9];
        // data[i+10..i+12] = flags, currently unused
        out.push(Note {
            pitch: key.min(127),
            start: pos as f32 / tpb,
            length: (len.max(1)) as f32 / tpb,
            velocity: vel.clamp(1, 127),
        });
        i += 12;
    }
    out
}

/// Applies a decoded event to the in-progress song.
fn apply_event(song: &mut Song, ppq: u16, id: u16, data: &[u8], unknowns: &mut FlpUnknowns) {
    let tpb = ppq.max(1) as f32;
    match id {
        FLP_TEMPO => {
            if let Ok(raw) = le_u16(data, 0) {
                song.bpm = decode_tempo(raw);
            }
        }
        FLP_VERSION => {
            if let Ok(v) = le_u32(data, 0) {
                let _ = v; // surfaced through `flp_info`
            }
        }
        FLP_NEW_CHAN => {
            let idx = data.first().copied().unwrap_or(0) as u32;
            let mut ch = Channel::new(
                idx,
                format!("channel {idx}"),
                ChannelKind::Synth(SynthSettings::default()),
            );
            ch.mixer_track = (song.channels.len()).min(song.mixer.tracks.len().saturating_sub(1));
            song.channels.push(ch);
        }
        FLP_CHAN_TYPE => {
            // type is retained only as metadata; no song field maps to it
            if let Some(&t) = data.first() {
                if let Some(ch) = song.channels.last_mut() {
                    // Heuristic: type 2 (automation) has no direct analogue;
                    // default channels stay synth. Record nothing destructive.
                    let _ = t;
                    if ch.name.is_empty() {
                        ch.name = String::from("channel");
                    }
                }
            }
        }
        FLP_CHAN_NAME => {
            let name = String::from_utf8_lossy(data).to_string();
            if let Some(ch) = song.channels.last_mut() {
                ch.name = name;
            }
        }
        FLP_PAT_NAME => {
            let name = String::from_utf8_lossy(data).to_string();
            if let Some(p) = song.patterns.last_mut() {
                p.name = name;
            }
        }
        FLP_PAT_LENGTH => {
            if let Ok(raw) = le_u16(data, 0) {
                if let Some(p) = song.patterns.last_mut() {
                    p.length = raw as f32 / tpb;
                }
            }
        }
        FLP_NOTES => {
            let notes = decode_notes(data, ppq);
            if let Some(p) = song.patterns.last_mut() {
                p.notes.extend(notes);
            }
        }
        FLP_COLOR => {
            if let Ok(v) = le_u32(data, 0) {
                let r = (v & 0xFF) as u8;
                let g = ((v >> 8) & 0xFF) as u8;
                let b = ((v >> 16) & 0xFF) as u8;
                if let Some(ch) = song.channels.last_mut() {
                    ch.color = [r, g, b];
                }
            }
        }
        FLP_PAT_NUM => {
            if let Ok(raw) = le_u16(data, 0) {
                // keep the pattern list valid; active pattern is advisory
                if raw as usize >= song.patterns.len() {
                    while song.patterns.len() <= raw as usize {
                        let id = song.patterns.len() as u32 + 1;
                        let mut p = Pattern::new(id, format!("pattern {id}"));
                        p.length = song.length;
                        song.patterns.push(p);
                    }
                }
            }
        }
        FLP_LOOP_ACTIVE => {
            song.loop_enabled = data.first().copied().unwrap_or(0) != 0;
        }
        FLP_LOOP_BEGIN => {
            if let Ok(v) = le_u32(data, 0) {
                song.loop_start = v as f32 / tpb;
            }
        }
        FLP_LOOP_END => {
            if let Ok(v) = le_u32(data, 0) {
                song.loop_end = v as f32 / tpb;
            }
        }
        other => {
            unknowns.events.push((other, data.to_vec()));
        }
    }
}

/// Reads an `.flp` buffer into a [`Song`], discarding undecoded events.
///
/// See the module docs for exactly which events are decoded and the
/// explicit non-fidelity note.
pub fn read_flp(bytes: &[u8]) -> Result<Song> {
    read_flp_with_unknowns(bytes).map(|(song, _)| song)
}

/// Reads an `.flp` buffer and also returns the events that were skipped.
pub fn read_flp_with_unknowns(bytes: &[u8]) -> Result<(Song, FlpUnknowns)> {
    let (header, body) = split_container(bytes)?;
    let mut song = Song::new_empty();
    song.name = String::from("imported");
    song.channels.clear();
    let mut unknowns = FlpUnknowns { events: Vec::new() };

    for ev in EventIter::new(body) {
        let (id, data) = ev?;
        apply_event(&mut song, header.ppq, id, data, &mut unknowns);
    }

    song.next_id = song.next_id.max(2);
    Ok((song, unknowns))
}

/// Reads summary information without building a [`Song`].
pub fn flp_info(bytes: &[u8]) -> Result<FlpInfo> {
    let (header, body) = split_container(bytes)?;
    let mut version = header.format as u32;
    let mut tempo = 120.0f32;
    let mut count = 0usize;
    let mut saw_tempo = false;

    for ev in EventIter::new(body) {
        let (id, data) = ev?;
        count += 1;
        match id {
            FLP_VERSION => {
                if let Ok(v) = le_u32(data, 0) {
                    version = v;
                }
            }
            FLP_TEMPO => {
                if let Ok(raw) = le_u16(data, 0) {
                    if !saw_tempo {
                        tempo = decode_tempo(raw);
                        saw_tempo = true;
                    }
                }
            }
            _ => {}
        }
    }

    Ok(FlpInfo {
        version,
        channels: header.channels,
        ppq: header.ppq,
        event_count: count,
        tempo,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Appends one event to an `FLdt` body for tests.
    fn push_event(out: &mut Vec<u8>, id: u16, ty: u8, payload: &[u8]) {
        if id > 0x7F {
            out.push(0x80 | (id & 0x7F) as u8);
            out.push((id >> 7) as u8);
        } else {
            out.push(id as u8);
        }
        out.push(ty);
        match spec_for(id) {
            Some(Spec::Text) => {
                out.extend_from_slice(payload);
                out.push(0);
                if (payload.len() + 1) % 2 == 1 {
                    out.push(0);
                }
            }
            Some(Spec::Data) => {
                out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
                out.extend_from_slice(payload);
            }
            _ => out.extend_from_slice(payload),
        }
    }

    fn build_flp() -> Vec<u8> {
        let mut body = Vec::new();
        // tempo 128 BPM
        push_event(&mut body, FLP_TEMPO, 1, &128u16.to_le_bytes());
        // channel 0
        push_event(&mut body, FLP_NEW_CHAN, 0, &[0]);
        push_event(&mut body, FLP_CHAN_TYPE, 0, &[0]);
        push_event(&mut body, FLP_CHAN_NAME, 3, b"Lead");
        push_event(&mut body, FLP_COLOR, 2, &0x0000_FF00u32.to_le_bytes()); // green in BGR => [0,255,0]
                                                                            // pattern name + length (16 beats at ppq 96 => 1536 ticks)
        push_event(&mut body, FLP_PAT_NAME, 3, b"Verse");
        push_event(&mut body, FLP_PAT_LENGTH, 1, &1536u16.to_le_bytes());
        // one note: pos 0, len 96 ticks (=1 beat), key 60, vel 100
        let mut note = Vec::new();
        note.extend_from_slice(&0u32.to_le_bytes());
        note.extend_from_slice(&96u32.to_le_bytes());
        note.push(60);
        note.push(100);
        note.extend_from_slice(&0u16.to_le_bytes());
        push_event(&mut body, FLP_NOTES, 4, &note);
        // loop
        push_event(&mut body, FLP_LOOP_ACTIVE, 0, &[1]);
        push_event(&mut body, FLP_LOOP_BEGIN, 2, &0u32.to_le_bytes());
        push_event(&mut body, FLP_LOOP_END, 2, &1536u32.to_le_bytes());
        // version
        push_event(&mut body, FLP_VERSION, 2, &0x0000_0001u32.to_le_bytes());

        let mut out = Vec::new();
        out.extend_from_slice(b"FLhd");
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes()); // format
        out.extend_from_slice(&1u16.to_le_bytes()); // channels
        out.extend_from_slice(&96u16.to_le_bytes()); // ppq
        out.extend_from_slice(b"FLdt");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn parse_synthetic_flp() {
        let bytes = build_flp();
        let song = read_flp(&bytes).expect("parse flp");

        assert!((song.bpm - 128.0).abs() < 1e-3, "bpm {}", song.bpm);
        assert_eq!(song.channels.len(), 1);
        assert_eq!(song.channels[0].name, "Lead");
        assert_eq!(song.channels[0].color, [0, 255, 0]);
        assert_eq!(song.patterns[0].name, "Verse");
        assert!((song.patterns[0].length - 16.0).abs() < 1e-4);
        assert_eq!(song.patterns[0].notes.len(), 1);
        let n = song.patterns[0].notes[0];
        assert_eq!(n.pitch, 60);
        assert_eq!(n.velocity, 100);
        assert!((n.start - 0.0).abs() < 1e-4);
        assert!((n.length - 1.0).abs() < 1e-4);
        assert!(song.loop_enabled);
        assert!((song.loop_end - 16.0).abs() < 1e-4);
    }

    #[test]
    fn info_matches() {
        let info = flp_info(&build_flp()).expect("info");
        assert_eq!(info.ppq, 96);
        assert_eq!(info.channels, 1);
        assert_eq!(info.version, 1);
        assert!((info.tempo - 128.0).abs() < 1e-3);
        assert!(info.event_count >= 10);
    }

    #[test]
    fn unknowns_preserved() {
        let mut body = Vec::new();
        push_event(&mut body, FLP_TEMPO, 1, &120u16.to_le_bytes());
        // generic id 2 (dword) is preserved but not decoded
        push_event(&mut body, 2, 2, &0xDEAD_BEEFu32.to_le_bytes());
        let mut out = Vec::new();
        out.extend_from_slice(b"FLhd");
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&96u16.to_le_bytes());
        out.extend_from_slice(b"FLdt");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);

        let (song, unknowns) = read_flp_with_unknowns(&out).expect("parse");
        assert!((song.bpm - 120.0).abs() < 1e-3);
        assert_eq!(unknowns.events.len(), 1);
        assert_eq!(unknowns.events[0].0, 2);
        assert_eq!(unknowns.events[0].1, 0xDEAD_BEEFu32.to_le_bytes().to_vec());
    }

    #[test]
    fn unknown_id_errors_cleanly() {
        let mut body = Vec::new();
        // id 999 is not in the table
        body.push(0x80 | (999u16 & 0x7F) as u8);
        body.push((999u16 >> 7) as u8);
        body.push(0);
        let mut out = Vec::new();
        out.extend_from_slice(b"FLhd");
        out.extend_from_slice(&6u32.to_le_bytes());
        out.extend_from_slice(&0u16.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&96u16.to_le_bytes());
        out.extend_from_slice(b"FLdt");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);

        match read_flp(&out) {
            Err(FormatError::UnknownEvent(999)) => {}
            other => panic!("expected UnknownEvent(999), got {other:?}"),
        }
    }

    #[test]
    fn truncated_is_err_not_panic() {
        let bytes = build_flp();
        for cut in 0..bytes.len() {
            let _ = read_flp(&bytes[..cut]);
            let _ = flp_info(&bytes[..cut]);
        }
        assert!(read_flp(b"FLhd").is_err());
        assert!(read_flp(b"XXXX\x06\x00\x00\x00").is_err());
    }

    #[test]
    fn fuzz_corrupted_flp() {
        let valid = build_flp();
        let mut state = 0xA5A5_1234u32;
        for _ in 0..200 {
            let mut v = valid.clone();
            for _ in 0..5 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let idx = (state as usize) % v.len();
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                v[idx] = (state >> 24) as u8;
            }
            let res = std::panic::catch_unwind(|| {
                let _ = read_flp(&v);
                let _ = flp_info(&v);
            });
            assert!(res.is_ok(), "panicked on corrupted input");
        }
    }
}
