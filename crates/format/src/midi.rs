//! Standard MIDI File (SMF) reader and writer.
//!
//! Supported on read: formats 0, 1 and 2; `MThd`/`MTrk` chunks; running
//! status; variable-length quantities; tempo (`0x51`), time-signature
//! (`0x58`) and track-name (`0x03`) meta events; note on/off, program change
//! and control change channel messages. SysEx and other meta/channel events
//! are retained as [`MidiEventKind::Other`] without interpretation.
//!
//! The writer produces a format-0 file at 480 PPQN.

use crate::{be_u16, be_u32, FormatError, Result};
use fs_model::Note;

/// One parsed track.
#[derive(Debug, Clone, PartialEq)]
pub struct Track {
    /// Track name from a `0x03` meta event, if present.
    pub name: String,
    /// Events in file order. Deltas are relative ticks, as stored.
    pub events: Vec<MidiEvent>,
}

/// A single MIDI event with its delta time in ticks.
#[derive(Debug, Clone, PartialEq)]
pub struct MidiEvent {
    /// Ticks since the previous event in this track.
    pub delta: u32,
    /// The event payload.
    pub kind: MidiEventKind,
}

/// Interpreted MIDI event kinds.
#[derive(Debug, Clone, PartialEq)]
pub enum MidiEventKind {
    /// Note on with non-zero velocity.
    NoteOn { channel: u8, key: u8, velocity: u8 },
    /// Note off (or note on with velocity 0).
    NoteOff { channel: u8, key: u8, velocity: u8 },
    /// Program change.
    ProgramChange { channel: u8, program: u8 },
    /// Control change.
    ControlChange {
        channel: u8,
        controller: u8,
        value: u8,
    },
    /// Tempo meta event, microseconds per quarter note.
    Tempo(u32),
    /// Time signature meta event.
    TimeSignature {
        numerator: u8,
        denominator: u8,
        clocks: u8,
        thirty_seconds: u8,
    },
    /// Track name meta event.
    TrackName(String),
    /// End of track meta event.
    EndOfTrack,
    /// Any other event: raw status byte and data bytes.
    Other { status: u8, data: Vec<u8> },
}

/// A parsed MIDI file.
#[derive(Debug, Clone, PartialEq)]
pub struct MidiFile {
    /// SMF format: 0, 1 or 2.
    pub format: u16,
    /// Raw division field (PPQN, or SMPTE encoding when bit 15 is set).
    pub division: u16,
    /// Parsed tracks.
    pub tracks: Vec<Track>,
    /// Tempo from the first tempo meta event, or 500_000 (120 BPM) if absent.
    pub tempo_us_per_beat: u32,
}

impl MidiFile {
    /// Tempo as beats per minute.
    pub fn bpm(&self) -> f32 {
        if self.tempo_us_per_beat == 0 {
            return 120.0;
        }
        60_000_000.0 / self.tempo_us_per_beat as f32
    }
}

/// Reads a variable-length quantity, returning `(value, bytes_consumed)`.
fn read_vlq(b: &[u8], mut pos: usize) -> Result<(u32, usize)> {
    let start = pos;
    let mut value: u32 = 0;
    for _ in 0..4 {
        let byte = *b.get(pos).ok_or(FormatError::Truncated)?;
        pos += 1;
        value = (value << 7) | (byte & 0x7F) as u32;
        if byte & 0x80 == 0 {
            return Ok((value, pos - start));
        }
    }
    Err(FormatError::Unsupported("VLQ longer than 4 bytes".into()))
}

/// Parses one `MTrk` body.
fn parse_track(body: &[u8]) -> Result<Track> {
    let mut pos = 0usize;
    let mut events = Vec::new();
    let mut name = String::new();
    let mut running: Option<u8> = None;

    while pos < body.len() {
        let (delta, used) = read_vlq(body, pos)?;
        pos += used;

        let byte = *body.get(pos).ok_or(FormatError::Truncated)?;
        let status = if byte < 0x80 {
            // running status: reuse previous status, `byte` is the first data byte
            running.ok_or(FormatError::Unsupported(
                "running status with no prior status".into(),
            ))?
        } else {
            pos += 1;
            if byte < 0xF0 {
                running = Some(byte);
            }
            byte
        };

        let kind = match status {
            0xFF => {
                let meta_type = *body.get(pos).ok_or(FormatError::Truncated)?;
                pos += 1;
                let (len, lused) = read_vlq(body, pos)?;
                pos += lused;
                let len = len as usize;
                let data = body.get(pos..pos + len).ok_or(FormatError::Truncated)?;
                pos += len;
                match meta_type {
                    0x2F => MidiEventKind::EndOfTrack,
                    0x51 if data.len() >= 3 => MidiEventKind::Tempo(
                        ((data[0] as u32) << 16) | ((data[1] as u32) << 8) | data[2] as u32,
                    ),
                    0x58 if data.len() >= 4 => MidiEventKind::TimeSignature {
                        numerator: data[0],
                        denominator: data[1],
                        clocks: data[2],
                        thirty_seconds: data[3],
                    },
                    0x03 => {
                        let s = String::from_utf8_lossy(data)
                            .trim_end_matches('\0')
                            .to_string();
                        name = s.clone();
                        MidiEventKind::TrackName(s)
                    }
                    t => MidiEventKind::Other {
                        status: 0xFF,
                        data: {
                            let mut v = vec![t];
                            v.extend_from_slice(data);
                            v
                        },
                    },
                }
            }
            0xF0 | 0xF7 => {
                let (len, lused) = read_vlq(body, pos)?;
                pos += lused;
                let len = len as usize;
                let data = body.get(pos..pos + len).ok_or(FormatError::Truncated)?;
                pos += len;
                MidiEventKind::Other {
                    status,
                    data: data.to_vec(),
                }
            }
            s if s >= 0x80 && s <= 0xEF => {
                let channel = s & 0x0F;
                let hi = s & 0xF0;
                let n_data = match hi {
                    0xC0 | 0xD0 => 1,
                    _ => 2,
                };
                let mut d = [0u8; 2];
                for slot in d.iter_mut().take(n_data) {
                    *slot = *body.get(pos).ok_or(FormatError::Truncated)?;
                    pos += 1;
                }
                match hi {
                    0x90 if d[1] != 0 => MidiEventKind::NoteOn {
                        channel,
                        key: d[0],
                        velocity: d[1],
                    },
                    0x90 => MidiEventKind::NoteOff {
                        channel,
                        key: d[0],
                        velocity: 0,
                    },
                    0x80 => MidiEventKind::NoteOff {
                        channel,
                        key: d[0],
                        velocity: d[1],
                    },
                    0xC0 => MidiEventKind::ProgramChange {
                        channel,
                        program: d[0],
                    },
                    0xB0 => MidiEventKind::ControlChange {
                        channel,
                        controller: d[0],
                        value: d[1],
                    },
                    _ => MidiEventKind::Other {
                        status,
                        data: d[..n_data].to_vec(),
                    },
                }
            }
            s => MidiEventKind::Other {
                status: s,
                data: Vec::new(),
            },
        };

        let is_eot = kind == MidiEventKind::EndOfTrack;
        events.push(MidiEvent { delta, kind });
        if is_eot {
            break;
        }
    }

    Ok(Track { name, events })
}

/// Reads a Standard MIDI File from `bytes`.
///
/// # Errors
/// * [`FormatError::Truncated`] for a short buffer.
/// * [`FormatError::BadMagic`] if the header is not `MThd`.
/// * [`FormatError::Unsupported`] for bad VLQs or running status without state.
pub fn read_midi(bytes: &[u8]) -> Result<MidiFile> {
    if bytes.len() < 14 {
        return Err(FormatError::Truncated);
    }
    if &bytes[0..4] != b"MThd" {
        return Err(FormatError::BadMagic);
    }
    let hlen = be_u32(bytes, 4)? as usize;
    if hlen < 6 {
        return Err(FormatError::Truncated);
    }
    let format = be_u16(bytes, 8)?;
    let ntrks = be_u16(bytes, 10)? as usize;
    let division = be_u16(bytes, 12)?;

    let mut pos = 8 + hlen;
    let mut tracks = Vec::new();
    let mut tempo_us_per_beat = 500_000u32;

    while pos + 8 <= bytes.len() && tracks.len() < ntrks.max(1) {
        let id = &bytes[pos..pos + 4];
        let len = be_u32(bytes, pos + 4)? as usize;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(len).ok_or(FormatError::Truncated)?;
        if body_end > bytes.len() {
            return Err(FormatError::Truncated);
        }
        if id == b"MTrk" {
            let track = parse_track(&bytes[body_start..body_end])?;
            for ev in &track.events {
                if let MidiEventKind::Tempo(t) = ev.kind {
                    if tempo_us_per_beat == 500_000 {
                        tempo_us_per_beat = t;
                    }
                }
            }
            tracks.push(track);
        }
        pos = body_end;
    }

    Ok(MidiFile {
        format,
        division,
        tracks,
        tempo_us_per_beat,
    })
}

/// Converts every note in `midi` to [`fs_model::Note`] expressed in beats.
///
/// `ticks_per_beat` is the PPQN used for the conversion (the file's own
/// `division` is not consulted, so callers can re-scale). Returns
/// `(channel, note)` pairs in track/file order.
pub fn midi_to_notes(midi: &MidiFile, ticks_per_beat: u32) -> Vec<(u8, Note)> {
    let tpb = ticks_per_beat.max(1) as f32;
    let mut out = Vec::new();

    for track in &midi.tracks {
        let mut abs: u64 = 0;
        // active notes: (channel, key) -> (start_tick, velocity)
        let mut active: Vec<(u8, u8, u64, u8)> = Vec::new();
        for ev in &track.events {
            abs += ev.delta as u64;
            match &ev.kind {
                MidiEventKind::NoteOn {
                    channel,
                    key,
                    velocity,
                } => {
                    active.push((*channel, *key, abs, *velocity));
                }
                MidiEventKind::NoteOff {
                    channel,
                    key,
                    velocity: _,
                } => {
                    if let Some(idx) = active
                        .iter()
                        .position(|(c, k, _, _)| c == channel && k == key)
                    {
                        let (c, k, start, vel) = active.remove(idx);
                        let len_ticks = abs.saturating_sub(start).max(1);
                        out.push((
                            c,
                            Note {
                                pitch: k.min(127),
                                start: start as f32 / tpb,
                                length: len_ticks as f32 / tpb,
                                velocity: vel.clamp(1, 127),
                            },
                        ));
                    }
                }
                _ => {}
            }
        }
        // close any hanging notes at the last tick
        for (c, k, start, vel) in active {
            let len_ticks = abs.saturating_sub(start).max(1);
            out.push((
                c,
                Note {
                    pitch: k.min(127),
                    start: start as f32 / tpb,
                    length: len_ticks as f32 / tpb,
                    velocity: vel.clamp(1, 127),
                },
            ));
        }
    }
    out
}

/// Appends a VLQ to `out`.
fn write_vlq(out: &mut Vec<u8>, mut value: u32) {
    let mut buf = [0u8; 4];
    let mut n = 0;
    loop {
        buf[n] = (value & 0x7F) as u8;
        value >>= 7;
        n += 1;
        if value == 0 {
            break;
        }
    }
    for i in (0..n).rev() {
        let mut b = buf[i];
        if i != 0 {
            b |= 0x80;
        }
        out.push(b);
    }
}

/// Writes `notes` as a format-0 SMF at `bpm`, with an optional track name.
///
/// Notes are sorted by start beat; simultaneous offs are emitted before ons.
/// Uses 480 PPQN and channel 0.
pub fn write_midi(notes: &[Note], bpm: f32, name: &str) -> Vec<u8> {
    const PPQN: u32 = 480;
    let bpm = if bpm.is_finite() && bpm > 0.0 {
        bpm
    } else {
        120.0
    };
    let tempo_us = (60_000_000.0 / bpm).round().clamp(1.0, 0x00FF_FFFF as f32) as u32;

    let mut body = Vec::new();

    // tempo meta
    body.push(0x00);
    body.push(0xFF);
    body.push(0x51);
    body.push(0x03);
    body.push((tempo_us >> 16) as u8);
    body.push((tempo_us >> 8) as u8);
    body.push(tempo_us as u8);

    // track name meta
    let name_bytes = name.as_bytes();
    let name_len = name_bytes.len().min(0x7F);
    body.push(0x00);
    body.push(0xFF);
    body.push(0x03);
    write_vlq(&mut body, name_len as u32);
    body.extend_from_slice(&name_bytes[..name_len]);

    // build (tick, is_off, key, vel) events
    let mut evs: Vec<(u32, bool, u8, u8)> = Vec::new();
    for n in notes {
        let start = (n.start.max(0.0) * PPQN as f32).round() as u32;
        let len = (n.length.max(0.0) * PPQN as f32).round() as u32;
        let end = start.saturating_add(len.max(1));
        evs.push((start, false, n.pitch.min(127), n.velocity.clamp(1, 127)));
        evs.push((end, true, n.pitch.min(127), 0));
    }
    // at the same tick, offs first
    evs.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| b.1.cmp(&a.1)));

    let mut last_tick = 0u32;
    for (tick, is_off, key, vel) in evs {
        let delta = tick.saturating_sub(last_tick);
        last_tick = tick;
        write_vlq(&mut body, delta);
        if is_off {
            body.push(0x80);
            body.push(key);
            body.push(0x40);
        } else {
            body.push(0x90);
            body.push(key);
            body.push(vel);
        }
    }

    // end of track
    write_vlq(&mut body, 0);
    body.push(0xFF);
    body.push(0x2F);
    body.push(0x00);

    let mut out = Vec::new();
    out.extend_from_slice(b"MThd");
    out.extend_from_slice(&6u32.to_be_bytes());
    out.extend_from_slice(&0u16.to_be_bytes()); // format 0
    out.extend_from_slice(&1u16.to_be_bytes()); // one track
    out.extend_from_slice(&(PPQN as u16).to_be_bytes());
    out.extend_from_slice(b"MTrk");
    out.extend_from_slice(&(body.len() as u32).to_be_bytes());
    out.extend_from_slice(&body);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Hand-built format-0 file: one note on at tick 0, off at tick 480.
    fn hand_built() -> Vec<u8> {
        let mut body = Vec::new();
        // delta 0, note on ch0 key 60 vel 100
        body.extend_from_slice(&[0x00, 0x90, 60, 100]);
        // delta 480 (VLQ 0x83 0x60), note off ch0 key 60
        body.extend_from_slice(&[0x83, 0x60, 0x80, 60, 64]);
        // delta 0, end of track
        body.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);

        let mut out = Vec::new();
        out.extend_from_slice(b"MThd");
        out.extend_from_slice(&6u32.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&480u16.to_be_bytes());
        out.extend_from_slice(b"MTrk");
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);
        out
    }

    #[test]
    fn parse_hand_built() {
        let m = read_midi(&hand_built()).expect("parse");
        assert_eq!(m.format, 0);
        assert_eq!(m.division, 480);
        assert_eq!(m.tracks.len(), 1);
        let notes = midi_to_notes(&m, 480);
        assert_eq!(notes.len(), 1);
        let (ch, n) = notes[0];
        assert_eq!(ch, 0);
        assert_eq!(n.pitch, 60);
        assert_eq!(n.velocity, 100);
        assert!((n.start - 0.0).abs() < 1e-6);
        assert!((n.length - 1.0).abs() < 1e-6);
    }

    #[test]
    fn running_status() {
        // note on 60, then running-status note on 64, then running-status note off 60
        let mut body = Vec::new();
        body.extend_from_slice(&[0x00, 0x90, 60, 100]);
        body.extend_from_slice(&[0x00, 64, 90]); // running status 0x90
        body.extend_from_slice(&[0x00, 60, 0]); // running status note on vel 0 => off
        body.extend_from_slice(&[0x00, 0xFF, 0x2F, 0x00]);
        let mut out = Vec::new();
        out.extend_from_slice(b"MThd");
        out.extend_from_slice(&6u32.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&1u16.to_be_bytes());
        out.extend_from_slice(&480u16.to_be_bytes());
        out.extend_from_slice(b"MTrk");
        out.extend_from_slice(&(body.len() as u32).to_be_bytes());
        out.extend_from_slice(&body);

        let m = read_midi(&out).expect("parse");
        let notes = midi_to_notes(&m, 480);
        assert_eq!(notes.len(), 2);
        assert!(notes.iter().any(|(_, n)| n.pitch == 60));
        assert!(notes.iter().any(|(_, n)| n.pitch == 64));
    }

    #[test]
    fn vlq_edge_cases() {
        assert_eq!(read_vlq(&[0x00], 0).unwrap(), (0x00, 1));
        assert_eq!(read_vlq(&[0x7F], 0).unwrap(), (0x7F, 1));
        assert_eq!(read_vlq(&[0x81, 0x00], 0).unwrap(), (0x80, 2));
        assert_eq!(read_vlq(&[0xFF, 0x7F], 0).unwrap(), (0x3FFF, 2));
        assert!(read_vlq(&[0x80], 0).is_err());
        assert!(read_vlq(&[], 0).is_err());
    }

    #[test]
    fn roundtrip_write_read() {
        let notes = vec![
            Note {
                pitch: 60,
                start: 0.0,
                length: 0.5,
                velocity: 100,
            },
            Note {
                pitch: 64,
                start: 0.5,
                length: 1.0,
                velocity: 80,
            },
            Note {
                pitch: 67,
                start: 1.5,
                length: 0.25,
                velocity: 120,
            },
        ];
        let bytes = write_midi(&notes, 128.0, "lead");
        let m = read_midi(&bytes).expect("parse");
        assert_eq!(m.format, 0);
        assert_eq!(m.division, 480);
        assert!((m.bpm() - 128.0).abs() < 0.1);
        assert_eq!(m.tracks[0].name, "lead");

        let got = midi_to_notes(&m, 480);
        assert_eq!(got.len(), notes.len());
        for orig in &notes {
            let found = got
                .iter()
                .find(|(_, n)| n.pitch == orig.pitch)
                .map(|(_, n)| *n)
                .expect("note present");
            assert!((found.start - orig.start).abs() < 1e-4);
            assert!((found.length - orig.length).abs() < 1e-4);
            assert_eq!(found.velocity, orig.velocity);
        }
    }

    #[test]
    fn truncated_is_err_not_panic() {
        let bytes = hand_built();
        for cut in 0..bytes.len() {
            let _ = read_midi(&bytes[..cut]);
        }
        assert!(read_midi(b"MThd\x00\x00").is_err());
        assert!(read_midi(b"XXXX\x00\x00\x00\x06\x00\x00\x00\x01\x01\xe0").is_err());
    }

    #[test]
    fn fuzz_corrupted_midi() {
        let valid = write_midi(
            &[
                Note {
                    pitch: 60,
                    start: 0.0,
                    length: 1.0,
                    velocity: 100,
                },
                Note {
                    pitch: 62,
                    start: 1.0,
                    length: 0.5,
                    velocity: 90,
                },
            ],
            120.0,
            "fuzz",
        );
        let mut state = 0xDEAD_BEEFu32;
        for _ in 0..200 {
            let mut v = valid.clone();
            for _ in 0..4 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let idx = (state as usize) % v.len();
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                v[idx] = (state >> 24) as u8;
            }
            let res = std::panic::catch_unwind(|| {
                if let Ok(m) = read_midi(&v) {
                    let _ = midi_to_notes(&m, 480);
                }
            });
            assert!(res.is_ok(), "panicked on corrupted input");
        }
    }
}
