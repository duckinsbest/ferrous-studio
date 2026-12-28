//! MIDI device I/O and wire-format parsing.
//!
//! Everything in this module degrades gracefully when no MIDI stack is
//! available: listing returns an empty vector and opening a port returns an
//! error rather than panicking.

use std::sync::mpsc::Sender;

/// A MIDI port advertised by the host MIDI stack.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MidiPort {
    /// Index of the port in the direction-specific list (`0..n`).
    pub index: usize,
    /// Human readable port name as reported by the driver.
    pub name: String,
    /// `true` for an input port, `false` for an output port.
    pub is_input: bool,
}

/// Enumerates every available MIDI input and output port.
///
/// Returns an empty vector when no MIDI backend can be initialised (headless
/// CI, container without ALSA, …). Never panics.
pub fn list_ports() -> Vec<MidiPort> {
    let mut out = Vec::new();

    if let Ok(input) = midir::MidiInput::new("fs-input-enum") {
        for (index, port) in input.ports().iter().enumerate() {
            if let Ok(name) = input.port_name(port) {
                out.push(MidiPort {
                    index,
                    name,
                    is_input: true,
                });
            }
        }
    }

    if let Ok(output) = midir::MidiOutput::new("fs-input-enum") {
        for (index, port) in output.ports().iter().enumerate() {
            if let Ok(name) = output.port_name(port) {
                out.push(MidiPort {
                    index,
                    name,
                    is_input: false,
                });
            }
        }
    }

    out
}

/// A parsed MIDI message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MidiMessage {
    /// Note start. `velocity` is always `1..=127`.
    NoteOn {
        /// Channel, `0..=15`.
        channel: u8,
        /// MIDI note number, `0..=127`.
        note: u8,
        /// MIDI velocity, `1..=127`.
        velocity: u8,
    },
    /// Note release. Also produced for a note-on with velocity zero.
    NoteOff {
        /// Channel, `0..=15`.
        channel: u8,
        /// MIDI note number, `0..=127`.
        note: u8,
    },
    /// Continuous controller change.
    ControlChange {
        /// Channel, `0..=15`.
        channel: u8,
        /// Controller number, `0..=127`.
        controller: u8,
        /// Controller value, `0..=127`.
        value: u8,
    },
    /// Pitch bend in `-8192..=8191`, zero centred.
    PitchBend {
        /// Channel, `0..=15`.
        channel: u8,
        /// Bend amount.
        value: i16,
    },
    /// Program (patch) change.
    ProgramChange {
        /// Channel, `0..=15`.
        channel: u8,
        /// Program number, `0..=127`.
        program: u8,
    },
    /// System real-time clock tick (0xF8).
    Clock,
    /// System real-time start (0xFA).
    Start,
    /// System real-time stop (0xFC).
    Stop,
    /// System real-time continue (0xFB).
    Continue,
    /// Anything this crate does not model, kept verbatim.
    Unknown(Vec<u8>),
}

impl MidiMessage {
    /// Encodes the message as raw MIDI bytes.
    pub fn to_bytes(&self) -> Vec<u8> {
        match self {
            MidiMessage::NoteOn {
                channel,
                note,
                velocity,
            } => vec![0x90 | (channel & 0x0F), note & 0x7F, velocity & 0x7F],
            MidiMessage::NoteOff { channel, note } => {
                vec![0x80 | (channel & 0x0F), note & 0x7F, 0x40]
            }
            MidiMessage::ControlChange {
                channel,
                controller,
                value,
            } => vec![0xB0 | (channel & 0x0F), controller & 0x7F, value & 0x7F],
            MidiMessage::PitchBend { channel, value } => {
                let raw = (*value as i32 + 8192).clamp(0, 16383) as u16;
                vec![
                    0xE0 | (channel & 0x0F),
                    (raw & 0x7F) as u8,
                    ((raw >> 7) & 0x7F) as u8,
                ]
            }
            MidiMessage::ProgramChange { channel, program } => {
                vec![0xC0 | (channel & 0x0F), program & 0x7F]
            }
            MidiMessage::Clock => vec![0xF8],
            MidiMessage::Start => vec![0xFA],
            MidiMessage::Stop => vec![0xFC],
            MidiMessage::Continue => vec![0xFB],
            MidiMessage::Unknown(bytes) => bytes.clone(),
        }
    }

    /// Channel the message belongs to, if any.
    pub fn channel(&self) -> Option<u8> {
        match self {
            MidiMessage::NoteOn { channel, .. }
            | MidiMessage::NoteOff { channel, .. }
            | MidiMessage::ControlChange { channel, .. }
            | MidiMessage::PitchBend { channel, .. }
            | MidiMessage::ProgramChange { channel, .. } => Some(*channel),
            _ => None,
        }
    }
}

/// Number of data bytes that follow a given status byte.
fn data_len(status: u8) -> Option<usize> {
    match status & 0xF0 {
        0x80 | 0x90 | 0xA0 | 0xB0 | 0xE0 => Some(2),
        0xC0 | 0xD0 => Some(1),
        _ => match status {
            0xF1 | 0xF3 => Some(1),
            0xF2 => Some(2),
            0xF6 => Some(0),
            _ => None,
        },
    }
}

fn build(status: u8, data: &[u8]) -> Option<MidiMessage> {
    let channel = status & 0x0F;
    match status & 0xF0 {
        0x80 => Some(MidiMessage::NoteOff {
            channel,
            note: data[0] & 0x7F,
        }),
        0x90 => {
            let note = data[0] & 0x7F;
            let velocity = data[1] & 0x7F;
            if velocity == 0 {
                Some(MidiMessage::NoteOff { channel, note })
            } else {
                Some(MidiMessage::NoteOn {
                    channel,
                    note,
                    velocity,
                })
            }
        }
        0xB0 => Some(MidiMessage::ControlChange {
            channel,
            controller: data[0] & 0x7F,
            value: data[1] & 0x7F,
        }),
        0xC0 => Some(MidiMessage::ProgramChange {
            channel,
            program: data[0] & 0x7F,
        }),
        0xE0 => {
            let raw = (((data[1] & 0x7F) as i16) << 7) | (data[0] & 0x7F) as i16;
            Some(MidiMessage::PitchBend {
                channel,
                value: raw - 8192,
            })
        }
        _ => {
            let mut v = Vec::with_capacity(1 + data.len());
            v.push(status);
            v.extend_from_slice(data);
            Some(MidiMessage::Unknown(v))
        }
    }
}

fn next_message(bytes: &[u8], running: &mut Option<u8>) -> Option<(MidiMessage, usize)> {
    let status = *bytes.first()?;

    // System real-time bytes may appear anywhere and are always one byte.
    if status >= 0xF8 {
        let msg = match status {
            0xF8 => MidiMessage::Clock,
            0xFA => MidiMessage::Start,
            0xFB => MidiMessage::Continue,
            0xFC => MidiMessage::Stop,
            other => MidiMessage::Unknown(vec![other]),
        };
        return Some((msg, 1));
    }

    // SysEx runs until the end-of-exclusive byte.
    if status == 0xF0 {
        let mut end = 1;
        while end < bytes.len() && bytes[end] != 0xF7 {
            end += 1;
        }
        if end < bytes.len() {
            end += 1;
        }
        return Some((MidiMessage::Unknown(bytes[..end].to_vec()), end));
    }

    if status >= 0x80 {
        if status >= 0xF0 {
            let len = data_len(status)?;
            if bytes.len() < 1 + len {
                return None;
            }
            let mut v = Vec::with_capacity(1 + len);
            v.push(status);
            v.extend_from_slice(&bytes[1..1 + len]);
            *running = None;
            return Some((MidiMessage::Unknown(v), 1 + len));
        }

        let len = data_len(status)?;
        if bytes.len() < 1 + len {
            return None;
        }
        let msg = build(status, &bytes[1..1 + len])?;
        *running = Some(status);
        return Some((msg, 1 + len));
    }

    // Data byte: only valid when a running status is in effect.
    let status = (*running)?;
    let len = data_len(status)?;
    if len == 0 || bytes.len() < len {
        return None;
    }
    let msg = build(status, &bytes[..len])?;
    Some((msg, len))
}

/// Parses the first MIDI message in `bytes`.
///
/// Returns `None` for empty, truncated or otherwise malformed input. A leading
/// data byte is accepted when it follows a status byte earlier in the same
/// slice (running status); use [`parse_with_status`] to carry running status
/// across packets.
pub fn parse(bytes: &[u8]) -> Option<MidiMessage> {
    let mut running = None;
    parse_with_status(bytes, &mut running)
}

/// Parses the first message in `bytes`, carrying running status across calls.
pub fn parse_with_status(bytes: &[u8], running: &mut Option<u8>) -> Option<MidiMessage> {
    next_message(bytes, running).map(|(msg, _)| msg)
}

/// Parses every message contained in a single MIDI packet.
///
/// Running status is honoured within the packet.
pub fn parse_all(bytes: &[u8]) -> Vec<MidiMessage> {
    let mut running = None;
    let mut out = Vec::new();
    let mut offset = 0usize;
    while offset < bytes.len() {
        match next_message(&bytes[offset..], &mut running) {
            Some((msg, used)) if used > 0 => {
                out.push(msg);
                offset += used;
            }
            _ => break,
        }
    }
    out
}

/// A live MIDI input connection.
pub struct MidiInput {
    connection: Option<midir::MidiInputConnection<()>>,
    /// Name of the port this connection is bound to.
    pub name: String,
}

impl MidiInput {
    /// Opens the input port at `port_index` and forwards parsed messages to
    /// `tx` on a background thread owned by `midir`.
    ///
    /// Returns an error when no MIDI backend exists or the index is out of
    /// range.
    pub fn open(port_index: usize, tx: Sender<MidiMessage>) -> anyhow::Result<Self> {
        let input = midir::MidiInput::new("fs-input")
            .map_err(|e| anyhow::anyhow!("midi backend unavailable: {e:?}"))?;
        let ports = input.ports();
        let port = ports
            .get(port_index)
            .ok_or_else(|| anyhow::anyhow!("no midi input port at index {port_index}"))?;
        let name = input
            .port_name(port)
            .unwrap_or_else(|_| String::from("unknown"));

        let connection = input
            .connect(
                port,
                "fs-input-read",
                move |_stamp, data, _| {
                    for msg in parse_all(data) {
                        if tx.send(msg).is_err() {
                            break;
                        }
                    }
                },
                (),
            )
            .map_err(|e| anyhow::anyhow!("midi connect failed: {e:?}"))?;

        Ok(Self {
            connection: Some(connection),
            name,
        })
    }

    /// Name of the bound port.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Closes the connection.
    pub fn close(mut self) {
        if let Some(conn) = self.connection.take() {
            conn.close();
        }
    }
}

/// A live MIDI output connection.
pub struct MidiOutput {
    connection: Option<midir::MidiOutputConnection>,
    /// Name of the bound port.
    pub name: String,
}

impl MidiOutput {
    /// Opens the output port at `port_index`.
    pub fn open(port_index: usize) -> anyhow::Result<Self> {
        let output = midir::MidiOutput::new("fs-input")
            .map_err(|e| anyhow::anyhow!("midi backend unavailable: {e:?}"))?;
        let ports = output.ports();
        let port = ports
            .get(port_index)
            .ok_or_else(|| anyhow::anyhow!("no midi output port at index {port_index}"))?;
        let name = output
            .port_name(port)
            .unwrap_or_else(|_| String::from("unknown"));

        let connection = output
            .connect(port, "fs-input-write")
            .map_err(|e| anyhow::anyhow!("midi connect failed: {e:?}"))?;

        Ok(Self {
            connection: Some(connection),
            name,
        })
    }

    /// Name of the bound port.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Sends one message.
    pub fn send(&mut self, msg: &MidiMessage) -> anyhow::Result<()> {
        let bytes = msg.to_bytes();
        match self.connection.as_mut() {
            Some(conn) => conn
                .send(&bytes)
                .map_err(|e| anyhow::anyhow!("midi send failed: {e:?}")),
            None => Err(anyhow::anyhow!("midi output is closed")),
        }
    }

    /// Closes the connection.
    pub fn close(mut self) {
        if let Some(conn) = self.connection.take() {
            conn.close();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn note_on_and_off() {
        assert_eq!(
            parse(&[0x90, 60, 100]),
            Some(MidiMessage::NoteOn {
                channel: 0,
                note: 60,
                velocity: 100
            })
        );
        assert_eq!(
            parse(&[0x83, 36, 0]),
            Some(MidiMessage::NoteOff {
                channel: 3,
                note: 36
            })
        );
        // velocity zero is a note-off
        assert_eq!(
            parse(&[0x91, 64, 0]),
            Some(MidiMessage::NoteOff {
                channel: 1,
                note: 64
            })
        );
    }

    #[test]
    fn control_change() {
        assert_eq!(
            parse(&[0xB2, 7, 99]),
            Some(MidiMessage::ControlChange {
                channel: 2,
                controller: 7,
                value: 99
            })
        );
    }

    #[test]
    fn pitch_bend_centre_and_extremes() {
        assert_eq!(
            parse(&[0xE0, 0x00, 0x40]),
            Some(MidiMessage::PitchBend {
                channel: 0,
                value: 0
            })
        );
        assert_eq!(
            parse(&[0xE0, 0x00, 0x00]),
            Some(MidiMessage::PitchBend {
                channel: 0,
                value: -8192
            })
        );
        assert_eq!(
            parse(&[0xE5, 0x7F, 0x7F]),
            Some(MidiMessage::PitchBend {
                channel: 5,
                value: 8191
            })
        );
    }

    #[test]
    fn program_change() {
        assert_eq!(
            parse(&[0xC7, 12]),
            Some(MidiMessage::ProgramChange {
                channel: 7,
                program: 12
            })
        );
    }

    #[test]
    fn realtime_messages() {
        assert_eq!(parse(&[0xF8]), Some(MidiMessage::Clock));
        assert_eq!(parse(&[0xFA]), Some(MidiMessage::Start));
        assert_eq!(parse(&[0xFB]), Some(MidiMessage::Continue));
        assert_eq!(parse(&[0xFC]), Some(MidiMessage::Stop));
        assert_eq!(parse(&[0xFE]), Some(MidiMessage::Unknown(vec![0xFE])));
    }

    #[test]
    fn running_status_across_packet() {
        let msgs = parse_all(&[0x90, 60, 100, 62, 90, 64, 80]);
        assert_eq!(msgs.len(), 3);
        assert!(matches!(
            msgs[0],
            MidiMessage::NoteOn {
                note: 60,
                velocity: 100,
                ..
            }
        ));
        assert!(matches!(msgs[1], MidiMessage::NoteOn { note: 62, .. }));
        assert!(matches!(msgs[2], MidiMessage::NoteOn { note: 64, .. }));

        // carried status between calls
        let mut status = Some(0x90u8);
        assert_eq!(
            parse_with_status(&[70, 100], &mut status),
            Some(MidiMessage::NoteOn {
                channel: 0,
                note: 70,
                velocity: 100
            })
        );
    }

    #[test]
    fn unknown_messages_survive() {
        assert_eq!(
            parse(&[0xA0, 60, 100]),
            Some(MidiMessage::Unknown(vec![0xA0, 60, 100]))
        );
        assert_eq!(
            parse(&[0xF2, 1, 2]),
            Some(MidiMessage::Unknown(vec![0xF2, 1, 2]))
        );
        assert_eq!(
            parse(&[0xF0, 0x7E, 0x7F, 0x09, 0xF7]),
            Some(MidiMessage::Unknown(vec![0xF0, 0x7E, 0x7F, 0x09, 0xF7]))
        );
    }

    #[test]
    fn malformed_input_is_rejected() {
        assert_eq!(parse(&[]), None);
        assert_eq!(parse(&[0x90]), None);
        assert_eq!(parse(&[0x90, 60]), None);
        assert_eq!(parse(&[0xC0]), None);
        assert_eq!(parse(&[0x60, 100]), None);
        assert_eq!(parse(&[0xF4]), None);
        assert!(parse_all(&[0x90, 60]).is_empty());
    }

    #[test]
    fn roundtrip_bytes() {
        let cases = [
            MidiMessage::NoteOn {
                channel: 3,
                note: 55,
                velocity: 77,
            },
            MidiMessage::NoteOff {
                channel: 0,
                note: 1,
            },
            MidiMessage::ControlChange {
                channel: 9,
                controller: 7,
                value: 42,
            },
            MidiMessage::PitchBend {
                channel: 1,
                value: -1234,
            },
            MidiMessage::ProgramChange {
                channel: 2,
                program: 5,
            },
            MidiMessage::Clock,
            MidiMessage::Start,
            MidiMessage::Stop,
            MidiMessage::Continue,
        ];
        for msg in cases {
            let bytes = msg.to_bytes();
            assert_eq!(parse(&bytes), Some(msg.clone()), "roundtrip {msg:?}");
        }
    }

    #[test]
    fn channel_accessor() {
        assert_eq!(
            MidiMessage::NoteOn {
                channel: 4,
                note: 1,
                velocity: 1
            }
            .channel(),
            Some(4)
        );
        assert_eq!(MidiMessage::Clock.channel(), None);
    }

    #[test]
    fn hardware_paths_do_not_panic() {
        let _ = list_ports();
        let (tx, _rx) = std::sync::mpsc::channel();
        assert!(MidiInput::open(usize::MAX, tx).is_err());
        assert!(MidiOutput::open(usize::MAX).is_err());
    }
}
