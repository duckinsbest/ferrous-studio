//! The request/response messages spoken across the sandbox boundary.
//!
//! Encoding is hand-written and deliberately boring: one tag byte, then the
//! fields in declaration order, little-endian. No length prefix is stored in
//! the payload itself — [`encode`] produces a self-contained buffer, and
//! [`write_message`] adds a 4-byte length when the bytes have to survive a
//! stream.
//!
//! Decoding is strict: every field is bounds-checked, every string length is
//! capped, and trailing bytes are a protocol violation. A hostile peer gets an
//! `Option::None`, never a panic and never an allocation it did not earn.

use crate::ipc::{self, Frame};
use std::io::{self, Read, Write};

/// Largest message accepted by [`read_message`], in bytes.
///
/// One full [`Frame`] at [`ipc::MAX_FRAMES`] is 64 KiB, so a megabyte leaves
/// generous headroom for state blobs without inviting a memory bomb.
pub const MAX_MESSAGE: usize = 1 << 20;

/// Longest plugin id accepted from the wire.
pub const MAX_ID_LEN: usize = 4096;

/// Longest error string accepted from the wire.
pub const MAX_ERROR_LEN: usize = 64 * 1024;

/// Tag byte for [`Request::Hello`].
pub const TAG_HELLO: u8 = 0;
/// Tag byte for [`Request::Prepare`].
pub const TAG_PREPARE: u8 = 1;
/// Tag byte for [`Request::Param`].
pub const TAG_PARAM: u8 = 2;
/// Tag byte for [`Request::Process`].
pub const TAG_PROCESS: u8 = 3;
/// Tag byte for [`Request::State`].
pub const TAG_STATE: u8 = 4;
/// Tag byte for [`Request::Shutdown`].
pub const TAG_SHUTDOWN: u8 = 5;

/// Tag byte for [`Response::Ready`].
pub const TAG_READY: u8 = 0x80;
/// Tag byte for [`Response::Processed`].
pub const TAG_PROCESSED: u8 = 0x81;
/// Tag byte for [`Response::State`].
pub const TAG_STATE_REPLY: u8 = 0x82;
/// Tag byte for [`Response::Error`].
pub const TAG_ERROR: u8 = 0x83;

/// A message from the host to a worker.
#[derive(Debug, Clone, PartialEq)]
pub enum Request {
    /// First message after the channel is established: announces the audio
    /// format. Answered with [`Response::Ready`].
    Hello {
        /// Device sample rate in Hz.
        sample_rate: f32,
        /// Maximum frames per block.
        block: usize,
    },
    /// Re-arms the plugin after a sample-rate or block-size change.
    Prepare {
        /// Device sample rate in Hz.
        sample_rate: f32,
        /// Maximum frames per block.
        block: usize,
    },
    /// Sets one parameter by stable id.
    Param {
        /// Stable parameter id.
        id: u32,
        /// Already-sanitised value.
        value: f32,
    },
    /// Renders one block in place; the reply carries the result.
    Process(Frame),
    /// Asks for the plugin's serialised preset state.
    State,
    /// Asks the worker to exit cleanly.
    Shutdown,
}

/// A message from a worker back to the host.
#[derive(Debug, Clone, PartialEq)]
pub enum Response {
    /// The worker is up and speaking the right ABI.
    Ready {
        /// ABI version the worker was built against.
        abi_version: u32,
        /// Plugin id the worker actually loaded.
        id: String,
    },
    /// The rendered block, same sequence number as the request.
    Processed(Frame),
    /// Serialised preset state.
    State(Vec<u8>),
    /// The worker could not service the request.
    Error(String),
}

impl Request {
    /// Tag byte this request encodes as.
    pub fn tag(&self) -> u8 {
        match self {
            Request::Hello { .. } => TAG_HELLO,
            Request::Prepare { .. } => TAG_PREPARE,
            Request::Param { .. } => TAG_PARAM,
            Request::Process(_) => TAG_PROCESS,
            Request::State => TAG_STATE,
            Request::Shutdown => TAG_SHUTDOWN,
        }
    }
}

impl Response {
    /// Tag byte this response encodes as.
    pub fn tag(&self) -> u8 {
        match self {
            Response::Ready { .. } => TAG_READY,
            Response::Processed(_) => TAG_PROCESSED,
            Response::State(_) => TAG_STATE_REPLY,
            Response::Error(_) => TAG_ERROR,
        }
    }
}

fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    let bytes = s.as_bytes();
    put_u32(out, bytes.len() as u32);
    out.extend_from_slice(bytes);
}

/// Encodes a request into a self-contained buffer.
pub fn encode(req: &Request) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.push(req.tag());
    match req {
        Request::Hello { sample_rate, block } | Request::Prepare { sample_rate, block } => {
            put_f32(&mut out, *sample_rate);
            put_u32(&mut out, *block as u32);
        }
        Request::Param { id, value } => {
            put_u32(&mut out, *id);
            put_f32(&mut out, *value);
        }
        Request::Process(frame) => {
            // Frames are always internally consistent; a malformed one can
            // only come from a bug here, so fall back to an empty block
            // rather than panicking on the encode path.
            let empty = Frame::silent(frame.seq, 0);
            let f = if frame.is_consistent() { frame } else { &empty };
            let mut body = Vec::with_capacity(ipc::HEADER_BYTES + f.len() * 8);
            if ipc::write_frame(&mut body, f).is_err() {
                body.clear();
                let _ = ipc::write_frame(&mut body, &empty);
            }
            out.extend_from_slice(&body);
        }
        Request::State | Request::Shutdown => {}
    }
    out
}

/// Decodes a request, or `None` if the bytes are malformed in any way.
pub fn decode(bytes: &[u8]) -> Option<Request> {
    let mut cur = io::Cursor::new(bytes);
    let tag = read_u8(&mut cur)?;
    let req = match tag {
        TAG_HELLO => Request::Hello {
            sample_rate: read_f32(&mut cur)?,
            block: read_u32(&mut cur)? as usize,
        },
        TAG_PREPARE => Request::Prepare {
            sample_rate: read_f32(&mut cur)?,
            block: read_u32(&mut cur)? as usize,
        },
        TAG_PARAM => Request::Param {
            id: read_u32(&mut cur)?,
            value: read_f32(&mut cur)?,
        },
        TAG_PROCESS => Request::Process(ipc::read_frame(&mut cur).ok()?),
        TAG_STATE => Request::State,
        TAG_SHUTDOWN => Request::Shutdown,
        _ => return None,
    };
    if cur.position() as usize != bytes.len() {
        return None;
    }
    Some(req)
}

/// Encodes a response into a self-contained buffer.
pub fn encode_response(res: &Response) -> Vec<u8> {
    let mut out = Vec::with_capacity(64);
    out.push(res.tag());
    match res {
        Response::Ready { abi_version, id } => {
            put_u32(&mut out, *abi_version);
            put_str(&mut out, id);
        }
        Response::Processed(frame) => {
            let empty = Frame::silent(frame.seq, 0);
            let f = if frame.is_consistent() { frame } else { &empty };
            let mut body = Vec::with_capacity(ipc::HEADER_BYTES + f.len() * 8);
            if ipc::write_frame(&mut body, f).is_err() {
                body.clear();
                let _ = ipc::write_frame(&mut body, &empty);
            }
            out.extend_from_slice(&body);
        }
        Response::State(data) => {
            let n = data.len().min(MAX_MESSAGE);
            put_u32(&mut out, n as u32);
            out.extend_from_slice(&data[..n]);
        }
        Response::Error(msg) => {
            let n = msg.len().min(MAX_ERROR_LEN);
            put_u32(&mut out, n as u32);
            out.extend_from_slice(&msg.as_bytes()[..n]);
        }
    }
    out
}

/// Decodes a response, or `None` if the bytes are malformed in any way.
pub fn decode_response(bytes: &[u8]) -> Option<Response> {
    let mut cur = io::Cursor::new(bytes);
    let tag = read_u8(&mut cur)?;
    let res = match tag {
        TAG_READY => Response::Ready {
            abi_version: read_u32(&mut cur)?,
            id: read_str(&mut cur, MAX_ID_LEN)?,
        },
        TAG_PROCESSED => Response::Processed(ipc::read_frame(&mut cur).ok()?),
        TAG_STATE_REPLY => {
            let n = read_u32(&mut cur)? as usize;
            if n > MAX_MESSAGE {
                return None;
            }
            Response::State(read_bytes(&mut cur, n)?.to_vec())
        }
        TAG_ERROR => Response::Error(read_str(&mut cur, MAX_ERROR_LEN)?),
        _ => return None,
    };
    if cur.position() as usize != bytes.len() {
        return None;
    }
    Some(res)
}

/// Writes a length-prefixed message to a stream.
pub fn write_message<W: Write + ?Sized>(w: &mut W, payload: &[u8]) -> io::Result<()> {
    if payload.len() > MAX_MESSAGE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "message exceeds cap",
        ));
    }
    w.write_all(&(payload.len() as u32).to_le_bytes())?;
    w.write_all(payload)
}

/// Reads a length-prefixed message, or `None` on a clean end of stream.
///
/// A partial length prefix or a declared length above [`MAX_MESSAGE`] is an
/// error; the caller should treat the channel as broken.
pub fn read_message<R: Read + ?Sized>(r: &mut R) -> io::Result<Option<Vec<u8>>> {
    let mut len = [0u8; 4];
    match r.read_exact(&mut len) {
        Ok(()) => {}
        Err(e) if e.kind() == io::ErrorKind::UnexpectedEof => return Ok(None),
        Err(e) => return Err(e),
    }
    let n = u32::from_le_bytes(len) as usize;
    if n == 0 || n > MAX_MESSAGE {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "message length out of range",
        ));
    }
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf)?;
    Ok(Some(buf))
}

/// Encodes and writes one request, length-prefixed.
pub fn write_request<W: Write + ?Sized>(w: &mut W, req: &Request) -> io::Result<()> {
    write_message(w, &encode(req))
}

/// Reads and decodes one request, length-prefixed.
pub fn read_request<R: Read + ?Sized>(r: &mut R) -> io::Result<Option<Request>> {
    match read_message(r)? {
        None => Ok(None),
        Some(bytes) => decode(&bytes).map(Some).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "malformed request payload")
        }),
    }
}

/// Encodes and writes one response, length-prefixed.
pub fn write_response<W: Write + ?Sized>(w: &mut W, res: &Response) -> io::Result<()> {
    write_message(w, &encode_response(res))
}

/// Reads and decodes one response, length-prefixed.
pub fn read_response<R: Read + ?Sized>(r: &mut R) -> io::Result<Option<Response>> {
    match read_message(r)? {
        None => Ok(None),
        Some(bytes) => decode_response(&bytes).map(Some).ok_or_else(|| {
            io::Error::new(io::ErrorKind::InvalidData, "malformed response payload")
        }),
    }
}

fn read_u8<R: Read + ?Sized>(r: &mut R) -> Option<u8> {
    let mut b = [0u8; 1];
    r.read_exact(&mut b).ok()?;
    Some(b[0])
}

fn read_u32<R: Read + ?Sized>(r: &mut R) -> Option<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(u32::from_le_bytes(b))
}

fn read_f32<R: Read + ?Sized>(r: &mut R) -> Option<f32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b).ok()?;
    Some(f32::from_le_bytes(b))
}

fn read_bytes<R: Read + ?Sized>(r: &mut R, n: usize) -> Option<Vec<u8>> {
    let mut buf = vec![0u8; n];
    r.read_exact(&mut buf).ok()?;
    Some(buf)
}

fn read_str<R: Read + ?Sized>(r: &mut R, cap: usize) -> Option<String> {
    let n = read_u32(r)? as usize;
    if n > cap {
        return None;
    }
    let bytes = read_bytes(r, n)?;
    String::from_utf8(bytes).ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frame() -> Frame {
        Frame {
            seq: 9,
            frames: 4,
            left: vec![0.1, 0.2, 0.3, 0.4],
            right: vec![-0.1, -0.2, -0.3, -0.4],
        }
    }

    #[test]
    fn hello_roundtrip() {
        let r = Request::Hello {
            sample_rate: 48_000.0,
            block: 512,
        };
        assert_eq!(decode(&encode(&r)), Some(r));
    }

    #[test]
    fn prepare_roundtrip() {
        let r = Request::Prepare {
            sample_rate: 44_100.0,
            block: 128,
        };
        assert_eq!(decode(&encode(&r)), Some(r));
    }

    #[test]
    fn param_roundtrip() {
        let r = Request::Param {
            id: 7,
            value: -12.5,
        };
        assert_eq!(decode(&encode(&r)), Some(r));
    }

    #[test]
    fn process_roundtrip() {
        let r = Request::Process(frame());
        assert_eq!(decode(&encode(&r)), Some(r));
    }

    #[test]
    fn state_and_shutdown_roundtrip() {
        assert_eq!(decode(&encode(&Request::State)), Some(Request::State));
        assert_eq!(
            decode(&encode(&Request::Shutdown)),
            Some(Request::Shutdown)
        );
    }

    #[test]
    fn response_variants_roundtrip() {
        let cases = vec![
            Response::Ready {
                abi_version: 1,
                id: String::from("studio.ferrous.gain"),
            },
            Response::Processed(frame()),
            Response::State(vec![1, 2, 3, 4, 5]),
            Response::Error(String::from("boom")),
        ];
        for res in cases {
            assert_eq!(decode_response(&encode_response(&res)), Some(res));
        }
    }

    #[test]
    fn tags_are_distinct() {
        assert_ne!(TAG_HELLO, TAG_READY);
        assert_eq!(Request::State.tag(), TAG_STATE);
        assert_eq!(
            Response::Error(String::new()).tag(),
            TAG_ERROR
        );
    }

    #[test]
    fn empty_input_rejected() {
        assert_eq!(decode(&[]), None);
        assert_eq!(decode_response(&[]), None);
    }

    #[test]
    fn unknown_tag_rejected() {
        assert_eq!(decode(&[0x7f]), None);
        assert_eq!(decode_response(&[0x00]), None);
    }

    #[test]
    fn trailing_bytes_rejected() {
        let mut bytes = encode(&Request::State);
        bytes.push(0);
        assert_eq!(decode(&bytes), None);
    }

    #[test]
    fn truncated_hello_rejected() {
        let bytes = encode(&Request::Hello {
            sample_rate: 1.0,
            block: 4,
        });
        for cut in 1..bytes.len() {
            assert_eq!(decode(&bytes[..cut]), None, "cut at {cut}");
        }
    }

    #[test]
    fn hostile_string_length_rejected() {
        // Ready with a 4 GiB id length.
        let mut bytes = vec![TAG_READY];
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode_response(&bytes), None);
    }

    #[test]
    fn over_cap_id_rejected() {
        let mut bytes = vec![TAG_READY];
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&((MAX_ID_LEN as u32) + 1).to_le_bytes());
        bytes.extend_from_slice(b"abcd");
        assert_eq!(decode_response(&bytes), None);
    }

    #[test]
    fn non_utf8_id_rejected() {
        let mut bytes = vec![TAG_READY];
        bytes.extend_from_slice(&1u32.to_le_bytes());
        bytes.extend_from_slice(&2u32.to_le_bytes());
        bytes.extend_from_slice(&[0xff, 0xfe]);
        assert_eq!(decode_response(&bytes), None);
    }

    #[test]
    fn hostile_process_frame_rejected() {
        let mut bytes = vec![TAG_PROCESS];
        bytes.extend_from_slice(b"FSB1");
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        assert_eq!(decode(&bytes), None);
    }

    #[test]
    fn message_framing_roundtrip() {
        let req = Request::Param { id: 1, value: 0.5 };
        let mut buf = Vec::new();
        write_request(&mut buf, &req).unwrap();
        let mut cur = io::Cursor::new(buf);
        assert_eq!(read_request(&mut cur).unwrap(), Some(req));
    }

    #[test]
    fn message_length_cap_enforced() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&((MAX_MESSAGE as u32) + 1).to_le_bytes());
        let mut cur = io::Cursor::new(buf);
        let err = read_message(&mut cur).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn zero_length_message_rejected() {
        let mut cur = io::Cursor::new(0u32.to_le_bytes().to_vec());
        assert!(read_message(&mut cur).is_err());
    }

    #[test]
    fn clean_eof_is_none() {
        let mut cur = io::Cursor::new(Vec::new());
        assert_eq!(read_message(&mut cur).unwrap(), None);
        assert_eq!(read_request(&mut cur).unwrap(), None);
    }

    #[test]
    fn malformed_payload_is_error() {
        let mut buf = Vec::new();
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf.extend_from_slice(&[0x7f, 0x7f]);
        let mut cur = io::Cursor::new(buf);
        assert!(read_request(&mut cur).is_err());
    }

    #[test]
    fn process_over_stream() {
        use std::os::unix::net::UnixStream;
        use std::thread;

        let (mut a, mut b) = UnixStream::pair().unwrap();
        let req = Request::Process(frame());
        let expected = req.clone();
        let t = thread::spawn(move || {
            write_request(&mut a, &req).unwrap();
            a.flush().unwrap();
        });
        let got = read_request(&mut b).unwrap().unwrap();
        t.join().unwrap();
        assert_eq!(got, expected);
    }
}
