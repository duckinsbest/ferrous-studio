//! Control-rate audio transport between the host and a sandboxed worker.
//!
//! # Trade-off: socket instead of shared memory
//!
//! The obvious transport for audio is a shared-memory ring buffer: the host
//! writes a block, the worker reads it, and no copy or syscall happens on the
//! hot path. That is what a production audio sandbox would do.
//!
//! Shared memory in Rust needs `mmap`, `memfd_create` and atomic index
//! management — all of it `unsafe`, all of it a place where a bug in the
//! worker can scribble over the host's heap. This crate is `forbid(unsafe_code)`
//! on purpose: it is the piece that is supposed to *contain* a misbehaving
//! plugin, so it must not itself be the source of the memory corruption.
//!
//! The transport is therefore a `UnixStream` carrying a fixed 16-byte header
//! and interleaved `f32` samples. A socket costs one `read` plus one `write`
//! syscall per block (plus the wakeup), roughly 2–6 µs on a modern desktop for
//! a 512-frame stereo block. At a 128-frame block size and 48 kHz that is
//! 375 blocks per second, so the transport overhead lands in the low single
//! digits of percent of one core. For a control-rate sandbox — a plugin that
//! is being isolated because it is untrusted or unstable, not because it is on
//! the fast path of the main instrument rack — that is the correct exchange:
//! safety and simplicity bought with a syscall budget.
//!
//! Blocks larger than [`MAX_FRAMES`] are rejected rather than truncated.

use std::io::{self, Read, Write};

/// Magic bytes at the head of every frame: `FSB1`.
pub const FRAME_MAGIC: [u8; 4] = *b"FSB1";

/// Hard cap on the number of frames in one [`Frame`].
///
/// Checked *before* any allocation so a hostile or corrupt header cannot make
/// the receiver reserve gigabytes.
pub const MAX_FRAMES: usize = 8192;

/// Size of the frame header in bytes: magic (4) + sequence (8) + frames (4).
pub const HEADER_BYTES: usize = 16;

/// One stereo block of audio travelling across the sandbox boundary.
#[derive(Debug, Clone, PartialEq)]
pub struct Frame {
    /// Monotonic block counter, used to drop stale or reordered replies.
    pub seq: u64,
    /// Frame count; always equal to `left.len()` and `right.len()`.
    pub frames: u32,
    /// Left channel samples.
    pub left: Vec<f32>,
    /// Right channel samples.
    pub right: Vec<f32>,
}

impl Frame {
    /// Builds a frame from two equally sized channels.
    ///
    /// The frame count is taken from the shorter channel; the caller is
    /// expected to hand in matching lengths.
    pub fn new(seq: u64, left: Vec<f32>, right: Vec<f32>) -> Self {
        let frames = left.len().min(right.len()) as u32;
        Self {
            seq,
            frames,
            left,
            right,
        }
    }

    /// A silent frame of `frames` samples.
    pub fn silent(seq: u64, frames: usize) -> Self {
        let n = frames.min(MAX_FRAMES);
        Self {
            seq,
            frames: n as u32,
            left: vec![0.0; n],
            right: vec![0.0; n],
        }
    }

    /// True when the declared frame count matches both channel buffers.
    pub fn is_consistent(&self) -> bool {
        let n = self.frames as usize;
        n <= MAX_FRAMES && self.left.len() == n && self.right.len() == n
    }

    /// Length of the frame in samples per channel.
    pub fn len(&self) -> usize {
        self.frames as usize
    }

    /// True when the frame carries no samples.
    pub fn is_empty(&self) -> bool {
        self.frames == 0
    }
}

fn invalid(msg: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg)
}

/// Writes one frame: header, then interleaved `f32` little-endian samples.
///
/// Returns [`io::ErrorKind::InvalidInput`] when the frame is inconsistent or
/// larger than [`MAX_FRAMES`]. The body is written in fixed 2 KiB chunks so a
/// single block never allocates.
pub fn write_frame<W: Write + ?Sized>(w: &mut W, f: &Frame) -> io::Result<()> {
    if !f.is_consistent() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "inconsistent frame",
        ));
    }
    let mut head = [0u8; HEADER_BYTES];
    head[0..4].copy_from_slice(&FRAME_MAGIC);
    head[4..12].copy_from_slice(&f.seq.to_le_bytes());
    head[12..16].copy_from_slice(&f.frames.to_le_bytes());
    w.write_all(&head)?;

    const CHUNK_FRAMES: usize = 256;
    let mut buf = [0u8; CHUNK_FRAMES * 8];
    let n = f.frames as usize;
    let mut i = 0;
    while i < n {
        let take = (n - i).min(CHUNK_FRAMES);
        for k in 0..take {
            let o = k * 8;
            buf[o..o + 4].copy_from_slice(&f.left[i + k].to_le_bytes());
            buf[o + 4..o + 8].copy_from_slice(&f.right[i + k].to_le_bytes());
        }
        w.write_all(&buf[..take * 8])?;
        i += take;
    }
    Ok(())
}

/// Reads one frame, rejecting hostile headers before allocating.
///
/// A frame count above [`MAX_FRAMES`] is a protocol violation, not a request
/// for memory, and returns [`io::ErrorKind::InvalidData`] immediately.
pub fn read_frame<R: Read + ?Sized>(r: &mut R) -> io::Result<Frame> {
    let mut head = [0u8; HEADER_BYTES];
    r.read_exact(&mut head)?;
    if head[0..4] != FRAME_MAGIC {
        return Err(invalid("bad frame magic"));
    }
    let seq = u64::from_le_bytes(head[4..12].try_into().unwrap());
    let frames = u32::from_le_bytes(head[12..16].try_into().unwrap());
    let n = frames as usize;
    if n > MAX_FRAMES {
        return Err(invalid("frame count exceeds cap"));
    }

    let mut left = vec![0.0f32; n];
    let mut right = vec![0.0f32; n];
    const CHUNK_FRAMES: usize = 256;
    let mut buf = [0u8; CHUNK_FRAMES * 8];
    let mut i = 0;
    while i < n {
        let take = (n - i).min(CHUNK_FRAMES);
        r.read_exact(&mut buf[..take * 8])?;
        for k in 0..take {
            let o = k * 8;
            left[i + k] = f32::from_le_bytes(buf[o..o + 4].try_into().unwrap());
            right[i + k] = f32::from_le_bytes(buf[o + 4..o + 8].try_into().unwrap());
        }
        i += take;
    }
    Ok(Frame {
        seq,
        frames,
        left,
        right,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::os::unix::net::UnixStream;
    use std::thread;

    fn ramp(n: usize, seq: u64) -> Frame {
        Frame {
            seq,
            frames: n as u32,
            left: (0..n).map(|i| i as f32 * 0.5).collect(),
            right: (0..n).map(|i| -(i as f32) * 0.25).collect(),
        }
    }

    #[test]
    fn roundtrip_through_vec() {
        let f = ramp(257, 42);
        let mut bytes = Vec::new();
        write_frame(&mut bytes, &f).unwrap();
        assert_eq!(bytes.len(), HEADER_BYTES + 257 * 8);
        assert_eq!(&bytes[0..4], b"FSB1");

        let mut cursor = std::io::Cursor::new(&bytes[..]);
        let back = read_frame(&mut cursor).unwrap();
        assert_eq!(back, f);
        assert_eq!(cursor.position() as usize, bytes.len());
    }

    #[test]
    fn roundtrip_through_unix_stream() {
        let (mut a, mut b) = UnixStream::pair().unwrap();
        let f = ramp(512, 7);
        let expected = f.clone();
        let t = thread::spawn(move || {
            write_frame(&mut a, &f).unwrap();
            a.flush().unwrap();
        });
        let got = read_frame(&mut b).unwrap();
        t.join().unwrap();
        assert_eq!(got, expected);
    }

    #[test]
    fn empty_frame_roundtrips() {
        let f = Frame::silent(1, 0);
        let mut bytes = Vec::new();
        write_frame(&mut bytes, &f).unwrap();
        assert_eq!(bytes.len(), HEADER_BYTES);
        let back = read_frame(&mut std::io::Cursor::new(&bytes[..])).unwrap();
        assert_eq!(back, f);
        assert!(back.is_empty());
    }

    #[test]
    fn truncated_header_is_error() {
        let bytes = b"FSB";
        let err = read_frame(&mut std::io::Cursor::new(&bytes[..])).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn truncated_body_is_error() {
        let f = ramp(64, 3);
        let mut bytes = Vec::new();
        write_frame(&mut bytes, &f).unwrap();
        bytes.truncate(bytes.len() - 16);
        let err = read_frame(&mut std::io::Cursor::new(&bytes[..])).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof);
    }

    #[test]
    fn hostile_frame_count_rejected_before_alloc() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FSB1");
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&u32::MAX.to_le_bytes());
        let err = read_frame(&mut std::io::Cursor::new(&bytes[..])).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(err.to_string().contains("cap"));
    }

    #[test]
    fn just_over_cap_rejected() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"FSB1");
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&((MAX_FRAMES as u32) + 1).to_le_bytes());
        assert!(read_frame(&mut std::io::Cursor::new(&bytes[..])).is_err());
    }

    #[test]
    fn bad_magic_rejected() {
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"XXXX");
        bytes.extend_from_slice(&1u64.to_le_bytes());
        bytes.extend_from_slice(&4u32.to_le_bytes());
        bytes.extend_from_slice(&[0u8; 32]);
        let err = read_frame(&mut std::io::Cursor::new(&bytes[..])).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
    }

    #[test]
    fn inconsistent_frame_refuses_to_write() {
        let f = Frame {
            seq: 0,
            frames: 4,
            left: vec![0.0; 4],
            right: vec![0.0; 2],
        };
        assert!(!f.is_consistent());
        let mut bytes = Vec::new();
        let err = write_frame(&mut bytes, &f).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
    }

    #[test]
    fn oversize_frame_refuses_to_write() {
        let f = Frame {
            seq: 0,
            frames: (MAX_FRAMES + 1) as u32,
            left: vec![0.0; MAX_FRAMES + 1],
            right: vec![0.0; MAX_FRAMES + 1],
        };
        let mut bytes = Vec::new();
        assert!(write_frame(&mut bytes, &f).is_err());
    }

    #[test]
    fn samples_are_little_endian() {
        let f = Frame {
            seq: 1,
            frames: 1,
            left: vec![1.0],
            right: vec![-2.0],
        };
        let mut bytes = Vec::new();
        write_frame(&mut bytes, &f).unwrap();
        assert_eq!(
            &bytes[HEADER_BYTES..HEADER_BYTES + 4],
            &1.0f32.to_le_bytes()
        );
        assert_eq!(
            &bytes[HEADER_BYTES + 4..HEADER_BYTES + 8],
            &(-2.0f32).to_le_bytes()
        );
    }
}
