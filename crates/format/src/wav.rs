//! RIFF/WAVE reader and writer.
//!
//! Supported on read:
//! * PCM 8 / 16 / 24 / 32-bit integer
//! * IEEE float 32 / 64-bit
//! * `WAVE_FORMAT_EXTENSIBLE` (resolved through its SubFormat GUID)
//! * any channel count ≥ 1 and any sample rate
//! * extra `LIST`, `fact`, `cue `, … chunks are skipped by size
//!
//! The writer emits canonical PCM RIFF (`fmt ` + `data`).

use crate::{le_u16, le_u32, FormatError, Result};

/// Deinterleaved audio: one `Vec<f32>` per channel, each sample in `-1.0..=1.0`.
#[derive(Debug, Clone, PartialEq)]
pub struct Audio {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// Number of channels (≥ 1).
    pub channels: u16,
    /// One sample vector per channel; all vectors have equal length.
    pub frames: Vec<Vec<f32>>,
}

impl Audio {
    /// Number of frames (samples per channel).
    pub fn frame_count(&self) -> usize {
        self.frames.first().map(|f| f.len()).unwrap_or(0)
    }

    /// Mixes all channels down to a single mono vector (simple average).
    pub fn mono(&self) -> Vec<f32> {
        let n = self.frame_count();
        if self.frames.is_empty() || n == 0 {
            return Vec::new();
        }
        let ch = self.frames.len() as f32;
        let mut out = vec![0.0f32; n];
        for frame in &self.frames {
            for (i, s) in frame.iter().enumerate() {
                out[i] += *s;
            }
        }
        for s in &mut out {
            *s /= ch;
        }
        out
    }

    /// Duration in seconds.
    pub fn duration_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.frame_count() as f32 / self.sample_rate as f32
    }
}

/// Parsed `fmt ` chunk fields needed for decoding.
struct Fmt {
    format: u16,
    channels: u16,
    sample_rate: u32,
    bits: u16,
}

const WAVE_FORMAT_PCM: u16 = 0x0001;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 0x0003;
const WAVE_FORMAT_EXTENSIBLE: u16 = 0xFFFE;

/// Parses a `fmt ` chunk body.
fn parse_fmt(body: &[u8]) -> Result<Fmt> {
    if body.len() < 16 {
        return Err(FormatError::Truncated);
    }
    let mut format = le_u16(body, 0)?;
    let channels = le_u16(body, 2)?;
    let sample_rate = le_u32(body, 4)?;
    let bits = le_u16(body, 14)?;

    if format == WAVE_FORMAT_EXTENSIBLE {
        // cbSize (u16) at 16, validBits u16 at 18, channelMask u32 at 20,
        // SubFormat GUID at 24 — first two bytes are the effective format tag.
        if body.len() < 40 {
            return Err(FormatError::Truncated);
        }
        format = le_u16(body, 24)?;
    }

    if channels == 0 {
        return Err(FormatError::Unsupported("zero channels".into()));
    }
    if sample_rate == 0 {
        return Err(FormatError::Unsupported("zero sample rate".into()));
    }
    Ok(Fmt {
        format,
        channels,
        sample_rate,
        bits,
    })
}

/// Decodes interleaved PCM/float bytes into deinterleaved `f32` channels.
fn decode_samples(data: &[u8], fmt: &Fmt) -> Result<Vec<Vec<f32>>> {
    let bytes_per_sample: usize = match (fmt.format, fmt.bits) {
        (WAVE_FORMAT_PCM, 8) => 1,
        (WAVE_FORMAT_PCM, 16) => 2,
        (WAVE_FORMAT_PCM, 24) => 3,
        (WAVE_FORMAT_PCM, 32) => 4,
        (WAVE_FORMAT_IEEE_FLOAT, 32) => 4,
        (WAVE_FORMAT_IEEE_FLOAT, 64) => 8,
        (f, b) => {
            return Err(FormatError::Unsupported(format!(
                "format {f} with {b} bits"
            )));
        }
    };
    let ch = fmt.channels as usize;
    let frame_bytes = bytes_per_sample
        .checked_mul(ch)
        .ok_or(FormatError::Truncated)?;
    if frame_bytes == 0 {
        return Err(FormatError::Truncated);
    }
    let n_frames = data.len() / frame_bytes;

    let mut frames: Vec<Vec<f32>> = (0..ch).map(|_| Vec::with_capacity(n_frames)).collect();

    let mut pos = 0usize;
    for _ in 0..n_frames {
        for chbuf in frames.iter_mut() {
            let s = data
                .get(pos..pos + bytes_per_sample)
                .ok_or(FormatError::Truncated)?;
            let v = match (fmt.format, bytes_per_sample) {
                (WAVE_FORMAT_PCM, 1) => (s[0] as f32 - 128.0) / 128.0,
                (WAVE_FORMAT_PCM, 2) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (WAVE_FORMAT_PCM, 3) => {
                    let raw = (s[0] as i32) | ((s[1] as i32) << 8) | ((s[2] as i32) << 16);
                    // sign-extend 24 → 32
                    let signed = (raw << 8) >> 8;
                    signed as f32 / 8_388_608.0
                }
                (WAVE_FORMAT_PCM, 4) => {
                    i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f32 / 2_147_483_648.0
                }
                (WAVE_FORMAT_IEEE_FLOAT, 4) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (WAVE_FORMAT_IEEE_FLOAT, 8) => {
                    f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]) as f32
                }
                _ => return Err(FormatError::Unsupported("bad sample width".into())),
            };
            chbuf.push(v);
            pos += bytes_per_sample;
        }
    }
    Ok(frames)
}

/// Reads a RIFF/WAVE buffer into deinterleaved [`Audio`].
///
/// # Errors
/// * [`FormatError::Truncated`] if the buffer ends mid-chunk.
/// * [`FormatError::BadMagic`] if it is not `RIFF…WAVE`.
/// * [`FormatError::Unsupported`] for codecs/widths not listed above.
pub fn read_wav(bytes: &[u8]) -> Result<Audio> {
    if bytes.len() < 12 {
        return Err(FormatError::Truncated);
    }
    if &bytes[0..4] != b"RIFF" {
        return Err(FormatError::BadMagic);
    }
    if &bytes[8..12] != b"WAVE" {
        return Err(FormatError::BadMagic);
    }

    let mut pos = 12usize;
    let mut fmt: Option<Fmt> = None;
    let mut data: Option<&[u8]> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = le_u32(bytes, pos + 4)? as usize;
        let body_start = pos + 8;
        let body_end = body_start.checked_add(size).ok_or(FormatError::Truncated)?;
        if body_end > bytes.len() {
            return Err(FormatError::Truncated);
        }
        let body = &bytes[body_start..body_end];
        match id {
            b"fmt " => fmt = Some(parse_fmt(body)?),
            b"data" => data = Some(body),
            _ => {}
        }
        // chunks are word-aligned: skip pad byte when size is odd
        pos = body_end + (size & 1);
    }

    let fmt = fmt.ok_or(FormatError::Unsupported("missing fmt chunk".into()))?;
    let data = data.ok_or(FormatError::Unsupported("missing data chunk".into()))?;
    let frames = decode_samples(data, &fmt)?;
    Ok(Audio {
        sample_rate: fmt.sample_rate,
        channels: fmt.channels,
        frames,
    })
}

/// Writes interleaved `f32` samples as a canonical PCM RIFF/WAVE file.
///
/// `samples` is interleaved (`ch0, ch1, ch0, ch1, …`). `bits` must be one of
/// 8, 16, 24 or 32; other widths fall back to 16. Values are clamped to
/// `-1.0..=1.0` before quantisation.
pub fn write_wav(samples: &[f32], channels: u16, sample_rate: u32, bits: u16) -> Vec<u8> {
    let bits = match bits {
        8 | 16 | 24 | 32 => bits,
        _ => 16,
    };
    let ch = channels.max(1);
    let bytes_per_sample = (bits / 8) as usize;
    let block_align = (ch as usize * bytes_per_sample) as u16;

    let frames = samples.len() / ch as usize;
    let data_len = frames * ch as usize * bytes_per_sample;

    let mut out = Vec::with_capacity(44 + data_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((36 + data_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&WAVE_FORMAT_PCM.to_le_bytes());
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&(sample_rate * block_align as u32).to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&bits.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(data_len as u32).to_le_bytes());

    for i in 0..frames * ch as usize {
        let v = samples[i].clamp(-1.0, 1.0);
        match bits {
            8 => out.push(((v * 127.0).round() as i32 + 128).clamp(0, 255) as u8),
            16 => out.extend_from_slice(&((v * 32767.0).round() as i16).to_le_bytes()),
            24 => {
                let q = (v * 8_388_607.0).round() as i32;
                let b = q.to_le_bytes();
                out.extend_from_slice(&b[0..3]);
            }
            _ => out.extend_from_slice(&((v * 2_147_483_647.0).round() as i32).to_le_bytes()),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(n: usize, ch: usize) -> Vec<f32> {
        (0..n * ch)
            .map(|i| ((i % n) as f32 / n as f32) * 1.6 - 0.8)
            .collect()
    }

    fn roundtrip(bits: u16, ch: u16) {
        let samples = ramp(200, ch as usize);
        let bytes = write_wav(&samples, ch, 44100, bits);
        let a = read_wav(&bytes).expect("read");
        assert_eq!(a.channels, ch);
        assert_eq!(a.sample_rate, 44100);
        let tol = match bits {
            8 => 0.02,
            16 => 1e-4,
            24 => 1e-6,
            _ => 1e-8,
        };
        for (i, s) in samples.iter().enumerate() {
            let got = a.frames[i % ch as usize][i / ch as usize];
            assert!(
                (got - s).abs() <= tol,
                "bits={bits} i={i} got={got} want={s}"
            );
        }
    }

    #[test]
    fn roundtrip_pcm_widths() {
        roundtrip(8, 1);
        roundtrip(16, 1);
        roundtrip(24, 1);
        roundtrip(32, 1);
        roundtrip(8, 2);
        roundtrip(16, 2);
        roundtrip(24, 2);
        roundtrip(32, 2);
    }

    #[test]
    fn read_float32_and_64() {
        for bits in [32u16, 64] {
            let ch = 2u16;
            let bps = (bits / 8) as usize;
            let n = 64usize;
            let mut data = Vec::new();
            for i in 0..n {
                let v = i as f32 / n as f32 - 0.5;
                for _ in 0..ch {
                    if bits == 32 {
                        data.extend_from_slice(&v.to_le_bytes());
                    } else {
                        data.extend_from_slice(&(v as f64).to_le_bytes());
                    }
                }
            }
            let mut out = Vec::new();
            out.extend_from_slice(b"RIFF");
            out.extend_from_slice(&((36 + data.len()) as u32).to_le_bytes());
            out.extend_from_slice(b"WAVE");
            out.extend_from_slice(b"fmt ");
            out.extend_from_slice(&16u32.to_le_bytes());
            out.extend_from_slice(&WAVE_FORMAT_IEEE_FLOAT.to_le_bytes());
            out.extend_from_slice(&ch.to_le_bytes());
            out.extend_from_slice(&48000u32.to_le_bytes());
            out.extend_from_slice(&(48000u32 * (bps as u32 * ch as u32)).to_le_bytes());
            out.extend_from_slice(&((bps as u16) * ch).to_le_bytes());
            out.extend_from_slice(&bits.to_le_bytes());
            out.extend_from_slice(b"data");
            out.extend_from_slice(&(data.len() as u32).to_le_bytes());
            out.extend_from_slice(&data);

            let a = read_wav(&out).expect("float read");
            assert_eq!(a.channels, 2);
            assert!((a.frames[0][10] - (10.0 / n as f32 - 0.5)).abs() < 1e-6);
        }
    }

    #[test]
    fn reads_extensible() {
        let mut data = Vec::new();
        for i in 0..16i16 {
            data.extend_from_slice(&(i * 1000).to_le_bytes());
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((36 + 40 + data.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WAVE");
        out.extend_from_slice(b"fmt ");
        out.extend_from_slice(&40u32.to_le_bytes());
        out.extend_from_slice(&WAVE_FORMAT_EXTENSIBLE.to_le_bytes());
        out.extend_from_slice(&1u16.to_le_bytes());
        out.extend_from_slice(&44100u32.to_le_bytes());
        out.extend_from_slice(&88200u32.to_le_bytes());
        out.extend_from_slice(&2u16.to_le_bytes());
        out.extend_from_slice(&16u16.to_le_bytes());
        out.extend_from_slice(&22u16.to_le_bytes()); // cbSize
        out.extend_from_slice(&16u16.to_le_bytes()); // valid bits
        out.extend_from_slice(&4u32.to_le_bytes()); // channel mask
        out.extend_from_slice(&WAVE_FORMAT_PCM.to_le_bytes());
        out.extend_from_slice(&[0u8; 14]); // rest of GUID
        out.extend_from_slice(b"data");
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(&data);

        let a = read_wav(&out).expect("extensible");
        assert_eq!(a.channels, 1);
        assert_eq!(a.frame_count(), 16);
        assert!((a.frames[0][1] - 1000.0 / 32768.0).abs() < 1e-6);
    }

    #[test]
    fn mono_and_duration() {
        let samples = vec![0.0f32; 48000 * 2];
        let bytes = write_wav(&samples, 2, 48000, 16);
        let a = read_wav(&bytes).unwrap();
        assert_eq!(a.frame_count(), 48000);
        assert!((a.duration_secs() - 1.0).abs() < 1e-6);
        assert_eq!(a.mono().len(), 48000);
    }

    #[test]
    fn truncated_is_err_not_panic() {
        let bytes = write_wav(&ramp(100, 1), 1, 44100, 16);
        for cut in 0..bytes.len() {
            let _ = read_wav(&bytes[..cut]);
        }
        assert!(read_wav(&bytes[..10]).is_err());
        assert!(read_wav(b"NOTRIFFxxxx").is_err());
    }

    #[test]
    fn fuzz_corrupted_wav() {
        let valid = write_wav(&ramp(64, 2), 2, 44100, 24);
        let mut state = 0x1234_5678u32;
        for _ in 0..200 {
            let mut v = valid.clone();
            for _ in 0..4 {
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                let idx = (state as usize) % v.len();
                state = state.wrapping_mul(1664525).wrapping_add(1013904223);
                v[idx] = (state >> 24) as u8;
            }
            let res = std::panic::catch_unwind(|| read_wav(&v));
            assert!(res.is_ok(), "panicked on corrupted input");
        }
    }
}
