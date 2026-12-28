//! Minimal RIFF/WAVE writer — no external crates.
//!
//! Writes 16-bit PCM stereo, which every player and DAW imports without
//! complaint. The interleaved float buffer produced by
//! [`crate::Engine::render_offline`] is dithered only by truncation and clamped
//! to the PCM range before conversion.

use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::Path;

use anyhow::{Context, Result};

/// Header size for a canonical 16-bit PCM WAV (RIFF + fmt + data).
pub const WAV_HEADER_BYTES: u32 = 44;

/// Number of channels written by [`write_wav_16`].
pub const WAV_CHANNELS: u16 = 2;

/// Bits per sample written by [`write_wav_16`].
pub const WAV_BITS: u16 = 16;

/// Converts a float sample to 16-bit PCM.
#[inline]
fn to_pcm16(x: f32) -> i16 {
    if !x.is_finite() {
        return 0;
    }
    let c = x.clamp(-1.0, 1.0);
    // 32767 rather than 32768 so +1.0 maps to i16::MAX without overflow.
    (c * 32767.0).round() as i16
}

/// Writes `interleaved` (stereo, -1..1) to `path` as a 16-bit PCM WAV.
///
/// The sample rate is taken from the engine so the file plays back at the
/// tempo it was rendered at.
pub fn write_wav_16(path: &Path, sample_rate: u32, interleaved: &[f32]) -> Result<()> {
    let sr = sample_rate.max(1);
    let frames = (interleaved.len() / WAV_CHANNELS as usize) as u32;
    let data_bytes = frames
        .checked_mul(WAV_CHANNELS as u32)
        .and_then(|v| v.checked_mul(2))
        .context("wav: too many samples")?;
    let byte_rate = sr * WAV_CHANNELS as u32 * (WAV_BITS as u32 / 8);
    let block_align = WAV_CHANNELS * (WAV_BITS / 8);

    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() && !dir.exists() {
            std::fs::create_dir_all(dir).with_context(|| format!("wav: create {dir:?}"))?;
        }
    }
    let file = File::create(path).with_context(|| format!("wav: create {path:?}"))?;
    let mut w = BufWriter::with_capacity(64 * 1024, file);

    // RIFF chunk descriptor
    w.write_all(b"RIFF")?;
    w.write_all(&(36 + data_bytes).to_le_bytes())?;
    w.write_all(b"WAVE")?;
    // fmt sub-chunk
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?; // sub-chunk size
    w.write_all(&1u16.to_le_bytes())?; // PCM
    w.write_all(&WAV_CHANNELS.to_le_bytes())?;
    w.write_all(&sr.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&WAV_BITS.to_le_bytes())?;
    // data sub-chunk
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    for s in interleaved {
        buf.extend_from_slice(&to_pcm16(*s).to_le_bytes());
        if buf.len() >= 8192 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    w.flush()?;
    Ok(())
}

/// Writes a 32-bit float WAV (stereo) — lossless, for internal bounces.
pub fn write_wav_f32(path: &Path, sample_rate: u32, interleaved: &[f32]) -> Result<()> {
    let sr = sample_rate.max(1);
    let frames = (interleaved.len() / WAV_CHANNELS as usize) as u32;
    let data_bytes = frames
        .checked_mul(WAV_CHANNELS as u32)
        .and_then(|v| v.checked_mul(4))
        .context("wav: too many samples")?;
    let byte_rate = sr * WAV_CHANNELS as u32 * 4;
    let block_align = WAV_CHANNELS * 4;

    if let Some(dir) = path.parent() {
        if !dir.as_os_str().is_empty() && !dir.exists() {
            std::fs::create_dir_all(dir).with_context(|| format!("wav: create {dir:?}"))?;
        }
    }
    let file = File::create(path).with_context(|| format!("wav: create {path:?}"))?;
    let mut w = BufWriter::with_capacity(64 * 1024, file);

    w.write_all(b"RIFF")?;
    w.write_all(&(36 + data_bytes).to_le_bytes())?;
    w.write_all(b"WAVE")?;
    w.write_all(b"fmt ")?;
    w.write_all(&16u32.to_le_bytes())?;
    w.write_all(&3u16.to_le_bytes())?; // IEEE float
    w.write_all(&WAV_CHANNELS.to_le_bytes())?;
    w.write_all(&sr.to_le_bytes())?;
    w.write_all(&byte_rate.to_le_bytes())?;
    w.write_all(&block_align.to_le_bytes())?;
    w.write_all(&32u16.to_le_bytes())?;
    w.write_all(b"data")?;
    w.write_all(&data_bytes.to_le_bytes())?;

    let mut buf: Vec<u8> = Vec::with_capacity(8192);
    for s in interleaved {
        let v = if s.is_finite() { *s } else { 0.0 };
        buf.extend_from_slice(&v.to_le_bytes());
        if buf.len() >= 8192 {
            w.write_all(&buf)?;
            buf.clear();
        }
    }
    if !buf.is_empty() {
        w.write_all(&buf)?;
    }
    w.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pcm16_clamps() {
        assert_eq!(to_pcm16(2.0), i16::MAX);
        assert_eq!(to_pcm16(-2.0), -i16::MAX);
        assert_eq!(to_pcm16(f32::NAN), 0);
        assert_eq!(to_pcm16(0.0), 0);
    }
}
