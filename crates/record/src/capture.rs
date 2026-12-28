//! Audio input capture.
//!
//! [`list_inputs`] enumerates capture devices through CPAL. [`Recorder`] opens
//! one, accumulates into a preallocated buffer, and hands back an
//! [`fs_format::wav::Audio`] on stop.
//!
//! # Allocation policy in the callback
//!
//! The CPAL data callback must not allocate, must not take a blocking lock and
//! must not panic. Three rules make that true here:
//!
//! 1. The capture buffer is allocated **once**, inside [`Recorder::start`], on
//!    the calling thread. Its length never changes.
//! 2. Samples are stored as [`AtomicU32`] bit patterns, so the callback can
//!    write into memory shared with the UI thread without a mutex and without
//!    `unsafe`.
//! 3. Sample-format conversion (`i16`/`u16`/`i32`/`f32`/`f64` → `f32`) is done
//!    inline, sample by sample, straight into the buffer. No scratch `Vec` is
//!    ever grown on the audio thread.
//!
//! # Capacity
//!
//! A 30-minute 48 kHz stereo ring is roughly 690 MB, which is not a sane thing
//! to allocate for a recorder that usually runs for one take. The cap is
//! [`MAX_CAPTURE_SAMPLE_SLOTS`] — **ten minutes of mono audio at 48 kHz**, i.e.
//! 28.8 million sample slots (about 115 MB). That works out as:
//!
//! * mono at 48 kHz → 10 minutes,
//! * stereo at 48 kHz → 5 minutes,
//! * stereo at 96 kHz → 2 minutes 30 seconds.
//!
//! When the cap is reached, further input is **dropped**, not wrapped over the
//! start of the take. Losing the end of a take is recoverable (you can hear
//! where it stopped); silently overwriting the beginning is not. The dropped
//! frame count is exposed by [`Recorder::dropped_frames`] and the take is
//! flagged by [`Recorder::is_full`].

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::{FromSample, Sample, SampleFormat, SizedSample};
use fs_format::wav::{write_wav, Audio};

/// Total sample slots the capture buffer is allowed to hold.
///
/// Ten minutes of mono audio at 48 kHz. Stereo halves the duration, doubling
/// the sample rate halves it again. See the module docs for the table.
pub const MAX_CAPTURE_SAMPLE_SLOTS: usize = 28_800_000;

/// Bit depth written by [`Recorder::stop_and_save`].
pub const SAVE_BITS: u16 = 24;

/// One capture device as reported by the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputDevice {
    /// Host-provided device name, e.g. `"default"` or `"USB Audio CODEC"`.
    pub name: String,
    /// Input channel count the device advertises by default.
    pub channels: u16,
    /// Default input sample rate in Hz.
    pub sample_rate: u32,
}

impl InputDevice {
    /// True when this device's name matches `needle` case-insensitively.
    pub fn matches(&self, needle: &str) -> bool {
        self.name.eq_ignore_ascii_case(needle)
    }
}

/// Enumerates capture devices.
///
/// Returns an empty vector when the host has no capture hardware, when
/// enumeration fails, or when a device will not report a default input config.
/// It never panics and never propagates an error: "no inputs" is a normal state
/// on headless machines, in containers, and in CI.
pub fn list_inputs() -> Vec<InputDevice> {
    let host = cpal::default_host();
    let devices = match host.input_devices() {
        Ok(d) => d,
        Err(_) => return Vec::new(),
    };
    let mut out = Vec::new();
    for device in devices {
        let name = match device.name() {
            Ok(n) => n,
            Err(_) => continue,
        };
        let cfg = match device.default_input_config() {
            Ok(c) => c,
            Err(_) => continue,
        };
        out.push(InputDevice {
            name,
            channels: cfg.channels(),
            sample_rate: cfg.sample_rate().0,
        });
    }
    out
}

/* ───────────────────────────── capture buffer ───────────────────────────── */

/// Fixed-size, lock-free capture buffer.
///
/// One producer (the CPAL callback) and one consumer (the owning [`Recorder`]).
/// Every slot is an `AtomicU32` holding the bit pattern of an `f32`, so the two
/// threads share it without `unsafe` and without a mutex.
struct CaptureRing {
    slots: Vec<AtomicU32>,
    channels: usize,
    capacity: usize,
    written: AtomicUsize,
    dropped: AtomicUsize,
    peak: AtomicU32,
    active: AtomicBool,
}

impl CaptureRing {
    fn new(capacity: usize, channels: usize) -> Self {
        let slots = (0..capacity.saturating_mul(channels))
            .map(|_| AtomicU32::new(0))
            .collect();
        Self {
            slots,
            channels: channels.max(1),
            capacity,
            written: AtomicUsize::new(0),
            dropped: AtomicUsize::new(0),
            peak: AtomicU32::new(0),
            active: AtomicBool::new(true),
        }
    }

    /// Appends one interleaved block, converting to `f32` inline.
    ///
    /// Called from the audio thread: no allocation, no lock, no panic. Frames
    /// past the capacity are counted as dropped rather than stored.
    fn push_block<T>(&self, data: &[T])
    where
        T: SizedSample + Copy,
        f32: FromSample<T>,
    {
        let ch = self.channels;
        let frames_in = data.len() / ch;
        if frames_in == 0 {
            return;
        }

        // Meter runs over the whole block, including frames that will not fit:
        // the user still wants to see the input is hot while the buffer is full.
        let mut peak = 0.0f32;
        for s in data {
            let v: f32 = Sample::to_sample(*s);
            if v.is_finite() {
                let a = v.abs();
                if a > peak {
                    peak = a;
                }
            }
        }
        self.peak.store(peak.to_bits(), Ordering::Relaxed);

        let start = self.written.load(Ordering::Relaxed);
        let free = self.capacity.saturating_sub(start);
        let n = frames_in.min(free);
        for i in 0..n * ch {
            let v: f32 = Sample::to_sample(data[i]);
            let v = if v.is_finite() { v } else { 0.0 };
            if let Some(slot) = self.slots.get(start * ch + i) {
                slot.store(v.to_bits(), Ordering::Relaxed);
            }
        }
        if n < frames_in {
            self.dropped
                .fetch_add(frames_in - n, Ordering::Relaxed);
        }
        self.written.store(start + n, Ordering::Release);
    }

    fn frames(&self) -> usize {
        self.written.load(Ordering::Acquire).min(self.capacity)
    }

    fn dropped_frames(&self) -> usize {
        self.dropped.load(Ordering::Relaxed)
    }

    /// Deinterleaves the stored frames into per-channel vectors.
    fn to_audio(&self, sample_rate: u32, channels: u16) -> Audio {
        let n = self.frames();
        let ch = self.channels;
        let mut frames: Vec<Vec<f32>> = (0..ch).map(|_| Vec::with_capacity(n)).collect();
        for i in 0..n {
            for (c, buf) in frames.iter_mut().enumerate() {
                let bits = self
                    .slots
                    .get(i * ch + c)
                    .map(|s| s.load(Ordering::Relaxed))
                    .unwrap_or(0);
                buf.push(f32::from_bits(bits));
            }
        }
        Audio {
            sample_rate,
            channels,
            frames,
        }
    }
}

/* ─────────────────────────────── recorder ───────────────────────────────── */

/// An open capture stream that accumulates into a preallocated buffer.
///
/// Create with [`Recorder::start`], poll [`Recorder::level`] for a meter, and
/// finish with [`Recorder::stop`] or [`Recorder::stop_and_save`]. Dropping the
/// recorder without stopping simply closes the device and discards the take.
pub struct Recorder {
    ring: Arc<CaptureRing>,
    stream: Option<cpal::Stream>,
    sample_rate: u32,
    channels: u16,
    device_name: String,
}

impl Recorder {
    /// Opens `device` (or the host default when `None`) and starts recording.
    ///
    /// `sample_rate` and `channels` are requests, not commands: if the device
    /// does not offer exactly that combination the recorder falls back to the
    /// device's default input config, and the resulting
    /// [`fs_format::wav::Audio`] carries the rate and channel count that were
    /// actually used. Query them back with [`Recorder::sample_rate`] and
    /// [`Recorder::channels`].
    ///
    /// # Errors
    ///
    /// Returns an error when the host has no default input device, when a named
    /// device does not exist, when the device will not report a config, or when
    /// the stream cannot be built or started.
    pub fn start(device: Option<&str>, sample_rate: u32, channels: u16) -> Result<Self> {
        let host = cpal::default_host();
        let dev = match device {
            Some(name) => {
                let mut found = None;
                if let Ok(devices) = host.input_devices() {
                    for d in devices {
                        if d.name().map(|n| n == name).unwrap_or(false) {
                            found = Some(d);
                            break;
                        }
                    }
                }
                found.ok_or_else(|| anyhow!("no input device named {name:?}"))?
            }
            None => host
                .default_input_device()
                .ok_or_else(|| anyhow!("no default audio input device"))?,
        };

        let device_name = dev.name().unwrap_or_else(|_| String::from("<unnamed>"));
        let (format, config) = choose_config(&dev, sample_rate, channels)?;

        let rate = config.sample_rate.0;
        let ch = config.channels.max(1);
        let capacity = capacity_frames(rate, ch);
        let ring = Arc::new(CaptureRing::new(capacity, ch as usize));

        let stream = match format {
            SampleFormat::F32 => build_stream::<f32>(&dev, &config, Arc::clone(&ring)),
            SampleFormat::I16 => build_stream::<i16>(&dev, &config, Arc::clone(&ring)),
            SampleFormat::U16 => build_stream::<u16>(&dev, &config, Arc::clone(&ring)),
            SampleFormat::I32 => build_stream::<i32>(&dev, &config, Arc::clone(&ring)),
            SampleFormat::F64 => build_stream::<f64>(&dev, &config, Arc::clone(&ring)),
            other => Err(anyhow!("unsupported input sample format {other:?}")),
        }?;

        stream.play().context("start input stream")?;

        Ok(Self {
            ring,
            stream: Some(stream),
            sample_rate: rate,
            channels: ch,
            device_name,
        })
    }

    /// True while the stream is open and the callback is accepting input.
    pub fn is_recording(&self) -> bool {
        self.stream.is_some() && self.ring.active.load(Ordering::Acquire)
    }

    /// Seconds captured so far.
    pub fn elapsed_secs(&self) -> f32 {
        if self.sample_rate == 0 {
            return 0.0;
        }
        self.ring.frames() as f32 / self.sample_rate as f32
    }

    /// Peak absolute sample of the most recent block, `0.0..=1.0`.
    ///
    /// Intended to drive an input meter: it is the raw peak of the last block,
    /// with no decay, so the UI owns the ballistics.
    pub fn level(&self) -> f32 {
        let p = f32::from_bits(self.ring.peak.load(Ordering::Relaxed));
        if p.is_finite() {
            p.clamp(0.0, 1.0)
        } else {
            0.0
        }
    }

    /// Sample rate actually in use.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Channel count actually in use.
    pub fn channels(&self) -> u16 {
        self.channels
    }

    /// Name of the device that was opened.
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Frames the buffer can hold before input starts being dropped.
    pub fn capacity_frames(&self) -> usize {
        self.ring.capacity
    }

    /// Frames that arrived after the buffer filled and were discarded.
    pub fn dropped_frames(&self) -> usize {
        self.ring.dropped_frames()
    }

    /// True once the buffer is full and new input is being dropped.
    pub fn is_full(&self) -> bool {
        self.ring.frames() >= self.ring.capacity
    }

    /// Closes the stream and returns everything captured as deinterleaved audio.
    ///
    /// Never fails: a recorder with no frames yields an `Audio` with empty
    /// channel vectors, which is still a valid value.
    pub fn stop(mut self) -> Result<Audio> {
        self.ring.active.store(false, Ordering::Release);
        drop(self.stream.take());
        Ok(self.ring.to_audio(self.sample_rate, self.channels))
    }

    /// Closes the stream, then writes the take to `path` as a WAV.
    ///
    /// The file is [`SAVE_BITS`]-bit PCM at the recorder's actual sample rate.
    /// Parent directories are created when missing.
    ///
    /// # Errors
    ///
    /// Propagates I/O errors from creating directories or writing the file.
    pub fn stop_and_save(self, path: &Path) -> Result<()> {
        let audio = self.stop()?;
        if let Some(dir) = path.parent() {
            if !dir.as_os_str().is_empty() && !dir.exists() {
                std::fs::create_dir_all(dir)
                    .with_context(|| format!("create output directory {dir:?}"))?;
            }
        }
        let interleaved = interleave(&audio);
        let bytes = write_wav(&interleaved, audio.channels, audio.sample_rate, SAVE_BITS);
        std::fs::write(path, bytes).with_context(|| format!("write {path:?}"))?;
        Ok(())
    }
}

impl Drop for Recorder {
    fn drop(&mut self) {
        self.ring.active.store(false, Ordering::Release);
        self.stream = None;
    }
}

/* ─────────────────────────────── helpers ────────────────────────────────── */

/// Frames the buffer holds for a given rate and channel count.
///
/// Scales the mono-at-48 kHz budget down for wider or faster streams so the
/// memory footprint stays roughly constant.
fn capacity_frames(sample_rate: u32, channels: u16) -> usize {
    let ch = channels.max(1) as usize;
    let sr = sample_rate.max(8_000) as usize;
    let per_channel = MAX_CAPTURE_SAMPLE_SLOTS / ch;
    (per_channel * 48_000 / sr).max(1)
}

/// Picks a stream config, preferring `f32` and an exact match on the request.
fn choose_config(
    device: &cpal::Device,
    want_rate: u32,
    want_channels: u16,
) -> Result<(SampleFormat, cpal::StreamConfig)> {
    let want = cpal::SampleRate(want_rate.max(8_000));
    let want_ch = want_channels.max(1);

    let mut fallback: Option<(SampleFormat, cpal::StreamConfig)> = None;
    if let Ok(ranges) = device.supported_input_configs() {
        for range in ranges {
            if range.channels() != want_ch {
                continue;
            }
            if range.min_sample_rate() > want || range.max_sample_rate() < want {
                continue;
            }
            let cfg = cpal::StreamConfig {
                channels: range.channels(),
                sample_rate: want,
                buffer_size: cpal::BufferSize::Default,
            };
            let candidate = (range.sample_format(), cfg);
            if candidate.0 == SampleFormat::F32 {
                return Ok(candidate);
            }
            if fallback.is_none() {
                fallback = Some(candidate);
            }
        }
    }
    if let Some(c) = fallback {
        return Ok(c);
    }

    let default = device
        .default_input_config()
        .context("query default input config")?;
    let cfg = cpal::StreamConfig {
        channels: default.channels(),
        sample_rate: default.sample_rate(),
        buffer_size: cpal::BufferSize::Default,
    };
    Ok((default.sample_format(), cfg))
}

/// Builds an input stream for one sample type.
fn build_stream<T>(
    device: &cpal::Device,
    config: &cpal::StreamConfig,
    ring: Arc<CaptureRing>,
) -> Result<cpal::Stream>
where
    T: SizedSample + Copy + Send + 'static,
    f32: FromSample<T>,
{
    let err_ring = Arc::clone(&ring);
    let err_fn = move |err: cpal::StreamError| {
        err_ring.active.store(false, Ordering::Release);
        eprintln!("fs-record: input stream error: {err}");
    };
    device
        .build_input_stream(
            config,
            move |data: &[T], _info: &cpal::InputCallbackInfo| {
                ring.push_block(data);
            },
            err_fn,
            None,
        )
        .context("build input stream")
}

/// Interleaves deinterleaved audio.
fn interleave(audio: &Audio) -> Vec<f32> {
    let n = audio.frame_count();
    let ch = audio.frames.len();
    let mut out = Vec::with_capacity(n * ch);
    for i in 0..n {
        for buf in &audio.frames {
            out.push(buf.get(i).copied().unwrap_or(0.0));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn list_inputs_never_panics_and_is_empty_without_hardware() {
        let inputs = list_inputs();
        // Whatever the host reports must be self-consistent.
        for d in &inputs {
            assert!(d.channels > 0, "device {:?} has zero channels", d.name);
            assert!(d.sample_rate > 0, "device {:?} has zero rate", d.name);
        }
        // This container has no capture hardware: the call must return an empty
        // list rather than failing or panicking.
        if cpal::default_host().default_input_device().is_none() {
            assert!(
                inputs.is_empty(),
                "expected no inputs without hardware, got {inputs:?}"
            );
        }
    }

    #[test]
    fn start_on_missing_device_is_err() {
        let err = Recorder::start(Some("fs-record-no-such-device"), 48_000, 2);
        assert!(err.is_err(), "expected Err for a nonexistent device");
    }

    #[test]
    fn ring_saturates_and_reports_drops() {
        let ring = CaptureRing::new(4, 1);
        ring.push_block(&[0.1f32, 0.2, 0.3, 0.4]);
        assert_eq!(ring.frames(), 4);
        assert_eq!(ring.dropped_frames(), 0);
        ring.push_block(&[0.5f32, 0.6]);
        assert_eq!(ring.frames(), 4, "capacity must not grow");
        assert_eq!(ring.dropped_frames(), 2);

        let audio = ring.to_audio(48_000, 1);
        assert_eq!(audio.frame_count(), 4);
        assert!((audio.frames[0][3] - 0.4).abs() < 1e-6);
    }

    #[test]
    fn ring_converts_integer_formats() {
        let ring = CaptureRing::new(8, 1);
        ring.push_block(&[i16::MAX, 0i16, i16::MIN]);
        let audio = ring.to_audio(48_000, 1);
        assert!((audio.frames[0][0] - 1.0).abs() < 1e-3);
        assert!(audio.frames[0][1].abs() < 1e-6);
        assert!((audio.frames[0][2] + 1.0).abs() < 1e-3);
    }

    #[test]
    fn ring_deinterleaves_stereo() {
        let ring = CaptureRing::new(8, 2);
        ring.push_block(&[1.0f32, -1.0, 0.5, -0.5]);
        let audio = ring.to_audio(44_100, 2);
        assert_eq!(audio.channels, 2);
        assert_eq!(audio.frame_count(), 2);
        assert!((audio.frames[0][1] - 0.5).abs() < 1e-6);
        assert!((audio.frames[1][1] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn capacity_scales_with_rate_and_channels() {
        let mono = capacity_frames(48_000, 1);
        assert_eq!(mono, MAX_CAPTURE_SAMPLE_SLOTS);
        assert_eq!(capacity_frames(48_000, 2), mono / 2);
        assert_eq!(capacity_frames(96_000, 2), mono / 4);
        assert!(capacity_frames(0, 0) > 0);
    }

    #[test]
    fn interleave_roundtrip() {
        let audio = Audio {
            sample_rate: 48_000,
            channels: 2,
            frames: vec![vec![0.1, 0.2], vec![-0.1, -0.2]],
        };
        let flat = interleave(&audio);
        assert_eq!(flat, vec![0.1, -0.1, 0.2, -0.2]);
    }
}
