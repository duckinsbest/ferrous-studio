//! Test helpers shared by the effect test modules.

use fs_plugin_api::{AudioBuffer, ProcessContext, Processor};

/// Sample rate used by every test.
pub const STEREO_SR: f32 = 48_000.0;

/// Builds a sine of `frames` samples at `hz`.
pub fn sine(sample_rate: f32, hz: f32, frames: usize) -> Vec<f32> {
    let step = std::f32::consts::TAU * hz / sample_rate;
    (0..frames).map(|i| (step * i as f32).sin() * 0.5).collect()
}

/// Builds a process context for a block of `frames`.
pub fn ctx(sample_rate: f32, frames: usize) -> ProcessContext {
    ProcessContext {
        sample_rate,
        frames,
        bpm: 120.0,
        position_beats: 0.0,
        playing: true,
    }
}

/// Runs `left`/`right` through `proc` in blocks, returning the processed copies.
pub fn run_blocks(
    proc: &mut dyn Processor,
    left: &[f32],
    right: &[f32],
    block: usize,
) -> (Vec<f32>, Vec<f32>) {
    let block = block.max(1);
    let frames = left.len().min(right.len());
    let mut l = left[..frames].to_vec();
    let mut r = right[..frames].to_vec();
    let mut start = 0;
    while start < frames {
        let n = block.min(frames - start);
        let context = ctx(STEREO_SR, n);
        let buf = AudioBuffer {
            left: &mut l[start..start + n],
            right: &mut r[start..start + n],
        };
        proc.process(buf, &context);
        start += n;
    }
    (l, r)
}

/// RMS of each non-overlapping block of `block` samples.
pub fn block_rms(signal: &[f32], block: usize) -> Vec<f32> {
    let block = block.max(1);
    signal
        .chunks(block)
        .map(|chunk| {
            let sum: f32 = chunk.iter().map(|v| v * v).sum();
            (sum / chunk.len() as f32).sqrt()
        })
        .collect()
}
