//! Measurement helpers shared by the effect test modules.
//!
//! Only compiled under `cargo test`; nothing here ships in the library.

use fs_plugin_api::{AudioBuffer, ProcessContext, Processor};

/// Sample rate every test runs at.
pub const SR: f32 = 48_000.0;

/// Builds a [`ProcessContext`] for a block of `frames`.
pub fn ctx(frames: usize) -> ProcessContext {
    ProcessContext {
        sample_rate: SR,
        frames,
        bpm: 120.0,
        position_beats: 0.0,
        playing: true,
    }
}

/// Builds a sine of `frames` samples at `hz`, peaking at 0.5.
pub fn sine(sample_rate: f32, hz: f32, frames: usize) -> Vec<f32> {
    let step = std::f32::consts::TAU * hz / sample_rate;
    (0..frames).map(|i| (step * i as f32).sin() * 0.5).collect()
}

/// Builds a silence buffer with a single unit impulse at the first sample.
pub fn impulse(frames: usize) -> Vec<f32> {
    let mut v = vec![0.0f32; frames];
    if frames > 0 {
        v[0] = 1.0;
    }
    v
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
        let context = ctx(n);
        let buf = AudioBuffer {
            left: &mut l[start..start + n],
            right: &mut r[start..start + n],
        };
        proc.process(buf, &context);
        start += n;
    }
    (l, r)
}

/// Root-mean-square of a slice.
pub fn rms(signal: &[f32]) -> f32 {
    if signal.is_empty() {
        return 0.0;
    }
    let sum: f32 = signal.iter().map(|v| v * v).sum();
    (sum / signal.len() as f32).sqrt()
}

/// Peak absolute value of a slice.
pub fn peak(signal: &[f32]) -> f32 {
    signal.iter().fold(0.0f32, |a, b| a.max(b.abs()))
}

/// Index of the largest absolute value inside `start..end`, clamped to the slice.
pub fn peak_in(signal: &[f32], start: usize, end: usize) -> usize {
    let lo = start.min(signal.len().saturating_sub(1));
    let hi = end.min(signal.len());
    let mut best = lo;
    let mut best_abs = -1.0f32;
    for (i, v) in signal.iter().enumerate().take(hi).skip(lo) {
        let a = v.abs();
        if a > best_abs {
            best_abs = a;
            best = i;
        }
    }
    best
}

/// True when every sample in the slice is finite.
pub fn all_finite(signal: &[f32]) -> bool {
    signal.iter().all(|v| v.is_finite())
}
