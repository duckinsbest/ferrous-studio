//! Shared measurement helpers for the effect test modules.
//!
//! These run only under `cargo test`; nothing here is compiled into the shipped
//! library.

use fs_plugin_api::{AudioBuffer, ParamInfo, PluginInfo, ProcessContext, Processor};

/// Sample rate every test runs at.
pub const SR: f32 = 48_000.0;

/// Block size every test renders with.
pub const BLOCK: usize = 256;

/// Samples skipped before analysis so oversampling transients settle.
pub const SETTLE: usize = 8_000;

/// Builds a [`ProcessContext`] for `frames` frames.
pub fn ctx(frames: usize) -> ProcessContext {
    ProcessContext {
        sample_rate: SR,
        frames,
        bpm: 120.0,
        position_beats: 0.0,
        playing: true,
    }
}

/// Magnitude of one DFT bin, computed with a rotating phasor.
///
/// The caller is responsible for handing in a slice that holds a whole number of
/// cycles of `freq`, which makes the result leakage-free.
pub fn bin_mag(sig: &[f32], freq: f32, sr: f32) -> f32 {
    let n = sig.len();
    if n == 0 {
        return 0.0;
    }
    let w = 2.0 * std::f64::consts::PI * freq as f64 / sr as f64;
    let (cw, sw) = (w.cos(), w.sin());
    let (mut c, mut s) = (1.0f64, 0.0f64);
    let (mut re, mut im) = (0.0f64, 0.0f64);
    for &x in sig {
        re += x as f64 * c;
        im -= x as f64 * s;
        let nc = c * cw - s * sw;
        let ns = s * cw + c * sw;
        c = nc;
        s = ns;
    }
    ((re * re + im * im).sqrt() / n as f64) as f32
}

/// Renders `frames` samples of a sine through `proc` and returns the left channel.
///
/// The processor is prepared first, so any parameters set beforehand must be
/// re-applied by the effect's `prepare` implementation.
pub fn run_sine(proc: &mut dyn Processor, freq: f32, amp: f32, frames: usize) -> Vec<f32> {
    proc.prepare(SR, BLOCK);
    let mut out = Vec::with_capacity(frames);
    let mut l = vec![0.0f32; BLOCK];
    let mut r = vec![0.0f32; BLOCK];
    let inc = 2.0 * std::f64::consts::PI * freq as f64 / SR as f64;
    let mut phase = 0.0f64;
    let mut done = 0usize;

    while done < frames {
        let n = BLOCK.min(frames - done);
        for i in 0..n {
            let s = (phase.sin() as f32) * amp;
            l[i] = s;
            r[i] = s;
            phase += inc;
        }
        let buf = AudioBuffer {
            left: &mut l[..n],
            right: &mut r[..n],
        };
        proc.process(buf, &ctx(n));
        out.extend_from_slice(&l[..n]);
        done += n;
    }
    out
}

/// Renders `frames` samples of a sine through `proc` and returns the right channel.
pub fn run_sine_right(proc: &mut dyn Processor, freq: f32, amp: f32, frames: usize) -> Vec<f32> {
    proc.prepare(SR, BLOCK);
    let mut out = Vec::with_capacity(frames);
    let mut l = vec![0.0f32; BLOCK];
    let mut r = vec![0.0f32; BLOCK];
    let inc = 2.0 * std::f64::consts::PI * freq as f64 / SR as f64;
    let mut phase = 0.0f64;
    let mut done = 0usize;

    while done < frames {
        let n = BLOCK.min(frames - done);
        for i in 0..n {
            let s = (phase.sin() as f32) * amp;
            l[i] = s;
            r[i] = s;
            phase += inc;
        }
        let buf = AudioBuffer {
            left: &mut l[..n],
            right: &mut r[..n],
        };
        proc.process(buf, &ctx(n));
        out.extend_from_slice(&r[..n]);
        done += n;
    }
    out
}

/// Feeds a unit impulse and returns the left channel.
pub fn run_impulse(proc: &mut dyn Processor, frames: usize) -> Vec<f32> {
    proc.prepare(SR, BLOCK);
    let mut out = Vec::with_capacity(frames);
    let mut l = vec![0.0f32; BLOCK];
    let mut r = vec![0.0f32; BLOCK];
    let mut done = 0usize;
    while done < frames {
        let n = BLOCK.min(frames - done);
        for i in 0..n {
            let s = if done + i == 0 { 1.0 } else { 0.0 };
            l[i] = s;
            r[i] = s;
        }
        let buf = AudioBuffer {
            left: &mut l[..n],
            right: &mut r[..n],
        };
        proc.process(buf, &ctx(n));
        out.extend_from_slice(&l[..n]);
        done += n;
    }
    out
}

/// Peak absolute value of a slice.
pub fn peak(sig: &[f32]) -> f32 {
    sig.iter().fold(0.0f32, |a, b| a.max(b.abs()))
}

/// True when every sample is finite.
pub fn all_finite(sig: &[f32]) -> bool {
    sig.iter().all(|v| v.is_finite())
}

/// Runs `frames` samples of a 440 Hz sine and reports whether the output stayed
/// finite on both channels.
pub fn runs_finite(proc: &mut dyn Processor, frames: usize) -> bool {
    proc.prepare(SR, BLOCK);
    let mut l = vec![0.0f32; BLOCK];
    let mut r = vec![0.0f32; BLOCK];
    let inc = 2.0 * std::f64::consts::PI * 440.0 / SR as f64;
    let mut phase = 0.0f64;
    let mut done = 0usize;
    while done < frames {
        let n = BLOCK.min(frames - done);
        for i in 0..n {
            let s = (phase.sin() as f32) * 0.9;
            l[i] = s;
            r[i] = s;
            phase += inc;
        }
        let buf = AudioBuffer {
            left: &mut l[..n],
            right: &mut r[..n],
        };
        proc.process(buf, &ctx(n));
        for i in 0..n {
            if !l[i].is_finite() || !r[i].is_finite() {
                return false;
            }
        }
        done += n;
    }
    true
}

/// Calls `f` with every parameter id paired with its minimum and its maximum.
pub fn for_each_extreme(info: &PluginInfo, mut f: impl FnMut(&ParamInfo, f32)) {
    for p in &info.params {
        f(p, p.min);
        f(p, p.max);
    }
}

/// Drives every parameter of `info` to both extremes in turn and checks that the
/// processor keeps producing finite output and never exceeds the output ceiling.
pub fn sweep_params_finite(info: &PluginInfo, mut make: impl FnMut() -> Box<dyn Processor>) {
    for p in &info.params {
        for value in [p.min, p.max] {
            let mut proc = make();
            proc.set_param(p.id, value);
            assert!(
                runs_finite(&mut *proc, 6_000),
                "{} param {} = {} produced non-finite output",
                info.id,
                p.id,
                value
            );
            let sig = run_sine(&mut *proc, 1_000.0, 0.7, 6_000);
            assert!(
                peak(&sig) <= 4.0 + 1e-5,
                "{} param {} = {} exceeded the ceiling: {}",
                info.id,
                p.id,
                value,
                peak(&sig)
            );
        }
    }
}

/// Ratio of one bin to another, guarded against a silent reference.
pub fn ratio(sig: &[f32], num: f32, den: f32) -> f32 {
    let d = bin_mag(sig, den, SR);
    if d < 1e-9 {
        f32::INFINITY
    } else {
        bin_mag(sig, num, SR) / d
    }
}
