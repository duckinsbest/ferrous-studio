//! Chunked inference: split a long track into overlapping segments, separate
//! each one, and stitch the results back together without seams.
//!
//! Demucs is trained on 7.8 s excerpts, so running it on a whole song means
//! windowing the audio, separating each window, and doing a weighted
//! overlap-add. The weights are a triangle that rises from 1 at the start of a
//! segment to `segment/2` in the middle and falls back to 1, so the middle of
//! every window — where the model saw the most context — dominates the blend
//! and the window edges, where the model saw zero padding, are faded out.
//!
//! ```text
//! segment k-1        segment k          segment k+1
//! |<-- 7.8 s -->|
//!            |<-- 7.8 s -->|
//!                     |<-- 7.8 s -->|
//!                 <-> hop = segment * (1 - overlap)
//! ```
//!
//! Audio is carried as **interleaved stereo** (`[L0, R0, L1, R1, ...]`) from
//! the public entry point all the way through the window, so one weight applies
//! to a frame's two samples together and the two channels cannot drift apart.
//!
//! The pipeline is generic over [`SegmentSeparator`] so the windowing logic can
//! be tested against a cheap stand-in instead of a 300 MB model.

use crate::htdemucs::{HtDemucs, HtDemucsConfig, ModelError};
use crate::safetensors::Weights;

/// Sample rate the released HTDemucs checkpoint was trained at.
pub const MODEL_SAMPLE_RATE: u32 = 44_100;

/// Order of the four stems in [`Stems`] and in the model output.
pub const STEM_NAMES: [&str; 4] = ["drums", "bass", "other", "vocals"];

/// How a long track is chopped up before it reaches the model.
#[derive(Clone, Debug, PartialEq)]
pub struct DemucsOptions {
    /// Segment length in seconds. The checkpoint was trained at 7.8 s.
    pub segment_secs: f32,
    /// Fraction of a segment shared with its neighbour, in `0.0..1.0`.
    pub overlap: f32,
    /// Number of time offsets to average over. `1` disables the shift trick.
    pub shifts: usize,
    /// Split the track into segments. `false` runs the whole signal at once,
    /// which needs memory proportional to the track length.
    pub split: bool,
}

impl Default for DemucsOptions {
    fn default() -> Self {
        DemucsOptions {
            segment_secs: 7.8,
            overlap: 0.25,
            shifts: 1,
            split: true,
        }
    }
}

/// Four separated stems plus the rate they are sampled at.
///
/// Every buffer is interleaved stereo: `[L0, R0, L1, R1, ...]`, so
/// `buffer.len() == 2 * frames`.
#[derive(Clone, Debug, PartialEq)]
pub struct Stems {
    /// Sample rate of every buffer below.
    pub sample_rate: u32,
    /// Percussion.
    pub drums: Vec<f32>,
    /// Low-frequency harmonic content.
    pub bass: Vec<f32>,
    /// Everything that is neither drums, bass nor vocals.
    pub other: Vec<f32>,
    /// Lead and backing vocals.
    pub vocals: Vec<f32>,
}

impl Stems {
    /// Borrow the stems in [`STEM_NAMES`] order.
    pub fn as_slices(&self) -> [&[f32]; 4] {
        [&self.drums, &self.bass, &self.other, &self.vocals]
    }

    /// Borrow the stems mutably in [`STEM_NAMES`] order.
    pub fn as_mut_slices(&mut self) -> [&mut [f32]; 4] {
        [
            &mut self.drums,
            &mut self.bass,
            &mut self.other,
            &mut self.vocals,
        ]
    }

    /// Length of each interleaved buffer, in samples (two per frame).
    pub fn len(&self) -> usize {
        self.drums.len()
    }

    /// Number of stereo frames per stem.
    pub fn frames(&self) -> usize {
        self.drums.len() / 2
    }

    /// True when the stems are empty.
    pub fn is_empty(&self) -> bool {
        self.drums.is_empty()
    }
}

/// Something that can separate one fixed-length interleaved stereo segment.
///
/// Implemented by [`ModelSeparator`] for the real graph and by test doubles
/// that need the windowing logic without the weights.
pub trait SegmentSeparator {
    /// Separate interleaved stereo into `[drums, bass, other, vocals]`.
    ///
    /// The input holds `2 * n` samples and each returned buffer must hold at
    /// least that many.
    fn separate_segment(&self, interleaved: &[f32]) -> Result<[Vec<f32>; 4], ModelError>;
}

/// [`SegmentSeparator`] backed by a loaded HTDemucs graph.
pub struct ModelSeparator<'a> {
    /// The graph.
    pub model: &'a HtDemucs,
    /// The checkpoint.
    pub weights: &'a Weights,
}

impl SegmentSeparator for ModelSeparator<'_> {
    fn separate_segment(&self, interleaved: &[f32]) -> Result<[Vec<f32>; 4], ModelError> {
        let frames = interleaved.len() / 2;
        if frames == 0 {
            return Err(ModelError::Pipeline("empty segment".into()));
        }
        let mut data = vec![0.0f32; 2 * frames];
        for i in 0..frames {
            data[i] = interleaved[2 * i];
            data[frames + i] = interleaved[2 * i + 1];
        }
        let x = fs_tensor::Tensor {
            data,
            shape: vec![1, 2, frames],
        };
        let y = self.model.forward(&x, self.weights)?;
        if y.shape.len() != 4 || y.shape[1] != 4 || y.shape[2] != 2 {
            return Err(ModelError::Pipeline(format!(
                "model returned {:?}, expected [1, 4, 2, T]",
                y.shape
            )));
        }
        let t = y.shape[3];
        let mut out: [Vec<f32>; 4] = Default::default();
        for (s, buf) in out.iter_mut().enumerate() {
            let mut v = vec![0.0f32; 2 * t];
            for i in 0..t {
                v[2 * i] = y.data[(s * 2) * t + i];
                v[2 * i + 1] = y.data[(s * 2 + 1) * t + i];
            }
            *buf = v;
        }
        Ok(out)
    }
}

/// Triangular overlap-add window used by Demucs.
///
/// `[1, 2, ..., n/2, n - n/2, ..., 2, 1]`: it never reaches zero, so a frame
/// covered by exactly one segment is still reproduced at full amplitude.
pub fn triangular_window(n: usize) -> Vec<f32> {
    let mut w = vec![0.0f32; n];
    if n == 0 {
        return w;
    }
    let half = n / 2;
    for (i, v) in w.iter_mut().enumerate() {
        *v = if i < half {
            (i + 1) as f32
        } else {
            (n - i) as f32
        };
    }
    w
}

/// Windowed-sinc sample-rate conversion.
///
/// Band-limited interpolation with a Hann-tapered sinc kernel 32 samples wide,
/// normalised per output sample so DC gain is exactly 1. When downsampling the
/// cutoff follows the ratio so the signal is low-passed before it is decimated.
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let ratio = to as f64 / from as f64;
    let out_len = ((x.len() as f64) * ratio).round().max(1.0) as usize;
    let cutoff = if ratio < 1.0 { ratio } else { 1.0 } * 0.94;
    let half: i64 = 16;
    let mut out = vec![0.0f32; out_len];

    for (i, slot) in out.iter_mut().enumerate() {
        let center = i as f64 / ratio;
        let base = center.floor() as i64;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in -half + 1..=half {
            let idx = base + k;
            if idx < 0 || idx as usize >= x.len() {
                continue;
            }
            let t = center - idx as f64;
            if t.abs() > half as f64 {
                continue;
            }
            let arg = std::f64::consts::PI * t * cutoff;
            let sinc = if t.abs() < 1e-12 {
                1.0
            } else {
                arg.sin() / arg
            };
            let taper = 0.5 * (1.0 + (std::f64::consts::PI * t / half as f64).cos());
            let w = sinc * cutoff * taper;
            acc += x[idx as usize] as f64 * w;
            wsum += w;
        }
        *slot = if wsum.abs() > 1e-12 {
            (acc / wsum) as f32
        } else {
            0.0
        };
    }
    out
}

/// Circularly shift `x` by `off` samples (positive shifts delay).
fn roll(x: &[f32], off: usize) -> Vec<f32> {
    let n = x.len();
    if n == 0 {
        return Vec::new();
    }
    let off = off % n;
    if off == 0 {
        return x.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    out.extend_from_slice(&x[n - off..]);
    out.extend_from_slice(&x[..n - off]);
    out
}

/// Deinterleave, resample each channel, reinterleave.
fn resample_stereo(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to {
        return x.to_vec();
    }
    let frames = x.len() / 2;
    let mut l = Vec::with_capacity(frames);
    let mut r = Vec::with_capacity(frames);
    for i in 0..frames {
        l.push(x[2 * i]);
        r.push(x[2 * i + 1]);
    }
    let l = resample(&l, from, to);
    let r = resample(&r, from, to);
    let n = l.len().min(r.len());
    let mut out = Vec::with_capacity(2 * n);
    for i in 0..n {
        out.push(l[i]);
        out.push(r[i]);
    }
    out
}

/// Separate `left`/`right` into four stems.
///
/// The buffers are resampled to 44.1 kHz for the model and back to
/// `sample_rate` afterwards, so any input rate works. Both channels must have
/// the same length; the shorter one wins if they differ. Each returned stem is
/// interleaved stereo and exactly `2 * left.len()` long.
pub fn separate(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    weights: &Weights,
    opts: &DemucsOptions,
) -> Result<Stems, ModelError> {
    let model = HtDemucs::new(HtDemucsConfig::default())?;
    let sep = ModelSeparator {
        model: &model,
        weights,
    };
    separate_with(&sep, left, right, sample_rate, opts)
}

/// [`separate`] with an explicit separator, which is what tests drive.
pub fn separate_with<S: SegmentSeparator>(
    sep: &S,
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    opts: &DemucsOptions,
) -> Result<Stems, ModelError> {
    if sample_rate == 0 {
        return Err(ModelError::Pipeline("sample rate must be non-zero".into()));
    }
    let n = left.len().min(right.len());
    if n == 0 {
        return Err(ModelError::Pipeline("empty input".into()));
    }
    if !(0.0..1.0).contains(&opts.overlap) {
        return Err(ModelError::Pipeline(format!(
            "overlap must be in 0.0..1.0, got {}",
            opts.overlap
        )));
    }
    if !(opts.segment_secs.is_finite() && opts.segment_secs > 0.0) {
        return Err(ModelError::Pipeline(format!(
            "segment_secs must be positive, got {}",
            opts.segment_secs
        )));
    }
    if opts.shifts == 0 {
        return Err(ModelError::Pipeline("shifts must be at least 1".into()));
    }

    // Interleave, then bring both channels to the model's rate together.
    let mut stereo = Vec::with_capacity(2 * n);
    for i in 0..n {
        stereo.push(left[i]);
        stereo.push(right[i]);
    }
    let model_rate = resample_stereo(&stereo, sample_rate, MODEL_SAMPLE_RATE);
    let frames = model_rate.len() / 2;

    let shifts = opts.shifts;
    let mut acc: [Vec<f64>; 4] = [
        vec![0.0; 2 * frames],
        vec![0.0; 2 * frames],
        vec![0.0; 2 * frames],
        vec![0.0; 2 * frames],
    ];

    for s in 0..shifts {
        let off = if shifts == 1 { 0 } else { s * frames / shifts };
        let shifted = roll(&model_rate, 2 * off);
        let part = run_once(sep, &shifted, opts)?;
        for (dst, src) in acc.iter_mut().zip(part.iter()) {
            let un = roll(src, 2 * ((frames - off) % frames.max(1)));
            for (d, v) in dst.iter_mut().zip(un.iter()) {
                *d += *v as f64;
            }
        }
    }

    let inv = 1.0 / shifts as f64;
    let mut out: [Vec<f32>; 4] = Default::default();
    for (dst, src) in out.iter_mut().zip(acc.iter()) {
        let mut v: Vec<f32> = src.iter().map(|x| (x * inv) as f32).collect();
        let back = resample_stereo(&v, MODEL_SAMPLE_RATE, sample_rate);
        v = back;
        v.resize(2 * n, 0.0);
        v.truncate(2 * n);
        *dst = v;
    }

    let [drums, bass, other, vocals] = out;
    Ok(Stems {
        sample_rate,
        drums,
        bass,
        other,
        vocals,
    })
}

/// One pass of windowing and overlap-add at the model's sample rate.
///
/// `stereo` is interleaved and its length is even.
fn run_once<S: SegmentSeparator>(
    sep: &S,
    stereo: &[f32],
    opts: &DemucsOptions,
) -> Result<[Vec<f32>; 4], ModelError> {
    let frames = stereo.len() / 2;
    let seg = ((opts.segment_secs as f64 * MODEL_SAMPLE_RATE as f64).round() as usize).max(2);
    // The graph needs at least two STFT hops to be meaningful.
    let seg = seg.max(2 * 1024);

    if !opts.split {
        let stems = sep.separate_segment(stereo)?;
        let mut out: [Vec<f32>; 4] = Default::default();
        for (i, (dst, src)) in out.iter_mut().zip(stems.iter()).enumerate() {
            if src.len() < 2 * frames {
                return Err(ModelError::Pipeline(format!(
                    "separator returned {} samples for stem {i}, expected {}",
                    src.len(),
                    2 * frames
                )));
            }
            *dst = src[..2 * frames].to_vec();
        }
        return Ok(out);
    }

    let hop = (((seg as f64) * (1.0 - opts.overlap as f64)).round() as usize).max(1);
    let n_seg = if frames <= seg {
        1
    } else {
        (frames - seg + hop - 1) / hop + 1
    };
    let total = (n_seg - 1) * hop + seg;

    let mut buf = vec![0.0f32; 2 * total];
    buf[..2 * frames].copy_from_slice(stereo);

    let window = triangular_window(seg);
    let mut acc: [Vec<f64>; 4] = [
        vec![0.0; 2 * total],
        vec![0.0; 2 * total],
        vec![0.0; 2 * total],
        vec![0.0; 2 * total],
    ];
    let mut wsum = vec![0.0f64; 2 * total];

    for k in 0..n_seg {
        let start = k * hop;
        let chunk = &buf[2 * start..2 * (start + seg)];
        let stems = sep.separate_segment(chunk)?;
        for (i, s) in stems.iter().enumerate() {
            if s.len() < 2 * seg {
                return Err(ModelError::Pipeline(format!(
                    "separator returned {} samples for stem {i}, expected {}",
                    s.len(),
                    2 * seg
                )));
            }
        }
        for i in 0..seg {
            let w = window[i] as f64;
            let base = 2 * (start + i);
            for c in 0..2 {
                wsum[base + c] += w;
                for (a, s) in acc.iter_mut().zip(stems.iter()) {
                    a[base + c] += w * s[2 * i + c] as f64;
                }
            }
        }
    }

    let mut out: [Vec<f32>; 4] = Default::default();
    for (dst, src) in out.iter_mut().zip(acc.iter()) {
        let mut v = Vec::with_capacity(2 * frames);
        for i in 0..2 * frames {
            let w = wsum[i];
            v.push(if w > 0.0 {
                (src[i] / w) as f32
            } else {
                src[i] as f32
            });
        }
        *dst = v;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Passes the input straight through to every stem: the overlap-add of a
    /// constant signal must then reproduce that constant exactly.
    struct Identity;

    impl SegmentSeparator for Identity {
        fn separate_segment(&self, interleaved: &[f32]) -> Result<[Vec<f32>; 4], ModelError> {
            Ok([
                interleaved.to_vec(),
                interleaved.to_vec(),
                interleaved.to_vec(),
                interleaved.to_vec(),
            ])
        }
    }

    /// Returns zeros, to prove the pipeline cannot invent signal.
    struct Silence;

    impl SegmentSeparator for Silence {
        fn separate_segment(&self, interleaved: &[f32]) -> Result<[Vec<f32>; 4], ModelError> {
            let z = vec![0.0f32; interleaved.len()];
            Ok([z.clone(), z.clone(), z.clone(), z])
        }
    }

    /// Counts how many segments it was handed.
    struct Counter(std::cell::Cell<usize>);

    impl SegmentSeparator for Counter {
        fn separate_segment(&self, interleaved: &[f32]) -> Result<[Vec<f32>; 4], ModelError> {
            self.0.set(self.0.get() + 1);
            let z = vec![0.0f32; interleaved.len()];
            Ok([z.clone(), z.clone(), z.clone(), z])
        }
    }

    #[test]
    fn defaults_match_demucs() {
        let o = DemucsOptions::default();
        assert_eq!(o.segment_secs, 7.8);
        assert_eq!(o.overlap, 0.25);
        assert_eq!(o.shifts, 1);
        assert!(o.split);
        assert_eq!(MODEL_SAMPLE_RATE, 44_100);
        assert_eq!(STEM_NAMES, ["drums", "bass", "other", "vocals"]);
    }

    #[test]
    fn triangular_window_shape() {
        let w = triangular_window(8);
        assert_eq!(w, vec![1.0, 2.0, 3.0, 4.0, 4.0, 3.0, 2.0, 1.0]);
        assert!(w.iter().all(|v| *v > 0.0), "window must never reach zero");
        assert!(triangular_window(0).is_empty());
    }

    #[test]
    fn three_segment_signal_has_no_seams() {
        // 3 segments at the default settings: 7.8 s each, 25% overlap.
        let seg = (7.8f32 * MODEL_SAMPLE_RATE as f32).round() as usize;
        let hop = ((seg as f32) * 0.75).round() as usize;
        let len = 2 * hop + seg; // exactly three segments, no padding needed
        let level = 0.42f32;
        let left = vec![level; len];
        let right = vec![-level; len];

        let stems = separate_with(
            &Identity,
            &left,
            &right,
            MODEL_SAMPLE_RATE,
            &DemucsOptions::default(),
        )
        .unwrap();
        assert_eq!(stems.frames(), len);
        assert_eq!(stems.len(), 2 * len);

        for (name, s) in STEM_NAMES.iter().zip(stems.as_slices()) {
            assert_eq!(s.len(), 2 * len, "{name} length");

            // No frame-to-frame jump anywhere, including at the segment joins.
            // Samples are interleaved, so compare like with like (stride 2).
            let mut worst = 0.0f32;
            for i in 2..s.len() {
                let d = (s[i] - s[i - 2]).abs();
                if d > worst {
                    worst = d;
                }
            }
            assert!(
                worst <= 0.05,
                "{name} has a {worst} discontinuity between samples"
            );

            // The blend reproduces the input rather than attenuating it, and the
            // channels stay where they were put.
            for i in 0..len {
                assert!(
                    (s[2 * i] - level).abs() < 1e-3,
                    "{name} L frame {i} is {}",
                    s[2 * i]
                );
                assert!(
                    (s[2 * i + 1] + level).abs() < 1e-3,
                    "{name} R frame {i} is {}",
                    s[2 * i + 1]
                );
            }
        }
    }

    #[test]
    fn zero_input_gives_zero_output() {
        let len = 5 * MODEL_SAMPLE_RATE as usize;
        let left = vec![0.0f32; len];
        let right = vec![0.0f32; len];
        let stems = separate_with(
            &Identity,
            &left,
            &right,
            MODEL_SAMPLE_RATE,
            &DemucsOptions::default(),
        )
        .unwrap();
        for s in stems.as_slices() {
            assert_eq!(s.len(), 2 * len);
            assert!(s.iter().all(|v| *v == 0.0), "silence produced signal");
        }

        // Also through a separator that returns zeros for a non-silent input.
        let loud = vec![0.5f32; len];
        let stems = separate_with(
            &Silence,
            &loud,
            &loud,
            MODEL_SAMPLE_RATE,
            &DemucsOptions::default(),
        )
        .unwrap();
        for s in stems.as_slices() {
            assert!(s.iter().all(|v| *v == 0.0));
        }
    }

    #[test]
    fn chunk_count_is_the_expected_number() {
        let seg = (7.8f32 * MODEL_SAMPLE_RATE as f32).round() as usize;
        let hop = ((seg as f32) * 0.75).round() as usize;
        for (len, expect) in [
            (seg / 2, 1usize),
            (seg, 1),
            (seg + 1, 2),
            (seg + hop, 2),
            (2 * hop + seg, 3),
        ] {
            let c = Counter(std::cell::Cell::new(0));
            let l = vec![0.0f32; len];
            let _ =
                separate_with(&c, &l, &l, MODEL_SAMPLE_RATE, &DemucsOptions::default()).unwrap();
            assert_eq!(c.0.get(), expect, "len {len}");
        }
    }

    #[test]
    fn output_length_always_matches_input() {
        for len in [1usize, 17, 1000, 44_100, 100_000, 300_000] {
            let l: Vec<f32> = (0..len).map(|i| (i as f32 * 0.001).sin() * 0.3).collect();
            let stems = separate_with(
                &Identity,
                &l,
                &l,
                MODEL_SAMPLE_RATE,
                &DemucsOptions::default(),
            )
            .unwrap();
            for s in stems.as_slices() {
                assert_eq!(s.len(), 2 * len);
                assert!(s.iter().all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn resample_preserves_length_and_level() {
        let sr_from = 44_100u32;
        let sr_to = 48_000u32;
        let n = sr_from as usize; // 1 s
        let freq = 1000.0f32;
        let x: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * freq * i as f32 / sr_from as f32).sin() * 0.5)
            .collect();

        let up = resample(&x, sr_from, sr_to);
        assert_eq!(up.len(), sr_to as usize);

        let rms = |v: &[f32]| -> f64 {
            (v.iter().map(|a| (*a as f64) * (*a as f64)).sum::<f64>() / v.len() as f64).sqrt()
        };
        let r0 = rms(&x);
        let r1 = rms(&up);
        assert!((r1 / r0 - 1.0).abs() < 0.02, "rms ratio {}", r1 / r0);

        let down = resample(&up, sr_to, sr_from);
        assert_eq!(down.len(), n);
        let r2 = rms(&down);
        assert!(
            (r2 / r0 - 1.0).abs() < 0.02,
            "round-trip rms ratio {}",
            r2 / r0
        );

        // Interior correlation should be high.
        let skip = 2000;
        let mut num = 0.0f64;
        let mut da = 0.0f64;
        let mut db = 0.0f64;
        for i in skip..n - skip {
            num += x[i] as f64 * down[i] as f64;
            da += (x[i] as f64).powi(2);
            db += (down[i] as f64).powi(2);
        }
        let corr = num / (da.sqrt() * db.sqrt());
        assert!(corr > 0.99, "correlation {corr}");
    }

    #[test]
    fn resample_is_identity_at_the_same_rate() {
        let x = vec![1.0f32, -0.5, 0.25];
        assert_eq!(resample(&x, 44_100, 44_100), x);
        assert!(resample(&[], 44_100, 48_000).is_empty());
    }

    #[test]
    fn pipeline_handles_a_foreign_sample_rate() {
        let n = 48_000usize; // 1 s at 48 kHz
        let x: Vec<f32> = (0..n)
            .map(|i| (2.0 * std::f32::consts::PI * 220.0 * i as f32 / 48_000.0).sin() * 0.2)
            .collect();
        let stems = separate_with(&Identity, &x, &x, 48_000, &DemucsOptions::default()).unwrap();
        assert_eq!(stems.sample_rate, 48_000);
        for s in stems.as_slices() {
            assert_eq!(s.len(), 2 * n);
            assert!(s.iter().all(|v| v.is_finite()));
        }
    }

    #[test]
    fn split_false_runs_a_single_pass() {
        let c = Counter(std::cell::Cell::new(0));
        let l = vec![0.1f32; 100_000];
        let opts = DemucsOptions {
            split: false,
            ..Default::default()
        };
        let _ = separate_with(&c, &l, &l, MODEL_SAMPLE_RATE, &opts).unwrap();
        assert_eq!(c.0.get(), 1);
    }

    #[test]
    fn shifts_average_without_changing_level() {
        let len = 3 * 44_100usize;
        let level = 0.3f32;
        let l = vec![level; len];
        let opts = DemucsOptions {
            shifts: 4,
            ..Default::default()
        };
        let stems = separate_with(&Identity, &l, &l, MODEL_SAMPLE_RATE, &opts).unwrap();
        for s in stems.as_slices() {
            assert_eq!(s.len(), 2 * len);
            let worst = s.iter().fold(0.0f32, |a, v| a.max((v - level).abs()));
            assert!(worst < 1e-3, "shift averaging moved the level by {worst}");
        }
    }

    #[test]
    fn bad_options_are_rejected() {
        let l = vec![0.0f32; 1000];
        let mut o = DemucsOptions::default();
        o.overlap = 1.0;
        assert!(separate_with(&Identity, &l, &l, 44_100, &o).is_err());
        let mut o = DemucsOptions::default();
        o.segment_secs = 0.0;
        assert!(separate_with(&Identity, &l, &l, 44_100, &o).is_err());
        let mut o = DemucsOptions::default();
        o.shifts = 0;
        assert!(separate_with(&Identity, &l, &l, 44_100, &o).is_err());
        assert!(separate_with(&Identity, &[], &[], 44_100, &DemucsOptions::default()).is_err());
        assert!(separate_with(&Identity, &l, &l, 0, &DemucsOptions::default()).is_err());
    }

    #[test]
    fn roll_is_circular() {
        let x = vec![1.0f32, 2.0, 3.0, 4.0];
        assert_eq!(roll(&x, 1), vec![4.0, 1.0, 2.0, 3.0]);
        assert_eq!(roll(&x, 0), x);
        assert_eq!(roll(&x, 4), x);
        assert!(roll(&[], 3).is_empty());
    }

    #[test]
    fn model_separator_deinterleaves_and_reinterleaves() {
        // With a tiny custom config the graph still runs, which checks that the
        // adapter's plumbing (deinterleave -> tensor -> interleave) is sound.
        let cfg = HtDemucsConfig {
            channels: 8,
            n_fft: 512,
            hop: 128,
            groups: 2,
            transformer_layers: 1,
            transformer_heads: 2,
            transformer_dim: 32,
            ffn_dim: 64,
            ..HtDemucsConfig::default()
        };
        let model = HtDemucs::new(cfg.clone()).unwrap();
        let w = crate::htdemucs::synthetic_weights(&cfg);
        let sep = ModelSeparator {
            model: &model,
            weights: &w,
        };
        let frames = 1024usize;
        let mut inter = Vec::with_capacity(2 * frames);
        for i in 0..frames {
            inter.push((i as f32 * 0.01).sin() * 0.2);
            inter.push((i as f32 * 0.02).cos() * 0.2);
        }
        let stems = sep.separate_segment(&inter).unwrap();
        for s in stems.iter() {
            assert_eq!(s.len(), 2 * frames);
            assert!(s.iter().all(|v| v.is_finite()));
        }
    }
}
