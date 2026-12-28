//! Editable, undo-aware audio buffer.
//!
//! [`EditBuffer`] is the document model behind the offline editor: a set of
//! channel vectors, an optional frame selection, and a linear undo/redo
//! history. Every destructive operation snapshots the channel data first, so
//! `undo` and `redo` restore the previous state byte-for-byte.
//!
//! Editing methods apply to [`EditBuffer::selection`] when it is set and to the
//! whole buffer otherwise. Methods that take an explicit frame position
//! ([`EditBuffer::insert_silence`], [`EditBuffer::paste`]) ignore the selection.

use std::f32::consts::PI;

/// Maximum number of undo snapshots retained before the oldest is dropped.
const UNDO_LIMIT: usize = 64;

/// A multichannel audio buffer with selection-aware editing and undo history.
#[derive(Debug, Clone, PartialEq)]
pub struct EditBuffer {
    /// Sample rate in Hz.
    pub sample_rate: u32,
    /// One `Vec<f32>` per channel, all nominally the same length.
    pub channels: Vec<Vec<f32>>,
    /// Optional `(start, end)` frame range used by selection-aware edits.
    pub selection: Option<(usize, usize)>,
    /// Snapshots captured before each destructive edit, oldest first.
    pub undo: Vec<Vec<Vec<f32>>>,
    /// Snapshots captured by `undo`, newest last.
    pub redo: Vec<Vec<Vec<f32>>>,
}

impl EditBuffer {
    /* ─────────────────────────── construction ─────────────────────────── */

    /// Creates an empty mono buffer at `sample_rate` Hz.
    pub fn new(sample_rate: u32) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            channels: vec![Vec::new()],
            selection: None,
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }

    /// Wraps a mono slice, copying it into a single channel.
    pub fn from_mono(samples: &[f32], sample_rate: u32) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            channels: vec![samples.to_vec()],
            selection: None,
            undo: Vec::new(),
            redo: Vec::new(),
        }
    }

    /// Number of channels.
    pub fn channel_count(&self) -> usize {
        self.channels.len()
    }

    /// Length of the longest channel, in frames.
    pub fn len(&self) -> usize {
        self.channels.iter().map(Vec::len).max().unwrap_or(0)
    }

    /// True when the buffer holds no frames.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Duration of the longest channel, in seconds.
    pub fn duration_secs(&self) -> f32 {
        self.len() as f32 / self.sample_rate.max(1) as f32
    }

    /// Resolves the active edit range, clamped to the buffer length.
    fn range(&self) -> (usize, usize) {
        let total = self.len();
        match self.selection {
            Some((a, b)) => {
                let s = a.min(total);
                let e = b.min(total);
                if s <= e {
                    (s, e)
                } else {
                    (e, s)
                }
            }
            None => (0, total),
        }
    }

    /* ──────────────────────────── undo / redo ─────────────────────────── */

    /// Snapshots the current channel data onto the undo stack.
    ///
    /// Clears the redo stack, since a new edit invalidates the future.
    pub fn push_undo(&mut self) {
        if self.undo.len() >= UNDO_LIMIT {
            self.undo.remove(0);
        }
        self.undo.push(self.channels.clone());
        self.redo.clear();
    }

    /// Restores the most recent snapshot. Returns `false` when the stack is empty.
    pub fn undo(&mut self) -> bool {
        match self.undo.pop() {
            Some(prev) => {
                self.redo.push(self.channels.clone());
                self.channels = prev;
                self.selection = None;
                true
            }
            None => false,
        }
    }

    /// Re-applies the most recently undone snapshot. Returns `false` when empty.
    pub fn redo(&mut self) -> bool {
        match self.redo.pop() {
            Some(next) => {
                self.undo.push(self.channels.clone());
                self.channels = next;
                self.selection = None;
                true
            }
            None => false,
        }
    }

    /* ─────────────────────────────── gain ─────────────────────────────── */

    /// Scales the active range so its absolute peak lands on `peak_db`.
    ///
    /// A silent buffer is left untouched.
    pub fn normalize(&mut self, peak_db: f32) {
        let (s, e) = self.range();
        let mut peak = 0.0f32;
        for ch in &self.channels {
            for v in ch.iter().take(e).skip(s) {
                peak = peak.max(v.abs());
            }
        }
        if !peak.is_finite() || peak <= 0.0 || !peak_db.is_finite() {
            return;
        }
        let target = 10f32.powf(peak_db / 20.0);
        let gain = target / peak;
        self.push_undo();
        self.scale_range(s, e, gain);
    }

    /// Applies `db` decibels of gain to the active range.
    pub fn amplify(&mut self, db: f32) {
        if !db.is_finite() {
            return;
        }
        let gain = 10f32.powf(db / 20.0);
        let (s, e) = self.range();
        self.push_undo();
        self.scale_range(s, e, gain);
    }

    fn scale_range(&mut self, s: usize, e: usize, gain: f32) {
        for ch in &mut self.channels {
            let hi = e.min(ch.len());
            if s < hi {
                for v in &mut ch[s..hi] {
                    *v *= gain;
                }
            }
        }
    }

    /* ─────────────────────────────── fades ────────────────────────────── */

    /// Linear fade-in over `secs` seconds at the start of the active range.
    pub fn fade_in(&mut self, secs: f32) {
        let (s, e) = self.range();
        let n = self.frames_for(secs).min(e.saturating_sub(s));
        if n == 0 {
            return;
        }
        self.push_undo();
        for ch in &mut self.channels {
            let hi = (s + n).min(ch.len());
            for (i, v) in ch[s.min(hi)..hi].iter_mut().enumerate() {
                *v *= i as f32 / n as f32;
            }
        }
    }

    /// Linear fade-out over `secs` seconds at the end of the active range.
    pub fn fade_out(&mut self, secs: f32) {
        let (s, e) = self.range();
        let n = self.frames_for(secs).min(e.saturating_sub(s));
        if n == 0 {
            return;
        }
        self.push_undo();
        for ch in &mut self.channels {
            let hi = e.min(ch.len());
            if hi <= s {
                continue;
            }
            let lo = hi.saturating_sub(n).max(s);
            let span = hi - lo;
            if span == 0 {
                continue;
            }
            for (i, v) in ch[lo..hi].iter_mut().enumerate() {
                *v *= 1.0 - (i as f32 + 1.0) / span as f32;
            }
        }
    }

    fn frames_for(&self, secs: f32) -> usize {
        if !secs.is_finite() || secs <= 0.0 {
            0
        } else {
            (secs * self.sample_rate.max(1) as f32).round() as usize
        }
    }

    /* ────────────────────────── destructive edits ─────────────────────── */

    /// Reverses the active range in place.
    pub fn reverse(&mut self) {
        let (s, e) = self.range();
        if e <= s + 1 {
            return;
        }
        self.push_undo();
        for ch in &mut self.channels {
            let hi = e.min(ch.len());
            if s < hi {
                ch[s..hi].reverse();
            }
        }
    }

    /// Replaces the active range with silence.
    pub fn silence(&mut self) {
        let (s, e) = self.range();
        if e <= s {
            return;
        }
        self.push_undo();
        for ch in &mut self.channels {
            let hi = e.min(ch.len());
            if s < hi {
                ch[s..hi].fill(0.0);
            }
        }
    }

    /// Discards everything outside the selection, then clears the selection.
    ///
    /// With no selection the buffer is unchanged.
    pub fn crop_to_selection(&mut self) {
        let (s, e) = self.range();
        if self.selection.is_none() {
            return;
        }
        self.push_undo();
        for ch in &mut self.channels {
            let hi = e.min(ch.len());
            let lo = s.min(hi);
            *ch = ch[lo..hi].to_vec();
        }
        self.selection = None;
    }

    /// Inserts `frames` of silence at frame `at` in every channel.
    pub fn insert_silence(&mut self, at: usize, frames: usize) {
        if frames == 0 {
            return;
        }
        self.push_undo();
        for ch in &mut self.channels {
            let pos = at.min(ch.len());
            ch.splice(pos..pos, std::iter::repeat(0.0).take(frames));
        }
    }

    /// Removes the active range and returns it as a channel snapshot.
    pub fn cut(&mut self) -> Vec<Vec<f32>> {
        let (s, e) = self.range();
        if e <= s {
            return Vec::new();
        }
        self.push_undo();
        let mut out = Vec::with_capacity(self.channels.len());
        for ch in &mut self.channels {
            let hi = e.min(ch.len());
            let lo = s.min(hi);
            out.push(ch[lo..hi].to_vec());
            ch.drain(lo..hi);
        }
        self.selection = None;
        out
    }

    /// Copies the active range without modifying the buffer.
    pub fn copy(&self) -> Vec<Vec<f32>> {
        let (s, e) = self.range();
        if e <= s {
            return Vec::new();
        }
        self.channels
            .iter()
            .map(|ch| {
                let hi = e.min(ch.len());
                let lo = s.min(hi);
                ch[lo..hi].to_vec()
            })
            .collect()
    }

    /// Inserts `data` at frame `at`, aligned channel by channel.
    ///
    /// Missing source channels reuse the last available channel; extra source
    /// channels are ignored. An empty `data` is a no-op.
    pub fn paste(&mut self, at: usize, data: &[Vec<f32>]) {
        if data.is_empty() {
            return;
        }
        let last = data.len() - 1;
        self.push_undo();
        for (ci, ch) in self.channels.iter_mut().enumerate() {
            let src = &data[ci.min(last)];
            let pos = at.min(ch.len());
            ch.splice(pos..pos, src.iter().copied());
        }
    }

    /// Subtracts the mean of the active range from every channel.
    pub fn dc_offset_remove(&mut self) {
        let (s, e) = self.range();
        if e <= s {
            return;
        }
        self.push_undo();
        for ch in &mut self.channels {
            let hi = e.min(ch.len());
            let lo = s.min(hi);
            if hi <= lo {
                continue;
            }
            let sum: f64 = ch[lo..hi].iter().map(|v| *v as f64).sum();
            let mean = (sum / (hi - lo) as f64) as f32;
            for v in &mut ch[lo..hi] {
                *v -= mean;
            }
        }
    }

    /// Trims leading and trailing frames below `threshold_db`, keeping the rest.
    pub fn trim_silence(&mut self, threshold_db: f32) {
        let (s, e) = self.range();
        if e <= s {
            return;
        }
        let thr = if threshold_db.is_finite() {
            10f32.powf(threshold_db / 20.0)
        } else {
            0.0
        };
        let mut first: Option<usize> = None;
        let mut last = s;
        for i in s..e {
            let mut peak = 0.0f32;
            for ch in &self.channels {
                if let Some(v) = ch.get(i) {
                    peak = peak.max(v.abs());
                }
            }
            if peak >= thr {
                if first.is_none() {
                    first = Some(i);
                }
                last = i;
            }
        }
        match first {
            Some(f) => {
                self.selection = Some((f, last + 1));
                self.crop_to_selection();
            }
            None => {
                self.selection = Some((s, s));
                self.crop_to_selection();
            }
        }
    }

    /// Crossfades the tail of the buffer into its head and drops the tail.
    ///
    /// The result loops without a click: frame 0 continues smoothly from what
    /// used to be the last frame.
    pub fn crossfade_loop(&mut self, secs: f32) {
        let n = self.len();
        if n < 4 {
            return;
        }
        let xf = self.frames_for(secs).min(n / 2);
        if xf == 0 {
            return;
        }
        self.push_undo();
        for ch in &mut self.channels {
            let len = ch.len();
            if len < xf * 2 {
                continue;
            }
            let tail_start = len - xf;
            for i in 0..xf {
                let t = (i as f32 + 0.5) / xf as f32;
                let head = ch[i];
                let tail = ch[tail_start + i];
                ch[i] = head * t + tail * (1.0 - t);
            }
            ch.truncate(tail_start);
        }
        self.selection = None;
    }

    /* ─────────────────────────────── meters ───────────────────────────── */

    /// Peak level of the active range in dBFS, `-inf` when silent.
    pub fn peak_db(&self) -> f32 {
        let (s, e) = self.range();
        let mut peak = 0.0f32;
        for ch in &self.channels {
            for v in ch.iter().take(e).skip(s) {
                peak = peak.max(v.abs());
            }
        }
        if peak <= 0.0 {
            f32::NEG_INFINITY
        } else {
            20.0 * peak.log10()
        }
    }

    /// RMS level of the active range in dBFS, `-inf` when silent.
    pub fn rms_db(&self) -> f32 {
        let (s, e) = self.range();
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for ch in &self.channels {
            for v in ch.iter().take(e).skip(s) {
                sum += (*v as f64) * (*v as f64);
                count += 1;
            }
        }
        if count == 0 || sum <= 0.0 {
            return f32::NEG_INFINITY;
        }
        let rms = (sum / count as f64).sqrt() as f32;
        20.0 * rms.log10()
    }

    /* ───────────────────────────── resampling ─────────────────────────── */

    /// Resamples every channel to `new_rate` with a windowed-sinc kernel.
    ///
    /// The kernel is low-passed to the smaller of the two Nyquist limits, so
    /// downsampling does not alias.
    pub fn resample(&mut self, new_rate: u32) {
        let new_rate = new_rate.max(1);
        if new_rate == self.sample_rate {
            return;
        }
        self.push_undo();
        let ratio = new_rate as f64 / self.sample_rate.max(1) as f64;
        for ch in &mut self.channels {
            *ch = resample_ratio(ch, ratio);
        }
        self.sample_rate = new_rate;
        self.selection = None;
    }
}

/* ───────────────────────────── kernel helpers ─────────────────────────── */

fn sinc(x: f32) -> f32 {
    if x.abs() < 1e-9 {
        1.0
    } else {
        let p = PI * x;
        p.sin() / p
    }
}

/// Blackman window over `[-1, 1]`.
fn blackman(t: f32) -> f32 {
    if t.abs() > 1.0 {
        return 0.0;
    }
    let p = PI * t;
    0.42 + 0.5 * p.cos() + 0.08 * (2.0 * p).cos()
}

/// Band-limited resampling of one channel by an output/input length ratio.
///
/// `ratio > 1` upsamples, `ratio < 1` downsamples. The cutoff follows
/// `min(1, ratio)` so the passband never exceeds the new Nyquist.
pub(crate) fn resample_ratio(input: &[f32], ratio: f64) -> Vec<f32> {
    if input.is_empty() || !ratio.is_finite() || ratio <= 0.0 {
        return Vec::new();
    }
    if (ratio - 1.0).abs() < 1e-9 {
        return input.to_vec();
    }
    let out_len = ((input.len() as f64) * ratio).round().max(1.0) as usize;
    let fc = ratio.min(1.0) as f32;
    let half = ((16.0 / fc).ceil() as i64).clamp(4, 512);
    let step = 1.0 / ratio;
    let mut out = vec![0.0f32; out_len];
    for (i, slot) in out.iter_mut().enumerate() {
        let pos = i as f64 * step;
        let center = pos.floor() as i64;
        let mut acc = 0.0f64;
        let mut wsum = 0.0f64;
        for k in -half..=half {
            let idx = center + k;
            if idx < 0 || idx as usize >= input.len() {
                continue;
            }
            let d = pos - idx as f64;
            let t = d as f32;
            let h = fc * sinc(fc * t) * blackman(t / half as f32);
            acc += input[idx as usize] as f64 * h as f64;
            wsum += h as f64;
        }
        *slot = if wsum.abs() > 1e-9 {
            (acc / wsum) as f32
        } else {
            0.0
        };
    }
    out
}
