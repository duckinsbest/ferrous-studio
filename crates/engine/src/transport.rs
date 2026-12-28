//! Transport clock and loop region maths.
//!
//! The transport is expressed in *beats* because the model (`fs-model`) is
//! entirely beat-based. Samples are derived from beats with the current tempo,
//! which makes tempo automation a simple re-evaluation of
//! [`beats_per_sample`] at the start of every block.

/// Converts a tempo in BPM and a sample rate into beats advanced per sample.
///
/// `beats_per_sample(48_000.0, 120.0) == 1.0 / 24_000.0` — one beat every
/// 24000 samples, i.e. half a second.
pub fn beats_per_sample(sample_rate: f64, bpm: f64) -> f64 {
    let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
        sample_rate
    } else {
        48_000.0
    };
    let tempo = if bpm.is_finite() && bpm > 0.0 {
        bpm
    } else {
        120.0
    };
    tempo / 60.0 / sr
}

/// Playhead state of the engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Transport {
    /// Whether the sequencer is currently producing audio.
    pub playing: bool,
    /// Absolute position on the timeline, in beats.
    pub position_beats: f64,
    /// Monotonic count of rendered samples since the engine was created.
    pub sample_pos: u64,
}

impl Default for Transport {
    fn default() -> Self {
        Self::new()
    }
}

impl Transport {
    /// A stopped transport parked at beat 0.
    pub fn new() -> Self {
        Self {
            playing: false,
            position_beats: 0.0,
            sample_pos: 0,
        }
    }

    /// Moves the playhead forward by `beats` without applying loop wrapping.
    ///
    /// Loop wrapping is handled by [`LoopRegion::wrap`] so that the caller can
    /// schedule the *unwrapped* segments of a block first.
    pub fn advance(&mut self, beats: f64) {
        if beats.is_finite() {
            self.position_beats += beats;
        }
    }
}

/// A loop bracket on the timeline.
///
/// The region is inactive when `enabled` is false, when the span is not
/// positive, or when any endpoint is non-finite.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LoopRegion {
    /// Mirrors `Song::loop_enabled`.
    pub enabled: bool,
    /// Start of the loop, in beats.
    pub start: f64,
    /// End of the loop, in beats.
    pub end: f64,
}

impl Default for LoopRegion {
    fn default() -> Self {
        Self {
            enabled: false,
            start: 0.0,
            end: 16.0,
        }
    }
}

impl LoopRegion {
    /// Builds a region from a song, sanitising non-finite values.
    pub fn from_song(song: &fs_model::Song) -> Self {
        let start = if song.loop_start.is_finite() {
            song.loop_start.max(0.0) as f64
        } else {
            0.0
        };
        let end = if song.loop_end.is_finite() {
            song.loop_end as f64
        } else {
            start + 16.0
        };
        Self {
            enabled: song.loop_enabled,
            start,
            end,
        }
    }

    /// True when the region is enabled *and* spans a positive number of beats.
    pub fn active(&self) -> bool {
        self.enabled && self.start.is_finite() && self.end.is_finite() && self.end > self.start
    }

    /// Length of the loop in beats, or `0.0` when inactive.
    pub fn len(&self) -> f64 {
        if self.active() {
            self.end - self.start
        } else {
            0.0
        }
    }

    /// Wraps a position that has run past `end` back into the region.
    ///
    /// Positions before `start` are left alone: a DAW plays into the loop from
    /// the left and only jumps once it reaches `end`.
    pub fn wrap(&self, position: f64) -> f64 {
        if !self.active() || !position.is_finite() {
            return position;
        }
        if position < self.end {
            return position;
        }
        let len = self.len();
        if len <= 0.0 {
            return position;
        }
        self.start + (position - self.end).rem_euclid(len)
    }
}

/// One contiguous stretch of a block that does not cross the loop point.
///
/// `beat_start..beat_end` is the timeline window; `sample_start` is the offset
/// of the window inside the block being rendered.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Segment {
    /// First beat covered by this segment.
    pub beat_start: f64,
    /// One past the last beat covered by this segment.
    pub beat_end: f64,
    /// Sample offset of `beat_start` inside the current block.
    pub sample_start: usize,
}

/// Maximum number of segments a single block can be split into.
///
/// A block is a few milliseconds; even a 1/64-beat loop cannot wrap more than
/// a handful of times. Extra wraps are folded into the last segment.
pub const MAX_SEGMENTS: usize = 8;

/// Splits a block of `frames` samples starting at `position` into segments that
/// never straddle the loop end.
///
/// Returns the segments, how many are valid, and the playhead position at the
/// end of the block (already wrapped).
pub fn split_block(
    position: f64,
    bps: f64,
    frames: usize,
    loop_region: &LoopRegion,
) -> ([Segment; MAX_SEGMENTS], usize, f64) {
    let mut segs = [Segment {
        beat_start: 0.0,
        beat_end: 0.0,
        sample_start: 0,
    }; MAX_SEGMENTS];
    let mut count = 0usize;
    let frames = frames.max(1);
    let bps = if bps.is_finite() && bps > 0.0 {
        bps
    } else {
        1.0 / 48_000.0
    };
    let total_beats = bps * frames as f64;

    let mut pos = if position.is_finite() {
        position.max(0.0)
    } else {
        0.0
    };
    // Starting past the loop end means we are already outside the bracket.
    pos = loop_region.wrap(pos);

    let mut consumed = 0.0f64;
    let mut guard = 0usize;

    while consumed < total_beats - 1e-12 && guard < MAX_SEGMENTS * 4 {
        guard += 1;
        let remaining = total_beats - consumed;
        let mut take = remaining;

        if loop_region.active() && pos < loop_region.end {
            let until_end = loop_region.end - pos;
            if until_end <= 1e-12 {
                pos = loop_region.start;
                continue;
            }
            if take > until_end {
                take = until_end;
            }
        }

        if count < MAX_SEGMENTS {
            let sample_start = ((consumed / bps) as usize).min(frames.saturating_sub(1));
            segs[count] = Segment {
                beat_start: pos,
                beat_end: pos + take,
                sample_start,
            };
            count += 1;
        }
        consumed += take;
        pos += take;

        if loop_region.active() && pos >= loop_region.end - 1e-9 && consumed < total_beats - 1e-12 {
            pos = loop_region.start;
        }
    }

    let end_pos = loop_region.wrap(pos);
    (segs, count, end_pos)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bps_matches_definition() {
        let b = beats_per_sample(48_000.0, 120.0);
        assert!((b - 1.0 / 24_000.0).abs() < 1e-15);
    }

    #[test]
    fn bps_survives_garbage() {
        assert!(beats_per_sample(0.0, 0.0).is_finite());
        assert!(beats_per_sample(f64::NAN, f64::NAN).is_finite());
    }

    #[test]
    fn wrap_folds_into_region() {
        let lr = LoopRegion {
            enabled: true,
            start: 4.0,
            end: 8.0,
        };
        assert!((lr.wrap(8.0) - 4.0).abs() < 1e-9);
        assert!((lr.wrap(9.5) - 5.5).abs() < 1e-9);
        assert!((lr.wrap(3.0) - 3.0).abs() < 1e-9);
    }

    #[test]
    fn split_produces_two_segments_on_wrap() {
        let lr = LoopRegion {
            enabled: true,
            start: 0.0,
            end: 1.0,
        };
        let bps = beats_per_sample(48_000.0, 120.0);
        let (segs, n, end) = split_block(0.9, bps, 4800, &lr);
        assert_eq!(n, 2);
        assert!((segs[0].beat_start - 0.9).abs() < 1e-9);
        assert!((segs[0].beat_end - 1.0).abs() < 1e-6);
        assert!((segs[1].beat_start - 0.0).abs() < 1e-9);
        assert!(end >= 0.0 && end < 1.0, "end {end}");
    }
}
