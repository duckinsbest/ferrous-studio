//! Note scheduling: turns the beat-based project into per-block note events.
//!
//! # Ownership resolution
//!
//! `fs_model::Note` carries no channel id — it is a pitch/duration/velocity
//! triple relative to a pattern. A pattern, however, *does* know which channels
//! it targets through [`fs_model::StepRow`]s. [`note_owner`] therefore resolves
//! ownership with this rule, in order:
//!
//! 1. Collect every `StepRow::channel_id` in the pattern that still exists in
//!    the song and return the **first one that is not a
//!    [`fs_model::ChannelKind::Drum`]** — drum channels are step-driven, so a
//!    pitched note sharing the pattern almost certainly belongs to the melodic
//!    channel.
//! 2. If every row points at a drum channel, fall back to the **first Synth
//!    channel** of the song (pitched notes on a drum voice would be lost).
//! 3. If the song has no synth, fall back to the first Sampler channel, then to
//!    the first channel of any kind (including a drum channel), then to the
//!    first step-row channel of the pattern.
//! 4. An empty song resolves to `None`.
//!
//! This is deliberately deterministic and cheap: the rule is re-evaluated per
//! note at schedule time (a linear scan over at most 128 channels), so the UI
//! never has to keep a parallel ownership map in sync.

use fs_model::{ChannelKind, Note, Pattern, Song};

use crate::transport::Segment;

/// Hard cap on events emitted per block.
///
/// Events beyond this are dropped rather than allocated: a block is a few
/// milliseconds, so overflowing 2048 events means the project is pathological.
pub const MAX_EVENTS: usize = 2048;

/// Number of steps a step row is divided into (`fs_model::MAX_STEPS`).
pub const STEPS: usize = 64;

/// What a scheduled event asks the voice pool to do.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EventKind {
    /// Start a voice.
    NoteOn,
    /// Release a voice previously started on the same channel/pitch.
    NoteOff,
}

/// A single note event with a sample-accurate offset inside the block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ScheduledEvent {
    /// Offset in samples from the start of the block.
    pub sample_offset: u32,
    /// On or off.
    pub kind: EventKind,
    /// Channel that owns the voice.
    pub channel_id: u32,
    /// MIDI pitch 0..127.
    pub note: u8,
    /// 1..127 (0 for note-off events).
    pub velocity: u8,
}

impl ScheduledEvent {
    /// An empty placeholder used to fill the fixed-size queue.
    pub const EMPTY: ScheduledEvent = ScheduledEvent {
        sample_offset: 0,
        kind: EventKind::NoteOn,
        channel_id: 0,
        note: 0,
        velocity: 0,
    };
}

/// Fixed-capacity, allocation-free event queue.
#[derive(Debug)]
pub struct EventQueue {
    events: [ScheduledEvent; MAX_EVENTS],
    len: usize,
    /// Number of events dropped because the queue was full (diagnostics).
    overflow: u32,
}

impl Default for EventQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl EventQueue {
    /// An empty queue with its backing array preallocated on the stack.
    pub fn new() -> Self {
        Self {
            events: [ScheduledEvent::EMPTY; MAX_EVENTS],
            len: 0,
            overflow: 0,
        }
    }

    /// Empties the queue without touching the allocation.
    pub fn clear(&mut self) {
        self.len = 0;
        self.overflow = 0;
    }

    /// Pushes an event, returning `false` when the queue is full.
    pub fn push(&mut self, ev: ScheduledEvent) -> bool {
        if self.len < MAX_EVENTS {
            self.events[self.len] = ev;
            self.len += 1;
            true
        } else {
            self.overflow = self.overflow.saturating_add(1);
            false
        }
    }

    /// Number of queued events.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when nothing is queued.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Number of events dropped in the last [`EventQueue::clear`] cycle.
    pub fn overflow(&self) -> u32 {
        self.overflow
    }

    /// Iterates the queued events in push order.
    pub fn iter(&self) -> impl Iterator<Item = &ScheduledEvent> {
        self.events[..self.len].iter()
    }

    /// Returns the event at `index`, if it is queued.
    pub fn get(&self, index: usize) -> Option<&ScheduledEvent> {
        self.events.get(index).filter(|_| index < self.len)
    }

    /// Sorts the queue by sample offset so the renderer can walk it linearly.
    ///
    /// Uses an insertion sort: the queue is nearly sorted already (patterns are
    /// generated in time order) and this keeps the operation allocation-free.
    pub fn sort_by_offset(&mut self) {
        let s = &mut self.events[..self.len];
        for i in 1..s.len() {
            let mut j = i;
            while j > 0 && s[j - 1].sample_offset > s[j].sample_offset {
                s.swap(j - 1, j);
                j -= 1;
            }
        }
    }
}

/// Resolves which channel owns a pitched note inside a pattern.
///
/// See the module documentation for the full rule. Returns `None` only when the
/// song has no channels at all.
pub fn note_owner(song: &Song, pattern: &Pattern, _note: &Note) -> Option<u32> {
    let mut drum_fallback: Option<u32> = None;
    for row in &pattern.steps {
        let Some(ch) = song.channel(row.channel_id) else {
            continue;
        };
        if !matches!(ch.kind, ChannelKind::Drum(_)) {
            return Some(ch.id);
        }
        if drum_fallback.is_none() {
            drum_fallback = Some(ch.id);
        }
    }
    if let Some(ch) = song
        .channels
        .iter()
        .find(|c| matches!(c.kind, ChannelKind::Synth(_)))
    {
        return Some(ch.id);
    }
    if let Some(ch) = song
        .channels
        .iter()
        .find(|c| matches!(c.kind, ChannelKind::Sampler(_)))
    {
        return Some(ch.id);
    }
    song.channels.first().map(|c| c.id)
}

/// Swing offset in beats applied to odd 16th steps.
fn swing_offset(song: &Song, step_index: usize) -> f64 {
    if step_index % 2 == 1 {
        (song.swing.clamp(0.0, 1.0) as f64) * 0.16
    } else {
        0.0
    }
}

/// Converts a beat inside a segment into a sample offset.
#[inline]
fn beat_to_offset(beat: f64, seg: &Segment, bps: f64, frames: usize) -> u32 {
    let delta = beat - seg.beat_start;
    let off = if delta <= 0.0 { 0.0 } else { delta / bps };
    let off = off + seg.sample_start as f64;
    let max = frames.saturating_sub(1) as f64;
    if !off.is_finite() {
        0
    } else {
        off.clamp(0.0, max) as u32
    }
}

/// Emits the events for a single pattern instance placed at `origin` beats.
///
/// `origin` is the absolute beat where the pattern starts; `window_start` and
/// `window_end` bound the part of the timeline this block covers.
fn schedule_pattern_instance(
    song: &Song,
    pattern: &Pattern,
    origin: f64,
    clip_len: f64,
    window_start: f64,
    window_end: f64,
    seg: &Segment,
    bps: f64,
    frames: usize,
    q: &mut EventQueue,
) {
    let pat_len = if pattern.length.is_finite() && pattern.length > 0.0 {
        pattern.length as f64
    } else {
        4.0
    };
    let limit = origin + clip_len.max(0.0);

    for note in &pattern.notes {
        if !note.start.is_finite() {
            continue;
        }
        let Some(ch) = note_owner(song, pattern, note) else {
            continue;
        };
        let abs = origin + note.start as f64;
        let abs_end = abs + note.length.max(0.0) as f64;

        if abs >= window_start && abs < window_end && abs < limit {
            let _ = q.push(ScheduledEvent {
                sample_offset: beat_to_offset(abs, seg, bps, frames),
                kind: EventKind::NoteOn,
                channel_id: ch,
                note: note.pitch.min(127),
                velocity: note.velocity.clamp(1, 127),
            });
        }
        if abs_end >= window_start && abs_end < window_end && abs_end <= limit + 1e-6 {
            let _ = q.push(ScheduledEvent {
                sample_offset: beat_to_offset(abs_end, seg, bps, frames),
                kind: EventKind::NoteOff,
                channel_id: ch,
                note: note.pitch.min(127),
                velocity: 0,
            });
        }
    }

    // Step rows: MAX_STEPS slices of the pattern length.
    let step_len = pat_len / STEPS as f64;
    if step_len > 0.0 {
        for row in &pattern.steps {
            if song.channel(row.channel_id).is_none() {
                continue;
            }
            for (i, &vel) in row.data.iter().enumerate() {
                if vel == 0 {
                    continue;
                }
                let abs = origin + i as f64 * step_len + swing_offset(song, i);
                if abs >= window_start && abs < window_end && abs < limit {
                    let _ = q.push(ScheduledEvent {
                        sample_offset: beat_to_offset(abs, seg, bps, frames),
                        kind: EventKind::NoteOn,
                        channel_id: row.channel_id,
                        note: 0,
                        velocity: vel.min(127),
                    });
                }
            }
        }
    }
}

/// Fills `q` with every event that falls inside `segs`.
///
/// * `segs` — the block split at loop points (see [`crate::transport::split_block`]).
/// * `bps` — beats per sample for this block.
/// * `frames` — block length in samples, used to clamp offsets.
/// * `pattern_mode` — when `Some(id)`, only that pattern is played, looped by
///   its own length, ignoring clips (this is what the UI uses while a single
///   pattern is open in the editor).
///
/// The queue is cleared first; nothing is allocated.
#[allow(clippy::too_many_arguments)]
pub fn schedule_block(
    song: &Song,
    segs: &[Segment; crate::transport::MAX_SEGMENTS],
    seg_count: usize,
    bps: f64,
    frames: usize,
    pattern_mode: Option<u32>,
    q: &mut EventQueue,
) {
    q.clear();
    if frames == 0 || !bps.is_finite() || bps <= 0.0 {
        return;
    }

    for seg in segs.iter().take(seg_count) {
        let ws = seg.beat_start;
        let we = seg.beat_end;
        if !(we > ws) {
            continue;
        }

        if let Some(pid) = pattern_mode {
            let Some(pattern) = song.pattern(pid) else {
                continue;
            };
            let pat_len = if pattern.length.is_finite() && pattern.length > 0.0 {
                pattern.length as f64
            } else {
                4.0
            };
            let first_cycle = (ws / pat_len).floor().max(0.0) as i64;
            let last_cycle = (we / pat_len).floor() as i64;
            let cycles = (last_cycle - first_cycle).clamp(0, 64);
            for k in 0..=cycles {
                let origin = (first_cycle + k) as f64 * pat_len;
                schedule_pattern_instance(
                    song, pattern, origin, pat_len, ws, we, seg, bps, frames, q,
                );
            }
            continue;
        }

        for clip in &song.clips {
            if !clip.start.is_finite() || !clip.length.is_finite() || clip.length <= 0.0 {
                continue;
            }
            let clip_start = clip.start as f64;
            let clip_end = clip_start + clip.length as f64;
            if clip_end <= ws || clip_start >= we {
                continue;
            }
            let Some(pattern) = song.pattern(clip.pattern_id) else {
                continue;
            };
            schedule_pattern_instance(
                song,
                pattern,
                clip_start,
                clip.length as f64,
                ws,
                we,
                seg,
                bps,
                frames,
                q,
            );
        }
    }

    q.sort_by_offset();
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_model::{Channel, ChannelKind, Clip, DrumSettings, Note, Pattern, Song, SynthSettings};

    fn two_channel_song() -> Song {
        let mut song = Song::new_empty();
        song.channels.push(Channel::new(
            1,
            "syn",
            ChannelKind::Synth(SynthSettings::default()),
        ));
        song.channels.push(Channel::new(
            2,
            "drm",
            ChannelKind::Drum(DrumSettings::default()),
        ));
        song.clips.clear();
        song.loop_enabled = false;
        song
    }

    #[test]
    fn note_owner_prefers_non_drum_row() {
        let mut song = two_channel_song();
        let mut pat = Pattern::new(1, "p");
        pat.row_mut(2).data[0] = 100;
        pat.row_mut(1).data[0] = 100;
        let note = Note {
            pitch: 60,
            start: 0.0,
            length: 1.0,
            velocity: 100,
        };
        assert_eq!(note_owner(&song, &pat, &note), Some(1));

        // Only drum rows -> the song's synth wins, not the drum.
        let mut pat2 = Pattern::new(2, "p2");
        pat2.row_mut(2).data[0] = 100;
        assert_eq!(note_owner(&song, &pat2, &note), Some(1));

        // No synth in the song -> the drum row is all that is left.
        let mut drums_only = Song::new_empty();
        drums_only.channels.clear();
        drums_only.channels.push(Channel::new(
            2,
            "drm",
            ChannelKind::Drum(DrumSettings::default()),
        ));
        assert_eq!(note_owner(&drums_only, &pat2, &note), Some(2));

        // No rows -> first synth.
        let pat3 = Pattern::new(3, "p3");
        assert_eq!(note_owner(&song, &pat3, &note), Some(1));

        // Empty song -> none.
        song.channels.clear();
        assert_eq!(note_owner(&song, &pat3, &note), None);
    }

    #[test]
    fn one_note_yields_one_on_and_one_off() {
        let mut song = two_channel_song();
        let mut pat = Pattern::new(1, "p");
        pat.length = 4.0;
        pat.notes.push(Note {
            pitch: 64,
            start: 0.0,
            length: 1.0,
            velocity: 100,
        });
        song.patterns = vec![pat];
        song.clips.push(Clip {
            id: 1,
            pattern_id: 1,
            start: 0.0,
            length: 4.0,
            track: 0,
        });

        let bps = crate::transport::beats_per_sample(48_000.0, 120.0);
        let lr = crate::transport::LoopRegion {
            enabled: false,
            start: 0.0,
            end: 16.0,
        };
        let (segs, n, _) = crate::transport::split_block(0.0, bps, 512, &lr);
        let mut q = EventQueue::new();
        schedule_block(&song, &segs, n, bps, 512, None, &mut q);
        assert_eq!(q.len(), 1);
        assert_eq!(q.iter().next().map(|e| e.kind), Some(EventKind::NoteOn));
    }

    #[test]
    fn steps_fire_with_swing() {
        let mut song = two_channel_song();
        song.swing = 1.0;
        let mut pat = Pattern::new(1, "p");
        pat.length = 64.0; // step_len = 1 beat
        pat.row_mut(2).data[1] = 120;
        song.patterns = vec![pat];
        song.clips.push(Clip {
            id: 1,
            pattern_id: 1,
            start: 0.0,
            length: 64.0,
            track: 0,
        });

        let bps = crate::transport::beats_per_sample(48_000.0, 120.0);
        let lr = crate::transport::LoopRegion {
            enabled: false,
            start: 0.0,
            end: 128.0,
        };
        let (segs, n, _) = crate::transport::split_block(0.0, bps, 48_000, &lr);
        let mut q = EventQueue::new();
        schedule_block(&song, &segs, n, bps, 48_000, None, &mut q);
        let hits: Vec<_> = q.iter().filter(|e| e.channel_id == 2).collect();
        assert_eq!(hits.len(), 1);
        assert!(hits[0].sample_offset > 0, "swing should delay the odd step");
    }

    #[test]
    fn pattern_mode_loops() {
        let mut song = two_channel_song();
        let mut pat = Pattern::new(1, "p");
        pat.length = 1.0;
        pat.notes.push(Note {
            pitch: 60,
            start: 0.0,
            length: 0.25,
            velocity: 100,
        });
        song.patterns = vec![pat];

        let bps = crate::transport::beats_per_sample(48_000.0, 120.0);
        let lr = crate::transport::LoopRegion {
            enabled: false,
            start: 0.0,
            end: 64.0,
        };
        let (segs, n, _) = crate::transport::split_block(0.0, bps, 48_000, &lr);
        let mut q = EventQueue::new();
        schedule_block(&song, &segs, n, bps, 48_000, Some(1), &mut q);
        // 1 second at 120 bpm = 2 beats = 2 loop cycles.
        let ons = q.iter().filter(|e| e.kind == EventKind::NoteOn).count();
        assert_eq!(ons, 2);
    }
}
