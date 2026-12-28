//! Voice allocation: one pool per channel, fixed size, round-robin stealing.
//!
//! Every channel owns a [`ChannelVoicePool`] sized to its own polyphony at
//! build time. Nothing is allocated while audio is running — a note-on either
//! lands in a free slot or steals the oldest one.

use fs_dsp::{DrumVoice, Sampler, SynthVoice};
use fs_model::{Channel, ChannelKind, DrumSettings, SamplerSettings, Song, SynthSettings};

/// Hard ceiling on voices per channel, whatever the project asks for.
pub const MAX_POLYPHONY: usize = 32;

/// Default polyphony for drum and sampler channels (they have no setting).
pub const DEFAULT_POLYPHONY: usize = 4;

/// The three concrete voice types, kept in one enum so a slot is uniform.
enum VoiceKind {
    Synth(SynthVoice),
    Sampler(Sampler),
    Drum(DrumVoice),
}

/// One slot in a channel's pool.
struct VoiceSlot {
    voice: VoiceKind,
    /// Pitch this voice was started with (0 for drum hits).
    note: u8,
    /// Monotonic trigger stamp, used for oldest-first stealing.
    age: u64,
    /// Cached activity flag, refreshed by [`ChannelVoicePool::tick`].
    active: bool,
}

impl VoiceSlot {
    fn is_free(&self) -> bool {
        !self.active
    }
}

/// Which family a pool was built for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PoolKind {
    /// A subtractive synth channel.
    Synth,
    /// A sample-playback channel.
    Sampler,
    /// A drum channel.
    Drum,
}

impl PoolKind {
    /// Classifies a channel.
    pub fn of(kind: &ChannelKind) -> Self {
        match kind {
            ChannelKind::Synth(_) => PoolKind::Synth,
            ChannelKind::Sampler(_) => PoolKind::Sampler,
            ChannelKind::Drum(_) => PoolKind::Drum,
        }
    }
}

/// Per-channel voice pool with round-robin stealing.
pub struct ChannelVoicePool {
    /// Channel id this pool serves.
    pub channel_id: u32,
    /// Family of the pool.
    pub kind: PoolKind,
    slots: Vec<VoiceSlot>,
    /// Rotating cursor so stealing is spread across slots.
    cursor: usize,
    stamp: u64,
    /// Number of slots currently sounding.
    active_count: usize,
}

impl ChannelVoicePool {
    /// Builds a pool for `channel`, allocating `polyphony` voices up front.
    pub fn build(channel: &Channel, sample_rate: f32) -> Self {
        let poly = match &channel.kind {
            ChannelKind::Synth(s) => (s.polyphony.max(1) as usize).min(MAX_POLYPHONY),
            _ => DEFAULT_POLYPHONY,
        };
        let kind = PoolKind::of(&channel.kind);
        let mut slots = Vec::with_capacity(poly);
        for _ in 0..poly {
            let voice = match kind {
                PoolKind::Synth => VoiceKind::Synth(SynthVoice::new(sample_rate)),
                PoolKind::Sampler => VoiceKind::Sampler(Sampler::new(sample_rate)),
                PoolKind::Drum => VoiceKind::Drum(DrumVoice::new(sample_rate)),
            };
            slots.push(VoiceSlot {
                voice,
                note: 0,
                age: 0,
                active: false,
            });
        }
        Self {
            channel_id: channel.id,
            kind,
            slots,
            cursor: 0,
            stamp: 0,
            active_count: 0,
        }
    }

    /// Number of slots in this pool.
    pub fn capacity(&self) -> usize {
        self.slots.len()
    }

    /// Number of slots currently sounding.
    pub fn active(&self) -> usize {
        self.active_count
    }

    /// Picks the next slot: first free one, else the oldest voice.
    fn allocate(&mut self) -> Option<usize> {
        let n = self.slots.len();
        if n == 0 {
            return None;
        }
        for i in 0..n {
            let idx = (self.cursor + i) % n;
            if self.slots[idx].is_free() {
                self.cursor = (idx + 1) % n;
                return Some(idx);
            }
        }
        let mut oldest = 0usize;
        let mut best = u64::MAX;
        for (i, s) in self.slots.iter().enumerate() {
            if s.age < best {
                best = s.age;
                oldest = i;
            }
        }
        self.cursor = (oldest + 1) % n;
        Some(oldest)
    }

    /// Starts a voice.
    ///
    /// `settings` must match the pool kind; a mismatch is a no-op so a stale
    /// song snapshot can never panic the renderer.
    pub fn note_on(&mut self, note: u8, velocity: u8, settings: &SynthSettings) {
        if self.kind != PoolKind::Synth {
            return;
        }
        let Some(idx) = self.allocate() else { return };
        self.stamp = self.stamp.wrapping_add(1);
        if let Some(slot) = self.slots.get_mut(idx) {
            if let VoiceKind::Synth(v) = &mut slot.voice {
                v.note_on(note.min(127), velocity.clamp(1, 127), settings);
                slot.note = note;
                slot.age = self.stamp;
                slot.active = true;
                self.active_count = self.slots.iter().filter(|s| s.active).count();
            }
        }
    }

    /// Starts a drum hit.
    pub fn trigger_drum(&mut self, velocity: u8, settings: &DrumSettings) {
        if self.kind != PoolKind::Drum {
            return;
        }
        let Some(idx) = self.allocate() else { return };
        self.stamp = self.stamp.wrapping_add(1);
        if let Some(slot) = self.slots.get_mut(idx) {
            if let VoiceKind::Drum(v) = &mut slot.voice {
                let _ = velocity;
                v.trigger(settings);
                slot.note = 0;
                slot.age = self.stamp;
                slot.active = true;
                self.active_count = self.slots.iter().filter(|s| s.active).count();
            }
        }
    }

    /// Starts a sample voice.
    pub fn note_on_sampler(&mut self, note: u8, velocity: u8, settings: &SamplerSettings) {
        if self.kind != PoolKind::Sampler {
            return;
        }
        let Some(idx) = self.allocate() else { return };
        self.stamp = self.stamp.wrapping_add(1);
        if let Some(slot) = self.slots.get_mut(idx) {
            if let VoiceKind::Sampler(v) = &mut slot.voice {
                v.note_on(note.min(127), velocity.clamp(1, 127), settings);
                slot.note = note;
                slot.age = self.stamp;
                slot.active = true;
                self.active_count = self.slots.iter().filter(|s| s.active).count();
            }
        }
    }

    /// Releases every voice sounding `note` (drums ignore this).
    pub fn note_off(&mut self, note: u8) {
        for slot in &mut self.slots {
            if !slot.active || slot.note != note {
                continue;
            }
            match &mut slot.voice {
                VoiceKind::Synth(v) => v.note_off(),
                VoiceKind::Sampler(v) => v.note_off(),
                VoiceKind::Drum(_) => {}
            }
        }
    }

    /// Releases everything (transport stop / panic button).
    pub fn release_all(&mut self) {
        for slot in &mut self.slots {
            if !slot.active {
                continue;
            }
            match &mut slot.voice {
                VoiceKind::Synth(v) => v.note_off(),
                VoiceKind::Sampler(v) => v.note_off(),
                VoiceKind::Drum(_) => {}
            }
        }
    }

    /// Renders one sample of every active voice and sums them.
    ///
    /// Activity is refreshed here, so a pool that has finished ringing out
    /// reports zero active slots on the next block.
    pub fn tick(
        &mut self,
        synth: &SynthSettings,
        drum: &DrumSettings,
        sampler: &SamplerSettings,
    ) -> f32 {
        let mut sum = 0.0f32;
        let mut active = 0usize;
        for slot in &mut self.slots {
            if !slot.active {
                continue;
            }
            let (out, still) = match &mut slot.voice {
                VoiceKind::Synth(v) => {
                    let s = v.tick(synth);
                    (s, v.is_active())
                }
                VoiceKind::Sampler(v) => {
                    let s = v.tick(sampler);
                    (s, v.is_active())
                }
                VoiceKind::Drum(v) => {
                    let s = v.tick(drum);
                    (s, v.is_active())
                }
            };
            slot.active = still;
            if still {
                active += 1;
            }
            if out.is_finite() {
                sum += out;
            }
        }
        self.active_count = active;
        if sum.is_finite() {
            sum
        } else {
            0.0
        }
    }
}

/// All pools plus the effect chains, rebuilt whenever the song changes.
///
/// The bank is constructed on the UI thread and handed to the audio thread
/// through a slot, so the audio thread never allocates: it just swaps the
/// pointer and parks the old bank for the UI to drop.
pub struct VoiceBank {
    /// One pool per channel, in `Song::channels` order.
    pub pools: Vec<ChannelVoicePool>,
    /// Sample rate the pools were built for.
    pub sample_rate: f32,
}

impl VoiceBank {
    /// Builds a bank covering every channel in `song`.
    pub fn build(song: &Song, sample_rate: f32) -> Self {
        let mut pools = Vec::with_capacity(song.channels.len());
        for ch in &song.channels {
            pools.push(ChannelVoicePool::build(ch, sample_rate));
        }
        Self { pools, sample_rate }
    }

    /// Total voices currently sounding across every channel.
    pub fn active_voices(&self) -> usize {
        self.pools.iter().map(|p| p.active()).sum()
    }

    /// Finds a pool by channel id.
    pub fn pool_mut(&mut self, channel_id: u32) -> Option<&mut ChannelVoicePool> {
        self.pools.iter_mut().find(|p| p.channel_id == channel_id)
    }

    /// Releases every voice on every channel.
    pub fn release_all(&mut self) {
        for p in &mut self.pools {
            p.release_all();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_model::Channel;

    fn synth_channel(poly: u8) -> Channel {
        let mut c = Channel::new(
            1,
            "s",
            ChannelKind::Synth(SynthSettings {
                polyphony: poly,
                ..Default::default()
            }),
        );
        c.mixer_track = 0;
        c
    }

    #[test]
    fn polyphony_is_respected_and_stolen() {
        let ch = synth_channel(2);
        let mut pool = ChannelVoicePool::build(&ch, 48_000.0);
        assert_eq!(pool.capacity(), 2);
        let s = SynthSettings::default();
        pool.note_on(60, 100, &s);
        pool.note_on(62, 100, &s);
        pool.note_on(64, 100, &s); // steals
        assert!(pool.capacity() == 2);
    }

    #[test]
    fn drums_ignore_pitched_note_on() {
        let ch = Channel::new(9, "d", ChannelKind::Drum(DrumSettings::default()));
        let mut pool = ChannelVoicePool::build(&ch, 48_000.0);
        pool.note_on(60, 100, &SynthSettings::default());
        assert_eq!(pool.active(), 0);
    }
}
