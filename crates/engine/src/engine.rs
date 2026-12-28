//! The engine facade: transport, threading, device output, offline render.
//!
//! # Threading model
//!
//! The UI thread owns the authoritative [`Song`]. Handing edits to the audio
//! thread happens through three lock-protected *slots* that the audio thread
//! only ever touches with [`std::sync::Mutex::try_lock`]:
//!
//! * `song_slot` — an `Option<Arc<Song>>` snapshot.
//! * `bank_slot` — a freshly built [`RenderBank`] (voice pools + effect state +
//!   scratch buffers).
//! * `retired_bank` — where the audio thread parks the previous bank so the UI
//!   thread can drop it. Dropping a bank frees memory, which is also not
//!   real-time safe, so the audio thread never does it in the normal path.
//!
//! When a `try_lock` fails the audio thread simply keeps rendering with the
//! snapshot it already holds — a dropped frame of an edit, never a blocked
//! callback. Because both the song and the bank are taken in the same poll,
//! they normally arrive together; if only one lands, the voice pool guards
//! against a kind mismatch instead of panicking.
//!
//! Everything else (play state, playhead, seek requests, pattern mode, peaks)
//! is lock-free atomics.
//!
//! # Automation
//!
//! Lanes are evaluated once per block at the block's start beat. The tempo lane
//! feeds [`beats_per_sample`], so tempo ramps glide across blocks rather than
//! snapping.

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, Context, Result};
use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use fs_model::{
    ChannelKind, DrumSettings, SamplerSettings, Song, SynthSettings, MAX_CHANNELS, MAX_MIXER_TRACKS,
};

use crate::automation::{evaluate_automation, AutoSnapshot};
use crate::mixer::{pan_gains, ChannelFeed, MixerRt, MAX_FRAMES};
use crate::schedule::{schedule_block, EventKind, EventQueue, ScheduledEvent, MAX_EVENTS};
use crate::transport::{beats_per_sample, split_block, LoopRegion, Transport, MAX_SEGMENTS};
use crate::voice::{PoolKind, VoiceBank};
use crate::wav::write_wav_16;

/// Sentinel stored in the seek atomic when no seek is pending.
const SEEK_NONE: f64 = f64::NAN;

/// Peak meter decay applied once per block.
const PEAK_DECAY: f32 = 0.85;

/// A UI note audition, queued for the audio thread.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreviewEvent {
    /// Channel to play on.
    pub channel_id: u32,
    /// MIDI pitch.
    pub note: u8,
    /// 1..127.
    pub velocity: u8,
    /// True for note-on, false for note-off.
    pub on: bool,
}

/// Preallocated capacity of the preview queue.
const PREVIEW_CAPACITY: usize = 128;

/// Cross-thread state shared between [`Engine`] and the audio callback.
pub struct Shared {
    playing: AtomicBool,
    position: AtomicU64,
    seek: AtomicU64,
    pattern_mode: AtomicI32,
    running: AtomicBool,
    active_voices: AtomicUsize,
    peaks: Vec<AtomicU32>,
    song_slot: Mutex<Option<Arc<Song>>>,
    bank_slot: Mutex<Option<Box<RenderBank>>>,
    retired_bank: Mutex<Option<Box<RenderBank>>>,
    previews: Mutex<Vec<PreviewEvent>>,
}

impl Shared {
    fn new() -> Self {
        Self {
            playing: AtomicBool::new(false),
            position: AtomicU64::new(0.0f64.to_bits()),
            seek: AtomicU64::new(SEEK_NONE.to_bits()),
            pattern_mode: AtomicI32::new(-1),
            running: AtomicBool::new(false),
            active_voices: AtomicUsize::new(0),
            peaks: (0..=MAX_MIXER_TRACKS).map(|_| AtomicU32::new(0)).collect(),
            song_slot: Mutex::new(None),
            bank_slot: Mutex::new(None),
            retired_bank: Mutex::new(None),
            previews: Mutex::new(Vec::with_capacity(PREVIEW_CAPACITY)),
        }
    }

    fn store_position(&self, beats: f64) {
        let v = if beats.is_finite() { beats } else { 0.0 };
        self.position.store(v.to_bits(), Ordering::Relaxed);
    }

    fn load_position(&self) -> f64 {
        f64::from_bits(self.position.load(Ordering::Relaxed))
    }

    fn peak_bits(&self, index: usize) -> f32 {
        self.peaks
            .get(index)
            .map(|p| f32::from_bits(p.load(Ordering::Relaxed)))
            .unwrap_or(0.0)
    }

    fn update_peak(&self, index: usize, block_peak: f32) {
        if let Some(cell) = self.peaks.get(index) {
            let prev = f32::from_bits(cell.load(Ordering::Relaxed));
            let decayed = if prev.is_finite() {
                prev * PEAK_DECAY
            } else {
                0.0
            };
            let next = if block_peak.is_finite() {
                block_peak.max(decayed)
            } else {
                decayed
            };
            cell.store(next.to_bits(), Ordering::Relaxed);
        }
    }

    fn clear_peaks(&self) {
        for p in &self.peaks {
            p.store(0.0f32.to_bits(), Ordering::Relaxed);
        }
    }
}

/// Everything the renderer needs for one audio stream, owned by that stream.
pub struct RenderBank {
    /// Voice pools, one per channel in `Song::channels` order.
    pub voices: VoiceBank,
    /// Mixer with its scratch buffers.
    pub mixer: MixerRt,
}

impl RenderBank {
    /// Builds pools and mixer state for `song`. Allocates; call on the UI side.
    pub fn build(song: &Song, sample_rate: f32) -> Self {
        Self {
            voices: VoiceBank::build(song, sample_rate),
            mixer: MixerRt::build(song, sample_rate),
        }
    }

    /// Total sounding voices.
    pub fn active_voices(&self) -> usize {
        self.voices.active_voices()
    }
}

/// Audio-thread renderer. Owns its own copy of the playhead.
pub struct AudioState {
    sr: f32,
    transport: Transport,
    song: Arc<Song>,
    bank: Box<RenderBank>,
    shared: Arc<Shared>,
    auto: AutoSnapshot,
    peaks: [f32; MAX_MIXER_TRACKS + 1],
    q: EventQueue,
    /// Per-block channel settings, reused (never reallocated once warm).
    synth_settings: Vec<SynthSettings>,
    feeds: Vec<ChannelFeed>,
    /// `(channel_id, index)` map rebuilt per block.
    chan_ids: Vec<(u32, usize)>,
    out_l: Vec<f32>,
    out_r: Vec<f32>,
    playing: bool,
    pattern_mode: Option<u32>,
    preview_buf: [PreviewEvent; 32],
    preview_len: usize,
}

impl AudioState {
    /// Creates a renderer for `song` at `sample_rate`.
    pub fn new(song: Arc<Song>, sample_rate: u32, shared: Arc<Shared>) -> Self {
        let sr = sample_rate.max(1) as f32;
        let bank = Box::new(RenderBank::build(&song, sr));
        Self {
            sr,
            transport: Transport::new(),
            song,
            bank,
            shared,
            auto: AutoSnapshot::new(),
            peaks: [0.0; MAX_MIXER_TRACKS + 1],
            q: EventQueue::new(),
            synth_settings: Vec::with_capacity(MAX_CHANNELS),
            feeds: Vec::with_capacity(MAX_CHANNELS),
            chan_ids: Vec::with_capacity(MAX_CHANNELS),
            out_l: vec![0.0; MAX_FRAMES],
            out_r: vec![0.0; MAX_FRAMES],
            playing: false,
            pattern_mode: None,
            preview_buf: [PreviewEvent {
                channel_id: 0,
                note: 0,
                velocity: 0,
                on: false,
            }; 32],
            preview_len: 0,
        }
    }

    /// Sample rate this renderer runs at.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Current playhead in beats.
    pub fn position_beats(&self) -> f64 {
        self.transport.position_beats
    }

    /// Moves the playhead (used by offline rendering / export).
    pub fn set_position(&mut self, beats: f64) {
        self.transport.position_beats = if beats.is_finite() {
            beats.max(0.0)
        } else {
            0.0
        };
        self.shared.store_position(self.transport.position_beats);
    }

    /// Enables or disables playback without going through the atomics.
    pub fn set_playing(&mut self, playing: bool) {
        self.playing = playing;
        self.shared.playing.store(playing, Ordering::Release);
    }

    /// Sets the solo pattern for pattern mode (offline path).
    pub fn set_pattern_mode(&mut self, pattern: Option<u32>) {
        self.pattern_mode = pattern;
        self.shared
            .pattern_mode
            .store(pattern.map(|p| p as i32).unwrap_or(-1), Ordering::Relaxed);
    }

    /// Replaces the song and rebuilds the render bank (offline path).
    pub fn set_song(&mut self, song: Arc<Song>) {
        self.bank = Box::new(RenderBank::build(&song, self.sr));
        self.song = song;
    }

    /// Takes a new song/bank from the shared slots if the UI published one.
    fn poll_shared(&mut self) {
        if let Ok(mut guard) = self.shared.song_slot.try_lock() {
            if let Some(song) = guard.take() {
                self.song = song;
            }
        }
        if let Ok(mut guard) = self.shared.bank_slot.try_lock() {
            if let Some(bank) = guard.take() {
                let old = std::mem::replace(&mut self.bank, bank);
                let mut parked = None;
                if let Ok(mut retired) = self.shared.retired_bank.try_lock() {
                    parked = retired.replace(old);
                }
                // `parked` (the bank that was already waiting) is dropped here,
                // which frees memory but never allocates.
                drop(parked);
            }
        }

        let seek_bits = self.shared.seek.swap(SEEK_NONE.to_bits(), Ordering::AcqRel);
        let seek = f64::from_bits(seek_bits);
        if seek.is_finite() {
            self.transport.position_beats = seek.max(0.0);
        }

        let pm = self.shared.pattern_mode.load(Ordering::Relaxed);
        self.pattern_mode = if pm < 0 { None } else { Some(pm as u32) };

        let playing = self.shared.playing.load(Ordering::Acquire);
        if self.playing && !playing {
            self.bank.voices.release_all();
        }
        self.playing = playing;

        self.preview_len = 0;
        if let Ok(mut q) = self.shared.previews.try_lock() {
            for ev in q.drain(..) {
                if self.preview_len < self.preview_buf.len() {
                    self.preview_buf[self.preview_len] = ev;
                    self.preview_len += 1;
                }
            }
        }
    }

    /// Renders `out` as interleaved audio with `nch` channels.
    ///
    /// Never allocates, never panics: every index is bounds-checked and every
    /// non-finite value is treated as silence.
    pub fn render_interleaved(&mut self, out: &mut [f32], nch: usize) {
        let nch = nch.max(1);
        let frames = out.len() / nch;
        let mut done = 0usize;
        while done < frames {
            let n = (frames - done).min(MAX_FRAMES);
            self.render_chunk(n);
            for i in 0..n {
                let l = self.out_l.get(i).copied().unwrap_or(0.0);
                let r = self.out_r.get(i).copied().unwrap_or(0.0);
                let base = (done + i) * nch;
                if let Some(s) = out.get_mut(base) {
                    *s = l;
                }
                if nch > 1 {
                    if let Some(s) = out.get_mut(base + 1) {
                        *s = r;
                    }
                }
                for c in 2..nch {
                    if let Some(s) = out.get_mut(base + c) {
                        *s = 0.0;
                    }
                }
            }
            done += n;
        }
    }

    /// Renders one block of at most [`MAX_FRAMES`] samples.
    fn render_chunk(&mut self, frames: usize) {
        let frames = frames.min(MAX_FRAMES);
        if frames == 0 {
            return;
        }
        self.poll_shared();

        let song = Arc::clone(&self.song);
        let playing = self.playing;

        let loop_region = LoopRegion::from_song(&song);
        let beat_now = self.transport.position_beats as f32;
        evaluate_automation(&song, beat_now, &mut self.auto);

        let mut bpm = if self.auto.tempo_bpm.is_finite() {
            self.auto.tempo_bpm as f64
        } else {
            song.bpm as f64
        };
        if !bpm.is_finite() || bpm <= 1.0 {
            bpm = 120.0;
        }
        let bps = beats_per_sample(self.sr as f64, bpm);

        let (segs, nseg, end_pos) =
            split_block(self.transport.position_beats, bps, frames, &loop_region);

        if playing {
            schedule_block(
                &song,
                &segs,
                nseg,
                bps,
                frames,
                self.pattern_mode,
                &mut self.q,
            );
        } else {
            self.q.clear();
        }

        // Per-block channel parameters.
        self.synth_settings.clear();
        self.feeds.clear();
        self.chan_ids.clear();

        let any_solo = song.any_solo();
        let ntracks = self.bank.mixer.track_count().max(1);

        for (ci, ch) in song.channels.iter().enumerate().take(MAX_CHANNELS) {
            let vol = self.auto.volume_of(ci).unwrap_or(ch.volume);
            let pan = self.auto.pan_of(ci).unwrap_or(ch.pan);
            let audible = !ch.mute && (!any_solo || ch.solo);
            let (gl, gr) = pan_gains(pan);
            let g = if audible { vol.clamp(0.0, 1.5) } else { 0.0 };
            let track = ch.mixer_track.min(ntracks.saturating_sub(1));
            self.feeds.push(ChannelFeed {
                track,
                gain_l: gl * g,
                gain_r: gr * g,
            });

            // Synth settings are `Copy`, so the automated cutoff override can
            // live in a per-block vector. Drum and sampler settings are read
            // straight out of the song snapshot: cloning a `SamplerSettings`
            // would allocate (it holds a path string).
            let mut synth = match &ch.kind {
                ChannelKind::Synth(s) => *s,
                _ => SynthSettings::default(),
            };
            if let Some(c) = self.auto.cutoff_of(ci) {
                synth.filter.cutoff = c;
            }
            self.synth_settings.push(synth);
            self.chan_ids.push((ch.id, ci));
        }

        for p in self.peaks.iter_mut() {
            *p = 0.0;
        }

        let nchan = song
            .channels
            .len()
            .min(self.bank.voices.pools.len())
            .min(MAX_CHANNELS);
        let qlen = self.q.len();

        // Apply queued auditions at the top of the block.
        for k in 0..self.preview_len {
            let ev = self.preview_buf[k];
            self.apply_preview(ev);
        }

        let default_synth = SynthSettings::default();
        let default_drum = DrumSettings::default();
        let default_sampler = SamplerSettings::default();

        {
            let RenderBank { voices, mixer } = &mut *self.bank;
            let mut cursor = 0usize;
            for i in 0..frames {
                // Events due at or before this sample (queue is sorted).
                while cursor < qlen {
                    let Some(ev) = self.q.get(cursor).copied() else {
                        break;
                    };
                    if (ev.sample_offset as usize) > i {
                        break;
                    }
                    Self::apply_event(
                        voices,
                        &ev,
                        &self.chan_ids,
                        &self.synth_settings,
                        &song,
                        &default_synth,
                        &default_drum,
                        &default_sampler,
                    );
                    cursor += 1;
                }

                for ci in 0..nchan {
                    let Some(pool) = voices.pools.get_mut(ci) else {
                        continue;
                    };
                    let synth = self.synth_settings.get(ci).unwrap_or(&default_synth);
                    let (drum, sampler) = settings_for(&song, ci, &default_drum, &default_sampler);
                    let v = pool.tick(synth, drum, sampler);
                    if let Some(slot) = mixer.chan_buf.get_mut(ci * MAX_FRAMES + i) {
                        *slot = v;
                    }
                }
            }

            mixer.render(
                song.as_ref(),
                &self.auto,
                frames,
                &self.feeds,
                &mut self.out_l,
                &mut self.out_r,
                &mut self.peaks,
            );
        }

        // Meters.
        for t in 0..=MAX_MIXER_TRACKS {
            let p = self.peaks.get(t).copied().unwrap_or(0.0);
            self.shared.update_peak(t, p);
        }

        self.transport.sample_pos = self.transport.sample_pos.saturating_add(frames as u64);
        if playing {
            self.transport.position_beats = end_pos;
        }
        self.shared.store_position(self.transport.position_beats);
        self.shared
            .active_voices
            .store(self.bank.active_voices(), Ordering::Relaxed);
    }

    fn apply_preview(&mut self, ev: PreviewEvent) {
        let ci = match self.chan_ids.iter().find(|(id, _)| *id == ev.channel_id) {
            Some((_, idx)) => *idx,
            None => return,
        };
        let song = Arc::clone(&self.song);
        let default_synth = SynthSettings::default();
        let default_drum = DrumSettings::default();
        let default_sampler = SamplerSettings::default();
        let Some(pool) = self.bank.voices.pools.get_mut(ci) else {
            return;
        };
        if !ev.on {
            pool.note_off(ev.note);
            return;
        }
        match pool.kind {
            PoolKind::Synth => {
                let s = self.synth_settings.get(ci).unwrap_or(&default_synth);
                pool.note_on(ev.note, ev.velocity.max(1), s);
            }
            PoolKind::Drum => {
                let (d, _) = settings_for(&song, ci, &default_drum, &default_sampler);
                pool.trigger_drum(ev.velocity.max(1), d);
            }
            PoolKind::Sampler => {
                let (_, s) = settings_for(&song, ci, &default_drum, &default_sampler);
                pool.note_on_sampler(ev.note, ev.velocity.max(1), s);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_event(
        voices: &mut VoiceBank,
        ev: &ScheduledEvent,
        map: &[(u32, usize)],
        synth: &[SynthSettings],
        song: &Song,
        default_synth: &SynthSettings,
        default_drum: &DrumSettings,
        default_sampler: &SamplerSettings,
    ) {
        let Some((_, ci)) = map.iter().find(|(id, _)| *id == ev.channel_id) else {
            return;
        };
        let ci = *ci;
        let Some(pool) = voices.pools.get_mut(ci) else {
            return;
        };
        match ev.kind {
            EventKind::NoteOn => match pool.kind {
                PoolKind::Synth => {
                    let s = synth.get(ci).unwrap_or(default_synth);
                    pool.note_on(ev.note, ev.velocity.max(1), s);
                }
                PoolKind::Drum => {
                    let (d, _) = settings_for(song, ci, default_drum, default_sampler);
                    pool.trigger_drum(ev.velocity.max(1), d);
                }
                PoolKind::Sampler => {
                    let (_, s) = settings_for(song, ci, default_drum, default_sampler);
                    pool.note_on_sampler(ev.note, ev.velocity.max(1), s);
                }
            },
            EventKind::NoteOff => pool.note_off(ev.note),
        }
    }
}

/// Borrows the drum/sampler settings for channel `ci`, falling back to the
/// supplied defaults for channels of the other kind.
#[inline]
fn settings_for<'a>(
    song: &'a Song,
    ci: usize,
    default_drum: &'a DrumSettings,
    default_sampler: &'a SamplerSettings,
) -> (&'a DrumSettings, &'a SamplerSettings) {
    match song.channels.get(ci).map(|c| &c.kind) {
        Some(ChannelKind::Drum(d)) => (d, default_sampler),
        Some(ChannelKind::Sampler(s)) => (default_drum, s),
        _ => (default_drum, default_sampler),
    }
}

/// The public engine facade.
///
/// ```no_run
/// use fs_engine::Engine;
/// use fs_model::Song;
/// let mut engine = Engine::new(Song::demo(), 48_000);
/// engine.play();
/// let audio = engine.render_offline(2.0);
/// assert!(audio.iter().any(|s| s.abs() > 0.0));
/// ```
pub struct Engine {
    song: Song,
    sample_rate: u32,
    shared: Arc<Shared>,
    offline: AudioState,
    stream: Option<cpal::Stream>,
    dirty: bool,
    revision: u64,
    edits: u64,
}

impl Engine {
    /// Creates an engine around `song`, rendering at `sample_rate`.
    pub fn new(song: Song, sample_rate: u32) -> Self {
        let sr = sample_rate.max(8_000);
        let shared = Arc::new(Shared::new());
        let arc = Arc::new(song.clone());
        let offline = AudioState::new(Arc::clone(&arc), sr, Arc::clone(&shared));
        Self {
            song,
            sample_rate: sr,
            shared,
            offline,
            stream: None,
            dirty: false,
            revision: 0,
            edits: 0,
        }
    }

    /// Sample rate used for offline rendering and for the device stream.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// The authoritative project.
    pub fn song(&self) -> &Song {
        &self.song
    }

    /// Mutable access to the project.
    ///
    /// The UI copy is never shared with the audio thread — the renderer only
    /// ever sees an immutable `Arc<Song>` snapshot — so there is no mutex to
    /// hold while the UI edits, and no chance of the callback blocking on the
    /// UI. Every call bumps the edit counter and marks the project dirty; the
    /// hand-off happens in [`Engine::publish`] (also called automatically by
    /// every transport method), which builds a new snapshot plus render bank
    /// and drops them into the lock-free slots the audio thread polls.
    pub fn song_mut(&mut self) -> &mut Song {
        self.dirty = true;
        self.edits = self.edits.wrapping_add(1);
        &mut self.song
    }

    /// Number of `song_mut` edits since the engine was created.
    pub fn edit_count(&self) -> u64 {
        self.edits
    }

    /// True when `song_mut` has been called since the last publish.
    pub fn is_dirty(&self) -> bool {
        self.dirty
    }

    /// Replaces the whole project and publishes it to the audio thread.
    pub fn set_song(&mut self, song: Song) {
        self.song = song;
        self.dirty = true;
        self.publish();
    }

    /// Current publish revision (bumped on every hand-off).
    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Hands a snapshot of the project and a freshly built render bank to the
    /// audio thread.
    ///
    /// Allocation happens here, on the caller's thread; the audio thread only
    /// swaps pointers under `try_lock`.
    pub fn publish(&mut self) {
        let arc = Arc::new(self.song.clone());
        if let Ok(mut slot) = self.shared.song_slot.lock() {
            *slot = Some(Arc::clone(&arc));
        }
        if let Ok(mut slot) = self.shared.bank_slot.lock() {
            *slot = Some(Box::new(RenderBank::build(
                &self.song,
                self.sample_rate as f32,
            )));
        }
        // Reclaim the bank the audio thread parked for us.
        if let Ok(mut retired) = self.shared.retired_bank.lock() {
            *retired = None;
        }
        self.offline.set_song(arc);
        self.shared.clear_peaks();
        self.revision = self.revision.wrapping_add(1);
        self.dirty = false;
    }

    /// Publishes pending edits, if any.
    pub fn flush(&mut self) {
        if self.dirty {
            self.publish();
        }
    }

    /// Starts playback.
    pub fn play(&mut self) {
        self.flush();
        self.shared.playing.store(true, Ordering::Release);
        self.offline.set_playing(true);
    }

    /// Stops playback, leaving the playhead where it is.
    pub fn stop(&mut self) {
        self.shared.playing.store(false, Ordering::Release);
        self.offline.set_playing(false);
        self.offline.bank.voices.release_all();
    }

    /// Flips play/stop.
    pub fn toggle(&mut self) {
        if self.is_playing() {
            self.stop();
        } else {
            self.play();
        }
    }

    /// Whether the transport is running.
    pub fn is_playing(&self) -> bool {
        self.shared.playing.load(Ordering::Acquire)
    }

    /// Current playhead in beats.
    pub fn position_beats(&self) -> f64 {
        let p = self.shared.load_position();
        if p.is_finite() {
            p
        } else {
            0.0
        }
    }

    /// Moves the playhead.
    pub fn seek(&mut self, beats: f64) {
        let b = if beats.is_finite() {
            beats.max(0.0)
        } else {
            0.0
        };
        self.shared.seek.store(b.to_bits(), Ordering::Release);
        self.offline.set_position(b);
    }

    /// Plays only `pattern` (looped), or the arrangement when `None`.
    pub fn set_pattern_mode(&mut self, pattern: Option<u32>) {
        self.shared
            .pattern_mode
            .store(pattern.map(|p| p as i32).unwrap_or(-1), Ordering::Relaxed);
        self.offline.set_pattern_mode(pattern);
    }

    /// The pattern currently being soloed, if any.
    pub fn active_pattern(&self) -> Option<u32> {
        let v = self.shared.pattern_mode.load(Ordering::Relaxed);
        if v < 0 {
            None
        } else {
            Some(v as u32)
        }
    }

    /// Auditions a note immediately (piano-roll click, MIDI keyboard).
    pub fn preview_note(&mut self, channel_id: u32, note: u8, velocity: u8) {
        let ev = PreviewEvent {
            channel_id,
            note: note.min(127),
            velocity: velocity.clamp(1, 127),
            on: true,
        };
        self.queue_preview(ev);
    }

    /// Releases an auditioned note.
    pub fn preview_off(&mut self, channel_id: u32, note: u8) {
        let ev = PreviewEvent {
            channel_id,
            note: note.min(127),
            velocity: 0,
            on: false,
        };
        self.queue_preview(ev);
    }

    fn queue_preview(&mut self, ev: PreviewEvent) {
        if self.audio_running() {
            if let Ok(mut q) = self.shared.previews.lock() {
                if q.len() < PREVIEW_CAPACITY {
                    q.push(ev);
                }
            }
        } else {
            // No stream: drive the offline renderer so the UI still hears it
            // through `render_offline`.
            self.offline.chan_ids = self
                .song
                .channels
                .iter()
                .enumerate()
                .map(|(i, c)| (c.id, i))
                .collect();
            self.offline.apply_preview(ev);
        }
    }

    /// Opens the default output device and starts the audio callback.
    pub fn start_audio(&mut self) -> Result<()> {
        if self.stream.is_some() {
            return Ok(());
        }
        self.flush();

        let host = cpal::default_host();
        let device = host
            .default_output_device()
            .ok_or_else(|| anyhow!("no default audio output device"))?;
        let supported = device
            .default_output_config()
            .context("query default output config")?;
        let device_sr = supported.sample_rate().0;
        let channels = supported.channels().max(1) as usize;

        let config = cpal::StreamConfig {
            channels: supported.channels(),
            sample_rate: cpal::SampleRate(device_sr),
            buffer_size: cpal::BufferSize::Default,
        };

        let mut state = AudioState::new(
            Arc::new(self.song.clone()),
            device_sr,
            Arc::clone(&self.shared),
        );
        state.set_playing(self.shared.playing.load(Ordering::Acquire));

        let err_fn = |err: cpal::StreamError| {
            eprintln!("fs-engine: audio stream error: {err}");
        };

        let stream = device
            .build_output_stream(
                &config,
                move |data: &mut [f32], _info: &cpal::OutputCallbackInfo| {
                    state.render_interleaved(data, channels);
                },
                err_fn,
                None,
            )
            .context("build output stream")?;

        stream.play().context("start output stream")?;
        self.stream = Some(stream);
        self.shared.running.store(true, Ordering::Release);
        Ok(())
    }

    /// True while a device stream is running.
    pub fn audio_running(&self) -> bool {
        self.stream.is_some() && self.shared.running.load(Ordering::Acquire)
    }

    /// Peak level of a mixer track, 0..1, decaying per block.
    pub fn track_peak(&self, index: usize) -> f32 {
        self.shared.peak_bits(index.min(MAX_MIXER_TRACKS - 1))
    }

    /// Peak level of the master bus, 0..1.
    pub fn master_peak(&self) -> f32 {
        self.shared.peak_bits(MAX_MIXER_TRACKS)
    }

    /// Voices currently sounding (offline renderer or live stream).
    pub fn active_voice_count(&self) -> usize {
        self.shared.active_voices.load(Ordering::Relaxed)
    }

    /// Renders `seconds` of stereo audio offline, starting at the current
    /// playhead. Implicitly starts playback (offline rendering always plays).
    pub fn render_offline(&mut self, seconds: f32) -> Vec<f32> {
        self.flush();
        let secs = if seconds.is_finite() && seconds > 0.0 {
            seconds
        } else {
            0.0
        };
        let frames = (secs * self.sample_rate as f32) as usize;
        let mut out = vec![0.0f32; frames * 2];
        if frames == 0 {
            return out;
        }
        if !self.offline.playing {
            self.offline.set_playing(true);
        }
        self.offline.set_pattern_mode(self.active_pattern());
        self.offline.set_position(self.position_beats());
        self.offline.render_interleaved(&mut out, 2);
        out
    }

    /// Renders and writes a 16-bit stereo WAV.
    pub fn export_wav(&mut self, path: &std::path::Path, seconds: f32) -> Result<()> {
        let audio = self.render_offline(seconds);
        write_wav_16(path, self.sample_rate, &audio)
    }

    /// Resets meters to silence (useful after a seek).
    pub fn clear_meters(&self) {
        self.shared.clear_peaks();
    }

    /// Maximum events a single block can carry (diagnostic).
    pub fn max_events() -> usize {
        MAX_EVENTS
    }

    /// Maximum segments a block is split into at loop points (diagnostic).
    pub fn max_segments() -> usize {
        MAX_SEGMENTS
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shared.running.store(false, Ordering::Release);
        self.stream = None;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_model::{Channel, Clip, Note, Pattern};

    fn write_test_wav(name: &str) -> std::path::PathBuf {
        let mut p = std::env::temp_dir();
        p.push(format!(
            "fs-engine-test-{}-{}.wav",
            std::process::id(),
            name
        ));
        p
    }

    fn single_note_song() -> Song {
        let mut song = Song::new_empty();
        song.bpm = 120.0;
        song.loop_enabled = false;
        song.length = 8.0;
        song.channels.clear();
        song.channels.push(Channel::new(
            1,
            "lead",
            ChannelKind::Synth(SynthSettings::default()),
        ));
        let mut pat = Pattern::new(1, "p");
        pat.length = 4.0;
        pat.notes.push(Note {
            pitch: 60,
            start: 0.0,
            length: 4.0,
            velocity: 100,
        });
        song.patterns = vec![pat];
        song.clips = vec![Clip {
            id: 1,
            pattern_id: 1,
            start: 0.0,
            length: 4.0,
            track: 0,
        }];
        song
    }

    #[test]
    fn demo_renders_non_silent_finite_audio() {
        let mut e = Engine::new(Song::demo(), 48_000);
        e.play();
        let buf = e.render_offline(2.0);
        assert_eq!(buf.len(), 2 * 2 * 48_000);
        assert!(
            buf.iter().all(|s| s.is_finite()),
            "non-finite sample in output"
        );
        let peak = buf.iter().fold(0.0f32, |a, s| a.max(s.abs()));
        assert!(peak > 1e-3, "output was silent (peak {peak})");
        assert!(peak <= 1.0001, "output exceeded full scale (peak {peak})");
    }

    #[test]
    fn loop_wraps_position() {
        let mut song = single_note_song();
        song.loop_enabled = true;
        song.loop_start = 0.0;
        song.loop_end = 2.0;
        let mut e = Engine::new(song, 48_000);
        e.play();
        // 2 seconds at 120 bpm = 4 beats, loop is 2 beats -> wrapped to < 2.
        let _ = e.render_offline(2.0);
        let pos = e.position_beats();
        assert!(
            pos >= 0.0 && pos < 2.0 + 1e-6,
            "position did not wrap: {pos}"
        );
    }

    #[test]
    fn solo_mutes_other_channels() {
        let mut song = Song::demo();
        song.loop_enabled = false;
        for c in &mut song.channels {
            if c.name == "lead" {
                c.solo = true;
            }
        }
        let mut e = Engine::new(song, 48_000);
        e.play();
        let _ = e.render_offline(0.5);
        // Bass lives on mixer track 1 and is not soloed -> must be silent.
        assert!(
            e.track_peak(1) < 1e-4,
            "soloed-out track still audible: {}",
            e.track_peak(1)
        );
        // The soloed channel is on track 0 and must be audible.
        assert!(
            e.track_peak(0) > 1e-4,
            "soloed track silent: {}",
            e.track_peak(0)
        );
    }

    #[test]
    fn export_wav_writes_riff_header() {
        let path = write_test_wav("header");
        let mut e = Engine::new(Song::demo(), 44_100);
        e.play();
        e.export_wav(&path, 0.25).expect("export");
        let bytes = std::fs::read(&path).expect("read back");
        assert!(bytes.len() > 44);
        assert_eq!(&bytes[0..4], b"RIFF");
        assert_eq!(&bytes[8..12], b"WAVE");
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn single_note_fires_one_voice() {
        let mut e = Engine::new(single_note_song(), 48_000);
        e.play();
        let _ = e.render_offline(0.1);
        assert_eq!(
            e.active_voice_count(),
            1,
            "expected exactly one sounding voice"
        );
    }

    #[test]
    fn pattern_mode_loops_selected_pattern() {
        let mut song = single_note_song();
        song.clips.clear();
        let mut e = Engine::new(song, 48_000);
        e.set_pattern_mode(Some(1));
        assert_eq!(e.active_pattern(), Some(1));
        e.play();
        let _ = e.render_offline(0.5);
        assert!(e.master_peak() > 1e-4, "pattern mode produced silence");
    }

    #[test]
    fn seek_moves_playhead() {
        let mut e = Engine::new(Song::demo(), 48_000);
        e.seek(8.0);
        assert!((e.position_beats() - 8.0).abs() < 1e-9);
    }

    #[test]
    fn empty_song_is_silent_and_safe() {
        let mut song = Song::new_empty();
        song.channels.clear();
        song.clips.clear();
        let mut e = Engine::new(song, 48_000);
        e.play();
        let buf = e.render_offline(0.2);
        assert!(buf.iter().all(|s| s.is_finite()));
        assert!(buf.iter().all(|s| s.abs() < 1e-9));
    }
}
