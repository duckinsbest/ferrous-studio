//! Ferrous Studio — audio engine.
//!
//! This crate turns the beat-based project in [`fs_model`] into samples. It
//! owns the transport, the sequencer, the per-channel voice pools, the mixer
//! with automation, the CPAL output stream and the WAV writer.
//!
//! ```
//! use fs_engine::Engine;
//! use fs_model::Song;
//!
//! let mut engine = Engine::new(Song::demo(), 48_000);
//! engine.play();
//! let audio = engine.render_offline(1.0);       // stereo interleaved
//! assert_eq!(audio.len(), 2 * 48_000);
//! assert!(audio.iter().any(|s| s.abs() > 0.0));
//! ```
//!
//! # Real-time rules
//!
//! * No `unsafe` — the whole crate is `#![forbid(unsafe_code)]`.
//! * No allocation, no blocking lock, no panic in the audio callback. The
//!   renderer swaps songs and render banks through `try_lock` slots and keeps
//!   going with its previous snapshot when a lock is contended.
//! * Every buffer is preallocated in [`RenderBank::build`] /
//!   [`MixerRt::build`]; blocks are rendered in chunks of at most
//!   [`MAX_FRAMES`] samples.
//!
//! # Note ownership
//!
//! `fs_model::Note` has no channel id. [`note_owner`] resolves it from the
//! pattern's step rows (first non-drum row wins, else the first row, else the
//! song's first synth). The full rule is documented on the function.
//!
//! # Integration note
//!
//! This crate links against `fs-dsp` for all signal generation
//! ([`fs_dsp::SynthVoice`], [`fs_dsp::DrumVoice`], [`fs_dsp::Sampler`],
//! [`fs_dsp::EffectState`]). It is written against the agreed API surface; if
//! the DSP crate lands with a different shape, adapt at the call sites in
//! `voice.rs` and `mixer.rs` — nothing else touches it.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

mod automation;
mod engine;
mod mixer;
mod schedule;
mod transport;
mod voice;
mod wav;

pub use automation::{
    evaluate_automation, AutoSnapshot, FxParamValue, MAX_AUTO_CHANNELS, MAX_AUTO_FX, TEMPO_MAX_BPM,
    TEMPO_MIN_BPM, UNSET,
};
pub use engine::{AudioState, Engine, PreviewEvent, RenderBank, Shared};
pub use mixer::{
    pan_gains, soft_clip, ChannelFeed, FxChainRt, MixerRt, MAX_FRAMES, MAX_FX_PER_CHAIN,
};
pub use schedule::{
    note_owner, schedule_block, EventKind, EventQueue, ScheduledEvent, MAX_EVENTS, STEPS,
};
pub use transport::{beats_per_sample, split_block, LoopRegion, Segment, Transport, MAX_SEGMENTS};
pub use voice::{ChannelVoicePool, PoolKind, VoiceBank, DEFAULT_POLYPHONY, MAX_POLYPHONY};
pub use wav::{write_wav_16, write_wav_f32, WAV_BITS, WAV_CHANNELS, WAV_HEADER_BYTES};

/// Crate version, mirrored from `Cargo.toml`.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");
