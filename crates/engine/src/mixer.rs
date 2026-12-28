//! The real-time mixer: channel → track → aux → master.
//!
//! Signal flow per block:
//!
//! ```text
//! channel voices ──► channel gain/pan ──► mixer track bus
//!                                            │
//!                                   track FX (stereo)
//!                                            │
//!                              track pan / gain / mute / solo
//!                                   │              │
//!                                   ▼              ▼
//!                              master bus     aux send 0/1
//!                                   │              │
//!                                   │        aux FX (stereo)
//!                                   │              │
//!                                   └──────┬───────┘
//!                                          ▼
//!                                  master FX → master gain
//!                                          ▼
//!                                   tanh soft limiter
//! ```
//!
//! Every buffer is allocated once in [`MixerRt::build`]; rendering only walks
//! preallocated memory, so the audio thread never allocates.

use fs_dsp::EffectState;
use fs_model::{Effect, Song};

use crate::automation::AutoSnapshot;

/// Largest block the mixer renders in one go. Longer requests are chunked by
/// the engine.
pub const MAX_FRAMES: usize = 1024;

/// Largest effect chain the mixer keeps state for, per track / aux / master.
pub const MAX_FX_PER_CHAIN: usize = 8;

/// One channel's contribution, precomputed by the engine.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ChannelFeed {
    /// Destination mixer track index.
    pub track: usize,
    /// Left gain (volume × constant-power pan).
    pub gain_l: f32,
    /// Right gain.
    pub gain_r: f32,
}

impl ChannelFeed {
    /// A silent feed pointing at track 0.
    pub const SILENT: ChannelFeed = ChannelFeed {
        track: 0,
        gain_l: 0.0,
        gain_r: 0.0,
    };
}

/// Stereo effect chain: one state object per side so `EffectState`'s mono
/// `process` can still handle a stereo bus.
pub struct FxChainRt {
    l: Vec<EffectState>,
    r: Vec<EffectState>,
}

impl FxChainRt {
    /// Builds state for up to [`MAX_FX_PER_CHAIN`] effects.
    pub fn build(effects: &[Effect], sample_rate: f32) -> Self {
        let n = effects.len().min(MAX_FX_PER_CHAIN);
        let mut l = Vec::with_capacity(n);
        let mut r = Vec::with_capacity(n);
        for e in effects.iter().take(n) {
            l.push(EffectState::make(e.kind, sample_rate));
            r.push(EffectState::make(e.kind, sample_rate));
        }
        Self { l, r }
    }

    /// Number of effect slots held by this chain.
    pub fn len(&self) -> usize {
        self.l.len()
    }

    /// True when the chain is empty (signal passes through).
    pub fn is_empty(&self) -> bool {
        self.l.is_empty()
    }

    /// Pushes current parameters into the DSP states.
    ///
    /// `effects` may be shorter than the chain (a slot was removed); remaining
    /// slots are silenced by setting their mix to 0.
    pub fn set_params(&mut self, effects: &[Effect], auto: &AutoSnapshot, track: Option<usize>) {
        for i in 0..self.l.len() {
            let Some(e) = effects.get(i) else {
                if let Some(s) = self.l.get_mut(i) {
                    s.set_params(0.0, [0.0; 4]);
                }
                if let Some(s) = self.r.get_mut(i) {
                    s.set_params(0.0, [0.0; 4]);
                }
                continue;
            };
            let mut mix = if e.enabled {
                e.mix.clamp(0.0, 1.0)
            } else {
                0.0
            };
            let mut params = e.params;
            if let Some(t) = track {
                for f in auto.fx.iter().take(auto.fx_len) {
                    if f.track == t && f.slot == i {
                        let p = (f.param as usize).min(3);
                        if let Some(slot) = params.get_mut(p) {
                            *slot = f.value;
                        }
                        // An automated parameter implies the effect is on.
                        if mix <= 0.0 {
                            mix = e.mix.clamp(0.0, 1.0).max(0.25);
                        }
                    }
                }
            }
            if let Some(s) = self.l.get_mut(i) {
                s.set_params(mix, params);
            }
            if let Some(s) = self.r.get_mut(i) {
                s.set_params(mix, params);
            }
        }
    }

    /// Runs one stereo sample through the chain.
    #[inline]
    pub fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        let mut lo = l;
        let mut ro = r;
        for (sl, sr) in self.l.iter_mut().zip(self.r.iter_mut()) {
            lo = sl.process(lo);
            ro = sr.process(ro);
        }
        if lo.is_finite() && ro.is_finite() {
            (lo, ro)
        } else {
            (0.0, 0.0)
        }
    }
}

/// Constant-power pan law.
///
/// `pan` is -1 (hard left) .. 1 (hard right); the pair sums to unity power at
/// every position, so sweeping a source does not change perceived loudness.
#[inline]
pub fn pan_gains(pan: f32) -> (f32, f32) {
    let p = if pan.is_finite() {
        pan.clamp(-1.0, 1.0)
    } else {
        0.0
    };
    let angle = (p * 0.5 + 0.5) * core::f32::consts::FRAC_PI_2;
    (angle.cos(), angle.sin())
}

/// Soft limiter applied to the master bus.
#[inline]
pub fn soft_clip(x: f32) -> f32 {
    if !x.is_finite() {
        0.0
    } else {
        x.tanh().clamp(-1.0, 1.0)
    }
}

/// All mixer state: per-track chains, aux buses, master chain and scratch
/// buffers.
pub struct MixerRt {
    tracks: Vec<FxChainRt>,
    aux: [FxChainRt; 2],
    master: FxChainRt,
    /// `MAX_CHANNELS * MAX_FRAMES` mono channel buffers.
    pub chan_buf: Vec<f32>,
    /// `MAX_MIXER_TRACKS * 2 * MAX_FRAMES` track buses.
    track_buf: Vec<f32>,
    /// `2 buses * 2 channels * MAX_FRAMES`.
    aux_buf: Vec<f32>,
    /// `2 * MAX_FRAMES` master bus.
    master_buf: Vec<f32>,
}

impl MixerRt {
    /// Builds a mixer matching `song`'s track/aux/master topology.
    pub fn build(song: &Song, sample_rate: f32) -> Self {
        let mut tracks =
            Vec::with_capacity(song.mixer.tracks.len().min(fs_model::MAX_MIXER_TRACKS));
        for t in song.mixer.tracks.iter().take(fs_model::MAX_MIXER_TRACKS) {
            tracks.push(FxChainRt::build(&t.effects, sample_rate));
        }
        let aux = [
            FxChainRt::build(&song.mixer.aux[0], sample_rate),
            FxChainRt::build(&song.mixer.aux[1], sample_rate),
        ];
        let master = FxChainRt::build(&song.mixer.master_effects, sample_rate);
        Self {
            tracks,
            aux,
            master,
            chan_buf: vec![0.0; fs_model::MAX_CHANNELS * MAX_FRAMES],
            track_buf: vec![0.0; fs_model::MAX_MIXER_TRACKS * 2 * MAX_FRAMES],
            aux_buf: vec![0.0; 2 * 2 * MAX_FRAMES],
            master_buf: vec![0.0; 2 * MAX_FRAMES],
        }
    }

    /// Number of mixer tracks this instance can serve.
    pub fn track_count(&self) -> usize {
        self.tracks.len()
    }

    /// Mutable access to a channel's mono scratch buffer.
    pub fn chan_slice_mut(&mut self, channel_index: usize) -> Option<&mut [f32]> {
        if channel_index >= fs_model::MAX_CHANNELS {
            return None;
        }
        let base = channel_index * MAX_FRAMES;
        self.chan_buf.get_mut(base..base + MAX_FRAMES)
    }

    /// Mixes everything down into `out_l` / `out_r`.
    ///
    /// * `feeds` — one entry per populated channel, in the same order as the
    ///   channel buffers written by the engine.
    /// * `peaks` — `MAX_MIXER_TRACKS` track peaks followed by the master peak;
    ///   values are the raw block maximum, the engine applies decay.
    #[allow(clippy::too_many_arguments)]
    pub fn render(
        &mut self,
        song: &Song,
        auto: &AutoSnapshot,
        frames: usize,
        feeds: &[ChannelFeed],
        out_l: &mut [f32],
        out_r: &mut [f32],
        peaks: &mut [f32],
    ) {
        let frames = frames.min(MAX_FRAMES).min(out_l.len()).min(out_r.len());
        if frames == 0 {
            return;
        }

        let ntracks = self.tracks.len().min(fs_model::MAX_MIXER_TRACKS);
        let any_track_solo = song.mixer.tracks.iter().take(ntracks).any(|t| t.solo);

        // 1. Clear buses.
        for t in 0..ntracks {
            let base = t * 2 * MAX_FRAMES;
            if let Some(b) = self.track_buf.get_mut(base..base + 2 * frames) {
                b.fill(0.0);
            }
        }
        if let Some(b) = self.master_buf.get_mut(..2 * frames) {
            b.fill(0.0);
        }
        if let Some(b) = self.aux_buf.get_mut(..4 * frames) {
            b.fill(0.0);
        }

        // 2. Channels → track buses.
        for (ci, feed) in feeds.iter().enumerate() {
            if feed.track >= ntracks {
                continue;
            }
            let cbase = ci * MAX_FRAMES;
            let tbase = feed.track * 2 * MAX_FRAMES;
            let gl = if feed.gain_l.is_finite() {
                feed.gain_l
            } else {
                0.0
            };
            let gr = if feed.gain_r.is_finite() {
                feed.gain_r
            } else {
                0.0
            };
            for i in 0..frames {
                let Some(x) = self.chan_buf.get(cbase + i).copied() else {
                    break;
                };
                if let Some(dst) = self.track_buf.get_mut(tbase + i) {
                    *dst += x * gl;
                }
                if let Some(dst) = self.track_buf.get_mut(tbase + MAX_FRAMES + i) {
                    *dst += x * gr;
                }
            }
        }

        // 3. Tracks → master + aux.
        for t in 0..ntracks {
            let Some(track) = song.mixer.tracks.get(t) else {
                continue;
            };
            if let Some(chain) = self.tracks.get_mut(t) {
                chain.set_params(&track.effects, auto, Some(t));
            }
            let gain = auto.gain_of(t).unwrap_or(track.gain).clamp(0.0, 1.5);
            let audible = if any_track_solo {
                track.solo
            } else {
                !track.mute
            };
            let (pl, pr) = pan_gains(track.pan);
            let (send0, send1) = (
                track.sends[0].clamp(0.0, 1.0),
                track.sends[1].clamp(0.0, 1.0),
            );

            let tbase = t * 2 * MAX_FRAMES;
            let mut peak = 0.0f32;
            for i in 0..frames {
                let l = self.track_buf.get(tbase + i).copied().unwrap_or(0.0);
                let r = self
                    .track_buf
                    .get(tbase + MAX_FRAMES + i)
                    .copied()
                    .unwrap_or(0.0);
                let (mut lo, mut ro) = match self.tracks.get_mut(t) {
                    Some(chain) => chain.process(l, r),
                    None => (l, r),
                };
                lo *= gain * pl;
                ro *= gain * pr;
                if !audible {
                    lo = 0.0;
                    ro = 0.0;
                }
                let a = lo.abs().max(ro.abs());
                if a > peak {
                    peak = a;
                }
                if let Some(dst) = self.master_buf.get_mut(i) {
                    *dst += lo;
                }
                if let Some(dst) = self.master_buf.get_mut(MAX_FRAMES + i) {
                    *dst += ro;
                }
                if let Some(dst) = self.aux_buf.get_mut(i) {
                    *dst += lo * send0;
                }
                if let Some(dst) = self.aux_buf.get_mut(MAX_FRAMES + i) {
                    *dst += ro * send0;
                }
                if let Some(dst) = self.aux_buf.get_mut(2 * MAX_FRAMES + i) {
                    *dst += lo * send1;
                }
                if let Some(dst) = self.aux_buf.get_mut(3 * MAX_FRAMES + i) {
                    *dst += ro * send1;
                }
            }
            if let Some(p) = peaks.get_mut(t) {
                *p = peak;
            }
        }

        // 4. Aux buses → master.
        for bus in 0..2 {
            let effects: &[Effect] = if bus == 0 {
                &song.mixer.aux[0]
            } else {
                &song.mixer.aux[1]
            };
            if let Some(chain) = self.aux.get_mut(bus) {
                chain.set_params(effects, auto, None);
            }
            let base = bus * 2 * MAX_FRAMES;
            for i in 0..frames {
                let l = self.aux_buf.get(base + i).copied().unwrap_or(0.0);
                let r = self
                    .aux_buf
                    .get(base + MAX_FRAMES + i)
                    .copied()
                    .unwrap_or(0.0);
                let (lo, ro) = match self.aux.get_mut(bus) {
                    Some(chain) => chain.process(l, r),
                    None => (l, r),
                };
                if let Some(dst) = self.master_buf.get_mut(i) {
                    *dst += lo;
                }
                if let Some(dst) = self.master_buf.get_mut(MAX_FRAMES + i) {
                    *dst += ro;
                }
            }
        }

        // 5. Master chain, gain, limiter.
        self.master
            .set_params(&song.mixer.master_effects, auto, None);
        let master_gain = if song.mixer.master_gain.is_finite() {
            song.mixer.master_gain.clamp(0.0, 1.5)
        } else {
            1.0
        };
        let mut mpeak = 0.0f32;
        for i in 0..frames {
            let l = self.master_buf.get(i).copied().unwrap_or(0.0);
            let r = self.master_buf.get(MAX_FRAMES + i).copied().unwrap_or(0.0);
            let (lo, ro) = self.master.process(l, r);
            let ol = soft_clip(lo * master_gain);
            let or = soft_clip(ro * master_gain);
            if let Some(dst) = out_l.get_mut(i) {
                *dst = ol;
            }
            if let Some(dst) = out_r.get_mut(i) {
                *dst = or;
            }
            let a = ol.abs().max(or.abs());
            if a > mpeak {
                mpeak = a;
            }
        }
        if let Some(p) = peaks.get_mut(fs_model::MAX_MIXER_TRACKS) {
            *p = mpeak;
        }
    }

    /// Releases every effect tail (transport stop).
    pub fn reset(&mut self) {
        for t in &mut self.tracks {
            *t = FxChainRt::build(&[], 48_000.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pan_law_is_constant_power() {
        for p in [-1.0f32, -0.5, 0.0, 0.5, 1.0] {
            let (l, r) = pan_gains(p);
            let power = l * l + r * r;
            assert!((power - 1.0).abs() < 1e-5, "pan {p} power {power}");
        }
        assert!((pan_gains(-1.0).0 - 1.0).abs() < 1e-5);
        assert!((pan_gains(1.0).1 - 1.0).abs() < 1e-5);
    }

    #[test]
    fn soft_clip_is_bounded_and_finite() {
        assert!(soft_clip(100.0).abs() <= 1.0);
        assert!(soft_clip(-100.0).abs() <= 1.0);
        assert_eq!(soft_clip(f32::NAN), 0.0);
        assert!((soft_clip(0.0)).abs() < 1e-6);
    }
}
