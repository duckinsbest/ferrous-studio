//! Automation evaluation.
//!
//! Lanes are evaluated once per audio block at the block's start beat and the
//! resulting values are applied for the whole block. That is a few milliseconds
//! of quantisation — inaudible for gain/pan/cutoff, and the tempo lane is fed
//! straight back into [`crate::transport::beats_per_sample`] so tempo ramps
//! glide instead of stepping.
//!
//! The snapshot is a plain `Copy` struct of fixed arrays so it can live on the
//! audio thread's stack: `f32::NAN` means "this lane is not automated".

use fs_model::{AutomationTarget, Song};

/// Maximum number of channels that can be automated individually.
pub const MAX_AUTO_CHANNELS: usize = fs_model::MAX_CHANNELS;

/// Maximum number of effect-parameter automation slots applied per block.
pub const MAX_AUTO_FX: usize = 16;

/// Sentinel meaning "no automation for this target".
pub const UNSET: f32 = f32::NAN;

/// A tempo lane value of `0.0` maps to this BPM.
pub const TEMPO_MIN_BPM: f32 = 20.0;
/// A tempo lane value of `1.0` maps to this BPM.
pub const TEMPO_MAX_BPM: f32 = 300.0;

/// One effect-parameter automation target resolved for this block.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FxParamValue {
    /// Mixer track index.
    pub track: usize,
    /// Effect slot inside the track chain.
    pub slot: usize,
    /// Parameter index 0..4.
    pub param: u8,
    /// Normalised value 0..1.
    pub value: f32,
}

impl FxParamValue {
    /// A blank slot.
    pub const EMPTY: FxParamValue = FxParamValue {
        track: 0,
        slot: 0,
        param: 0,
        value: UNSET,
    };
}

/// Automation values resolved for one block.
#[derive(Debug, Clone, Copy)]
pub struct AutoSnapshot {
    /// Per-channel volume override (0..1.5), `UNSET` when not automated.
    pub channel_volume: [f32; MAX_AUTO_CHANNELS],
    /// Per-channel pan override (-1..1), `UNSET` when not automated.
    pub channel_pan: [f32; MAX_AUTO_CHANNELS],
    /// Per-mixer-track gain override (0..1.5), `UNSET` when not automated.
    pub mixer_gain: [f32; MAX_AUTO_CHANNELS],
    /// Per-channel normalised filter cutoff (0..1), `UNSET` when not automated.
    pub filter_cutoff: [f32; MAX_AUTO_CHANNELS],
    /// Effective tempo in BPM, `UNSET` when no tempo lane is active.
    pub tempo_bpm: f32,
    /// Effect parameter targets.
    pub fx: [FxParamValue; MAX_AUTO_FX],
    /// How many entries of `fx` are valid.
    pub fx_len: usize,
}

impl Default for AutoSnapshot {
    fn default() -> Self {
        Self::new()
    }
}

impl AutoSnapshot {
    /// An all-`UNSET` snapshot.
    pub fn new() -> Self {
        Self {
            channel_volume: [UNSET; MAX_AUTO_CHANNELS],
            channel_pan: [UNSET; MAX_AUTO_CHANNELS],
            mixer_gain: [UNSET; MAX_AUTO_CHANNELS],
            filter_cutoff: [UNSET; MAX_AUTO_CHANNELS],
            tempo_bpm: UNSET,
            fx: [FxParamValue::EMPTY; MAX_AUTO_FX],
            fx_len: 0,
        }
    }

    /// Clears every override back to `UNSET`.
    pub fn reset(&mut self) {
        self.channel_volume = [UNSET; MAX_AUTO_CHANNELS];
        self.channel_pan = [UNSET; MAX_AUTO_CHANNELS];
        self.mixer_gain = [UNSET; MAX_AUTO_CHANNELS];
        self.filter_cutoff = [UNSET; MAX_AUTO_CHANNELS];
        self.tempo_bpm = UNSET;
        self.fx_len = 0;
    }

    /// True when nothing is automated in this block.
    pub fn is_empty(&self) -> bool {
        self.tempo_bpm.is_nan()
            && self.fx_len == 0
            && !self.channel_volume.iter().any(|v| v.is_finite())
            && !self.channel_pan.iter().any(|v| v.is_finite())
            && !self.mixer_gain.iter().any(|v| v.is_finite())
            && !self.filter_cutoff.iter().any(|v| v.is_finite())
    }

    /// Volume override for a channel, or `None`.
    pub fn volume_of(&self, index: usize) -> Option<f32> {
        self.channel_volume
            .get(index)
            .copied()
            .filter(|v| v.is_finite())
    }

    /// Pan override for a channel, or `None`.
    pub fn pan_of(&self, index: usize) -> Option<f32> {
        self.channel_pan
            .get(index)
            .copied()
            .filter(|v| v.is_finite())
    }

    /// Gain override for a mixer track, or `None`.
    pub fn gain_of(&self, index: usize) -> Option<f32> {
        self.mixer_gain
            .get(index)
            .copied()
            .filter(|v| v.is_finite())
    }

    /// Filter-cutoff override for a channel, or `None`.
    pub fn cutoff_of(&self, index: usize) -> Option<f32> {
        self.filter_cutoff
            .get(index)
            .copied()
            .filter(|v| v.is_finite())
    }
}

/// Evaluates every enabled lane of `song` at `beat` into `out`.
///
/// `out` is fully reset first, so the same snapshot can be reused every block
/// without allocating.
pub fn evaluate_automation(song: &Song, beat: f32, out: &mut AutoSnapshot) {
    out.reset();
    if !beat.is_finite() {
        return;
    }

    for lane in &song.automation {
        if !lane.enabled {
            continue;
        }
        let Some(v) = lane.value_at(beat) else {
            continue;
        };
        if !v.is_finite() {
            continue;
        }
        match &lane.target {
            AutomationTarget::ChannelVolume(id) => {
                if let Some(idx) = channel_index(song, *id) {
                    if let Some(slot) = out.channel_volume.get_mut(idx) {
                        *slot = v.clamp(0.0, 1.5);
                    }
                }
            }
            AutomationTarget::ChannelPan(id) => {
                if let Some(idx) = channel_index(song, *id) {
                    if let Some(slot) = out.channel_pan.get_mut(idx) {
                        *slot = v.clamp(-1.0, 1.0);
                    }
                }
            }
            AutomationTarget::MixerGain(idx) => {
                if let Some(slot) = out.mixer_gain.get_mut(*idx) {
                    *slot = v.clamp(0.0, 1.5);
                }
            }
            AutomationTarget::FilterCutoff(id) => {
                if let Some(idx) = channel_index(song, *id) {
                    if let Some(slot) = out.filter_cutoff.get_mut(idx) {
                        *slot = v.clamp(0.0, 1.0);
                    }
                }
            }
            AutomationTarget::Tempo => {
                out.tempo_bpm = TEMPO_MIN_BPM + v.clamp(0.0, 1.0) * (TEMPO_MAX_BPM - TEMPO_MIN_BPM);
            }
            AutomationTarget::EffectParam { track, slot, param } => {
                if out.fx_len < MAX_AUTO_FX && *param < 4 {
                    out.fx[out.fx_len] = FxParamValue {
                        track: *track,
                        slot: *slot,
                        param: *param,
                        value: v.clamp(0.0, 1.0),
                    };
                    out.fx_len += 1;
                }
            }
        }
    }
}

/// Index of a channel id inside `song.channels`.
#[inline]
fn channel_index(song: &Song, id: u32) -> Option<usize> {
    song.channels.iter().position(|c| c.id == id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_model::{AutomationLane, AutomationPoint, Channel, ChannelKind, SynthSettings};

    fn song_with_lanes() -> Song {
        let mut song = Song::new_empty();
        song.channels.push(Channel::new(
            7,
            "a",
            ChannelKind::Synth(SynthSettings::default()),
        ));
        song.automation.push(AutomationLane {
            target: AutomationTarget::ChannelVolume(7),
            enabled: true,
            points: vec![
                AutomationPoint {
                    time: 0.0,
                    value: 0.2,
                    tension: 0.0,
                },
                AutomationPoint {
                    time: 8.0,
                    value: 0.9,
                    tension: 0.0,
                },
            ],
        });
        song.automation.push(AutomationLane {
            target: AutomationTarget::Tempo,
            enabled: true,
            points: vec![AutomationPoint {
                time: 0.0,
                value: 0.0,
                tension: 0.0,
            }],
        });
        song.automation.push(AutomationLane {
            target: AutomationTarget::EffectParam {
                track: 2,
                slot: 0,
                param: 3,
            },
            enabled: false,
            points: vec![AutomationPoint {
                time: 0.0,
                value: 1.0,
                tension: 0.0,
            }],
        });
        song
    }

    #[test]
    fn evaluates_and_clamps() {
        let song = song_with_lanes();
        let mut snap = AutoSnapshot::new();
        evaluate_automation(&song, 4.0, &mut snap);
        let v = snap.volume_of(0).expect("automated");
        assert!((v - 0.55).abs() < 1e-3, "got {v}");
        assert!((snap.tempo_bpm - TEMPO_MIN_BPM).abs() < 1e-3);
        assert_eq!(snap.fx_len, 0, "disabled lane must be ignored");
        assert!(snap.pan_of(0).is_none());
    }

    #[test]
    fn reset_clears() {
        let song = song_with_lanes();
        let mut snap = AutoSnapshot::new();
        evaluate_automation(&song, 4.0, &mut snap);
        assert!(!snap.is_empty());
        snap.reset();
        assert!(snap.is_empty());
    }
}
