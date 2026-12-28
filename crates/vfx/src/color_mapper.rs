//! `studio.ferrous.vfx_color_mapper` — MIDI colour slots to output channels.
//!
//! Sixteen colour slots, each with an enable, a gain and an implied output
//! channel. An incoming note is assigned to a slot by `note % 16`, which is the
//! convention FL Studio's piano-roll colour groups follow, and the note's
//! velocity lights that slot up. The activity decays over roughly a second so a
//! short note still reads as a visible flash.
//!
//! Audio is a bit-exact passthrough — the mapper is a control router only.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::util::{norm, stepped, toggle, unit, CONTROL_PERIOD};

/// Number of colour slots.
///
/// One slot per output channel the mixer can address; asserted below so a
/// future widening of the model is caught here rather than at runtime.
pub const SLOTS: usize = 16;

const _: () = assert!(SLOTS <= fs_model::MAX_CHANNELS);

/// Parameter id of the first slot gain; gains occupy `0..16`.
pub const P_GAIN0: u32 = 0;
/// Parameter id of the first slot enable; enables occupy `16..32`.
pub const P_ENABLE0: u32 = 16;
/// Parameter id of the base output channel.
pub const P_BASE_OUT: u32 = 32;

/// Decay coefficient applied per control tick, roughly 1 s to silence.
const DECAY: f32 = 0.94;

/// Builds the parameter table.
pub fn params() -> Vec<ParamInfo> {
    let mut v: Vec<ParamInfo> = (0..SLOTS)
        .map(|i| norm(P_GAIN0 + i as u32, &format!("Slot {} Gain", i + 1), 1.0))
        .collect();
    v.extend((0..SLOTS).map(|i| toggle(P_ENABLE0 + i as u32, &format!("Slot {} On", i + 1), 1.0)));
    v.push(stepped(P_BASE_OUT, "Base Output", 0.0, 15.0, 0.0, 16));
    v
}

/// Descriptor for the colour mapper.
pub struct ColorMapperPlugin {
    info: PluginInfo,
}

impl Default for ColorMapperPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl ColorMapperPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vfx_color_mapper"),
                name: String::from("VFX Color Mapper"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Routes sixteen MIDI colour slots to output channels with per-slot gain.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for ColorMapperPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(ColorMapperProcessor::new())
    }
}

/// Live colour mapper.
pub struct ColorMapperProcessor {
    gain: [f32; SLOTS],
    enable: [bool; SLOTS],
    routed: [f32; SLOTS],
    base_out: usize,
    phase: usize,
}

impl Default for ColorMapperProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl ColorMapperProcessor {
    /// Builds an instance with every slot enabled at unity gain.
    pub fn new() -> Self {
        Self {
            gain: [1.0; SLOTS],
            enable: [true; SLOTS],
            routed: [0.0; SLOTS],
            base_out: 0,
            phase: 0,
        }
    }

    /// Records a note, lighting the slot that owns it.
    ///
    /// Slot assignment is `note % 16`; velocity scales the activity. Disabled
    /// slots stay dark so a muted colour group reads as silent in the panel.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        let slot = (note as usize) % SLOTS;
        let vel = (velocity as f32 / 127.0).clamp(0.0, 1.0);
        let lit = if self.enable[slot] {
            vel * self.gain[slot]
        } else {
            0.0
        };
        self.routed[slot] = lit;
    }

    /// Extinguishes one slot immediately.
    pub fn note_off(&mut self, note: u8) {
        self.routed[(note as usize) % SLOTS] = 0.0;
    }

    /// Per-slot activity, `0..1` after gain.
    pub fn routed(&self) -> [f32; SLOTS] {
        self.routed
    }

    /// Output channel a slot is wired to.
    pub fn output_for(&self, slot: usize) -> usize {
        (self.base_out + slot) % SLOTS
    }

    /// Advances the decay clock by `frames` audio frames.
    pub fn advance(&mut self, frames: usize) {
        self.phase += frames;
        while self.phase >= CONTROL_PERIOD {
            self.phase -= CONTROL_PERIOD;
            for r in self.routed.iter_mut() {
                *r *= DECAY;
                if *r < 1e-5 {
                    *r = 0.0;
                }
            }
        }
    }
}

impl Processor for ColorMapperProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {
        self.phase = 0;
    }

    fn process(&mut self, _buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        self.advance(ctx.frames.min(1 << 20));
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_GAIN0..=15 => self.gain[id as usize] = unit(value),
            P_ENABLE0..=31 => {
                let slot = (id - P_ENABLE0) as usize;
                self.enable[slot] = value >= 0.5;
                if !self.enable[slot] {
                    self.routed[slot] = 0.0;
                }
            }
            P_BASE_OUT => self.base_out = (value.round().clamp(0.0, 15.0)) as usize,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_GAIN0..=15 => self.gain[id as usize],
            P_ENABLE0..=31 => {
                if self.enable[(id - P_ENABLE0) as usize] {
                    1.0
                } else {
                    0.0
                }
            }
            P_BASE_OUT => self.base_out as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.routed = [0.0; SLOTS];
        self.phase = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::Registry;

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    #[test]
    fn registered() {
        let mut r = Registry::new();
        assert_eq!(crate::register_all(&mut r), 9);
        assert!(r.find("studio.ferrous.vfx_color_mapper").is_some());
    }

    #[test]
    fn param_table_complete() {
        let p = ColorMapperPlugin::new();
        assert_eq!(p.info().params.len(), 33);
        assert!(p.info().param(P_ENABLE0).unwrap().is_stepped());
        assert!(p.info().param(P_BASE_OUT).unwrap().is_stepped());
        assert_eq!(p.info().param(P_BASE_OUT).unwrap().steps, 16);
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut proc = ColorMapperPlugin::new().create();
        proc.prepare(48_000.0, 256);
        proc.set_param(P_GAIN0, 0.25);
        proc.set_param(P_ENABLE0 + 3, 0.0);
        let mut l: Vec<f32> = (0..256).map(|i| (i as f32 * 0.003).sin()).collect();
        let mut r: Vec<f32> = (0..256).map(|i| (i as f32 * 0.007).cos()).collect();
        let (lb, rb) = (l.clone(), r.clone());
        let c = ctx(256);
        for _ in 0..4 {
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            assert_eq!(l, lb);
            assert_eq!(r, rb);
        }
    }

    #[test]
    fn note_lights_its_slot() {
        let mut proc = ColorMapperProcessor::new();
        proc.note_on(60, 127);
        let routed = proc.routed();
        assert!((routed[60 % 16] - 1.0).abs() < 1e-6);
        for (i, v) in routed.iter().enumerate() {
            if i != 60 % 16 {
                assert_eq!(*v, 0.0, "slot {i} should be dark");
            }
        }
    }

    #[test]
    fn velocity_and_gain_scale_activity() {
        let mut proc = ColorMapperProcessor::new();
        proc.set_param(P_GAIN0, 0.5);
        proc.note_on(0, 64);
        assert!((proc.routed()[0] - (64.0 / 127.0) * 0.5).abs() < 1e-6);
    }

    #[test]
    fn disabled_slot_stays_dark() {
        let mut proc = ColorMapperProcessor::new();
        proc.set_param(P_ENABLE0 + 5, 0.0);
        proc.note_on(5, 127);
        assert_eq!(proc.routed()[5], 0.0);
    }

    #[test]
    fn base_output_rotates_channels() {
        let mut proc = ColorMapperProcessor::new();
        assert_eq!(proc.output_for(0), 0);
        proc.set_param(P_BASE_OUT, 14.0);
        assert_eq!(proc.output_for(0), 14);
        assert_eq!(proc.output_for(2), 0);
    }

    #[test]
    fn activity_decays_to_zero() {
        let mut proc = ColorMapperProcessor::new();
        proc.note_on(1, 127);
        for _ in 0..600 {
            proc.advance(64);
        }
        assert_eq!(proc.routed()[1], 0.0);
    }
}
