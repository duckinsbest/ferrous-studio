//! `studio.ferrous.drumaxx` — physically modelled membrane and plate percussion.
//!
//! Eight pads, MIDI notes `36..=43`. Each pad excites two banks of six tuned
//! modal resonators: a circular membrane (`1.000, 1.593, 2.135, 2.295, 2.653,
//! 2.917 × f0`, the ratios of the first Bessel zeros of a 2D membrane) and an
//! inharmonic plate bank (`1.000, 1.414, 1.732, 2.236, 2.646, 3.317 × f0`).
//! A short noise burst adds the stick impact. Strike position attenuates the
//! individual modes, which is what moves a hit from the centre of the skin to
//! the rim.
//!
//! # Triggering
//!
//! * Inherent: [`DrumaxxProcessor::note_on`] / [`DrumaxxProcessor::note_off`].
//! * Trait-visible fallback: parameter id [`PARAM_TRIGGER`] fires a pad, with
//!   the note and velocity packed as `note as f32 + velocity as f32 * 0.001`
//!   (so note 38 at velocity 100 is `38.1`). Parameter id [`PARAM_ALL_OFF`]
//!   stops every ringing pad.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH,
};

use crate::util::{decay_coeff, decode_params, encode_params, pan_gains, soft_clip, Rng, TAU};

/// Number of pads.
pub const PADS: usize = 8;

/// Parameters exposed per pad.
pub const PAD_PARAMS: usize = 10;

/// Resonant modes per bank.
pub const MODES: usize = 6;

/// MIDI note of the first pad; the pads run `FIRST_NOTE .. FIRST_NOTE + 8`.
pub const FIRST_NOTE: u8 = 36;

/// Parameter id that fires a pad from a host automation lane.
///
/// Encode the note and velocity as `note as f32 + velocity as f32 * 0.001`.
pub const PARAM_TRIGGER: u32 = 100;

/// Parameter id that stops every ringing pad.
pub const PARAM_ALL_OFF: u32 = 101;

const MEMBRANE_RATIOS: [f32; MODES] = [1.000, 1.593, 2.135, 2.295, 2.653, 2.917];
const PLATE_RATIOS: [f32; MODES] = [1.000, 1.414, 1.732, 2.236, 2.646, 3.317];

const P_TENSION: usize = 0;
const P_MEMBRANE_DAMPING: usize = 1;
const P_PLATE_MIX: usize = 2;
const P_PLATE_DAMPING: usize = 3;
const P_STRIKE: usize = 4;
const P_NOISE: usize = 5;
const P_PITCH: usize = 6;
const P_DECAY: usize = 7;
const P_PAN: usize = 8;
const P_LEVEL: usize = 9;

const LABELS: [&str; PADS] = [
    "Kick", "Snare", "Rim", "Clap", "Tom", "Hat", "Shaker", "Metal",
];

const PITCH_DEFAULT: [f32; PADS] = [55.0, 180.0, 900.0, 1200.0, 110.0, 7000.0, 5000.0, 320.0];
const DECAY_DEFAULT: [f32; PADS] = [0.55, 0.30, 0.08, 0.25, 0.40, 0.06, 0.12, 1.20];
const LEVEL_DEFAULT: [f32; PADS] = [0.95, 0.80, 0.60, 0.65, 0.70, 0.50, 0.45, 0.40];
const PAN_DEFAULT: [f32; PADS] = [0.0, 0.0, -0.20, 0.15, 0.0, 0.25, -0.30, 0.10];
const TENSION_DEFAULT: [f32; PADS] = [0.35, 0.50, 0.70, 0.55, 0.45, 0.60, 0.50, 0.80];
const MEM_DAMP_DEFAULT: [f32; PADS] = [0.25, 0.40, 0.60, 0.50, 0.35, 0.70, 0.60, 0.30];
const PLATE_MIX_DEFAULT: [f32; PADS] = [0.10, 0.20, 0.35, 0.25, 0.15, 0.40, 0.30, 0.75];
const PLATE_DAMP_DEFAULT: [f32; PADS] = [0.50, 0.60, 0.70, 0.65, 0.55, 0.75, 0.70, 0.45];
const STRIKE_DEFAULT: [f32; PADS] = [0.20, 0.35, 0.50, 0.40, 0.30, 0.55, 0.60, 0.25];
const NOISE_DEFAULT: [f32; PADS] = [0.15, 0.60, 0.40, 0.50, 0.10, 0.80, 0.70, 0.30];

/// Static descriptor for one pad's ten knobs.
fn pad_params(pad: usize) -> Vec<ParamInfo> {
    let base = (pad * PAD_PARAMS) as u32;
    let label = LABELS[pad];
    let spec: [(usize, &str, &str, f32, f32, f32, u32); PAD_PARAMS] = [
        (
            P_TENSION,
            "Membrane Tension",
            "",
            0.0,
            1.0,
            TENSION_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
        ),
        (
            P_MEMBRANE_DAMPING,
            "Membrane Damping",
            "",
            0.0,
            1.0,
            MEM_DAMP_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
        ),
        (
            P_PLATE_MIX,
            "Plate Mix",
            "%",
            0.0,
            1.0,
            PLATE_MIX_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
        ),
        (
            P_PLATE_DAMPING,
            "Plate Damping",
            "",
            0.0,
            1.0,
            PLATE_DAMP_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
        ),
        (
            P_STRIKE,
            "Strike Position",
            "",
            0.0,
            1.0,
            STRIKE_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
        ),
        (
            P_NOISE,
            "Noise Burst",
            "%",
            0.0,
            1.0,
            NOISE_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
        ),
        (
            P_PITCH,
            "Pitch",
            "Hz",
            20.0,
            12_000.0,
            PITCH_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
        ),
        (
            P_DECAY,
            "Decay",
            "s",
            0.02,
            4.0,
            DECAY_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
        ),
        (
            P_PAN,
            "Pan",
            "",
            -1.0,
            1.0,
            PAN_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
        ),
        (
            P_LEVEL,
            "Level",
            "%",
            0.0,
            1.0,
            LEVEL_DEFAULT[pad],
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
        ),
    ];
    spec.iter()
        .map(|&(field, name, unit, min, max, default, flags)| ParamInfo {
            id: base + field as u32,
            name: format!("{label} {name}"),
            unit: String::from(unit),
            min,
            max,
            default,
            flags,
            steps: 0,
        })
        .collect()
}

/// Builds the full parameter table: 80 pad knobs plus the two trigger lanes.
fn build_params() -> Vec<ParamInfo> {
    let mut out = Vec::with_capacity(PADS * PAD_PARAMS + 2);
    for pad in 0..PADS {
        out.extend(pad_params(pad));
    }
    out.push(ParamInfo {
        id: PARAM_TRIGGER,
        name: String::from("Trigger"),
        unit: String::new(),
        min: 0.0,
        max: 1.0,
        default: 0.0,
        flags: PARAM_AUTOMATABLE,
        steps: 0,
    });
    out.push(ParamInfo {
        id: PARAM_ALL_OFF,
        name: String::from("All Notes Off"),
        unit: String::new(),
        min: 0.0,
        max: 1.0,
        default: 0.0,
        flags: PARAM_AUTOMATABLE,
        steps: 0,
    });
    out
}

/// One tuned resonator.
#[derive(Clone, Copy, Debug, Default)]
struct Mode {
    y1: f32,
    y2: f32,
    a1: f32,
    a2: f32,
    amp: f32,
}

/// Per-pad knob state.
#[derive(Clone, Copy, Debug)]
struct PadParams {
    tension: f32,
    membrane_damping: f32,
    plate_mix: f32,
    plate_damping: f32,
    strike: f32,
    noise: f32,
    pitch: f32,
    decay: f32,
    pan: f32,
    level: f32,
}

impl Default for PadParams {
    fn default() -> Self {
        Self {
            tension: 0.5,
            membrane_damping: 0.4,
            plate_mix: 0.2,
            plate_damping: 0.6,
            strike: 0.3,
            noise: 0.3,
            pitch: 120.0,
            decay: 0.4,
            pan: 0.0,
            level: 0.8,
        }
    }
}

/// Live state of one pad.
#[derive(Clone, Copy, Debug, Default)]
struct Pad {
    membrane: [Mode; MODES],
    plate: [Mode; MODES],
    noise_env: f32,
    noise_coeff: f32,
    hold: f32,
    active: bool,
    gl: f32,
    gr: f32,
}

/// Amplitude of mode `n` for a strike at normalised radius `strike`.
fn strike_amp(n: usize, strike: f32) -> f32 {
    let x = std::f32::consts::PI * (n as f32 + 1.0) * strike.clamp(0.0, 1.0);
    (x.cos().abs() * 0.85 + 0.15) / (1.0 + n as f32 * 0.9)
}

/// One live Drumaxx instance.
pub struct DrumaxxProcessor {
    params: [PadParams; PADS],
    pads: [Pad; PADS],
    sample_rate: f32,
    rng: Rng,
}

impl Default for DrumaxxProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl DrumaxxProcessor {
    /// Builds an instance with every pad at its factory setting.
    pub fn new() -> Self {
        let mut params = [PadParams::default(); PADS];
        for (pad, p) in params.iter_mut().enumerate() {
            *p = PadParams {
                tension: TENSION_DEFAULT[pad],
                membrane_damping: MEM_DAMP_DEFAULT[pad],
                plate_mix: PLATE_MIX_DEFAULT[pad],
                plate_damping: PLATE_DAMP_DEFAULT[pad],
                strike: STRIKE_DEFAULT[pad],
                noise: NOISE_DEFAULT[pad],
                pitch: PITCH_DEFAULT[pad],
                decay: DECAY_DEFAULT[pad],
                pan: PAN_DEFAULT[pad],
                level: LEVEL_DEFAULT[pad],
            };
        }
        let mut this = Self {
            params,
            pads: [Pad::default(); PADS],
            sample_rate: 48_000.0,
            rng: Rng::new(0x5eed_1234),
        };
        for pad in 0..PADS {
            this.recompute_pad(pad);
        }
        this
    }

    /// Recomputes both modal banks for one pad.
    fn recompute_pad(&mut self, index: usize) {
        let sr = self.sample_rate.max(1000.0);
        let p = self.params[index];
        let pad = &mut self.pads[index];

        let f0 = p.pitch * (0.6 + 0.8 * p.tension);
        for (n, mode) in pad.membrane.iter_mut().enumerate() {
            let freq = (f0 * MEMBRANE_RATIOS[n]).clamp(20.0, sr * 0.45);
            let w = TAU * freq / sr;
            let t = (p.decay / (1.0 + n as f32 * 0.5)) * (1.0 - 0.5 * p.membrane_damping);
            let r = decay_coeff(t, sr).clamp(0.0, 0.999_99);
            mode.a1 = 2.0 * r * w.cos();
            mode.a2 = r * r;
            mode.amp = strike_amp(n, p.strike) * 0.34;
        }

        for (n, mode) in pad.plate.iter_mut().enumerate() {
            let freq = (f0 * PLATE_RATIOS[n] * 2.0).clamp(20.0, sr * 0.45);
            let w = TAU * freq / sr;
            let t = (p.decay / (1.0 + n as f32 * 0.8)) * (1.0 - 0.7 * p.plate_damping);
            let r = decay_coeff(t, sr).clamp(0.0, 0.999_99);
            mode.a1 = 2.0 * r * w.cos();
            mode.a2 = r * r;
            mode.amp = strike_amp(n, p.strike) * 0.22 * p.plate_mix;
        }
    }

    /// Fires a pad. `velocity` is `0.0..=1.0`.
    fn trigger(&mut self, pad: usize, velocity: f32) {
        if pad >= PADS {
            return;
        }
        let p = self.params[pad];
        let (pl, pr) = pan_gains(p.pan);
        let pad_state = &mut self.pads[pad];
        for mode in pad_state.membrane.iter_mut() {
            mode.y1 = mode.amp * velocity;
            mode.y2 = 0.0;
        }
        for mode in pad_state.plate.iter_mut() {
            mode.y1 = mode.amp * velocity;
            mode.y2 = 0.0;
        }
        pad_state.noise_env = p.noise * velocity * 0.6;
        pad_state.noise_coeff = decay_coeff(0.03, self.sample_rate.max(1000.0));
        pad_state.hold = (p.decay * 8.0 + 0.05) * self.sample_rate.max(1000.0);
        pad_state.active = true;
        pad_state.gl = pl * p.level;
        pad_state.gr = pr * p.level;
    }

    /// Fires the pad mapped to `note` (`36..=43`).
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if note < FIRST_NOTE {
            return;
        }
        let pad = (note - FIRST_NOTE) as usize;
        if pad >= PADS {
            return;
        }
        self.trigger(pad, velocity as f32 / 127.0);
    }

    /// Percussion ignores note-off; the pad rings out on its own.
    pub fn note_off(&mut self, _note: u8) {}

    /// Stops every ringing pad immediately.
    pub fn all_notes_off(&mut self) {
        for pad in self.pads.iter_mut() {
            *pad = Pad::default();
        }
    }

    /// Current level of one pad's ring, for meters.
    pub fn pad_level(&self, pad: usize) -> f32 {
        self.pads.get(pad).map_or(0.0, |p| p.membrane[0].y1.abs())
    }
}

/// Decodes a packed trigger value into `(note, velocity)`.
fn decode_trigger(value: f32) -> (u8, u8) {
    let v = if value.is_finite() { value } else { 0.0 };
    let note = v.floor().clamp(0.0, 127.0) as u8;
    let vel = ((v - v.floor()) * 1000.0).round().clamp(0.0, 127.0) as u8;
    (note, vel)
}

impl Processor for DrumaxxProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        for pad in 0..PADS {
            self.recompute_pad(pad);
        }
        self.all_notes_off();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        for i in 0..frames {
            let mut l = 0.0f32;
            let mut r = 0.0f32;
            for pad in self.pads.iter_mut() {
                if !pad.active {
                    continue;
                }
                let mut m = 0.0f32;
                for mode in pad.membrane.iter_mut() {
                    let y = mode.a1 * mode.y1 - mode.a2 * mode.y2;
                    mode.y2 = mode.y1;
                    mode.y1 = y;
                    m += y;
                }
                let mut p = 0.0f32;
                for mode in pad.plate.iter_mut() {
                    let y = mode.a1 * mode.y1 - mode.a2 * mode.y2;
                    mode.y2 = mode.y1;
                    mode.y1 = y;
                    p += y;
                }
                let n = if pad.noise_env > 1.0e-6 {
                    let v = self.rng.bipolar() * pad.noise_env;
                    pad.noise_env *= pad.noise_coeff;
                    v
                } else {
                    0.0
                };
                let s = m + p + n;
                l += s * pad.gl;
                r += s * pad.gr;
                pad.hold -= 1.0;
                if pad.hold <= 0.0 {
                    pad.active = false;
                }
            }
            buffer.left[i] = soft_clip(l);
            buffer.right[i] = soft_clip(r);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id < (PADS * PAD_PARAMS) as u32 {
            let pad = (id as usize) / PAD_PARAMS;
            let field = (id as usize) % PAD_PARAMS;
            let p = &mut self.params[pad];
            match field {
                P_TENSION => p.tension = value,
                P_MEMBRANE_DAMPING => p.membrane_damping = value,
                P_PLATE_MIX => p.plate_mix = value,
                P_PLATE_DAMPING => p.plate_damping = value,
                P_STRIKE => p.strike = value,
                P_NOISE => p.noise = value,
                P_PITCH => p.pitch = value,
                P_DECAY => p.decay = value,
                P_PAN => p.pan = value,
                P_LEVEL => p.level = value,
                _ => {}
            }
            self.recompute_pad(pad);
            return;
        }
        match id {
            PARAM_TRIGGER => {
                let (note, vel) = decode_trigger(value);
                if vel > 0 {
                    self.note_on(note, vel);
                }
            }
            PARAM_ALL_OFF => self.all_notes_off(),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if id < (PADS * PAD_PARAMS) as u32 {
            let pad = (id as usize) / PAD_PARAMS;
            let field = (id as usize) % PAD_PARAMS;
            let p = &self.params[pad];
            return match field {
                P_TENSION => p.tension,
                P_MEMBRANE_DAMPING => p.membrane_damping,
                P_PLATE_MIX => p.plate_mix,
                P_PLATE_DAMPING => p.plate_damping,
                P_STRIKE => p.strike,
                P_NOISE => p.noise,
                P_PITCH => p.pitch,
                P_DECAY => p.decay,
                P_PAN => p.pan,
                P_LEVEL => p.level,
                _ => 0.0,
            };
        }
        0.0
    }

    fn reset(&mut self) {
        self.all_notes_off();
    }

    fn tail_seconds(&self) -> f32 {
        4.0
    }

    fn save_state(&self) -> Vec<u8> {
        let mut flat = [0.0f32; PADS * PAD_PARAMS];
        for pad in 0..PADS {
            let base = pad * PAD_PARAMS;
            flat[base + P_TENSION] = self.params[pad].tension;
            flat[base + P_MEMBRANE_DAMPING] = self.params[pad].membrane_damping;
            flat[base + P_PLATE_MIX] = self.params[pad].plate_mix;
            flat[base + P_PLATE_DAMPING] = self.params[pad].plate_damping;
            flat[base + P_STRIKE] = self.params[pad].strike;
            flat[base + P_NOISE] = self.params[pad].noise;
            flat[base + P_PITCH] = self.params[pad].pitch;
            flat[base + P_DECAY] = self.params[pad].decay;
            flat[base + P_PAN] = self.params[pad].pan;
            flat[base + P_LEVEL] = self.params[pad].level;
        }
        encode_params(&flat)
    }

    fn load_state(&mut self, data: &[u8]) {
        let mut flat = [0.0f32; PADS * PAD_PARAMS];
        if !decode_params(data, &mut flat) {
            return;
        }
        for pad in 0..PADS {
            let base = pad * PAD_PARAMS;
            self.params[pad] = PadParams {
                tension: flat[base + P_TENSION],
                membrane_damping: flat[base + P_MEMBRANE_DAMPING],
                plate_mix: flat[base + P_PLATE_MIX],
                plate_damping: flat[base + P_PLATE_DAMPING],
                strike: flat[base + P_STRIKE],
                noise: flat[base + P_NOISE],
                pitch: flat[base + P_PITCH],
                decay: flat[base + P_DECAY],
                pan: flat[base + P_PAN],
                level: flat[base + P_LEVEL],
            };
            self.recompute_pad(pad);
        }
    }
}

/// Descriptor for `studio.ferrous.drumaxx`.
pub struct Drumaxx {
    info: PluginInfo,
}

impl Default for Drumaxx {
    fn default() -> Self {
        Self::new()
    }
}

impl Drumaxx {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.drumaxx"),
                name: String::from("Physical Drums"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Drum"),
                description: String::from(
                    "Eight-pad percussion built from tuned membrane and plate modal banks.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// Builds a concrete instance, exposing the inherent note methods.
    pub fn create_instance(&self) -> DrumaxxProcessor {
        DrumaxxProcessor::new()
    }
}

impl Plugin for Drumaxx {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(self.create_instance())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::render;

    fn prepared() -> DrumaxxProcessor {
        let mut p = DrumaxxProcessor::new();
        p.prepare(48_000.0, 4096);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let d = Drumaxx::new();
        assert_eq!(d.info().params.len(), PADS * PAD_PARAMS + 2);
        assert_eq!(d.info().category, "Drum");
        assert_eq!(d.info().kind, PluginKind::Instrument);
        let ids: Vec<u32> = d.info().params.iter().map(|p| p.id).collect();
        let mut sorted = ids.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(ids.len(), sorted.len());
        assert!(d.info().param(PARAM_TRIGGER).is_some());
        assert!(d.info().param(PARAM_ALL_OFF).is_some());
    }

    #[test]
    fn pad_maps_to_note() {
        let mut p = prepared();
        p.note_on(FIRST_NOTE, 100);
        assert!(p.pads[0].active);
        assert!(!p.pads[1].active);
        p.note_on(FIRST_NOTE + 3, 90);
        assert!(p.pads[3].active);
    }

    #[test]
    fn rings_after_note_on() {
        let mut p = prepared();
        p.note_on(FIRST_NOTE, 120);
        let (l, r) = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak > 0.02, "peak {peak}");
    }

    #[test]
    fn silent_when_idle() {
        let mut p = prepared();
        let (l, r) = render(&mut p, 48_000.0, 4_800, 120.0, 0.0, false);
        assert!(l.iter().all(|v| *v == 0.0));
        assert!(r.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn finite_and_bounded() {
        let mut p = prepared();
        for pad in 0..PADS {
            p.note_on(FIRST_NOTE + pad as u8, 127);
        }
        let (l, r) = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        for v in l.iter().chain(r.iter()) {
            assert!(v.is_finite(), "not finite");
            assert!(v.abs() <= 4.0, "out of range {v}");
        }
    }

    #[test]
    fn every_param_extreme_is_finite() {
        let d = Drumaxx::new();
        let mut p = prepared();
        p.note_on(FIRST_NOTE, 100);
        for info in d.info().params.iter() {
            for v in [info.min, info.max] {
                p.set_param(info.id, v);
                let (l, r) = render(&mut p, 48_000.0, 512, 120.0, 0.0, true);
                assert!(l.iter().chain(r.iter()).all(|x| x.is_finite()));
                assert_eq!(p.get_param(info.id), p.get_param(info.id));
            }
        }
    }

    #[test]
    fn trigger_param_fires_a_pad() {
        let mut p = prepared();
        p.set_param(PARAM_TRIGGER, 36.1);
        assert!(p.pads[0].active);
        p.set_param(PARAM_ALL_OFF, 1.0);
        assert!(!p.pads[0].active);
        let (l, _) = render(&mut p, 48_000.0, 256, 120.0, 0.0, true);
        assert!(l.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn state_roundtrip() {
        let mut a = prepared();
        a.set_param(3, 0.9);
        a.set_param(47, 1200.0);
        let bytes = a.save_state();
        let mut b = prepared();
        b.load_state(&bytes);
        assert_eq!(b.get_param(3), 0.9);
        assert_eq!(b.get_param(47), 1200.0);
    }
}
