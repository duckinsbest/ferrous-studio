//! `studio.ferrous.pitchhiker` — real-time pitch correction and voice stacker.
//!
//! A control-rate autocorrelation detector watches the input every 64 samples
//! and reports a frequency plus a confidence. That frequency is snapped to the
//! nearest degree of a selectable scale, and the resulting ratio drives a bank
//! of two-head windowed delay-line shifters — one for the corrected voice and
//! up to four more for harmonies.
//!
//! The whole thing is allocation-free in `process`: five shifters, two formant
//! biquads and one analysis window are sized in `prepare` and reused forever.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::dsp::{
    hz_to_midi, midi_to_hz, semis_to_ratio, Biquad, PitchDetector, Rng, Shifter, Xfade,
};

/// Control block length for pitch detection.
pub const CONTROL_BLOCK: usize = 64;
/// Maximum simultaneous voices (corrected + four harmonies).
pub const MAX_VOICES: usize = 5;

/// Parameter ids.
pub mod ids {
    /// Correction speed, `0..1`.
    pub const SPEED: u32 = 0;
    /// Correction strength, `0..1`.
    pub const STRENGTH: u32 = 1;
    /// Scale root, `0..11` (C..B).
    pub const ROOT: u32 = 2;
    /// Scale type selector.
    pub const SCALE: u32 = 3;
    /// Voice mode selector.
    pub const MODE: u32 = 4;
    /// Number of harmony voices, `0..4`.
    pub const HARMONY: u32 = 5;
    /// Formant tilt, `-12..+12`.
    pub const FORMANT: u32 = 6;
    /// Vibrato rate in Hz.
    pub const VIB_RATE: u32 = 7;
    /// Vibrato depth in semitones.
    pub const VIB_DEPTH: u32 = 8;
    /// Static detune in cents.
    pub const DETUNE: u32 = 9;
    /// Arpeggiator switch.
    pub const ARP_ON: u32 = 10;
    /// Arpeggiator shape.
    pub const ARP_SHAPE: u32 = 11;
    /// Arpeggiator rate division.
    pub const ARP_RATE: u32 = 12;
    /// Dry/wet.
    pub const MIX: u32 = 13;
    /// Output trim in dB.
    pub const OUTPUT: u32 = 14;
    /// Custom scale as a 12-bit pitch-class mask.
    pub const CUSTOM_MASK: u32 = 15;
}

/// Voice mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VoiceMode {
    /// One corrected voice.
    Mono,
    /// Corrected voice frozen on the first confident pitch it hears.
    Hold,
    /// Dry signal summed with the corrected voice.
    Parallel,
    /// Corrected voice plus harmonies at +3, +4, +7, +12.
    RotateUp,
    /// Corrected voice plus harmonies at -3, -4, -7, -12.
    RotateDown,
}

impl VoiceMode {
    /// Maps a stepped parameter value to a mode.
    pub fn from_index(index: u32) -> Self {
        match index {
            1 => VoiceMode::Hold,
            2 => VoiceMode::Parallel,
            3 => VoiceMode::RotateUp,
            4 => VoiceMode::RotateDown,
            _ => VoiceMode::Mono,
        }
    }

    /// True when the mode stacks harmony voices.
    pub fn is_rotating(self) -> bool {
        matches!(self, VoiceMode::RotateUp | VoiceMode::RotateDown)
    }
}

/// Scale table entry: a 12-bit mask of allowed pitch classes.
pub const SCALE_CHROMATIC: u32 = 0xFFF;
/// Major (Ionian).
pub const SCALE_MAJOR: u32 = 0xAB5;
/// Natural minor (Aeolian).
pub const SCALE_MINOR: u32 = 0x5AD;
/// Harmonic minor.
pub const SCALE_HARMONIC_MINOR: u32 = 0x9AD;
/// Major pentatonic.
pub const SCALE_PENTATONIC: u32 = 0x295;
/// Blues (minor pentatonic plus the flat fifth).
pub const SCALE_BLUES: u32 = 0x4E9;
/// Dorian.
pub const SCALE_DORIAN: u32 = 0x6AD;

/// Mask for a scale selector value; `custom` is used for the custom slot.
pub fn scale_mask(index: u32, custom: u32) -> u32 {
    let m = match index {
        1 => SCALE_MAJOR,
        2 => SCALE_MINOR,
        3 => SCALE_HARMONIC_MINOR,
        4 => SCALE_PENTATONIC,
        5 => SCALE_BLUES,
        6 => SCALE_DORIAN,
        7 => custom & 0xFFF,
        _ => SCALE_CHROMATIC,
    };
    if m == 0 {
        SCALE_CHROMATIC
    } else {
        m
    }
}

/// Snaps a frequency to the nearest allowed degree of a scale.
///
/// `root` is the pitch class of the tonic (`0` = C), `mask` the allowed classes.
pub fn snap_to_scale(hz: f32, root: u32, mask: u32) -> f32 {
    if !(hz.is_finite() && hz > 0.0) {
        return hz;
    }
    let mask = if mask & 0xFFF == 0 {
        SCALE_CHROMATIC
    } else {
        mask
    };
    let m = hz_to_midi(hz);
    let base = m.round() as i32;
    let mut best = base;
    let mut best_dist = f32::MAX;
    for offset in -6i32..=6 {
        let note = base + offset;
        let pc = (note - root as i32).rem_euclid(12) as u32;
        if mask & (1 << pc) != 0 {
            let d = (note as f32 - m).abs();
            if d < best_dist {
                best_dist = d;
                best = note;
            }
        }
    }
    midi_to_hz(best as f32)
}

/// Builds the parameter table.
fn params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: ids::SPEED,
            name: String::from("Correction Speed"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::STRENGTH,
            name: String::from("Strength"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::ROOT,
            name: String::from("Scale Root"),
            unit: String::new(),
            min: 0.0,
            max: 11.0,
            default: 9.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 12,
        },
        ParamInfo {
            id: ids::SCALE,
            name: String::from("Scale"),
            unit: String::new(),
            min: 0.0,
            max: 7.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 8,
        },
        ParamInfo {
            id: ids::MODE,
            name: String::from("Voice Mode"),
            unit: String::new(),
            min: 0.0,
            max: 4.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 5,
        },
        ParamInfo {
            id: ids::HARMONY,
            name: String::from("Harmony Count"),
            unit: String::new(),
            min: 0.0,
            max: 4.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 5,
        },
        ParamInfo {
            id: ids::FORMANT,
            name: String::from("Formant Shift"),
            unit: String::from("st"),
            min: -12.0,
            max: 12.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::VIB_RATE,
            name: String::from("Vibrato Rate"),
            unit: String::from("Hz"),
            min: 0.0,
            max: 12.0,
            default: 5.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::VIB_DEPTH,
            name: String::from("Vibrato Depth"),
            unit: String::from("st"),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::DETUNE,
            name: String::from("Detune"),
            unit: String::from("ct"),
            min: -50.0,
            max: 50.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::ARP_ON,
            name: String::from("Arpeggiator"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo {
            id: ids::ARP_SHAPE,
            name: String::from("Arp Shape"),
            unit: String::new(),
            min: 0.0,
            max: 3.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 4,
        },
        ParamInfo {
            id: ids::ARP_RATE,
            name: String::from("Arp Rate"),
            unit: String::new(),
            min: 0.0,
            max: 5.0,
            default: 3.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 6,
        },
        ParamInfo {
            id: ids::MIX,
            name: String::from("Mix"),
            unit: String::from("%"),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::OUTPUT,
            name: String::from("Output"),
            unit: String::from("dB"),
            min: -24.0,
            max: 24.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
            steps: 0,
        },
        ParamInfo {
            id: ids::CUSTOM_MASK,
            name: String::from("Custom Scale"),
            unit: String::new(),
            min: 0.0,
            max: 4095.0,
            default: 4095.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 4096,
        },
    ]
}

/// Descriptor for `studio.ferrous.pitchhiker`.
#[derive(Debug, Clone)]
pub struct PitchHikerPlugin {
    info: PluginInfo,
}

impl PitchHikerPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.pitchhiker"),
                name: String::from("PitchHiker"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Vocal"),
                description: String::from(
                    "Scale-aware pitch correction with hold, parallel and rotating harmony voices.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for PitchHikerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for PitchHikerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(PitchHikerProcessor::new())
    }
}

/// Live instance of `studio.ferrous.pitchhiker`.
pub struct PitchHikerProcessor {
    sample_rate: f32,
    speed: f32,
    strength: f32,
    root: u32,
    scale: u32,
    mode: u32,
    harmony: u32,
    formant: f32,
    vib_rate: f32,
    vib_depth: f32,
    detune: f32,
    arp_on: bool,
    arp_shape: u32,
    arp_rate: u32,
    mix: f32,
    output_db: f32,
    custom_mask: u32,

    detector: PitchDetector,
    shifters: [Shifter; MAX_VOICES],
    formant_l: Biquad,
    formant_r: Biquad,

    control_count: usize,
    ratio: f32,
    held_hz: f32,
    hold_locked: bool,
    last_hz: f32,
    confidence: f32,
    vib_phase: f32,
    arp_index: usize,
    arp_acc: f32,
    rotation: usize,
    rot_acc: f32,
    rng: Rng,
    semis: [f32; MAX_VOICES],
    voices: usize,
    mix_smooth: SmoothedParam,
    out_smooth: SmoothedParam,
    window: usize,
}

impl PitchHikerProcessor {
    /// Builds a processor with default parameters; call `prepare` next.
    pub fn new() -> Self {
        let mut shifters = [
            Shifter::new(),
            Shifter::new(),
            Shifter::new(),
            Shifter::new(),
            Shifter::new(),
        ];
        for s in shifters.iter_mut() {
            s.set_shape(Xfade::SinSquared);
        }
        Self {
            sample_rate: 48_000.0,
            speed: 0.5,
            strength: 1.0,
            root: 9,
            scale: 0,
            mode: 0,
            harmony: 1,
            formant: 0.0,
            vib_rate: 5.5,
            vib_depth: 0.0,
            detune: 0.0,
            arp_on: false,
            arp_shape: 0,
            arp_rate: 3,
            mix: 1.0,
            output_db: 0.0,
            custom_mask: 4095,

            detector: PitchDetector::new(),
            shifters,
            formant_l: Biquad::new(),
            formant_r: Biquad::new(),

            control_count: 0,
            ratio: 1.0,
            held_hz: 0.0,
            hold_locked: false,
            last_hz: 0.0,
            confidence: 0.0,
            vib_phase: 0.0,
            arp_index: 0,
            arp_acc: 0.0,
            rotation: 0,
            rot_acc: 0.0,
            rng: Rng::new(0x51ED_2C4B),
            semis: [0.0; MAX_VOICES],
            voices: 1,
            mix_smooth: SmoothedParam::new(1.0, 48_000.0, 20.0),
            out_smooth: SmoothedParam::new(1.0, 48_000.0, 20.0),
            window: 1024,
        }
    }

    /// Most recent confident pitch estimate, `0.0` when nothing is tracked.
    pub fn detected_pitch_hz(&self) -> f32 {
        self.last_hz
    }

    /// Detector confidence, `0.0..1.0`.
    pub fn confidence(&self) -> f32 {
        self.confidence
    }

    /// Current correction ratio applied to the lead voice.
    pub fn correction_ratio(&self) -> f32 {
        self.ratio
    }

    fn mask(&self) -> u32 {
        scale_mask(self.scale, self.custom_mask)
    }

    fn update_formant(&mut self) {
        if self.formant.abs() < 0.01 {
            self.formant_l.set_bypass();
            self.formant_r.set_bypass();
            return;
        }
        let fc = 900.0 * semis_to_ratio(self.formant);
        let gain = 6.0 * (self.formant / 12.0);
        self.formant_l.peaking(self.sample_rate, fc, 1.1, gain);
        self.formant_r.peaking(self.sample_rate, fc, 1.1, gain);
    }

    fn arp_step_samples(&self, bpm: f32) -> f32 {
        let beats = match self.arp_rate {
            0 => 4.0,
            1 => 2.0,
            2 => 1.0,
            3 => 0.5,
            4 => 0.25,
            _ => 0.125,
        };
        let bpm = if bpm.is_finite() && bpm > 1.0 {
            bpm
        } else {
            120.0
        };
        beats * 60.0 / bpm * self.sample_rate
    }

    fn arp_offset(&mut self) -> f32 {
        let table: [f32; 4] = [3.0, 4.0, 7.0, 12.0];
        match self.arp_shape {
            0 => table[self.arp_index % 4],
            1 => table[3 - (self.arp_index % 4)],
            2 => {
                const CYCLE: [f32; 6] = [3.0, 4.0, 7.0, 12.0, 7.0, 4.0];
                CYCLE[self.arp_index % 6]
            }
            _ => table[self.rng.below(4)],
        }
    }

    fn build_voices(&mut self) {
        let rotating = VoiceMode::from_index(self.mode).is_rotating();
        let count = if rotating {
            (self.harmony as usize + 1).min(MAX_VOICES)
        } else {
            1
        };
        self.voices = count;
        self.semis = [0.0; MAX_VOICES];

        if !rotating {
            return;
        }

        let dir = if VoiceMode::from_index(self.mode) == VoiceMode::RotateDown {
            -1.0
        } else {
            1.0
        };

        for voice in 1..count {
            let semis = if self.arp_on {
                self.arp_offset()
            } else {
                let table = [3.0f32, 4.0, 7.0, 12.0];
                table[(self.rotation + voice - 1) % 4]
            };
            self.semis[voice] = dir * semis;
        }
    }

    fn control(&mut self, ctx: &ProcessContext) {
        let hz = self.detector.analyze(self.sample_rate);
        self.confidence = self.detector.confidence;
        if hz > 0.0 && self.confidence > 0.2 {
            self.last_hz = hz;
        }

        let mode = VoiceMode::from_index(self.mode);
        let mask = self.mask();

        let target_hz = match mode {
            VoiceMode::Hold => {
                if !self.hold_locked && self.last_hz > 0.0 {
                    self.held_hz = snap_to_scale(self.last_hz, self.root, mask);
                    self.hold_locked = true;
                }
                self.held_hz
            }
            _ => {
                self.hold_locked = false;
                if self.last_hz > 0.0 {
                    snap_to_scale(self.last_hz, self.root, mask)
                } else {
                    0.0
                }
            }
        };

        if target_hz > 0.0 && self.last_hz > 0.0 {
            let raw = (target_hz / self.last_hz).clamp(0.5, 2.0);
            let strength = self.strength.clamp(0.0, 1.0);
            let wanted = 1.0 + strength * (raw - 1.0);
            let speed = self.speed.clamp(0.0, 1.0);
            let coeff = 0.02 + 0.98 * speed;
            self.ratio += (wanted - self.ratio) * coeff;
        } else {
            // No pitch: relax toward unity so the shifter does not sit on a stale ratio.
            self.ratio += (1.0 - self.ratio) * 0.05;
        }

        // Arpeggiator / rotation clock.
        let step = self.arp_step_samples(ctx.bpm);
        if self.arp_on {
            self.arp_acc += CONTROL_BLOCK as f32;
            if self.arp_acc >= step.max(1.0) {
                self.arp_acc = 0.0;
                self.arp_index = self.arp_index.wrapping_add(1);
            }
        }
        self.rot_acc += CONTROL_BLOCK as f32;
        if self.rot_acc >= step.max(1.0) {
            self.rot_acc = 0.0;
            self.rotation = (self.rotation + 1) % 4;
        }

        self.build_voices();
        self.update_formant();
    }
}

impl Default for PitchHikerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for PitchHikerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.window = ((self.sample_rate * 0.0213) as usize).clamp(256, 4096);
        for s in self.shifters.iter_mut() {
            s.resize(self.window, self.sample_rate);
            s.set_shape(Xfade::SinSquared);
        }
        self.detector.resize(self.sample_rate);
        self.formant_l.reset();
        self.formant_r.reset();
        self.control_count = 0;
        self.ratio = 1.0;
        self.held_hz = 0.0;
        self.hold_locked = false;
        self.last_hz = 0.0;
        self.confidence = 0.0;
        self.vib_phase = 0.0;
        self.arp_index = 0;
        self.arp_acc = 0.0;
        self.rotation = 0;
        self.rot_acc = 0.0;
        self.semis = [0.0; MAX_VOICES];
        self.voices = 1;
        self.mix_smooth = SmoothedParam::new(self.mix, self.sample_rate, 20.0);
        self.out_smooth =
            SmoothedParam::new(10f32.powf(self.output_db / 20.0), self.sample_rate, 20.0);
        self.update_formant();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        let vib_inc = (self.vib_rate / self.sample_rate).clamp(0.0, 0.5);
        let detune = semis_to_ratio(self.detune / 100.0);
        let depth = self.vib_depth.clamp(0.0, 1.0);

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];
            let mono = 0.5 * (dry_l + dry_r);

            self.detector.push(mono);
            if self.control_count == 0 {
                self.control(ctx);
            }
            self.control_count += 1;
            if self.control_count >= CONTROL_BLOCK {
                self.control_count = 0;
            }

            self.vib_phase += vib_inc;
            if self.vib_phase >= 1.0 {
                self.vib_phase -= 1.0;
            }
            let vib = if depth > 0.0 {
                let lfo = (std::f32::consts::TAU * self.vib_phase).sin();
                semis_to_ratio(depth * lfo)
            } else {
                1.0
            };

            let base = self.ratio * detune * vib;
            let mode = VoiceMode::from_index(self.mode);
            let scale = 1.0 / (self.voices as f32).sqrt();

            let mut wet = 0.0f32;
            match mode {
                VoiceMode::Parallel => {
                    let corrected = self.shifters[0].tick(mono, base);
                    wet = 0.5 * (mono + corrected);
                }
                _ => {
                    for v in 0..self.voices {
                        let ratio = base * semis_to_ratio(self.semis[v]);
                        wet += self.shifters[v].tick(mono, ratio);
                    }
                    wet *= scale;
                }
            }

            wet = self.formant_l.tick(wet);

            let m = self.mix_smooth.next();
            let g = self.out_smooth.next();
            let out = ((dry_l * (1.0 - m)) + wet * m) * g;
            let out_r = ((dry_r * (1.0 - m)) + wet * m) * g;

            buffer.left[i] = clamp_out(out);
            buffer.right[i] = clamp_out(out_r);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            ids::SPEED => self.speed = v.clamp(0.0, 1.0),
            ids::STRENGTH => self.strength = v.clamp(0.0, 1.0),
            ids::ROOT => self.root = v.clamp(0.0, 11.0) as u32,
            ids::SCALE => self.scale = v.clamp(0.0, 7.0) as u32,
            ids::MODE => {
                self.mode = v.clamp(0.0, 4.0) as u32;
                self.hold_locked = false;
            }
            ids::HARMONY => self.harmony = v.clamp(0.0, 4.0) as u32,
            ids::FORMANT => {
                self.formant = v.clamp(-12.0, 12.0);
                self.update_formant();
            }
            ids::VIB_RATE => self.vib_rate = v.clamp(0.0, 12.0),
            ids::VIB_DEPTH => self.vib_depth = v.clamp(0.0, 1.0),
            ids::DETUNE => self.detune = v.clamp(-50.0, 50.0),
            ids::ARP_ON => self.arp_on = v >= 0.5,
            ids::ARP_SHAPE => self.arp_shape = v.clamp(0.0, 3.0) as u32,
            ids::ARP_RATE => self.arp_rate = v.clamp(0.0, 5.0) as u32,
            ids::MIX => {
                self.mix = v.clamp(0.0, 1.0);
                self.mix_smooth.set_target(self.mix);
            }
            ids::OUTPUT => {
                self.output_db = v.clamp(-24.0, 24.0);
                self.out_smooth
                    .set_target(10f32.powf(self.output_db / 20.0));
            }
            ids::CUSTOM_MASK => self.custom_mask = v.clamp(0.0, 4095.0) as u32,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::SPEED => self.speed,
            ids::STRENGTH => self.strength,
            ids::ROOT => self.root as f32,
            ids::SCALE => self.scale as f32,
            ids::MODE => self.mode as f32,
            ids::HARMONY => self.harmony as f32,
            ids::FORMANT => self.formant,
            ids::VIB_RATE => self.vib_rate,
            ids::VIB_DEPTH => self.vib_depth,
            ids::DETUNE => self.detune,
            ids::ARP_ON => {
                if self.arp_on {
                    1.0
                } else {
                    0.0
                }
            }
            ids::ARP_SHAPE => self.arp_shape as f32,
            ids::ARP_RATE => self.arp_rate as f32,
            ids::MIX => self.mix,
            ids::OUTPUT => self.output_db,
            ids::CUSTOM_MASK => self.custom_mask as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for s in self.shifters.iter_mut() {
            s.reset();
        }
        self.detector.reset();
        self.formant_l.reset();
        self.formant_r.reset();
        self.control_count = 0;
        self.ratio = 1.0;
        self.held_hz = 0.0;
        self.hold_locked = false;
        self.last_hz = 0.0;
        self.confidence = 0.0;
        self.vib_phase = 0.0;
        self.arp_index = 0;
        self.arp_acc = 0.0;
        self.rotation = 0;
        self.rot_acc = 0.0;
        self.voices = 1;
        self.semis = [0.0; MAX_VOICES];
    }

    fn latency_samples(&self) -> usize {
        self.window
    }

    fn tail_seconds(&self) -> f32 {
        0.1
    }

    fn save_state(&self) -> Vec<u8> {
        let values = [
            self.speed,
            self.strength,
            self.root as f32,
            self.scale as f32,
            self.mode as f32,
            self.harmony as f32,
            self.formant,
            self.vib_rate,
            self.vib_depth,
            self.detune,
            if self.arp_on { 1.0 } else { 0.0 },
            self.arp_shape as f32,
            self.arp_rate as f32,
            self.mix,
            self.output_db,
            self.custom_mask as f32,
        ];
        let mut out = Vec::with_capacity(values.len() * 4);
        for v in values {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        if data.len() < 16 * 4 {
            return;
        }
        for (i, chunk) in data.chunks_exact(4).take(16).enumerate() {
            let v = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
            self.set_param(i as u32, v);
        }
    }
}

#[inline]
fn clamp_out(v: f32) -> f32 {
    if v.is_finite() {
        v.clamp(-4.0, 4.0)
    } else {
        0.0
    }
}

/* ────────────────────────────── tests ──────────────────────────────── */

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    fn ctx(frames: usize, sr: f32) -> ProcessContext {
        ProcessContext {
            sample_rate: sr,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn goertzel(samples: &[f32], sr: f32, freq: f32) -> f32 {
        let w = 2.0 * PI * freq / sr;
        let c = 2.0 * w.cos();
        let (mut s1, mut s2) = (0.0f32, 0.0f32);
        for &x in samples {
            let s0 = x + c * s1 - s2;
            s2 = s1;
            s1 = s0;
        }
        (s1 * s1 + s2 * s2 - c * s1 * s2).max(0.0).sqrt() / samples.len() as f32
    }

    fn dominant(samples: &[f32], sr: f32, lo: f32, hi: f32, step: f32) -> f32 {
        let mut best = lo;
        let mut best_mag = -1.0f32;
        let mut f = lo;
        while f <= hi {
            let m = goertzel(samples, sr, f);
            if m > best_mag {
                best_mag = m;
                best = f;
            }
            f += step;
        }
        best
    }

    fn render(proc: &mut PitchHikerProcessor, hz: f32, sr: f32, frames: usize) -> Vec<f32> {
        render_glide(proc, hz, hz, sr, frames)
    }

    fn render_glide(
        proc: &mut PitchHikerProcessor,
        f0: f32,
        f1: f32,
        sr: f32,
        frames: usize,
    ) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames);
        let mut l = vec![0.0f32; 256];
        let mut r = vec![0.0f32; 256];
        let mut phase = 0.0f32;
        let mut n = 0usize;
        while n < frames {
            let block = 256.min(frames - n);
            for i in 0..block {
                let t = (n + i) as f32 / frames as f32;
                let hz = f0 + (f1 - f0) * t;
                phase += 2.0 * PI * hz / sr;
                if phase > 2.0 * PI {
                    phase -= 2.0 * PI;
                }
                let v = 0.5 * phase.sin();
                l[i] = v;
                r[i] = v;
            }
            let buf = AudioBuffer {
                left: &mut l[..block],
                right: &mut r[..block],
            };
            proc.process(buf, &ctx(block, sr));
            out.extend_from_slice(&l[..block]);
            n += block;
        }
        out
    }

    #[test]
    fn corrects_445_to_440() {
        let mut p = PitchHikerProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::SPEED, 1.0);
        p.set_param(ids::STRENGTH, 1.0);
        p.set_param(ids::SCALE, 0.0);
        p.set_param(ids::ROOT, 9.0);
        p.set_param(ids::MODE, 0.0);
        p.set_param(ids::MIX, 1.0);
        p.set_param(ids::OUTPUT, 0.0);
        p.set_param(ids::VIB_DEPTH, 0.0);
        p.set_param(ids::DETUNE, 0.0);
        let out = render(&mut p, 445.0, 48_000.0, 72_000);
        let tail = &out[24_000..];
        let f = dominant(tail, 48_000.0, 400.0, 480.0, 0.5);
        assert!((f - 440.0).abs() <= 3.0, "dominant {f} Hz");
        assert!((p.detected_pitch_hz() - 445.0).abs() < 4.0);
    }

    #[test]
    fn hold_freezes_output_pitch() {
        let mut p = PitchHikerProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::MODE, 1.0);
        p.set_param(ids::SPEED, 1.0);
        p.set_param(ids::STRENGTH, 1.0);
        p.set_param(ids::MIX, 1.0);
        // Feed 220 Hz first so the hold latches A3.
        let _ = render(&mut p, 220.0, 48_000.0, 24_000);
        let held = p.detected_pitch_hz();
        assert!((held - 220.0).abs() < 4.0, "held {held}");
        // Now glide up: the output must stay near the held pitch.
        let out = render(&mut p, 247.0, 48_000.0, 48_000);
        let f = dominant(&out[24_000..], 48_000.0, 200.0, 260.0, 0.5);
        assert!((f - 220.0).abs() < 8.0, "hold drifted to {f}");
    }

    #[test]
    fn voice_modes_differ() {
        let sr = 48_000.0;
        // Band probes: below the fundamental, the fundamental region, and the
        // three harmony regions a +3/+4/+7/+12 stack can land in.
        let bands: [[f32; 3]; 5] = [
            [160.0, 175.0, 190.0],
            [215.0, 230.0, 245.0],
            [260.0, 275.0, 290.0],
            [320.0, 335.0, 350.0],
            [430.0, 445.0, 460.0],
        ];
        let mut spectra = Vec::new();
        for mode in 0..5u32 {
            let mut p = PitchHikerProcessor::new();
            p.prepare(sr, 256);
            p.set_param(ids::MODE, mode as f32);
            p.set_param(ids::HARMONY, 3.0);
            p.set_param(ids::SPEED, 1.0);
            p.set_param(ids::STRENGTH, 1.0);
            p.set_param(ids::MIX, 1.0);
            // Glide A3 -> B3: Hold latches A3, Mono tracks B3.
            let out = render_glide(&mut p, 220.0, 247.0, sr, 48_000);
            let tail = &out[16_000..];
            let spec: Vec<f32> = bands
                .iter()
                .map(|b| b.iter().map(|f| goertzel(tail, sr, *f)).sum())
                .collect();
            spectra.push(spec);
        }

        let mono = &spectra[0];
        let hold = &spectra[1];
        let parallel = &spectra[2];
        let up = &spectra[3];
        let down = &spectra[4];

        // Up-stack carries energy above the fundamental, down-stack below it.
        assert!(up[2] > down[2] * 2.0, "up {} down {}", up[2], down[2]);
        assert!(down[0] > up[0] * 2.0, "down {} up {}", down[0], up[0]);

        // Hold stays on the latched pitch: more low-band energy than Mono.
        assert!(
            hold[0] + hold[1] > mono[0] + mono[1],
            "hold {hold:?} mono {mono:?}"
        );

        // Parallel is dry plus wet, so it differs from Mono in level and shape.
        let diff: f32 = mono
            .iter()
            .zip(parallel.iter())
            .map(|(a, b)| (a - b).abs())
            .sum();
        assert!(diff > 1e-5, "parallel identical to mono");

        // Every pair must differ somewhere.
        for a in 0..spectra.len() {
            for b in (a + 1)..spectra.len() {
                let d: f32 = spectra[a]
                    .iter()
                    .zip(spectra[b].iter())
                    .map(|(x, y)| (x - y).abs())
                    .sum();
                assert!(
                    d > 1e-6,
                    "modes {a} and {b} identical: {:?} {:?}",
                    spectra[a],
                    spectra[b]
                );
            }
        }
    }

    #[test]
    fn registers_and_reports_latency() {
        let p = PitchHikerPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 256);
        assert!(proc.latency_samples() > 0);
    }

    #[test]
    fn no_nan_and_bounded() {
        let mut p = PitchHikerProcessor::new();
        p.prepare(48_000.0, 256);
        p.set_param(ids::MODE, 3.0);
        p.set_param(ids::HARMONY, 4.0);
        p.set_param(ids::ARP_ON, 1.0);
        p.set_param(ids::VIB_DEPTH, 0.7);
        p.set_param(ids::FORMANT, 7.0);
        p.set_param(ids::OUTPUT, 12.0);
        let out = render(&mut p, 330.0, 48_000.0, 48_000);
        for v in &out {
            assert!(v.is_finite(), "non-finite sample");
            assert!(v.abs() <= 4.0, "out of range {v}");
        }
    }

    #[test]
    fn every_param_extreme_is_finite() {
        let p = PitchHikerPlugin::new();
        let info = p.info();
        for param in &info.params {
            for value in [param.min, param.max, param.default] {
                let mut proc = p.create();
                proc.prepare(48_000.0, 256);
                proc.set_param(param.id, value);
                let mut l = vec![0.0f32; 512];
                let mut r = vec![0.0f32; 512];
                for i in 0..512 {
                    let v = (i as f32 * 0.01).sin() * 0.3;
                    l[i] = v;
                    r[i] = v;
                }
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &ctx(512, 48_000.0));
                for v in l.iter().chain(r.iter()) {
                    assert!(
                        v.is_finite(),
                        "param {} value {value} produced {v}",
                        param.id
                    );
                }
            }
        }
    }

    #[test]
    fn scale_snapping() {
        // A4 is in every scale listed.
        assert!((snap_to_scale(445.0, 9, SCALE_CHROMATIC) - 440.0).abs() < 1.0);
        assert!((snap_to_scale(445.0, 9, SCALE_MAJOR) - 440.0).abs() < 1.0);
        // C#4 (277.18) is not in C major; it snaps to C or D.
        let s = snap_to_scale(277.18, 0, SCALE_MAJOR);
        assert!(
            (s - 261.63).abs() < 1.0 || (s - 293.66).abs() < 1.0,
            "got {s}"
        );
        // Empty custom mask falls back to chromatic.
        assert!((snap_to_scale(445.0, 0, 0) - 440.0).abs() < 1.0);
    }

    #[test]
    fn custom_mask_selects_notes() {
        // Only C (pc 0) allowed: everything snaps to the nearest C.
        let only_c = 1u32;
        let s = snap_to_scale(300.0, 0, only_c);
        assert!(
            (s - 261.63).abs() < 1.0 || (s - 523.25).abs() < 1.0,
            "got {s}"
        );
    }
}
