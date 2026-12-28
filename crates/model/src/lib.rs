//! Ferrous Studio — project model.
//!
//! This crate is the shared contract between the DSP, engine and UI crates.
//! Everything here is plain data: serialisable, cloneable, no audio code.

use serde::{Deserialize, Serialize};

pub const MAX_CHANNELS: usize = 128;
pub const MAX_MIXER_TRACKS: usize = 128;
pub const MAX_STEPS: usize = 64;

/* ───────────────────────────── primitives ───────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Waveform {
    Sine,
    Triangle,
    Saw,
    Square,
    Noise,
}

impl Waveform {
    pub const ALL: [Waveform; 5] = [
        Waveform::Sine,
        Waveform::Triangle,
        Waveform::Saw,
        Waveform::Square,
        Waveform::Noise,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Waveform::Sine => "sine",
            Waveform::Triangle => "triangle",
            Waveform::Saw => "saw",
            Waveform::Square => "square",
            Waveform::Noise => "noise",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FilterKind {
    LowPass,
    HighPass,
    BandPass,
    Notch,
}

impl FilterKind {
    pub const ALL: [FilterKind; 4] = [
        FilterKind::LowPass,
        FilterKind::HighPass,
        FilterKind::BandPass,
        FilterKind::Notch,
    ];

    pub fn label(self) -> &'static str {
        match self {
            FilterKind::LowPass => "LP",
            FilterKind::HighPass => "HP",
            FilterKind::BandPass => "BP",
            FilterKind::Notch => "notch",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum EffectKind {
    Reverb,
    Delay,
    Chorus,
    Distortion,
    Compressor,
    Bitcrush,
    Eq3,
}

impl EffectKind {
    pub const ALL: [EffectKind; 7] = [
        EffectKind::Reverb,
        EffectKind::Delay,
        EffectKind::Chorus,
        EffectKind::Distortion,
        EffectKind::Compressor,
        EffectKind::Bitcrush,
        EffectKind::Eq3,
    ];

    pub fn label(self) -> &'static str {
        match self {
            EffectKind::Reverb => "reverb",
            EffectKind::Delay => "delay",
            EffectKind::Chorus => "chorus",
            EffectKind::Distortion => "distortion",
            EffectKind::Compressor => "compressor",
            EffectKind::Bitcrush => "bitcrush",
            EffectKind::Eq3 => "3-band eq",
        }
    }
}

/* ───────────────────────────── envelopes ────────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Envelope {
    /// seconds
    pub attack: f32,
    pub decay: f32,
    /// 0..1
    pub sustain: f32,
    pub release: f32,
    /// 0..1 amount of velocity that scales the envelope
    pub vel_sens: f32,
}

impl Default for Envelope {
    fn default() -> Self {
        Self {
            attack: 0.005,
            decay: 0.12,
            sustain: 0.75,
            release: 0.25,
            vel_sens: 0.6,
        }
    }
}

impl Envelope {
    pub fn pluck() -> Self {
        Self {
            attack: 0.001,
            decay: 0.18,
            sustain: 0.0,
            release: 0.10,
            vel_sens: 0.8,
        }
    }
    pub fn pad() -> Self {
        Self {
            attack: 0.45,
            decay: 0.8,
            sustain: 0.85,
            release: 1.2,
            vel_sens: 0.3,
        }
    }
    pub fn perc() -> Self {
        Self {
            attack: 0.0005,
            decay: 0.09,
            sustain: 0.0,
            release: 0.05,
            vel_sens: 0.9,
        }
    }
}

/* ─────────────────────────────── synth ──────────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct OscSettings {
    pub wave: Waveform,
    /// semitones, -24..24
    pub coarse: i8,
    /// cents, -100..100
    pub fine: f32,
    /// 0..1
    pub level: f32,
    /// 0..1 detune spread for unison
    pub spread: f32,
}

impl Default for OscSettings {
    fn default() -> Self {
        Self {
            wave: Waveform::Saw,
            coarse: 0,
            fine: 0.0,
            level: 1.0,
            spread: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct FilterSettings {
    pub kind: FilterKind,
    /// 0..1 normalised cutoff (maps exponentially to 20 Hz..20 kHz)
    pub cutoff: f32,
    /// 0..1
    pub resonance: f32,
    /// 0..1 how much the filter envelope opens the cutoff
    pub env_amount: f32,
}

impl Default for FilterSettings {
    fn default() -> Self {
        Self {
            kind: FilterKind::LowPass,
            cutoff: 0.8,
            resonance: 0.15,
            env_amount: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SynthSettings {
    pub osc: [OscSettings; 2],
    pub amp_env: Envelope,
    pub filter_env: Envelope,
    pub filter: FilterSettings,
    /// 0..1
    pub glide: f32,
    /// voices
    pub polyphony: u8,
}

impl Default for SynthSettings {
    fn default() -> Self {
        Self {
            osc: [
                OscSettings::default(),
                OscSettings {
                    wave: Waveform::Square,
                    level: 0.0,
                    ..Default::default()
                },
            ],
            amp_env: Envelope::default(),
            filter_env: Envelope::pluck(),
            filter: FilterSettings::default(),
            glide: 0.0,
            polyphony: 16,
        }
    }
}

/* ────────────────────────────── sampler ─────────────────────────────── */

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SamplerSettings {
    pub path: Option<String>,
    /// root note the sample plays back at unity rate
    pub root_note: u8,
    pub amp_env: Envelope,
    /// 0..1
    pub gain: f32,
    /// playback start offset 0..1
    pub start: f32,
    pub end: f32,
    pub reverse: bool,
}

impl Default for SamplerSettings {
    fn default() -> Self {
        Self {
            path: None,
            root_note: 60,
            amp_env: Envelope::perc(),
            gain: 0.9,
            start: 0.0,
            end: 1.0,
            reverse: false,
        }
    }
}

/* ─────────────────────────────── drums ──────────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum DrumKind {
    Kick,
    Snare,
    HatClosed,
    HatOpen,
    Clap,
    Tom,
    Rim,
    Cymbal,
}

impl DrumKind {
    pub const ALL: [DrumKind; 8] = [
        DrumKind::Kick,
        DrumKind::Snare,
        DrumKind::HatClosed,
        DrumKind::HatOpen,
        DrumKind::Clap,
        DrumKind::Tom,
        DrumKind::Rim,
        DrumKind::Cymbal,
    ];

    pub fn label(self) -> &'static str {
        match self {
            DrumKind::Kick => "kick",
            DrumKind::Snare => "snare",
            DrumKind::HatClosed => "hat",
            DrumKind::HatOpen => "open hat",
            DrumKind::Clap => "clap",
            DrumKind::Tom => "tom",
            DrumKind::Rim => "rim",
            DrumKind::Cymbal => "cymbal",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DrumSettings {
    pub kind: DrumKind,
    /// 0..1
    pub tone: f32,
    pub decay: f32,
    pub gain: f32,
}

impl Default for DrumSettings {
    fn default() -> Self {
        Self {
            kind: DrumKind::Kick,
            tone: 0.5,
            decay: 0.5,
            gain: 0.9,
        }
    }
}

/* ────────────────────────────── channel ─────────────────────────────── */

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum ChannelKind {
    Synth(SynthSettings),
    Sampler(SamplerSettings),
    Drum(DrumSettings),
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Channel {
    pub id: u32,
    pub name: String,
    pub kind: ChannelKind,
    pub volume: f32,
    pub pan: f32,
    pub mute: bool,
    pub solo: bool,
    /// index into `MixerState::tracks`
    pub mixer_track: usize,
    pub color: [u8; 3],
}

impl Channel {
    pub fn new(id: u32, name: impl Into<String>, kind: ChannelKind) -> Self {
        Self {
            id,
            name: name.into(),
            kind,
            volume: 0.8,
            pan: 0.0,
            mute: false,
            solo: false,
            mixer_track: 0,
            color: [120, 150, 200],
        }
    }
}

/* ──────────────────────────────── notes ─────────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Note {
    /// MIDI note number 0..127
    pub pitch: u8,
    /// beats from pattern start
    pub start: f32,
    /// beats
    pub length: f32,
    /// 1..127
    pub velocity: u8,
}

impl Note {
    pub fn end(&self) -> f32 {
        self.start + self.length
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Pattern {
    pub id: u32,
    pub name: String,
    /// beats
    pub length: f32,
    pub notes: Vec<Note>,
    /// per-channel step grid: channel id -> [step; MAX_STEPS]
    pub steps: Vec<StepRow>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepRow {
    pub channel_id: u32,
    /// 0 = off, 1..127 = velocity. Always `MAX_STEPS` long.
    pub data: Vec<u8>,
}

impl Pattern {
    pub fn new(id: u32, name: impl Into<String>) -> Self {
        Self {
            id,
            name: name.into(),
            length: 16.0,
            notes: Vec::new(),
            steps: Vec::new(),
        }
    }

    pub fn row_mut(&mut self, channel_id: u32) -> &mut StepRow {
        if let Some(pos) = self.steps.iter().position(|r| r.channel_id == channel_id) {
            return &mut self.steps[pos];
        }
        self.steps.push(StepRow {
            channel_id,
            data: vec![0; MAX_STEPS],
        });
        let last = self.steps.len() - 1;
        &mut self.steps[last]
    }
}

/* ───────────────────────────── arrangement ──────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Clip {
    pub id: u32,
    pub pattern_id: u32,
    /// beats on the timeline
    pub start: f32,
    /// beats
    pub length: f32,
    pub track: usize,
}

/* ────────────────────────────── automation ──────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct AutomationPoint {
    /// beats
    pub time: f32,
    /// 0..1
    pub value: f32,
    /// bezier tension -1..1
    pub tension: f32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AutomationLane {
    pub target: AutomationTarget,
    pub points: Vec<AutomationPoint>,
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AutomationTarget {
    ChannelVolume(u32),
    ChannelPan(u32),
    MixerGain(usize),
    FilterCutoff(u32),
    Tempo,
    EffectParam {
        track: usize,
        slot: usize,
        param: u8,
    },
}

impl AutomationLane {
    /// Linear-interpolated value at a given beat position.
    pub fn value_at(&self, beat: f32) -> Option<f32> {
        if self.points.is_empty() {
            return None;
        }
        let mut pts = self.points.clone();
        pts.sort_by(|a, b| a.time.partial_cmp(&b.time).unwrap());
        if beat <= pts[0].time {
            return Some(pts[0].value);
        }
        let last = *pts.last().unwrap();
        if beat >= last.time {
            return Some(last.value);
        }
        for w in pts.windows(2) {
            let (a, b) = (w[0], w[1]);
            if beat >= a.time && beat <= b.time {
                let span = (b.time - a.time).max(1e-6);
                let t = (beat - a.time) / span;
                // bezier-ish ease controlled by tension
                let e = if a.tension.abs() < 1e-4 {
                    t
                } else {
                    let k = (a.tension + 1.0) * 0.5;
                    let t2 = t * t;
                    let t3 = t2 * t;
                    // cubic bezier with control points pulled by k
                    let p1 = k;
                    let p2 = k;
                    3.0 * (1.0 - t) * (1.0 - t) * t * p1 + 3.0 * (1.0 - t) * t * t * p2 + t3
                };
                return Some(a.value + (b.value - a.value) * e);
            }
        }
        Some(last.value)
    }
}

/* ─────────────────────────────── mixer ──────────────────────────────── */

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Effect {
    pub kind: EffectKind,
    pub enabled: bool,
    /// 0..1 wet/dry
    pub mix: f32,
    /// kind-specific parameters, all 0..1
    pub params: [f32; 4],
}

impl Effect {
    pub fn new(kind: EffectKind) -> Self {
        Self {
            kind,
            enabled: true,
            mix: 0.25,
            params: [0.5; 4],
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixerTrack {
    pub name: String,
    /// 0..1.5 linear
    pub gain: f32,
    pub pan: f32,
    pub mute: bool,
    pub solo: bool,
    /// send levels into the two aux buses
    pub sends: [f32; 2],
    pub effects: Vec<Effect>,
}

impl Default for MixerTrack {
    fn default() -> Self {
        Self {
            name: String::from("track"),
            gain: 0.8,
            pan: 0.0,
            mute: false,
            solo: false,
            sends: [0.0, 0.0],
            effects: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MixerState {
    pub tracks: Vec<MixerTrack>,
    /// aux bus effect chains (reverb / delay sends)
    pub aux: [Vec<Effect>; 2],
    pub master_gain: f32,
    pub master_effects: Vec<Effect>,
}

impl Default for MixerState {
    fn default() -> Self {
        let mut tracks = Vec::with_capacity(16);
        for i in 0..16 {
            tracks.push(MixerTrack {
                name: format!("track {}", i + 1),
                ..Default::default()
            });
        }
        Self {
            tracks,
            aux: [
                vec![Effect::new(EffectKind::Reverb)],
                vec![Effect::new(EffectKind::Delay)],
            ],
            master_gain: 0.85,
            master_effects: vec![Effect::new(EffectKind::Compressor)],
        }
    }
}

/* ──────────────────────────────── song ──────────────────────────────── */

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Song {
    pub name: String,
    /// beats per minute
    pub bpm: f32,
    /// 0..1, delays odd 16ths
    pub swing: f32,
    /// beats
    pub length: f32,
    pub channels: Vec<Channel>,
    pub patterns: Vec<Pattern>,
    pub clips: Vec<Clip>,
    pub mixer: MixerState,
    pub automation: Vec<AutomationLane>,
    pub loop_enabled: bool,
    pub loop_start: f32,
    pub loop_end: f32,
    pub next_id: u32,
}

impl Default for Song {
    fn default() -> Self {
        Self::new_empty()
    }
}

impl Song {
    pub fn new_empty() -> Self {
        Self {
            name: String::from("untitled"),
            bpm: 140.0,
            swing: 0.0,
            length: 64.0,
            channels: Vec::new(),
            patterns: vec![Pattern::new(1, "pattern 1")],
            clips: Vec::new(),
            mixer: MixerState::default(),
            automation: Vec::new(),
            loop_enabled: true,
            loop_start: 0.0,
            loop_end: 16.0,
            next_id: 2,
        }
    }

    pub fn alloc_id(&mut self) -> u32 {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn channel(&self, id: u32) -> Option<&Channel> {
        self.channels.iter().find(|c| c.id == id)
    }

    pub fn channel_mut(&mut self, id: u32) -> Option<&mut Channel> {
        self.channels.iter_mut().find(|c| c.id == id)
    }

    pub fn pattern(&self, id: u32) -> Option<&Pattern> {
        self.patterns.iter().find(|p| p.id == id)
    }

    pub fn pattern_mut(&mut self, id: u32) -> Option<&mut Pattern> {
        self.patterns.iter_mut().find(|p| p.id == id)
    }

    pub fn any_solo(&self) -> bool {
        self.channels.iter().any(|c| c.solo)
    }

    /// Builds a small demo project so the app opens with something audible.
    pub fn demo() -> Self {
        let mut song = Song::new_empty();
        song.name = String::from("demo");

        let mut lead = Channel::new(
            2,
            "lead",
            ChannelKind::Synth(SynthSettings {
                osc: [
                    OscSettings {
                        wave: Waveform::Saw,
                        coarse: 0,
                        fine: 0.0,
                        level: 0.8,
                        spread: 0.25,
                    },
                    OscSettings {
                        wave: Waveform::Square,
                        coarse: -12,
                        fine: 4.0,
                        level: 0.35,
                        spread: 0.1,
                    },
                ],
                amp_env: Envelope::pluck(),
                filter: FilterSettings {
                    cutoff: 0.55,
                    resonance: 0.35,
                    env_amount: 0.6,
                    ..Default::default()
                },
                polyphony: 8,
                ..Default::default()
            }),
        );
        lead.mixer_track = 0;
        lead.color = [110, 170, 240];

        let mut bass = Channel::new(
            3,
            "bass",
            ChannelKind::Synth(SynthSettings {
                osc: [
                    OscSettings {
                        wave: Waveform::Saw,
                        coarse: -12,
                        fine: 0.0,
                        level: 0.9,
                        spread: 0.0,
                    },
                    OscSettings {
                        wave: Waveform::Sine,
                        coarse: -24,
                        fine: 0.0,
                        level: 0.6,
                        spread: 0.0,
                    },
                ],
                amp_env: Envelope {
                    attack: 0.002,
                    decay: 0.25,
                    sustain: 0.4,
                    release: 0.12,
                    vel_sens: 0.5,
                },
                filter: FilterSettings {
                    cutoff: 0.35,
                    resonance: 0.2,
                    env_amount: 0.5,
                    ..Default::default()
                },
                polyphony: 4,
                ..Default::default()
            }),
        );
        bass.mixer_track = 1;
        bass.color = [230, 150, 90];

        let mut kick = Channel::new(
            4,
            "kick",
            ChannelKind::Drum(DrumSettings {
                kind: DrumKind::Kick,
                tone: 0.5,
                decay: 0.45,
                gain: 1.0,
            }),
        );
        kick.mixer_track = 2;
        kick.color = [220, 110, 110];

        let mut hat = Channel::new(
            5,
            "hat",
            ChannelKind::Drum(DrumSettings {
                kind: DrumKind::HatClosed,
                tone: 0.6,
                decay: 0.2,
                gain: 0.55,
            }),
        );
        hat.mixer_track = 3;
        hat.color = [200, 200, 140];

        song.channels.extend([lead, bass, kick, hat]);

        // pattern 1 — a small riff
        if let Some(pat) = song.pattern_mut(1) {
            pat.length = 16.0;
            let scale = [0u8, 3, 5, 7, 10, 12];
            for i in 0..16 {
                let step = i as f32 * 0.5;
                let deg = scale[(i * 3) % scale.len()];
                pat.notes.push(Note {
                    pitch: 60 + deg,
                    start: step,
                    length: 0.45,
                    velocity: 100,
                });
            }
            for i in 0..16 {
                let deg = [0u8, 0, 7, 0][i % 4];
                pat.notes.push(Note {
                    pitch: 48 + deg,
                    start: i as f32 * 0.5,
                    length: 0.45,
                    velocity: 110,
                });
            }
            let row = pat.row_mut(4);
            for i in (0..16).step_by(4) {
                row.data[i] = 127;
            }
            let row = pat.row_mut(5);
            for i in (2..16).step_by(4) {
                row.data[i] = 90;
            }
        }

        song.clips.push(Clip {
            id: 100,
            pattern_id: 1,
            start: 0.0,
            length: 16.0,
            track: 0,
        });
        song.clips.push(Clip {
            id: 101,
            pattern_id: 1,
            start: 16.0,
            length: 16.0,
            track: 0,
        });
        song.loop_end = 32.0;
        song.length = 32.0;
        song.next_id = 200;
        song
    }

    pub fn to_json(&self) -> String {
        serde_json::to_string_pretty(self).unwrap_or_default()
    }

    pub fn from_json(s: &str) -> Option<Self> {
        serde_json::from_str(s).ok()
    }

    pub fn save(&self, path: &std::path::Path) -> std::io::Result<()> {
        std::fs::write(path, self.to_json())
    }

    pub fn load(path: &std::path::Path) -> std::io::Result<Option<Self>> {
        let s = std::fs::read_to_string(path)?;
        Ok(Self::from_json(&s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_is_populated() {
        let s = Song::demo();
        assert_eq!(s.channels.len(), 4);
        assert!(!s.patterns[0].notes.is_empty());
        assert_eq!(s.patterns[0].steps.len(), 2);
    }

    #[test]
    fn roundtrip_json() {
        let s = Song::demo();
        let back = Song::from_json(&s.to_json()).expect("parse");
        assert_eq!(s.channels.len(), back.channels.len());
        assert_eq!(s.patterns[0].notes.len(), back.patterns[0].notes.len());
    }

    #[test]
    fn automation_interpolates() {
        let lane = AutomationLane {
            target: AutomationTarget::Tempo,
            enabled: true,
            points: vec![
                AutomationPoint {
                    time: 0.0,
                    value: 0.0,
                    tension: 0.0,
                },
                AutomationPoint {
                    time: 8.0,
                    value: 1.0,
                    tension: 0.0,
                },
            ],
        };
        let mid = lane.value_at(4.0).unwrap();
        assert!((mid - 0.5).abs() < 1e-3, "got {mid}");
        assert_eq!(lane.value_at(-1.0), Some(0.0));
        assert_eq!(lane.value_at(99.0), Some(1.0));
    }

    #[test]
    fn step_row_is_created_once() {
        let mut p = Pattern::new(9, "p");
        p.row_mut(4).data[0] = 100;
        p.row_mut(4).data[1] = 90;
        assert_eq!(p.steps.len(), 1);
        assert_eq!(p.steps[0].data[1], 90);
    }
}
