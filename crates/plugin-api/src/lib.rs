//! Ferrous Studio — plugin ABI.
//!
//! A stable, versioned, pure-Rust extension contract. Plugins may be written in
//! Rust and loaded as `cdylib`, or spoken to across a process boundary.
//!
//! Design rules:
//! * No `unsafe` in this crate — it is the shared contract, not the loader.
//! * Every breaking change bumps [`ABI_VERSION`]; the host refuses mismatches.
//! * All audio entry points are allocation-free and panic-free by contract.
//! * Parameters are addressed by stable `u32` ids, never by index.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::Arc;

/// Bumped whenever the trait signatures or struct layouts change.
pub const ABI_VERSION: u32 = 1;

/// Maximum frames a host may hand a processor in one `process` call.
pub const MAX_BLOCK: usize = 4096;

/* ───────────────────────────── parameters ───────────────────────────── */

/// Parameter is exposed to automation lanes.
pub const PARAM_AUTOMATABLE: u32 = 1 << 0;
/// Parameter takes discrete values (switch, mode selector).
pub const PARAM_STEPPED: u32 = 1 << 1;
/// Parameter is centred on zero (pan, tuning).
pub const PARAM_BIPOLAR: u32 = 1 << 2;
/// Parameter should be displayed on a logarithmic scale (frequency, time).
pub const PARAM_LOG: u32 = 1 << 3;
/// Parameter changes must be ramped, not stepped, to avoid clicks.
pub const PARAM_SMOOTH: u32 = 1 << 4;
/// Parameter is read-only telemetry (meter, gain reduction).
pub const PARAM_READONLY: u32 = 1 << 5;

/// Static description of one parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct ParamInfo {
    /// Stable id. Never reuse an id for a different meaning.
    pub id: u32,
    /// Display name.
    pub name: String,
    /// Unit suffix, e.g. `"Hz"`, `"dB"`, `"%"`.
    pub unit: String,
    /// Minimum value.
    pub min: f32,
    /// Maximum value.
    pub max: f32,
    /// Value used on instantiation.
    pub default: f32,
    /// Bitmask of the `PARAM_*` constants.
    pub flags: u32,
    /// Number of discrete steps when [`PARAM_STEPPED`] is set.
    pub steps: u32,
}

impl ParamInfo {
    /// Convenience constructor for a continuous 0..1 parameter.
    pub fn unit_norm(id: u32, name: impl Into<String>, default: f32) -> Self {
        Self {
            id,
            name: name.into(),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        }
    }

    /// True when the value must be quantised.
    pub fn is_stepped(&self) -> bool {
        self.flags & PARAM_STEPPED != 0 && self.steps > 1
    }

    /// Clamps and, if stepped, quantises a value into the legal range.
    pub fn sanitize(&self, value: f32) -> f32 {
        let mut v = value.clamp(self.min, self.max);
        if self.is_stepped() {
            let n = (self.steps - 1) as f32;
            let t = (v - self.min) / (self.max - self.min).max(1e-9);
            v = self.min + (t * n).round() / n * (self.max - self.min);
        }
        v
    }

    /// Normalised 0..1 position of a value, respecting the log flag.
    pub fn normalize(&self, value: f32) -> f32 {
        let v = value.clamp(self.min, self.max);
        if self.flags & PARAM_LOG != 0 && self.min > 0.0 {
            ((v / self.min).ln() / (self.max / self.min).ln()).clamp(0.0, 1.0)
        } else {
            ((v - self.min) / (self.max - self.min).max(1e-9)).clamp(0.0, 1.0)
        }
    }

    /// Inverse of [`ParamInfo::normalize`].
    pub fn denormalize(&self, norm: f32) -> f32 {
        let n = norm.clamp(0.0, 1.0);
        if self.flags & PARAM_LOG != 0 && self.min > 0.0 {
            self.min * (self.max / self.min).powf(n)
        } else {
            self.min + n * (self.max - self.min)
        }
    }
}

/* ──────────────────────────────── buses ─────────────────────────────── */

/// Audio channel count a bus carries.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BusWidth {
    /// One channel.
    Mono,
    /// Two channels.
    Stereo,
}

/// Declares an input or output of a plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BusInfo {
    /// Display name, e.g. `"main"`, `"sidechain"`.
    pub name: String,
    /// Channel count.
    pub width: BusWidth,
    /// When true the host may leave the bus unconnected.
    pub optional: bool,
}

impl BusInfo {
    /// Stereo main bus.
    pub fn stereo_main() -> Self {
        Self {
            name: String::from("main"),
            width: BusWidth::Stereo,
            optional: false,
        }
    }
    /// Mono main bus.
    pub fn mono_main() -> Self {
        Self {
            name: String::from("main"),
            width: BusWidth::Mono,
            optional: false,
        }
    }
}

/* ─────────────────────────────── identity ───────────────────────────── */

/// What a plugin is for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PluginKind {
    /// Generates audio, placed in the channel rack.
    Instrument,
    /// Processes audio, placed in a mixer insert.
    Effect,
    /// Neither: analysers, editors, MIDI utilities.
    Utility,
}

impl PluginKind {
    /// Human label used by the browser panel.
    pub fn label(self) -> &'static str {
        match self {
            PluginKind::Instrument => "instrument",
            PluginKind::Effect => "effect",
            PluginKind::Utility => "utility",
        }
    }
}

/// Static metadata a plugin exposes to the browser and the mixer.
#[derive(Debug, Clone, PartialEq)]
pub struct PluginInfo {
    /// Reverse-DNS style unique id, e.g. `"studio.ferrous.reverb"`.
    pub id: String,
    /// Display name.
    pub name: String,
    /// Author or vendor.
    pub vendor: String,
    /// Semantic version, packed as major/minor/patch.
    pub version: (u16, u16, u16),
    /// Role.
    pub kind: PluginKind,
    /// Browser category, e.g. `"Reverb"`, `"Synth"`, `"Dynamics"`.
    pub category: String,
    /// Free-form description shown in the browser.
    pub description: String,
    /// Parameter list, ids unique and stable.
    pub params: Vec<ParamInfo>,
    /// Inputs, empty for instruments.
    pub inputs: Vec<BusInfo>,
    /// Outputs.
    pub outputs: Vec<BusInfo>,
}

impl PluginInfo {
    /// Looks a parameter up by id.
    pub fn param(&self, id: u32) -> Option<&ParamInfo> {
        self.params.iter().find(|p| p.id == id)
    }

    /// Renders `major.minor.patch`.
    pub fn version_string(&self) -> String {
        format!("{}.{}.{}", self.version.0, self.version.1, self.version.2)
    }
}

/* ────────────────────────────── audio I/O ───────────────────────────── */

/// Interleaved-free stereo audio handed to a processor.
///
/// Slices are exactly `frames` long. A mono plugin reads `left` only.
pub struct AudioBuffer<'a> {
    /// Left / mono channel.
    pub left: &'a mut [f32],
    /// Right channel; may alias silence for mono hosts.
    pub right: &'a mut [f32],
}

impl<'a> AudioBuffer<'a> {
    /// Number of frames in the buffer.
    pub fn frames(&self) -> usize {
        self.left.len().min(self.right.len())
    }

    /// Silences the buffer.
    pub fn clear(&mut self) {
        self.left.fill(0.0);
        self.right.fill(0.0);
    }
}

/// Timing information for one process call.
#[derive(Debug, Clone, Copy)]
pub struct ProcessContext {
    /// Device sample rate in Hz.
    pub sample_rate: f32,
    /// Frames in this block.
    pub frames: usize,
    /// Current tempo.
    pub bpm: f32,
    /// Transport position in beats, `-1.0` when stopped.
    pub position_beats: f64,
    /// True while the transport is rolling.
    pub playing: bool,
}

/* ─────────────────────────────── traits ─────────────────────────────── */

/// A live instance of a plugin.
///
/// Implementors must not allocate, lock, or panic inside [`Processor::process`].
pub trait Processor: Send {
    /// Called before audio starts and whenever the sample rate or block size changes.
    fn prepare(&mut self, sample_rate: f32, max_block: usize);

    /// Renders one block in place.
    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext);

    /// Sets a parameter by id. Values arrive already sanitised by the host.
    fn set_param(&mut self, id: u32, value: f32);

    /// Reads the current value of a parameter.
    fn get_param(&self, id: u32) -> f32;

    /// Clears internal state (delay lines, envelopes) without reallocating.
    fn reset(&mut self) {}

    /// Processing latency in samples, reported to the host for delay compensation.
    fn latency_samples(&self) -> usize {
        0
    }

    /// Seconds of audio still to come after the input stops, used for offline render.
    fn tail_seconds(&self) -> f32 {
        0.0
    }

    /// Serialises the plugin's own state (preset data).
    fn save_state(&self) -> Vec<u8> {
        Vec::new()
    }

    /// Restores state produced by [`Processor::save_state`].
    fn load_state(&mut self, _data: &[u8]) {}
}

/// Factory for a plugin. One instance lives in the registry for the app's lifetime.
pub trait Plugin: Send + Sync {
    /// Static metadata.
    fn info(&self) -> &PluginInfo;

    /// Builds a processor instance.
    fn create(&self) -> Box<dyn Processor>;
}

/* ──────────────────────────── parameter ramp ────────────────────────── */

/// One-pole parameter smoother that removes zipper noise on knob moves.
#[derive(Debug, Clone, Copy)]
pub struct SmoothedParam {
    current: f32,
    target: f32,
    coeff: f32,
}

impl SmoothedParam {
    /// `time_ms` is the time to reach ~63 % of a step change.
    pub fn new(initial: f32, sample_rate: f32, time_ms: f32) -> Self {
        let coeff = if time_ms <= 0.0 {
            1.0
        } else {
            1.0 - (-1.0 / (time_ms * 0.001 * sample_rate)).exp()
        };
        Self {
            current: initial,
            target: initial,
            coeff,
        }
    }

    /// Sets the destination value.
    pub fn set_target(&mut self, v: f32) {
        self.target = v;
    }

    /// Jumps immediately, skipping the ramp.
    pub fn set_immediate(&mut self, v: f32) {
        self.current = v;
        self.target = v;
    }

    /// Advances one sample and returns the smoothed value.
    pub fn next(&mut self) -> f32 {
        self.current += (self.target - self.current) * self.coeff;
        self.current
    }

    /// Current value without advancing.
    pub fn value(&self) -> f32 {
        self.current
    }

    /// True while still converging.
    pub fn is_moving(&self) -> bool {
        (self.target - self.current).abs() > 1e-6
    }
}

/* ─────────────────────────────── registry ───────────────────────────── */

/// In-memory catalogue of everything the host can instantiate.
#[derive(Default)]
pub struct Registry {
    plugins: Vec<Arc<dyn Plugin>>,
}

impl Registry {
    /// Empty registry.
    pub fn new() -> Self {
        Self {
            plugins: Vec::new(),
        }
    }

    /// Adds a plugin. Duplicate ids are rejected and the call returns false.
    pub fn register(&mut self, plugin: Arc<dyn Plugin>) -> bool {
        let id = plugin.info().id.clone();
        if self.plugins.iter().any(|p| p.info().id == id) {
            return false;
        }
        self.plugins.push(plugin);
        true
    }

    /// Every registered plugin.
    pub fn all(&self) -> &[Arc<dyn Plugin>] {
        &self.plugins
    }

    /// Number of registered plugins.
    pub fn len(&self) -> usize {
        self.plugins.len()
    }

    /// True when nothing is registered.
    pub fn is_empty(&self) -> bool {
        self.plugins.is_empty()
    }

    /// Finds a plugin by id.
    pub fn find(&self, id: &str) -> Option<&Arc<dyn Plugin>> {
        self.plugins.iter().find(|p| p.info().id == id)
    }

    /// All plugins of one role.
    pub fn by_kind(&self, kind: PluginKind) -> Vec<&Arc<dyn Plugin>> {
        self.plugins
            .iter()
            .filter(|p| p.info().kind == kind)
            .collect()
    }

    /// Category names in stable alphabetical order, for the browser tree.
    pub fn categories(&self) -> Vec<String> {
        let mut cats: Vec<String> = self
            .plugins
            .iter()
            .map(|p| p.info().category.clone())
            .collect();
        cats.sort();
        cats.dedup();
        cats
    }

    /// Plugins inside one category, sorted by name.
    pub fn in_category(&self, category: &str) -> Vec<&Arc<dyn Plugin>> {
        let mut out: Vec<&Arc<dyn Plugin>> = self
            .plugins
            .iter()
            .filter(|p| p.info().category == category)
            .collect();
        out.sort_by(|a, b| a.info().name.cmp(&b.info().name));
        out
    }
}

/* ─────────────────────────── built-in example ───────────────────────── */

/// Reference implementation used by tests and as a template for authors.
pub struct GainPlugin {
    info: PluginInfo,
}

impl Default for GainPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl GainPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.gain"),
                name: String::from("Gain"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Utility"),
                description: String::from("Trim with a smoothed fader and polarity flip."),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Gain"),
                        unit: String::from("dB"),
                        min: -60.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Invert"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for GainPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(GainProcessor {
            gain_db: 0.0,
            invert: false,
            smoothed: SmoothedParam::new(1.0, 48_000.0, 20.0),
        })
    }
}

struct GainProcessor {
    gain_db: f32,
    invert: bool,
    smoothed: SmoothedParam,
}

impl Processor for GainProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.smoothed = SmoothedParam::new(10f32.powf(self.gain_db / 20.0), sample_rate, 20.0);
    }

    fn process(&mut self, mut buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let sign = if self.invert { -1.0 } else { 1.0 };
        for i in 0..buffer.frames() {
            let g = self.smoothed.next() * sign;
            buffer.left[i] *= g;
            buffer.right[i] *= g;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => {
                self.gain_db = value;
                self.smoothed.set_target(10f32.powf(value / 20.0));
            }
            1 => self.invert = value >= 0.5,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.gain_db,
            1 => {
                if self.invert {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stepped_param_quantises() {
        let p = ParamInfo {
            id: 1,
            name: String::from("mode"),
            unit: String::new(),
            min: 0.0,
            max: 3.0,
            default: 0.0,
            flags: PARAM_STEPPED,
            steps: 4,
        };
        assert_eq!(p.sanitize(1.4), 1.0);
        assert_eq!(p.sanitize(1.7), 2.0);
        assert_eq!(p.sanitize(-5.0), 0.0);
        assert_eq!(p.sanitize(99.0), 3.0);
    }

    #[test]
    fn log_param_roundtrip() {
        let p = ParamInfo {
            id: 2,
            name: String::from("freq"),
            unit: String::from("Hz"),
            min: 20.0,
            max: 20_000.0,
            default: 440.0,
            flags: PARAM_LOG,
            steps: 0,
        };
        let n = p.normalize(440.0);
        let back = p.denormalize(n);
        assert!((back - 440.0).abs() < 0.5, "got {back}");
        assert!(p.normalize(20.0).abs() < 1e-4);
        assert!((p.normalize(20_000.0) - 1.0).abs() < 1e-4);
    }

    #[test]
    fn smoother_converges() {
        let mut s = SmoothedParam::new(0.0, 48_000.0, 10.0);
        s.set_target(1.0);
        for _ in 0..48_000 {
            s.next();
        }
        assert!((s.value() - 1.0).abs() < 1e-3, "got {}", s.value());
        assert!(
            (s.value() - 1.0).abs() < 1e-4,
            "still moving: {}",
            s.value()
        );
    }

    #[test]
    fn smoother_instant() {
        let mut s = SmoothedParam::new(0.0, 48_000.0, 50.0);
        s.set_immediate(0.7);
        assert!((s.next() - 0.7).abs() < 1e-6);
    }

    #[test]
    fn registry_rejects_duplicates() {
        let mut r = Registry::new();
        assert!(r.register(Arc::new(GainPlugin::new())));
        assert!(!r.register(Arc::new(GainPlugin::new())));
        assert_eq!(r.len(), 1);
        assert!(r.find("studio.ferrous.gain").is_some());
        assert!(r.find("nope").is_none());
    }

    #[test]
    fn registry_categories() {
        let mut r = Registry::new();
        r.register(Arc::new(GainPlugin::new()));
        assert_eq!(r.categories(), vec![String::from("Utility")]);
        assert_eq!(r.in_category("Utility").len(), 1);
        assert_eq!(r.by_kind(PluginKind::Effect).len(), 1);
        assert_eq!(r.by_kind(PluginKind::Instrument).len(), 0);
    }

    #[test]
    fn gain_plugin_applies_db() {
        let p = GainPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 256);
        proc.set_param(0, 6.0206); // ~2x
        let mut l = vec![0.25f32; 512];
        let mut r = vec![0.25f32; 512];
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 512,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        for _ in 0..40 {
            let mut buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &ctx);
            for v in l.iter_mut() {
                *v = 0.25;
            }
            for v in r.iter_mut() {
                *v = 0.25;
            }
        }
        let mut buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &ctx);
        assert!((l[511] - 0.5).abs() < 0.02, "got {}", l[511]);
    }

    #[test]
    fn gain_plugin_inverts() {
        let p = GainPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 8);
        proc.set_param(0, 0.0);
        proc.set_param(1, 1.0);
        let mut l = vec![0.5f32; 64];
        let mut r = vec![0.5f32; 64];
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 64,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        for _ in 0..10 {
            l.fill(0.5);
            r.fill(0.5);
            let mut buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &ctx);
        }
        assert!(l[63] < 0.0, "got {}", l[63]);
    }

    #[test]
    fn param_info_lookup() {
        let p = GainPlugin::new();
        let info = p.info();
        assert_eq!(info.param(0).unwrap().name, "Gain");
        assert!(info.param(99).is_none());
        assert_eq!(info.version_string(), "1.0.0");
        assert_eq!(info.kind.label(), "effect");
    }
}
