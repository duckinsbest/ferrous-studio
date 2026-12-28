//! Ferrous Studio — plugin host bridge.
//!
//! Turns a [`fs_plugin_api::Registry`] entry into something the engine can
//! drive: a channel source that responds to notes, or an insert effect that
//! sits in a mixer slot.
//!
//! The contract for note events is the one every device crate implements:
//! parameter id `100` triggers (`note as f32 + velocity as f32 * 0.001`) and
//! id `101` is all-notes-off.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::Arc;

use fs_plugin_api::{
    AudioBuffer, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, Registry,
};

/// Parameter id every device uses to trigger a note.
pub const PARAM_TRIGGER: u32 = 100;
/// Parameter id every device uses to release everything.
pub const PARAM_ALL_OFF: u32 = 101;

/// Errors raised while wiring a plugin into the host.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HostError {
    /// No plugin with that id is registered.
    UnknownPlugin(String),
    /// The plugin exists but is the wrong role for the requested slot.
    WrongKind {
        /// Plugin id.
        id: String,
        /// What the plugin is.
        actual: PluginKind,
        /// What the slot needed.
        expected: PluginKind,
    },
}

impl std::fmt::Display for HostError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HostError::UnknownPlugin(id) => write!(f, "no plugin registered as `{id}`"),
            HostError::WrongKind {
                id,
                actual,
                expected,
            } => {
                write!(
                    f,
                    "`{id}` is a {} but the slot needs a {}",
                    actual.label(),
                    expected.label()
                )
            }
        }
    }
}

impl std::error::Error for HostError {}

/// Encodes a note-on into the trigger parameter value.
pub fn encode_trigger(note: u8, velocity: u8) -> f32 {
    note as f32 + velocity as f32 * 0.001
}

/// One live plugin, driven by the host.
pub struct PluginInstance {
    id: String,
    info: PluginInfo,
    processor: Box<dyn Processor>,
    sample_rate: f32,
    /// Parameters changed since the last `process`, so the host can log automation.
    last_touch: Vec<(u32, f32)>,
}

impl std::fmt::Debug for PluginInstance {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PluginInstance")
            .field("id", &self.id)
            .field("kind", &self.info.kind)
            .field("sample_rate", &self.sample_rate)
            .finish_non_exhaustive()
    }
}

impl PluginInstance {
    /// Instantiates `id` from `registry`.
    pub fn create(
        registry: &Registry,
        id: &str,
        sample_rate: f32,
        max_block: usize,
    ) -> Result<Self, HostError> {
        let plugin: &Arc<dyn Plugin> = registry
            .find(id)
            .ok_or_else(|| HostError::UnknownPlugin(id.to_string()))?;
        let mut processor = plugin.create();
        processor.prepare(sample_rate, max_block);
        Ok(Self {
            id: id.to_string(),
            info: plugin.info().clone(),
            processor,
            sample_rate,
            last_touch: Vec::with_capacity(8),
        })
    }

    /// Builds an instance and checks it is usable in a channel slot.
    pub fn create_instrument(
        registry: &Registry,
        id: &str,
        sample_rate: f32,
        max_block: usize,
    ) -> Result<Self, HostError> {
        let inst = Self::create(registry, id, sample_rate, max_block)?;
        if inst.info.kind != PluginKind::Instrument && inst.info.kind != PluginKind::Utility {
            return Err(HostError::WrongKind {
                id: id.to_string(),
                actual: inst.info.kind,
                expected: PluginKind::Instrument,
            });
        }
        Ok(inst)
    }

    /// Builds an instance and checks it is usable in an insert slot.
    pub fn create_effect(
        registry: &Registry,
        id: &str,
        sample_rate: f32,
        max_block: usize,
    ) -> Result<Self, HostError> {
        let inst = Self::create(registry, id, sample_rate, max_block)?;
        if inst.info.kind == PluginKind::Instrument {
            return Err(HostError::WrongKind {
                id: id.to_string(),
                actual: inst.info.kind,
                expected: PluginKind::Effect,
            });
        }
        Ok(inst)
    }

    /// Stable plugin id.
    pub fn id(&self) -> &str {
        &self.id
    }

    /// Static metadata.
    pub fn info(&self) -> &PluginInfo {
        &self.info
    }

    /// Parameter table.
    pub fn params(&self) -> &[ParamInfo] {
        &self.info.params
    }

    /// Sample rate this instance was prepared for.
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// Re-prepares the processor after a device change.
    pub fn prepare(&mut self, sample_rate: f32, max_block: usize) {
        self.sample_rate = sample_rate;
        self.processor.prepare(sample_rate, max_block);
    }

    /// Fires a note. Uses the shared trigger-parameter convention.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        self.processor
            .set_param(PARAM_TRIGGER, encode_trigger(note, velocity));
    }

    /// Releases every voice.
    pub fn note_off_all(&mut self) {
        self.processor.set_param(PARAM_ALL_OFF, 1.0);
    }

    /// Sets a parameter and records it for the automation log.
    pub fn set_param(&mut self, id: u32, value: f32) {
        let value = match self.info.param(id) {
            Some(p) => p.sanitize(value),
            None => value,
        };
        if self.last_touch.len() < 8 {
            self.last_touch.push((id, value));
        }
        self.processor.set_param(id, value);
    }

    /// Reads a parameter.
    pub fn get_param(&self, id: u32) -> f32 {
        self.processor.get_param(id)
    }

    /// Applies a whole parameter snapshot.
    pub fn apply_params(&mut self, values: &[(u32, f32)]) {
        for (id, v) in values {
            self.set_param(*id, *v);
        }
    }

    /// Drains the automation log.
    pub fn take_touches(&mut self) -> Vec<(u32, f32)> {
        std::mem::take(&mut self.last_touch)
    }

    /// Reported latency in samples.
    pub fn latency_samples(&self) -> usize {
        self.processor.latency_samples()
    }

    /// Tail length in seconds.
    pub fn tail_seconds(&self) -> f32 {
        self.processor.tail_seconds()
    }

    /// Renders in place.
    pub fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        self.processor.process(buffer, ctx);
    }

    /// Serialises plugin state.
    pub fn save_state(&self) -> Vec<u8> {
        self.processor.save_state()
    }

    /// Restores plugin state.
    pub fn load_state(&mut self, data: &[u8]) {
        self.processor.load_state(data);
    }

    /// Clears internal buffers.
    pub fn reset(&mut self) {
        self.processor.reset();
    }
}

/// A serial insert chain of plugin instances.
pub struct HostChain {
    slots: Vec<PluginInstance>,
    sample_rate: f32,
    max_block: usize,
    /// Scratch buffers, sized in `prepare`.
    scratch_l: Vec<f32>,
    scratch_r: Vec<f32>,
}

impl HostChain {
    /// Empty chain at a given rate.
    pub fn new(sample_rate: f32, max_block: usize) -> Self {
        Self {
            slots: Vec::with_capacity(8),
            sample_rate,
            max_block,
            scratch_l: vec![0.0; max_block],
            scratch_r: vec![0.0; max_block],
        }
    }

    /// Adds a slot from the registry.
    pub fn push(&mut self, registry: &Registry, id: &str) -> Result<usize, HostError> {
        let inst = PluginInstance::create_effect(registry, id, self.sample_rate, self.max_block)?;
        self.slots.push(inst);
        Ok(self.slots.len() - 1)
    }

    /// Removes a slot by index.
    pub fn remove(&mut self, index: usize) -> Option<PluginInstance> {
        if index < self.slots.len() {
            Some(self.slots.remove(index))
        } else {
            None
        }
    }

    /// Number of slots.
    pub fn len(&self) -> usize {
        self.slots.len()
    }

    /// True when the chain is empty.
    pub fn is_empty(&self) -> bool {
        self.slots.is_empty()
    }

    /// Borrows a slot.
    pub fn slot(&self, index: usize) -> Option<&PluginInstance> {
        self.slots.get(index)
    }

    /// Mutably borrows a slot.
    pub fn slot_mut(&mut self, index: usize) -> Option<&mut PluginInstance> {
        self.slots.get_mut(index)
    }

    /// Every slot, in order.
    pub fn slots(&self) -> &[PluginInstance] {
        &self.slots
    }

    /// Re-prepares every slot for a new rate or block size.
    pub fn prepare(&mut self, sample_rate: f32, max_block: usize) {
        self.sample_rate = sample_rate;
        self.max_block = max_block;
        self.scratch_l.resize(max_block, 0.0);
        self.scratch_r.resize(max_block, 0.0);
        for s in &mut self.slots {
            s.prepare(sample_rate, max_block);
        }
    }

    /// Total reported latency of the chain.
    pub fn latency_samples(&self) -> usize {
        self.slots.iter().map(|s| s.latency_samples()).sum()
    }

    /// Longest tail in the chain.
    pub fn tail_seconds(&self) -> f32 {
        self.slots
            .iter()
            .map(|s| s.tail_seconds())
            .fold(0.0f32, f32::max)
    }

    /// Runs the chain over a stereo block, in place.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32], ctx: &ProcessContext) {
        let frames = left.len().min(right.len()).min(self.max_block);
        if frames == 0 {
            return;
        }
        for slot in &mut self.slots {
            slot.process(
                AudioBuffer {
                    left: &mut left[..frames],
                    right: &mut right[..frames],
                },
                ctx,
            );
        }
        let _ = (&mut self.scratch_l, &mut self.scratch_r);
    }

    /// Clears every slot.
    pub fn reset(&mut self) {
        for s in &mut self.slots {
            s.reset();
        }
    }
}

/// A channel-level plugin (instrument or utility) the host can drive with notes.
pub struct PluginChannel {
    instance: PluginInstance,
    gain: f32,
    pan: f32,
    /// Scratch voice buffer.
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
}

impl PluginChannel {
    /// Builds a channel from the registry.
    pub fn create(
        registry: &Registry,
        id: &str,
        sample_rate: f32,
        max_block: usize,
    ) -> Result<Self, HostError> {
        Ok(Self {
            instance: PluginInstance::create_instrument(registry, id, sample_rate, max_block)?,
            gain: 1.0,
            pan: 0.0,
            buf_l: vec![0.0; max_block],
            buf_r: vec![0.0; max_block],
        })
    }

    /// Plugin id.
    pub fn id(&self) -> &str {
        self.instance.id()
    }

    /// Gain in linear units.
    pub fn set_gain(&mut self, gain: f32) {
        self.gain = gain.clamp(0.0, 2.0);
    }

    /// Pan, −1 left .. +1 right.
    pub fn set_pan(&mut self, pan: f32) {
        self.pan = pan.clamp(-1.0, 1.0);
    }

    /// Fires a note.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        self.instance.note_on(note, velocity);
    }

    /// Releases all voices.
    pub fn note_off_all(&mut self) {
        self.instance.note_off_all();
    }

    /// Sets a plugin parameter.
    pub fn set_param(&mut self, id: u32, value: f32) {
        self.instance.set_param(id, value);
    }

    /// Re-prepares after a device change.
    pub fn prepare(&mut self, sample_rate: f32, max_block: usize) {
        self.instance.prepare(sample_rate, max_block);
        self.buf_l.resize(max_block, 0.0);
        self.buf_r.resize(max_block, 0.0);
    }

    /// Renders the channel into the supplied buffers, adding to what is there.
    pub fn render(&mut self, left: &mut [f32], right: &mut [f32], ctx: &ProcessContext) {
        let frames = left.len().min(right.len()).min(self.buf_l.len());
        if frames == 0 {
            return;
        }

        self.buf_l[..frames].fill(0.0);
        self.buf_r[..frames].fill(0.0);
        self.instance.process(
            AudioBuffer {
                left: &mut self.buf_l[..frames],
                right: &mut self.buf_r[..frames],
            },
            ctx,
        );

        // constant-power pan
        let angle = (self.pan + 1.0) * std::f32::consts::FRAC_PI_4;
        let gl = angle.cos() * self.gain;
        let gr = angle.sin() * self.gain;

        for i in 0..frames {
            let l = sanitize(self.buf_l[i]);
            let r = sanitize(self.buf_r[i]);
            left[i] += l * gl;
            right[i] += r * gr;
        }
    }
}

#[inline]
fn sanitize(x: f32) -> f32 {
    if x.is_finite() {
        x.clamp(-4.0, 4.0)
    } else {
        0.0
    }
}

/// Everything the host knows how to build, with counts for the browser panel.
#[derive(Debug, Clone, Default)]
pub struct Catalog {
    /// `(category, [(id, name, kind)])`
    pub groups: Vec<(String, Vec<(String, String, PluginKind)>)>,
}

impl Catalog {
    /// Builds the browser tree from a registry.
    pub fn from_registry(registry: &Registry) -> Self {
        let mut groups = Vec::new();
        for category in registry.categories() {
            let items = registry
                .in_category(&category)
                .into_iter()
                .map(|p| {
                    let info = p.info();
                    (info.id.clone(), info.name.clone(), info.kind)
                })
                .collect();
            groups.push((category, items));
        }
        Self { groups }
    }

    /// Total plugin count.
    pub fn len(&self) -> usize {
        self.groups.iter().map(|(_, v)| v.len()).sum()
    }

    /// True when the catalogue is empty.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::GainPlugin;

    fn registry() -> Registry {
        let mut r = Registry::new();
        r.register(Arc::new(GainPlugin::new()));
        r
    }

    fn ctx() -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames: 64,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    #[test]
    fn trigger_encoding_roundtrips() {
        let v = encode_trigger(60, 100);
        let note = v.trunc() as u8;
        let vel = ((v.fract()) * 1000.0).round() as u8;
        assert_eq!(note, 60);
        assert_eq!(vel, 100);
    }

    #[test]
    fn unknown_plugin_is_an_error() {
        let r = registry();
        let e = PluginInstance::create(&r, "nope", 48_000.0, 64).unwrap_err();
        assert_eq!(e, HostError::UnknownPlugin("nope".into()));
    }

    #[test]
    fn effect_slot_rejects_instrument() {
        let mut r = Registry::new();
        r.register(Arc::new(FakeInstrument));
        let e = PluginInstance::create_effect(&r, "test.instrument", 48_000.0, 64).unwrap_err();
        assert!(matches!(e, HostError::WrongKind { .. }));
    }

    #[test]
    fn chain_processes_and_reports_latency() {
        let r = registry();
        let mut chain = HostChain::new(48_000.0, 64);
        chain.push(&r, "studio.ferrous.gain").unwrap();
        chain.push(&r, "studio.ferrous.gain").unwrap();
        assert_eq!(chain.len(), 2);
        assert_eq!(chain.latency_samples(), 0);

        let mut l = vec![0.5f32; 64];
        let mut r_buf = vec![0.5f32; 64];
        for _ in 0..50 {
            chain.process(&mut l, &mut r_buf, &ctx());
        }
        assert!(l[63].is_finite());
        assert!(
            (l[63] - 0.5).abs() < 0.05,
            "unity chain changed level: {}",
            l[63]
        );
    }

    #[test]
    fn chain_remove_works() {
        let r = registry();
        let mut chain = HostChain::new(48_000.0, 64);
        chain.push(&r, "studio.ferrous.gain").unwrap();
        assert!(chain.remove(0).is_some());
        assert!(chain.is_empty());
        assert!(chain.remove(0).is_none());
    }

    #[test]
    fn channel_renders_and_pans() {
        let mut r = Registry::new();
        r.register(Arc::new(FakeInstrument));
        let mut ch = PluginChannel::create(&r, "test.instrument", 48_000.0, 64).unwrap();
        ch.set_gain(1.0);
        ch.set_pan(0.0);
        ch.note_on(60, 100);

        let mut l = vec![0.0f32; 64];
        let mut r_buf = vec![0.0f32; 64];
        ch.render(&mut l, &mut r_buf, &ctx());

        let peak = l
            .iter()
            .chain(r_buf.iter())
            .fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak > 0.0, "instrument produced silence");
        assert!(peak.is_finite());
    }

    #[test]
    fn catalog_groups_by_category() {
        let r = registry();
        let c = Catalog::from_registry(&r);
        assert_eq!(c.len(), 1);
        assert_eq!(c.groups[0].0, "Utility");
        assert_eq!(c.groups[0].1[0].0, "studio.ferrous.gain");
    }

    /* a tiny instrument used only by these tests */
    struct FakeInstrument;

    struct FakeProc {
        phase: f32,
        inc: f32,
        active: bool,
        amp: f32,
    }

    impl Plugin for FakeInstrument {
        fn info(&self) -> &PluginInfo {
            static INFO: std::sync::OnceLock<PluginInfo> = std::sync::OnceLock::new();
            INFO.get_or_init(|| PluginInfo {
                id: String::from("test.instrument"),
                name: String::from("Test Tone"),
                vendor: String::from("test"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::new(),
                params: vec![ParamInfo::unit_norm(0, "Level", 1.0)],
                inputs: vec![],
                outputs: vec![fs_plugin_api::BusInfo::stereo_main()],
            })
        }

        fn create(&self) -> Box<dyn Processor> {
            Box::new(FakeProc {
                phase: 0.0,
                inc: 440.0 / 48_000.0,
                active: false,
                amp: 1.0,
            })
        }
    }

    impl Processor for FakeProc {
        fn prepare(&mut self, sr: f32, _max: usize) {
            self.inc = 440.0 / sr;
        }

        fn process(&mut self, mut buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
            if !self.active {
                return;
            }
            for i in 0..buffer.frames() {
                self.phase = (self.phase + self.inc) % 1.0;
                let s = (self.phase * std::f32::consts::TAU).sin() * self.amp * 0.5;
                buffer.left[i] = s;
                buffer.right[i] = s;
            }
        }

        fn set_param(&mut self, id: u32, value: f32) {
            match id {
                PARAM_TRIGGER => self.active = true,
                PARAM_ALL_OFF => self.active = false,
                0 => self.amp = value,
                _ => {}
            }
        }

        fn get_param(&self, _id: u32) -> f32 {
            self.amp
        }
    }
}
