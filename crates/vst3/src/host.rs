//! The safe host API.
//!
//! Nothing in this module contains `unsafe`: every raw pointer, vtable call and
//! lifetime hazard lives behind [`crate::com`] and [`crate::module`], which
//! expose checked wrappers. Callers of this module can host a VST 3 plug-in
//! without ever writing `unsafe`, and a plug-in that misbehaves gets a
//! `tresult` back rather than a panic.
//!
//! # Lifecycle
//!
//! ```text
//! scan(dir)            → Vst3Entry { path, classes }
//!   instantiate(entry) → Vst3Plugin
//!     set_active(true) → process(..) ..
//!     save_state()     → load_state(..)
//! ```
//!
//! The [`Vst3Module`] is owned by [`Vst3Plugin`] and dropped last, after the
//! component and controller have been terminated, so no vtable ever points into
//! an unloaded library.

use std::fmt;
use std::path::{Path, PathBuf};

use fs_plugin_api as api;

use crate::com::{
    self, read_char16, succeeded, AudioBusBuffers, BusInfo, ComponentHandler, HostApplication,
    IAudioProcessor, IComponent, IEditController, MemoryStream, Owned, ParamChanges, ParameterInfo,
    ProcessContext, ProcessData, ProcessSetup, FUID, K_AUDIO, K_BAR_POSITION_VALID, K_MAIN,
    K_OUTPUT, K_PLAYING, K_PROJECT_TIME_MUSIC_VALID, K_REALTIME, K_SAMPLE_32, K_TEMPO_VALID,
    K_TIME_SIG_VALID,
};
use crate::module::{ClassInfo, Vst3Module};

/// Everything that can go wrong while hosting a plug-in.
///
/// The variants are deliberately coarse: a host that cannot tell "the file is
/// not a library" from "the library has no factory" is not much use, but a host
/// that turns every failure into a `String` is worse. These six cover the
/// distinct failure modes the loader can actually observe.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Vst3Error {
    /// The bundle or library could not be opened, or is not a VST 3 plug-in.
    Load(String),
    /// The library loaded but `GetPluginFactory` is missing or returned null.
    NoFactory,
    /// The requested class index does not exist, or the class is not an
    /// `Audio Module Class`.
    NoClass,
    /// The factory refused to create the component or controller.
    Instantiate(String),
    /// The plug-in loaded but cannot do what was asked — wrong sample size,
    /// no audio output bus, and so on.
    Unsupported(String),
    /// A file-system operation failed.
    Io(String),
}

impl fmt::Display for Vst3Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Vst3Error::Load(m) => write!(f, "could not load plug-in: {m}"),
            Vst3Error::NoFactory => write!(f, "library does not export GetPluginFactory"),
            Vst3Error::NoClass => write!(f, "no such audio effect class in this bundle"),
            Vst3Error::Instantiate(m) => write!(f, "instantiation failed: {m}"),
            Vst3Error::Unsupported(m) => write!(f, "unsupported by this plug-in: {m}"),
            Vst3Error::Io(m) => write!(f, "i/o error: {m}"),
        }
    }
}

impl std::error::Error for Vst3Error {}

/// One `.vst3` bundle found on disk, with the classes it exports.
///
/// `classes` is empty when the bundle exists but could not be loaded — a broken
/// plug-in shows up in a scan rather than disappearing from it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Vst3Entry {
    /// Path to the `.vst3` bundle directory.
    pub path: PathBuf,
    /// `kVstAudioEffectClass` entries exported by the bundle.
    pub classes: Vec<ClassInfo>,
}

impl Vst3Entry {
    /// The bundle's file name without the `.vst3` extension.
    pub fn display_name(&self) -> String {
        self.path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string()
    }
}

/// One automatable parameter, flattened out of `Vst3::ParameterInfo`.
#[derive(Debug, Clone, PartialEq)]
pub struct Vst3Parameter {
    /// Stable parameter id (`ParamID`).
    pub id: u32,
    /// Display title.
    pub name: String,
    /// Unit suffix, e.g. `"dB"`.
    pub unit: String,
    /// Default normalised value in `[0, 1]`.
    pub default: f64,
    /// Discrete step count; `0` means continuous.
    pub step_count: i32,
    /// Raw `ParameterInfo::ParameterFlags`.
    pub flags: i32,
}

impl From<&Vst3Parameter> for api::ParamInfo {
    fn from(p: &Vst3Parameter) -> Self {
        let mut flags = 0u32;
        if p.flags & com::PARAM_FLAG_CAN_AUTOMATE != 0 {
            flags |= api::PARAM_AUTOMATABLE;
        }
        if p.step_count > 0 {
            flags |= api::PARAM_STEPPED;
        }
        if p.flags & com::PARAM_FLAG_READ_ONLY != 0 {
            flags |= api::PARAM_READONLY;
        }
        api::ParamInfo {
            id: p.id,
            name: p.name.clone(),
            unit: p.unit.clone(),
            min: 0.0,
            max: 1.0,
            default: p.default as f32,
            flags,
            steps: p.step_count.max(0) as u32,
        }
    }
}

/// Scans directories for `.vst3` bundles.
///
/// This is the entry point everything else hangs off.
pub struct Vst3Host;

impl Vst3Host {
    /// Scans `dir` (non-recursively) for `.vst3` bundles.
    ///
    /// Bundles that fail to load are still reported, with an empty `classes`
    /// list, so a UI can show "this one is broken" instead of silently losing
    /// it. A directory that does not exist yields an empty vector.
    pub fn scan(dir: &Path) -> Vec<Vst3Entry> {
        let Ok(entries) = std::fs::read_dir(dir) else {
            return Vec::new();
        };

        let mut out = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            let is_bundle = path
                .extension()
                .and_then(|e| e.to_str())
                .map(|e| e.eq_ignore_ascii_case("vst3"))
                .unwrap_or(false);
            if !is_bundle {
                continue;
            }
            out.push(Vst3Entry {
                classes: classes_of(&path),
                path,
            });
        }
        out.sort_by(|a, b| a.path.cmp(&b.path));
        out
    }

    /// Scans several directories and concatenates the results.
    pub fn scan_all(dirs: &[PathBuf]) -> Vec<Vst3Entry> {
        let mut out = Vec::new();
        for d in dirs {
            out.extend(Vst3Host::scan(d));
        }
        out.sort_by(|a, b| a.path.cmp(&b.path));
        out.dedup_by(|a, b| a.path == b.path);
        out
    }
}

/// Loads `path` just far enough to enumerate its audio effect classes.
fn classes_of(path: &Path) -> Vec<ClassInfo> {
    match Vst3Module::open(path) {
        Ok(module) => module.classes(),
        Err(_) => Vec::new(),
    }
}

/// Pre-allocated per-block buffers, so `process` never allocates.
struct Scratch {
    /// Silence fed to every audio input bus.
    in_samples: Vec<f32>,
    /// Buffers for every output channel that is not the caller's stereo pair.
    out_samples: Vec<f32>,
    /// Flattened channel pointers for every input bus.
    in_ch: Vec<*mut f32>,
    /// Flattened channel pointers for every output bus.
    out_ch: Vec<*mut f32>,
    /// `AudioBusBuffers` array handed to the plug-in.
    in_buses: Vec<AudioBusBuffers>,
    /// `AudioBusBuffers` array handed to the plug-in.
    out_buses: Vec<AudioBusBuffers>,
    /// Start index of each input bus inside `in_ch`.
    in_offsets: Vec<usize>,
    /// Start index of each output bus inside `out_ch`.
    out_offsets: Vec<usize>,
    /// Channel count of each input bus, as reported by `getBusInfo`.
    in_channels: Vec<usize>,
    /// Channel count of each output bus, as reported by `getBusInfo`.
    out_channels: Vec<usize>,
}

/// Prefix-sum offsets for a list of bus channel counts.
fn bus_offsets(channels: &[usize]) -> Vec<usize> {
    let mut out = Vec::with_capacity(channels.len());
    let mut acc = 0usize;
    for &c in channels {
        out.push(acc);
        acc += c;
    }
    out
}

impl Scratch {
    fn new(in_channels: Vec<usize>, out_channels: Vec<usize>, block: usize) -> Self {
        let in_offsets = bus_offsets(&in_channels);
        let out_offsets = bus_offsets(&out_channels);
        let total_in: usize = in_channels.iter().sum();
        let total_out: usize = out_channels.iter().sum();
        let num_in = in_channels.len();
        let num_out = out_channels.len();
        Scratch {
            in_samples: vec![0.0; total_in * block],
            out_samples: vec![0.0; total_out * block],
            in_ch: vec![std::ptr::null_mut(); total_in],
            out_ch: vec![std::ptr::null_mut(); total_out],
            in_buses: vec![AudioBusBuffers::default(); num_in],
            out_buses: vec![AudioBusBuffers::default(); num_out],
            in_offsets,
            out_offsets,
            in_channels,
            out_channels,
        }
    }
}

/// An instantiated, ready-to-process VST 3 plug-in.
///
/// Holds the module, the component, its processor, the edit controller when the
/// plug-in has one, and the host-side objects the plug-in holds references to.
/// Dropping it terminates the plug-in in the correct order and then unloads the
/// library.
pub struct Vst3Plugin {
    component: IComponent,
    processor: IAudioProcessor,
    controller: Option<IEditController>,
    /// The `IHostApplication` handed to `initialize`.
    host: Owned<HostApplication>,
    /// The `IComponentHandler` handed to the controller.
    handler: Owned<ComponentHandler>,

    name: String,
    vendor: String,
    version: String,
    sample_rate: f32,
    block_size: usize,
    latency: u32,
    tail: u32,
    params: Vec<Vst3Parameter>,

    active: bool,
    /// Running sample position, used when the caller does not supply one.
    playhead: i64,
    /// Parameters set since the last block, forwarded through
    /// `ProcessData::inputParameterChanges`.
    pending: Vec<(u32, f32)>,

    num_in_buses: usize,
    num_out_buses: usize,
    scratch: Scratch,

    /// **Must stay last.** Rust drops fields in declaration order, so putting
    /// the module here guarantees the library is unloaded only after every
    /// interface wrapper above has released its reference into it.
    module: Vst3Module,
}

impl Vst3Plugin {
    /// Instantiates `entry.classes[class_index]`.
    ///
    /// `sample_rate` and `block_size` are the values the plug-in is set up for;
    /// `process` refuses to hand it more than `block_size` frames.
    pub fn instantiate(
        entry: &Vst3Entry,
        class_index: usize,
        sample_rate: f32,
        block_size: usize,
    ) -> Result<Self, Vst3Error> {
        if block_size == 0 {
            return Err(Vst3Error::Unsupported("block_size must be non-zero".into()));
        }
        if !(sample_rate.is_finite() && sample_rate > 0.0) {
            return Err(Vst3Error::Unsupported(format!(
                "bad sample rate {sample_rate}"
            )));
        }
        let class = entry.classes.get(class_index).ok_or(Vst3Error::NoClass)?;

        let module = Vst3Module::open(&entry.path)?;
        let factory = module.factory()?;

        // Hand the factory our host application before it creates anything, so
        // plug-ins that look up host services at construction find them.
        let host = HostApplication::new("Ferrous Studio");
        factory.set_host_context(host.as_void());

        let component = factory.create_component(&class.cid)?;

        let init = component.initialize(host.as_void());
        if !succeeded(init) {
            return Err(Vst3Error::Instantiate(format!(
                "component initialize returned {init:#x}"
            )));
        }

        let processor = component
            .as_unknown()
            .query_interface(&com::iid::IAUDIOPROCESSOR)
            .and_then(|u| IAudioProcessor::from_unknown(&u))
            .ok_or_else(|| {
                Vst3Error::Unsupported("component does not implement IAudioProcessor".into())
            })?;

        if !succeeded(processor.can_process_sample_size(K_SAMPLE_32)) {
            return Err(Vst3Error::Unsupported(
                "plug-in does not support 32-bit float processing".into(),
            ));
        }

        // ── controller ──────────────────────────────────────────────────
        // A plug-in either splits component/controller (getControllerClassId
        // returns a class id we ask the factory for) or is single-component
        // (the same object implements IEditController).
        let mut controller_cid = FUID::NIL;
        let controller = if succeeded(component.get_controller_class_id(&mut controller_cid))
            && controller_cid.is_valid()
        {
            match factory.create_controller(&controller_cid) {
                Ok(c) => {
                    // A controller that refuses `initialize` is still usable for
                    // parameter reads on most plug-ins, so keep it rather than
                    // discarding the only view of the parameters we have.
                    c.initialize(host.as_void());
                    Some(c)
                }
                Err(_) => None,
            }
        } else {
            component
                .as_unknown()
                .query_interface(&com::iid::IEDITCONTROLLER)
                .and_then(|u| IEditController::from_unknown(&u))
        };

        let handler = ComponentHandler::new();
        if let Some(c) = controller.as_ref() {
            c.set_component_handler(handler.as_void());
        }

        // ── bus configuration ───────────────────────────────────────────
        let num_in_buses = component.get_bus_count(K_AUDIO, com::K_INPUT).max(0) as usize;
        let num_out_buses = component.get_bus_count(K_AUDIO, K_OUTPUT).max(0) as usize;
        if num_out_buses == 0 {
            return Err(Vst3Error::Unsupported(
                "plug-in exposes no audio output bus".into(),
            ));
        }

        // Read the real channel count of every audio bus. Assuming stereo is
        // how hosts corrupt memory on surround and mono plug-ins: the count in
        // `AudioBusBuffers::numChannels` must match what `getBusInfo` reported.
        let in_channels = bus_channels(&component, com::K_INPUT, num_in_buses);
        let out_channels = bus_channels(&component, K_OUTPUT, num_out_buses);

        // Activate the first main bus of each direction, plus anything the
        // plug-in flagged as default-active.
        for dir in [com::K_INPUT, K_OUTPUT] {
            let count = component.get_bus_count(K_AUDIO, dir).max(0);
            for index in 0..count {
                let mut bus = BusInfo::default();
                let mut want = index == 0;
                if succeeded(component.get_bus_info(K_AUDIO, dir, index, &mut bus)) {
                    if bus.bus_type == K_MAIN && bus.flags & com::BUS_FLAG_DEFAULT_ACTIVE != 0 {
                        want = true;
                    }
                }
                if want {
                    component.activate_bus(K_AUDIO, dir, index, true);
                }
            }
        }

        // ── setup ───────────────────────────────────────────────────────
        let mut setup = ProcessSetup {
            process_mode: K_REALTIME,
            symbolic_sample_size: K_SAMPLE_32,
            max_samples_per_block: block_size as i32,
            sample_rate: sample_rate as f64,
        };
        let setup_result = processor.setup_processing(&mut setup);
        if !succeeded(setup_result) {
            return Err(Vst3Error::Instantiate(format!(
                "setupProcessing returned {setup_result:#x}"
            )));
        }

        component.set_active(true);
        processor.set_processing(true);

        let latency = processor.get_latency_samples();
        let tail = processor.get_tail_samples();

        let params = read_parameters(controller.as_ref());

        let (vendor, version) = factory
            .classes()
            .iter()
            .find(|c| c.cid == class.cid)
            .map(|c| (c.vendor.clone(), c.version.clone()))
            .unwrap_or_default();

        let name = if class.name.is_empty() {
            entry.display_name()
        } else {
            class.name.clone()
        };

        let scratch = Scratch::new(in_channels, out_channels, block_size);

        Ok(Vst3Plugin {
            module,
            component,
            processor,
            controller,
            host,
            handler,
            name,
            vendor,
            version,
            sample_rate,
            block_size,
            latency,
            tail,
            params,
            active: true,
            playhead: 0,
            pending: Vec::with_capacity(16),
            num_in_buses,
            num_out_buses,
            scratch,
        })
    }

    /// The plug-in's display name.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// The vendor name, empty when the plug-in only publishes `PClassInfo`.
    pub fn vendor(&self) -> &str {
        &self.vendor
    }

    /// The version string, empty when the plug-in only publishes `PClassInfo`.
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Reported latency in samples, measured after activation.
    pub fn latency_samples(&self) -> u32 {
        self.latency
    }

    /// Reported tail length in samples (`kInfiniteTail` is `u32::MAX`).
    pub fn tail_samples(&self) -> u32 {
        self.tail
    }

    /// The sample rate the plug-in was set up for.
    pub fn sample_rate(&self) -> f32 {
        self.sample_rate
    }

    /// The maximum frames `process` will hand the plug-in.
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// A copy of the parameter list read at instantiation.
    pub fn parameters(&self) -> Vec<Vst3Parameter> {
        self.params.clone()
    }

    /// The parameter list in the shared `fs-plugin-api` shape.
    pub fn parameters_as_api(&self) -> Vec<api::ParamInfo> {
        self.params.iter().map(api::ParamInfo::from).collect()
    }

    /// Looks a parameter up by id.
    pub fn parameter(&self, id: u32) -> Option<&Vst3Parameter> {
        self.params.iter().find(|p| p.id == id)
    }

    /// `true` when the plug-in has an edit controller.
    pub fn has_controller(&self) -> bool {
        self.controller.is_some()
    }

    /// Sets a parameter to a normalised value and queues it for the next block.
    ///
    /// The controller is updated immediately so `get_parameter` reflects the
    /// change; the value is also forwarded to the processor through
    /// `ProcessData::inputParameterChanges` on the next `process` call, which is
    /// what split-architecture plug-ins actually listen to.
    pub fn set_parameter(&mut self, id: u32, normalized: f32) {
        let v = normalized.clamp(0.0, 1.0) as f64;
        if let Some(c) = self.controller.as_ref() {
            c.set_param_normalized(id, v);
        }
        // Replace rather than append: only the latest value in a block matters.
        if let Some(slot) = self.pending.iter_mut().find(|(pid, _)| *pid == id) {
            slot.1 = v as f32;
        } else {
            self.pending.push((id, v as f32));
        }
    }

    /// Reads a parameter's current normalised value.
    pub fn get_parameter(&self, id: u32) -> f32 {
        match self.controller.as_ref() {
            Some(c) => c.get_param_normalized(id) as f32,
            None => self
                .params
                .iter()
                .find(|p| p.id == id)
                .map(|p| p.default as f32)
                .unwrap_or(0.0),
        }
    }

    /// The plug-in's own human-readable rendering of a parameter value, e.g.
    /// `"-6.0 dB"`.
    pub fn parameter_display(&self, id: u32, normalized: f32) -> String {
        let Some(c) = self.controller.as_ref() else {
            return format!("{normalized:.3}");
        };
        let mut buf: com::String128 = [0u16; 128];
        let r = c.get_param_string_by_value(id, normalized.clamp(0.0, 1.0) as f64, &mut buf);
        if succeeded(r) {
            let s = read_char16(&buf);
            if !s.is_empty() {
                return s;
            }
        }
        format!("{normalized:.3}")
    }

    /// Activates or deactivates the plug-in.
    ///
    /// Deactivating stops the DSP and lets the plug-in free its internal
    /// buffers; `process` becomes a no-op until reactivated.
    pub fn set_active(&mut self, active: bool) {
        if active == self.active {
            return;
        }
        if active {
            self.component.set_active(true);
            self.processor.set_processing(true);
            self.active = true;
        } else {
            self.processor.set_processing(false);
            self.component.set_active(false);
            self.active = false;
        }
    }

    /// `true` while the plug-in is active and will process audio.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Processes one block in place.
    ///
    /// `left` and `right` are deinterleaved channel buffers of equal length.
    /// `position_beats` is the transport position in quarter notes and `bpm` the
    /// tempo; both are passed through [`ProcessContext`] so tempo-synced
    /// plug-ins (delays, LFOs) stay locked.
    ///
    /// If the slices are shorter than `block_size` only that many frames are
    /// processed. If they differ in length the shorter one wins. A zero-length
    /// block, a deactivated plug-in, or a plug-in that refuses the block all
    /// return quietly rather than panicking.
    pub fn process(&mut self, left: &mut [f32], right: &mut [f32], position_beats: f64, bpm: f64) {
        let frames = left.len().min(right.len()).min(self.block_size);
        if frames == 0 || !self.active || self.num_out_buses == 0 {
            return;
        }
        let block = self.block_size;

        // ── output buses ────────────────────────────────────────────────
        // Bus 0, channels 0 and 1 are the caller's buffers. Every other
        // channel — extra channels on bus 0, and every channel of every
        // additional bus — renders into scratch memory so the plug-in never
        // writes somewhere invalid.
        for bus in 0..self.num_out_buses {
            let off = self.scratch.out_offsets[bus];
            let nch = self.scratch.out_channels[bus];
            for c in 0..nch {
                let ptr = if bus == 0 && c == 0 {
                    left.as_mut_ptr()
                } else if bus == 0 && c == 1 {
                    right.as_mut_ptr()
                } else {
                    let base = (off + c) * block;
                    self.scratch.out_samples[base..base + block].as_mut_ptr()
                };
                self.scratch.out_ch[off + c] = ptr;
            }
            self.scratch.out_buses[bus] = AudioBusBuffers {
                num_channels: nch as i32,
                silence_flags: 0,
                channel_buffers: self.scratch.out_ch[off..].as_mut_ptr(),
            };
        }

        // ── input buses ─────────────────────────────────────────────────
        // This host has no input signal path, so every input bus is fed
        // silence. Instruments ignore them; effects will process silence.
        for bus in 0..self.num_in_buses {
            let off = self.scratch.in_offsets[bus];
            let nch = self.scratch.in_channels[bus];
            for c in 0..nch {
                let base = (off + c) * block;
                self.scratch.in_ch[off + c] =
                    self.scratch.in_samples[base..base + block].as_mut_ptr();
            }
            self.scratch.in_buses[bus] = AudioBusBuffers {
                num_channels: nch as i32,
                silence_flags: if nch >= 64 {
                    u64::MAX
                } else {
                    (1u64 << nch) - 1
                },
                channel_buffers: self.scratch.in_ch[off..].as_mut_ptr(),
            };
        }

        // ── transport ───────────────────────────────────────────────────
        let mut ctx = ProcessContext::default();
        ctx.sample_rate = self.sample_rate as f64;
        ctx.state = K_PLAYING
            | K_TEMPO_VALID
            | K_PROJECT_TIME_MUSIC_VALID
            | K_TIME_SIG_VALID
            | K_BAR_POSITION_VALID;
        ctx.tempo = if bpm.is_finite() && bpm > 0.0 {
            bpm
        } else {
            120.0
        };
        ctx.project_time_music = if position_beats.is_finite() {
            position_beats
        } else {
            0.0
        };
        ctx.project_time_samples = if bpm.is_finite() && bpm > 0.0 {
            (position_beats * 60.0 / bpm * self.sample_rate as f64) as i64
        } else {
            self.playhead
        };
        ctx.bar_position_music = (ctx.project_time_music / 4.0).floor() * 4.0;
        ctx.time_sig_numerator = 4;
        ctx.time_sig_denominator = 4;
        self.playhead = ctx.project_time_samples.saturating_add(frames as i64);

        // ── parameter changes ───────────────────────────────────────────
        let changes = ParamChanges::from_pairs(&self.pending);
        self.pending.clear();

        let mut data = ProcessData {
            process_mode: K_REALTIME,
            symbolic_sample_size: K_SAMPLE_32,
            num_samples: frames as i32,
            num_inputs: self.num_in_buses as i32,
            num_outputs: self.num_out_buses as i32,
            inputs: if self.num_in_buses == 0 {
                std::ptr::null_mut()
            } else {
                self.scratch.in_buses.as_mut_ptr()
            },
            outputs: self.scratch.out_buses.as_mut_ptr(),
            input_parameter_changes: changes
                .as_ref()
                .map(|c| c.as_void())
                .unwrap_or(std::ptr::null_mut()),
            output_parameter_changes: std::ptr::null_mut(),
            input_events: std::ptr::null_mut(),
            output_events: std::ptr::null_mut(),
            process_context: &mut ctx,
        };

        // The return value is advisory: a plug-in that reports failure has
        // still been called correctly and we simply leave the buffer alone.
        let _ = self.processor.process(&mut data);
        drop(changes);
    }

    /// Serialises the plug-in's state.
    ///
    /// Layout: `b"FSV3"`, `u32` component-state length, component bytes, then —
    /// only when the plug-in has a *separate* controller — `u32` controller
    /// length followed by its bytes. Returns an empty vector when the plug-in
    /// produces nothing, which is a legitimate answer for a stateless plug-in.
    pub fn save_state(&mut self) -> Vec<u8> {
        let mut out = Vec::with_capacity(64);
        out.extend_from_slice(b"FSV3");

        let comp = MemoryStream::new_writable();
        let r = self.component.get_state(comp.as_void());
        let comp_bytes = if succeeded(r) {
            MemoryStream::contents(&comp)
        } else {
            Vec::new()
        };
        out.extend_from_slice(&(comp_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&comp_bytes);

        let ctrl_bytes = match self.controller.as_ref() {
            Some(c) => {
                let s = MemoryStream::new_writable();
                if succeeded(c.get_state(s.as_void())) {
                    MemoryStream::contents(&s)
                } else {
                    Vec::new()
                }
            }
            None => Vec::new(),
        };
        out.extend_from_slice(&(ctrl_bytes.len() as u32).to_le_bytes());
        out.extend_from_slice(&ctrl_bytes);

        out
    }

    /// Restores state produced by [`Vst3Plugin::save_state`].
    ///
    /// A buffer without the `FSV3` header is treated as a bare component-state
    /// blob, so state saved by another host still loads.
    pub fn load_state(&mut self, data: &[u8]) {
        let (comp, ctrl) = if data.len() >= 4 && &data[..4] == b"FSV3" {
            parse_state(data).unwrap_or((Vec::new(), Vec::new()))
        } else {
            (data.to_vec(), Vec::new())
        };

        if !comp.is_empty() {
            let stream = MemoryStream::from_bytes(&comp);
            self.component.set_state(stream.as_void());
            if let Some(c) = self.controller.as_ref() {
                let s = MemoryStream::from_bytes(&comp);
                c.set_component_state(s.as_void());
            }
        }
        if !ctrl.is_empty() {
            if let Some(c) = self.controller.as_ref() {
                let s = MemoryStream::from_bytes(&ctrl);
                c.set_state(s.as_void());
            }
        }
        // Values may have moved; refresh the cached list's defaults view.
        self.params = read_parameters(self.controller.as_ref());
    }

    /// How many times the plug-in asked the host to restart it.
    ///
    /// A real host would react to this by re-querying latency and bus layout.
    pub fn restart_requests(&self) -> i32 {
        ComponentHandler::restart_count(&self.handler)
    }

    /// The `IHostApplication` object, for plug-ins that ask for it directly.
    pub fn host_object(&self) -> *mut std::ffi::c_void {
        self.host.as_void()
    }

    /// The bundle this plug-in was loaded from.
    pub fn bundle_path(&self) -> &Path {
        self.module.path()
    }
}

impl fmt::Debug for Vst3Plugin {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Vst3Plugin")
            .field("name", &self.name)
            .field("vendor", &self.vendor)
            .field("version", &self.version)
            .field("latency", &self.latency)
            .field("tail", &self.tail)
            .field("params", &self.params.len())
            .finish()
    }
}

impl Drop for Vst3Plugin {
    fn drop(&mut self) {
        // Order matters: stop the DSP, deactivate, terminate the controller and
        // the component, and only then let `module` unload the library.
        self.processor.set_processing(false);
        self.component.set_active(false);
        if let Some(c) = self.controller.as_ref() {
            c.set_component_handler(std::ptr::null_mut());
            c.terminate();
        }
        self.component.terminate();
    }
}

/// Reads the reported channel count of every audio bus in one direction.
///
/// A bus whose `getBusInfo` fails is recorded as zero channels, which makes the
/// plug-in receive a zero-channel bus rather than a wrongly-sized one.
fn bus_channels(component: &IComponent, dir: com::BusDirection, count: usize) -> Vec<usize> {
    let mut out = Vec::with_capacity(count);
    for index in 0..count as i32 {
        let mut bus = BusInfo::default();
        let n = if succeeded(component.get_bus_info(K_AUDIO, dir, index, &mut bus)) {
            bus.channel_count.max(0) as usize
        } else {
            0
        };
        out.push(n);
    }
    // A plug-in that reports a zero-channel main output bus has not finished
    // describing itself. Wire the caller's stereo pair anyway rather than
    // silently rendering into nothing.
    if dir == K_OUTPUT {
        if let Some(first) = out.first_mut() {
            if *first == 0 {
                *first = 2;
            }
        }
    }
    out
}

/// Reads the full parameter list from a controller.
fn read_parameters(controller: Option<&IEditController>) -> Vec<Vst3Parameter> {
    let Some(c) = controller else {
        return Vec::new();
    };
    let count = c.get_parameter_count();
    if count <= 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(count as usize);
    for index in 0..count {
        let mut info = ParameterInfo::default();
        if !succeeded(c.get_parameter_info(index, &mut info)) {
            continue;
        }
        if info.id == com::K_NO_PARAM_ID {
            continue;
        }
        out.push(Vst3Parameter {
            id: info.id,
            name: read_char16(&info.title),
            unit: read_char16(&info.units),
            default: info.default_normalized_value,
            step_count: info.step_count,
            flags: info.flags,
        });
    }
    out
}

/// Parses the `FSV3` state container.
fn parse_state(data: &[u8]) -> Option<(Vec<u8>, Vec<u8>)> {
    let mut at = 4usize;
    let take = |at: &mut usize, data: &[u8]| -> Option<Vec<u8>> {
        if *at + 4 > data.len() {
            return None;
        }
        let len = u32::from_le_bytes(data[*at..*at + 4].try_into().ok()?) as usize;
        *at += 4;
        if *at + len > data.len() {
            return None;
        }
        let v = data[*at..*at + len].to_vec();
        *at += len;
        Some(v)
    };
    let comp = take(&mut at, data)?;
    let ctrl = take(&mut at, data).unwrap_or_default();
    Some((comp, ctrl))
}

/* ════════════════════════════════ tests ═════════════════════════════════ */

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{fake_bundle, TempDir};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[test]
    fn scan_of_a_nonexistent_directory_is_empty() {
        let dir = TempDir::new("scan-missing");
        let gone = dir.path().join("does-not-exist");
        assert!(Vst3Host::scan(&gone).is_empty());
    }

    #[test]
    fn scan_finds_a_fake_bundle_without_panicking() {
        let dir = TempDir::new("scan-fake");
        let bundle = fake_bundle(dir.path(), "Fake Amp");

        let entries = Vst3Host::scan(dir.path());
        assert_eq!(entries.len(), 1, "expected the fake bundle to be listed");
        assert_eq!(entries[0].path, bundle);
        // No shared library inside, so no classes — but the entry survives.
        assert!(entries[0].classes.is_empty());
        assert_eq!(entries[0].display_name(), "Fake Amp");
    }

    #[test]
    fn instantiate_on_a_fake_bundle_returns_err() {
        let dir = TempDir::new("instantiate-fake");
        fake_bundle(dir.path(), "Fake Amp");
        let entries = Vst3Host::scan(dir.path());
        let err = Vst3Plugin::instantiate(&entries[0], 0, 48_000.0, 512)
            .expect_err("a bundle with no binary cannot be instantiated");
        assert!(matches!(err, Vst3Error::NoClass), "got {err:?}");
    }

    #[test]
    fn instantiate_rejects_out_of_range_class_index() {
        let entry = Vst3Entry {
            path: PathBuf::from("/nonexistent/Foo.vst3"),
            classes: Vec::new(),
        };
        let err = Vst3Plugin::instantiate(&entry, 0, 48_000.0, 512).unwrap_err();
        assert_eq!(err, Vst3Error::NoClass);
        let err = Vst3Plugin::instantiate(&entry, 7, 48_000.0, 512).unwrap_err();
        assert_eq!(err, Vst3Error::NoClass);
    }

    #[test]
    fn instantiate_rejects_bad_setup_parameters() {
        let entry = Vst3Entry {
            path: PathBuf::from("/nonexistent/Foo.vst3"),
            classes: vec![ClassInfo {
                cid: FUID::NIL,
                name: "Foo".into(),
                vendor: String::new(),
                version: String::new(),
                category: com::K_AUDIO_EFFECT_CLASS.into(),
                subcategories: String::new(),
                cardinality: com::K_MANY_INSTANCES,
            }],
        };
        assert!(matches!(
            Vst3Plugin::instantiate(&entry, 0, 48_000.0, 0),
            Err(Vst3Error::Unsupported(_))
        ));
        assert!(matches!(
            Vst3Plugin::instantiate(&entry, 0, 0.0, 512),
            Err(Vst3Error::Unsupported(_))
        ));
        // A class that exists but whose bundle is not there fails at load.
        assert!(matches!(
            Vst3Plugin::instantiate(&entry, 0, 48_000.0, 512),
            Err(Vst3Error::Load(_))
        ));
    }

    #[test]
    fn error_display_covers_every_variant() {
        let cases = [
            Vst3Error::Load("x".into()),
            Vst3Error::NoFactory,
            Vst3Error::NoClass,
            Vst3Error::Instantiate("x".into()),
            Vst3Error::Unsupported("x".into()),
            Vst3Error::Io("x".into()),
        ];
        for e in cases {
            assert!(!e.to_string().is_empty());
        }
    }

    #[test]
    fn parameter_maps_onto_the_shared_api() {
        let p = Vst3Parameter {
            id: 42,
            name: "Gain".into(),
            unit: "dB".into(),
            default: 0.5,
            step_count: 0,
            flags: com::PARAM_FLAG_CAN_AUTOMATE,
        };
        let a: api::ParamInfo = (&p).into();
        assert_eq!(a.id, 42);
        assert_eq!(a.name, "Gain");
        assert_eq!(a.unit, "dB");
        assert_eq!(a.default, 0.5);
        assert!(a.flags & api::PARAM_AUTOMATABLE != 0);
        assert!(a.flags & api::PARAM_STEPPED == 0);
    }

    #[test]
    fn state_container_round_trips() {
        let blob = {
            let mut v = Vec::new();
            v.extend_from_slice(b"FSV3");
            v.extend_from_slice(&3u32.to_le_bytes());
            v.extend_from_slice(&[1, 2, 3]);
            v.extend_from_slice(&2u32.to_le_bytes());
            v.extend_from_slice(&[9, 8]);
            v
        };
        let (c, t) = parse_state(&blob).expect("valid container");
        assert_eq!(c, vec![1, 2, 3]);
        assert_eq!(t, vec![9, 8]);

        // Truncated containers must not panic.
        assert!(parse_state(b"FSV3").is_none());
        assert!(parse_state(b"FSV3\x05\x00\x00\x00\x01").is_none());
    }

    /// Walks every safe entry point on the failure paths. None of these may
    /// panic, and none may be reached through `unsafe`.
    #[test]
    fn no_safe_api_panics_on_errored_paths() {
        let result = catch_unwind(AssertUnwindSafe(|| {
            let dir = TempDir::new("stress");
            fake_bundle(dir.path(), "Broken Unit");
            let entries = Vst3Host::scan(dir.path());
            assert_eq!(entries.len(), 1);

            for entry in &entries {
                let _ = entry.display_name();
                let _ = &entry.classes;
                for idx in 0..3 {
                    let outcome = Vst3Plugin::instantiate(entry, idx, 44_100.0, 256);
                    match outcome {
                        Ok(_) => {}
                        Err(e) => {
                            let _ = e.to_string();
                            let _ = format!("{e:?}");
                        }
                    }
                }
            }

            // Scanning nonsense paths must be silent, not loud.
            for p in ["", "/", "/dev/null", "/proc/self/mem"] {
                let _ = Vst3Host::scan(Path::new(p));
            }
            let _ = Vst3Host::scan_all(&[]);
            let _ = Vst3Host::scan_all(&[dir.path().to_path_buf(), PathBuf::from("/nope")]);
        }));
        assert!(result.is_ok(), "a safe API panicked");
    }
}
