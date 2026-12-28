//! `studio.ferrous.rack` — a modular container for other plugins.
//!
//! A rack holds up to [`MAX_MODULES`] module slots. Each module is a plugin id
//! plus a parameter snapshot, and modules are wired together through
//! [`RackConnection`]s between [`RackNode`]s. The graph is a DAG and is
//! processed one block at a time in topological order.
//!
//! Patches can be saved with [`patch_to_string`] and restored with
//! [`patch_from_string`].

use std::fmt::Write as _;

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_READONLY, PARAM_STEPPED,
};

/// Maximum number of modules a single rack can hold.
pub const MAX_MODULES: usize = 32;

/// Maximum frames processed in one internal block.
pub const MAX_FRAMES: usize = 1024;

/// Version tag written at the top of a serialised patch.
pub const PATCH_FORMAT_VERSION: u32 = 1;

/// A point in the rack graph: the rack input, the rack output, or a module.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RackNode {
    /// The audio entering the rack.
    Input,
    /// The audio leaving the rack.
    Output,
    /// One module slot, addressed by index into [`RackPatch::modules`].
    Module {
        /// Slot index.
        slot: usize,
    },
}

/// A directed, gain-scaled link between two rack nodes.
#[derive(Debug, Clone, PartialEq)]
pub struct RackConnection {
    /// Source node.
    pub from: RackNode,
    /// Destination node.
    pub to: RackNode,
    /// Linear gain applied to the signal on this link.
    pub gain: f32,
}

/// One module slot: a plugin id, its parameter snapshot and a bypass flag.
#[derive(Debug, Clone, PartialEq)]
pub struct RackModule {
    /// Registered plugin id, e.g. `"studio.ferrous.gain"`.
    pub plugin_id: String,
    /// Parameter snapshot as `(id, value)` pairs, applied on build.
    pub params: Vec<(u32, f32)>,
    /// When true the module is skipped and its input is passed through.
    pub bypass: bool,
}

/// A complete rack patch: modules and the connections between them.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RackPatch {
    /// Module slots, in display order.
    pub modules: Vec<RackModule>,
    /// Directed connections.
    pub connections: Vec<RackConnection>,
}

impl RackPatch {
    /// An empty patch.
    pub fn new() -> Self {
        Self::default()
    }
}

/* ───────────────────────────── serialisation ─────────────────────────── */

fn node_token(node: RackNode) -> String {
    match node {
        RackNode::Input => String::from("in"),
        RackNode::Output => String::from("out"),
        RackNode::Module { slot } => format!("m{slot}"),
    }
}

fn parse_node(token: &str) -> Result<RackNode, String> {
    match token {
        "in" => Ok(RackNode::Input),
        "out" => Ok(RackNode::Output),
        other => {
            let digits = other
                .strip_prefix('m')
                .ok_or_else(|| format!("bad node token `{other}`"))?;
            let slot: usize = digits
                .parse()
                .map_err(|_| format!("bad module slot in `{other}`"))?;
            if slot >= MAX_MODULES {
                return Err(format!("module slot {slot} out of range"));
            }
            Ok(RackNode::Module { slot })
        }
    }
}

/// Serialises a patch to the crate's line-oriented text format.
///
/// The format is:
///
/// ```text
/// fsrack 1
/// module <slot> <plugin-id>
/// param <slot> <param-id> <value>
/// bypass <slot> <0|1>
/// connect <from-node> <to-node> <gain>
/// ```
///
/// Nodes are `in`, `out` or `m<slot>`.
pub fn patch_to_string(patch: &RackPatch) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "fsrack {PATCH_FORMAT_VERSION}");
    for (slot, module) in patch.modules.iter().enumerate() {
        let _ = writeln!(out, "module {slot} {}", module.plugin_id);
        for &(id, value) in &module.params {
            let _ = writeln!(out, "param {slot} {id} {value:.6}");
        }
        let _ = writeln!(out, "bypass {slot} {}", u8::from(module.bypass));
    }
    for connection in &patch.connections {
        let _ = writeln!(
            out,
            "connect {} {} {:.6}",
            node_token(connection.from),
            node_token(connection.to),
            connection.gain
        );
    }
    out
}

/// Parses a patch produced by [`patch_to_string`].
pub fn patch_from_string(text: &str) -> Result<RackPatch, String> {
    let mut patch = RackPatch::new();
    let mut saw_header = false;
    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let keyword = parts.next().unwrap_or_default();
        let err = |msg: &str| format!("line {}: {msg}", line_no + 1);
        match keyword {
            "fsrack" => {
                let version: u32 = parts
                    .next()
                    .ok_or_else(|| err("missing format version"))?
                    .parse()
                    .map_err(|_| err("bad format version"))?;
                if version != PATCH_FORMAT_VERSION {
                    return Err(err("unsupported patch version"));
                }
                if parts.next().is_some() {
                    return Err(err("trailing tokens after version"));
                }
                saw_header = true;
            }
            "module" => {
                let slot: usize = parts
                    .next()
                    .ok_or_else(|| err("missing module slot"))?
                    .parse()
                    .map_err(|_| err("bad module slot"))?;
                let plugin_id = parts
                    .next()
                    .ok_or_else(|| err("missing plugin id"))?
                    .to_string();
                if parts.next().is_some() {
                    return Err(err("trailing tokens after plugin id"));
                }
                if slot != patch.modules.len() {
                    return Err(err("module slots must be declared in order from 0"));
                }
                if slot >= MAX_MODULES {
                    return Err(err("too many modules"));
                }
                patch.modules.push(RackModule {
                    plugin_id,
                    params: Vec::new(),
                    bypass: false,
                });
            }
            "param" => {
                let slot: usize = parts
                    .next()
                    .ok_or_else(|| err("missing param slot"))?
                    .parse()
                    .map_err(|_| err("bad param slot"))?;
                let id: u32 = parts
                    .next()
                    .ok_or_else(|| err("missing param id"))?
                    .parse()
                    .map_err(|_| err("bad param id"))?;
                let value: f32 = parts
                    .next()
                    .ok_or_else(|| err("missing param value"))?
                    .parse()
                    .map_err(|_| err("bad param value"))?;
                if !value.is_finite() {
                    return Err(err("param value is not finite"));
                }
                let module = patch
                    .modules
                    .get_mut(slot)
                    .ok_or_else(|| err("param references an unknown module"))?;
                module.params.push((id, value));
            }
            "bypass" => {
                let slot: usize = parts
                    .next()
                    .ok_or_else(|| err("missing bypass slot"))?
                    .parse()
                    .map_err(|_| err("bad bypass slot"))?;
                let flag: u8 = parts
                    .next()
                    .ok_or_else(|| err("missing bypass flag"))?
                    .parse()
                    .map_err(|_| err("bad bypass flag"))?;
                let module = patch
                    .modules
                    .get_mut(slot)
                    .ok_or_else(|| err("bypass references an unknown module"))?;
                module.bypass = flag != 0;
            }
            "connect" => {
                let from = parse_node(parts.next().ok_or_else(|| err("missing source"))?)
                    .map_err(|m| err(&m))?;
                let to = parse_node(parts.next().ok_or_else(|| err("missing destination"))?)
                    .map_err(|m| err(&m))?;
                let gain: f32 = parts
                    .next()
                    .ok_or_else(|| err("missing connection gain"))?
                    .parse()
                    .map_err(|_| err("bad connection gain"))?;
                if !gain.is_finite() {
                    return Err(err("connection gain is not finite"));
                }
                patch.connections.push(RackConnection { from, to, gain });
            }
            other => return Err(err(&format!("unknown keyword `{other}`"))),
        }
    }
    if !saw_header {
        return Err(String::from("missing fsrack header"));
    }
    Ok(patch)
}

/* ────────────────────────────── plugin ───────────────────────────────── */

/// Plugin descriptor for `studio.ferrous.rack`.
pub struct RackPlugin {
    info: PluginInfo,
}

impl Default for RackPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl RackPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.rack"),
                name: String::from("Rack"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Modular container: patch other plugins into a DAG and process them in topological order.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Modules"),
                        unit: String::new(),
                        min: 0.0,
                        max: MAX_MODULES as f32,
                        default: 0.0,
                        flags: PARAM_READONLY,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Bypass"),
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

impl Plugin for RackPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(RackProcessor::new())
    }
}

/// Live rack instance.
pub struct RackProcessor {
    patch: RackPatch,
    processors: Vec<Box<dyn Processor>>,
    slot_index: [Option<usize>; MAX_MODULES],
    order: Vec<usize>,
    buffers_l: Vec<Vec<f32>>,
    buffers_r: Vec<Vec<f32>>,
    input_l: Vec<f32>,
    input_r: Vec<f32>,
    output_l: Vec<f32>,
    output_r: Vec<f32>,
    acc_l: Vec<f32>,
    acc_r: Vec<f32>,
    sample_rate: f32,
    bypass: bool,
}

impl Default for RackProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl RackProcessor {
    /// Creates an empty rack.
    pub fn new() -> Self {
        Self {
            patch: RackPatch::new(),
            processors: Vec::new(),
            slot_index: [None; MAX_MODULES],
            order: Vec::new(),
            buffers_l: (0..MAX_MODULES).map(|_| vec![0.0; MAX_FRAMES]).collect(),
            buffers_r: (0..MAX_MODULES).map(|_| vec![0.0; MAX_FRAMES]).collect(),
            input_l: vec![0.0; MAX_FRAMES],
            input_r: vec![0.0; MAX_FRAMES],
            output_l: vec![0.0; MAX_FRAMES],
            output_r: vec![0.0; MAX_FRAMES],
            acc_l: vec![0.0; MAX_FRAMES],
            acc_r: vec![0.0; MAX_FRAMES],
            sample_rate: 48_000.0,
            bypass: false,
        }
    }

    /// The patch currently loaded.
    pub fn patch(&self) -> &RackPatch {
        &self.patch
    }

    /// Sets a module parameter, updating both the patch and the live instance.
    ///
    /// `module` is an index into [`RackPatch::modules`].
    pub fn set_param(&mut self, module: usize, id: u32, value: f32) {
        if let Some(entry) = self.patch.modules.get_mut(module) {
            match entry.params.iter_mut().find(|(pid, _)| *pid == id) {
                Some(slot) => slot.1 = value,
                None => entry.params.push((id, value)),
            }
        }
        if let Some(processor) = self.processors.get_mut(module) {
            processor.set_param(id, value);
        }
    }

    /// Sets the bypass flag of a module.
    pub fn set_module_bypass(&mut self, module: usize, bypass: bool) {
        if let Some(entry) = self.patch.modules.get_mut(module) {
            entry.bypass = bypass;
        }
    }

    /// Rebuilds the live processor graph from `patch`.
    ///
    /// Returns an error when the patch references an unknown plugin, an
    /// out-of-range slot, or contains a cycle.
    pub fn build_from(
        &mut self,
        patch: &RackPatch,
        registry: &Registry,
        sample_rate: f32,
    ) -> Result<(), String> {
        if patch.modules.len() > MAX_MODULES {
            return Err(format!(
                "rack holds at most {MAX_MODULES} modules, patch has {}",
                patch.modules.len()
            ));
        }
        let mut slot_index = [None; MAX_MODULES];
        for (index, module) in patch.modules.iter().enumerate() {
            if slot_index[index].is_some() {
                return Err(format!("duplicate module slot {index}"));
            }
            slot_index[index] = Some(index);
            if registry.find(&module.plugin_id).is_none() {
                return Err(format!("plugin `{}` is not registered", module.plugin_id));
            }
        }
        let order = topological_order(patch)?;

        self.processors.clear();
        for module in &patch.modules {
            let factory = registry
                .find(&module.plugin_id)
                .ok_or_else(|| format!("plugin `{}` is not registered", module.plugin_id))?;
            let mut processor = factory.create();
            processor.prepare(sample_rate, MAX_FRAMES);
            for &(id, value) in &module.params {
                processor.set_param(id, value);
            }
            self.processors.push(processor);
        }

        self.patch = patch.clone();
        self.slot_index = slot_index;
        self.order = order;
        self.sample_rate = sample_rate;
        Ok(())
    }

    fn module_index(&self, slot: usize) -> Option<usize> {
        self.slot_index.get(slot).copied().flatten()
    }
}

/// Kahn topological sort over module nodes. Returns `Err` on a cycle.
fn topological_order(patch: &RackPatch) -> Result<Vec<usize>, String> {
    let count = patch.modules.len();
    for connection in &patch.connections {
        for node in [connection.from, connection.to] {
            if let RackNode::Module { slot } = node {
                if slot >= count {
                    return Err(format!("connection references missing module slot {slot}"));
                }
            }
        }
        if connection.from == RackNode::Output {
            return Err(String::from("rack output cannot be a source"));
        }
        if connection.to == RackNode::Input {
            return Err(String::from("rack input cannot be a destination"));
        }
    }

    let mut indegree = vec![0usize; count];
    let mut edges: Vec<Vec<usize>> = vec![Vec::new(); count];
    for connection in &patch.connections {
        if let (RackNode::Module { slot: from }, RackNode::Module { slot: to }) =
            (connection.from, connection.to)
        {
            edges[from].push(to);
            indegree[to] += 1;
        }
    }

    let mut queue: Vec<usize> = (0..count).filter(|&i| indegree[i] == 0).collect();
    let mut order = Vec::with_capacity(count);
    let mut head = 0;
    while head < queue.len() {
        let node = queue[head];
        head += 1;
        order.push(node);
        for &next in &edges[node] {
            indegree[next] -= 1;
            if indegree[next] == 0 {
                queue.push(next);
            }
        }
    }
    if order.len() != count {
        return Err(String::from("rack patch contains a cycle"));
    }
    Ok(order)
}

impl Processor for RackProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate;
        for processor in &mut self.processors {
            processor.prepare(sample_rate, MAX_FRAMES);
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        if self.bypass {
            return;
        }
        let total = buffer.frames();
        let mut offset = 0;
        while offset < total {
            let frames = (total - offset).min(MAX_FRAMES);
            let ctx = ProcessContext { frames, ..*ctx };

            self.input_l[..frames].copy_from_slice(&buffer.left[offset..offset + frames]);
            self.input_r[..frames].copy_from_slice(&buffer.right[offset..offset + frames]);
            self.output_l[..frames].fill(0.0);
            self.output_r[..frames].fill(0.0);

            for order_index in 0..self.order.len() {
                let module = self.order[order_index];
                self.acc_l[..frames].fill(0.0);
                self.acc_r[..frames].fill(0.0);

                let connections = &self.patch.connections;
                for connection in connections {
                    if connection.to != (RackNode::Module { slot: module }) {
                        continue;
                    }
                    let gain = connection.gain;
                    match connection.from {
                        RackNode::Input => {
                            for i in 0..frames {
                                self.acc_l[i] += self.input_l[i] * gain;
                                self.acc_r[i] += self.input_r[i] * gain;
                            }
                        }
                        RackNode::Module { slot: source } => {
                            let Some(source_index) = self.module_index(source) else {
                                continue;
                            };
                            let source_l = &self.buffers_l[source_index];
                            let source_r = &self.buffers_r[source_index];
                            for i in 0..frames {
                                self.acc_l[i] += source_l[i] * gain;
                                self.acc_r[i] += source_r[i] * gain;
                            }
                        }
                        RackNode::Output => {}
                    }
                }

                let bypassed = self
                    .patch
                    .modules
                    .get(module)
                    .map(|m| m.bypass)
                    .unwrap_or(false);
                self.buffers_l[module][..frames].copy_from_slice(&self.acc_l[..frames]);
                self.buffers_r[module][..frames].copy_from_slice(&self.acc_r[..frames]);
                if !bypassed {
                    if let Some(processor) = self.processors.get_mut(module) {
                        let left = &mut self.buffers_l[module];
                        let right = &mut self.buffers_r[module];
                        let audio = AudioBuffer {
                            left: &mut left[..frames],
                            right: &mut right[..frames],
                        };
                        processor.process(audio, &ctx);
                    }
                }
            }

            let connections = &self.patch.connections;
            for connection in connections {
                if connection.to != RackNode::Output {
                    continue;
                }
                let gain = connection.gain;
                match connection.from {
                    RackNode::Input => {
                        for i in 0..frames {
                            self.output_l[i] += self.input_l[i] * gain;
                            self.output_r[i] += self.input_r[i] * gain;
                        }
                    }
                    RackNode::Module { slot } => {
                        let Some(index) = self.module_index(slot) else {
                            continue;
                        };
                        let source_l = &self.buffers_l[index];
                        let source_r = &self.buffers_r[index];
                        for i in 0..frames {
                            self.output_l[i] += source_l[i] * gain;
                            self.output_r[i] += source_r[i] * gain;
                        }
                    }
                    RackNode::Output => {}
                }
            }

            buffer.left[offset..offset + frames].copy_from_slice(&self.output_l[..frames]);
            buffer.right[offset..offset + frames].copy_from_slice(&self.output_r[..frames]);
            offset += frames;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id == 1 {
            self.bypass = value >= 0.5;
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.patch.modules.len() as f32,
            1 => {
                if self.bypass {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for processor in &mut self.processors {
            processor.reset();
        }
    }
}
