//! `studio.ferrous.zge_visualizer` — scene-graph generator.
//!
//! Audio passes through untouched. The processor turns the audio level, the
//! spectrum and the transport position into a bounded list of drawable
//! primitives. The app rasterises them; nothing here knows about a GPU.
//!
//! Eight presets are implemented as original geometry generators. Every scene
//! is capped at [`MAX_NODES`] primitives and every coordinate is finite.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::{smooth, stepped};

/// Parameter id: preset selector `0..=7`.
pub const P_PRESET: u32 = 0;
/// Parameter id: overall intensity `0..=2`.
pub const P_INTENSITY: u32 = 1;
/// Parameter id: animation speed `0..=4`.
pub const P_SPEED: u32 = 2;
/// Parameter id: complexity `1..=8`.
pub const P_COMPLEXITY: u32 = 3;
/// Parameter id: base hue `0..=1`.
pub const P_HUE: u32 = 4;
/// Parameter id: saturation `0..=1`.
pub const P_SATURATION: u32 = 5;
/// Parameter id: background mode `0..=2`.
pub const P_BACKGROUND: u32 = 6;
/// Parameter id: camera zoom `0.25..=4`.
pub const P_ZOOM: u32 = 7;
/// Parameter id: node limit `16..=512`.
pub const P_NODE_LIMIT: u32 = 8;

/// Hard cap on primitives in one scene.
pub const MAX_NODES: usize = 512;

/// One drawable primitive in scene space, origin top-left.
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// Axis-aligned filled rectangle.
    Rect {
        /// Left edge.
        x: f32,
        /// Top edge.
        y: f32,
        /// Width.
        w: f32,
        /// Height.
        h: f32,
        /// Linear RGBA.
        color: [f32; 4],
    },
    /// Filled circle.
    Circle {
        /// Centre X.
        x: f32,
        /// Centre Y.
        y: f32,
        /// Radius.
        r: f32,
        /// Linear RGBA.
        color: [f32; 4],
    },
    /// Stroked line segment.
    Line {
        /// Start X.
        x1: f32,
        /// Start Y.
        y1: f32,
        /// End X.
        x2: f32,
        /// End Y.
        y2: f32,
        /// Stroke width in pixels.
        width: f32,
        /// Linear RGBA.
        color: [f32; 4],
    },
    /// Single line of text.
    Text {
        /// Baseline X.
        x: f32,
        /// Baseline Y.
        y: f32,
        /// Point size.
        size: f32,
        /// The string to draw.
        content: String,
        /// Linear RGBA.
        color: [f32; 4],
    },
}

impl Node {
    /// True when every numeric field is finite.
    pub fn is_finite(&self) -> bool {
        match self {
            Node::Rect { x, y, w, h, color } => {
                x.is_finite()
                    && y.is_finite()
                    && w.is_finite()
                    && h.is_finite()
                    && color.iter().all(|c| c.is_finite())
            }
            Node::Circle { x, y, r, color } => {
                x.is_finite()
                    && y.is_finite()
                    && r.is_finite()
                    && color.iter().all(|c| c.is_finite())
            }
            Node::Line {
                x1,
                y1,
                x2,
                y2,
                width,
                color,
            } => {
                x1.is_finite()
                    && y1.is_finite()
                    && x2.is_finite()
                    && y2.is_finite()
                    && width.is_finite()
                    && color.iter().all(|c| c.is_finite())
            }
            Node::Text {
                x, y, size, color, ..
            } => {
                x.is_finite()
                    && y.is_finite()
                    && size.is_finite()
                    && color.iter().all(|c| c.is_finite())
            }
        }
    }
}

/// A frame's worth of geometry.
#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    /// Primitives in paint order.
    pub nodes: Vec<Node>,
    /// Clear colour, linear RGBA.
    pub background: [f32; 4],
}

impl Scene {
    /// Empty scene with a transparent background.
    pub fn empty() -> Self {
        Self {
            nodes: Vec::new(),
            background: [0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// Visual style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    /// Bar graph straight from the spectrum.
    Spectrum,
    /// Nested frames rushing toward the viewer.
    Tunnel,
    /// Drifting dots seeded from the level.
    Particles,
    /// Concentric pulses.
    Rings,
    /// Mirrored bar graph around the centre line.
    Bars,
    /// Oscilloscope-style polyline.
    Waveform,
    /// Perspective grid.
    Grid,
    /// Central orb with radiating spokes.
    Orb,
}

impl Preset {
    /// Every preset, in browser order.
    pub fn all() -> [Preset; 8] {
        [
            Preset::Spectrum,
            Preset::Tunnel,
            Preset::Particles,
            Preset::Rings,
            Preset::Bars,
            Preset::Waveform,
            Preset::Grid,
            Preset::Orb,
        ]
    }

    /// Human-readable label.
    pub fn label(self) -> &'static str {
        match self {
            Preset::Spectrum => "Spectrum",
            Preset::Tunnel => "Tunnel",
            Preset::Particles => "Particles",
            Preset::Rings => "Rings",
            Preset::Bars => "Bars",
            Preset::Waveform => "Waveform",
            Preset::Grid => "Grid",
            Preset::Orb => "Orb",
        }
    }

    /// Stable index used by the stepped parameter.
    pub fn index(self) -> u32 {
        match self {
            Preset::Spectrum => 0,
            Preset::Tunnel => 1,
            Preset::Particles => 2,
            Preset::Rings => 3,
            Preset::Bars => 4,
            Preset::Waveform => 5,
            Preset::Grid => 6,
            Preset::Orb => 7,
        }
    }

    /// Inverse of [`Preset::index`].
    pub fn from_index(i: u32) -> Self {
        match i {
            1 => Preset::Tunnel,
            2 => Preset::Particles,
            3 => Preset::Rings,
            4 => Preset::Bars,
            5 => Preset::Waveform,
            6 => Preset::Grid,
            7 => Preset::Orb,
            _ => Preset::Spectrum,
        }
    }
}

/// Deterministic xorshift so particle scenes are reproducible frame to frame.
struct Rng(u32);

impl Rng {
    fn new(seed: u32) -> Self {
        Self(if seed == 0 { 0x9E37_79B9 } else { seed })
    }

    fn next_unit(&mut self) -> f32 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 17;
        x ^= x << 5;
        self.0 = x;
        (x >> 8) as f32 / 16_777_216.0
    }
}

/// HSV to linear-ish RGBA.
fn hsv(h: f32, s: f32, v: f32) -> [f32; 4] {
    let h = (if h.is_finite() { h } else { 0.0 }).rem_euclid(1.0) * 6.0;
    let s = if s.is_finite() {
        s.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let v = if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let i = h.floor();
    let f = h - i;
    let p = v * (1.0 - s);
    let q = v * (1.0 - s * f);
    let t = v * (1.0 - s * (1.0 - f));
    let (r, g, b) = match i as i32 {
        0 => (v, t, p),
        1 => (q, v, p),
        2 => (p, v, t),
        3 => (p, q, v),
        4 => (t, p, v),
        _ => (v, p, q),
    };
    [r, g, b, 1.0]
}

fn push(nodes: &mut Vec<Node>, limit: usize, node: Node) {
    if nodes.len() < limit {
        nodes.push(node);
    }
}

/// Samples a normalised position from a slice, clamped.
fn sample_at(data: &[f32], t: f32) -> f32 {
    if data.is_empty() {
        return 0.0;
    }
    let t = if t.is_finite() {
        t.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let idx = ((t * (data.len() - 1) as f32).round() as usize).min(data.len() - 1);
    let v = data[idx];
    if v.is_finite() {
        v.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

/// Descriptor for the visualiser.
pub struct VisualizerPlugin {
    info: PluginInfo,
}

impl Default for VisualizerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl VisualizerPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let mut params: Vec<ParamInfo> = vec![
            stepped(P_PRESET, "Preset", 0.0, 7.0, 0.0, 8),
            smooth(P_INTENSITY, "Intensity", "", 0.0, 2.0, 1.0),
            smooth(P_SPEED, "Speed", "", 0.0, 4.0, 1.0),
            stepped(P_COMPLEXITY, "Complexity", 1.0, 8.0, 4.0, 8),
            smooth(P_HUE, "Hue", "", 0.0, 1.0, 0.55),
            smooth(P_SATURATION, "Saturation", "", 0.0, 1.0, 0.75),
            stepped(P_BACKGROUND, "Background", 0.0, 2.0, 0.0, 3),
            smooth(P_ZOOM, "Camera Zoom", "x", 0.25, 4.0, 1.0),
            stepped(P_NODE_LIMIT, "Node Limit", 16.0, 512.0, 256.0, 497),
        ];
        params.shrink_to_fit();
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.zge_visualizer"),
                name: String::from("Video Visualizer"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Scene-graph visualiser: eight original presets driven by level, spectrum and transport.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for VisualizerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(VisualizerProcessor::new())
    }
}

/// Live visualiser. Pass-through for audio.
pub struct VisualizerProcessor {
    preset: Preset,
    intensity: f32,
    speed: f32,
    complexity: u32,
    hue: f32,
    saturation: f32,
    background_mode: u32,
    zoom: f32,
    node_limit: usize,
    level: f32,
    spectrum: Vec<f32>,
}

impl Default for VisualizerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl VisualizerProcessor {
    /// Fresh visualiser on the Spectrum preset.
    pub fn new() -> Self {
        Self {
            preset: Preset::Spectrum,
            intensity: 1.0,
            speed: 1.0,
            complexity: 4,
            hue: 0.55,
            saturation: 0.75,
            background_mode: 0,
            zoom: 1.0,
            node_limit: 256,
            level: 0.0,
            spectrum: Vec::new(),
        }
    }

    /// Currently selected preset.
    pub fn preset(&self) -> Preset {
        self.preset
    }

    /// Audio level of the last block, `0..1`.
    pub fn level(&self) -> f32 {
        self.level
    }

    /// Spectrum snapshot the app can feed straight into [`VisualizerProcessor::build_scene`].
    pub fn spectrum(&self) -> &[f32] {
        &self.spectrum
    }

    /// Records an analysis frame without going through the audio path.
    pub fn set_analysis(&mut self, level: f32, spectrum: &[f32]) {
        self.level = if level.is_finite() {
            level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        self.spectrum.clear();
        self.spectrum.extend_from_slice(spectrum);
    }

    fn colour(&self, offset: f32, value: f32) -> [f32; 4] {
        let h = self.hue + if offset.is_finite() { offset } else { 0.0 };
        hsv(h, self.saturation, value)
    }

    fn background(&self, level: f32) -> [f32; 4] {
        match self.background_mode {
            1 => {
                let v = 0.04 + level * 0.06;
                [v * 0.6, v * 0.55, v * 0.9, 1.0]
            }
            2 => [0.0, 0.0, 0.0, 0.0],
            _ => [0.015, 0.017, 0.024, 1.0],
        }
    }

    /// Builds one frame of geometry.
    ///
    /// `level` is the broadband level `0..1`, `spectrum` a normalised magnitude
    /// slice, `width`/`height` the target surface in pixels. The result holds at
    /// most `node_limit` primitives (never more than [`MAX_NODES`]) and every
    /// coordinate is finite.
    pub fn build_scene(
        &self,
        ctx: &ProcessContext,
        level: f32,
        spectrum: &[f32],
        width: u32,
        height: u32,
    ) -> Scene {
        let w = width.max(1) as f32;
        let h = height.max(1) as f32;
        let lvl = if level.is_finite() {
            level.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let limit = self.node_limit.clamp(1, MAX_NODES);
        let beats = if ctx.position_beats.is_finite() {
            ctx.position_beats.max(0.0)
        } else {
            0.0
        };
        let phase = (beats as f32) * self.speed;

        let mut scene = Scene {
            nodes: Vec::with_capacity(limit.min(64)),
            background: self.background(lvl),
        };

        match self.preset {
            Preset::Spectrum => self.scene_spectrum(&mut scene, spectrum, w, h, lvl, limit),
            Preset::Tunnel => self.scene_tunnel(&mut scene, w, h, lvl, phase, limit),
            Preset::Particles => self.scene_particles(&mut scene, w, h, lvl, phase, limit),
            Preset::Rings => self.scene_rings(&mut scene, w, h, lvl, phase, limit),
            Preset::Bars => self.scene_bars(&mut scene, spectrum, w, h, lvl, limit),
            Preset::Waveform => self.scene_waveform(&mut scene, spectrum, w, h, lvl, limit),
            Preset::Grid => self.scene_grid(&mut scene, w, h, lvl, phase, limit),
            Preset::Orb => self.scene_orb(&mut scene, w, h, lvl, phase, limit),
        }

        if scene.nodes.len() > limit {
            scene.nodes.truncate(limit);
        }
        scene
    }

    fn scene_spectrum(
        &self,
        scene: &mut Scene,
        spectrum: &[f32],
        w: f32,
        h: f32,
        lvl: f32,
        limit: usize,
    ) {
        let n = (self.complexity as usize * 8).clamp(8, 128);
        let bw = w / n as f32;
        for i in 0..n {
            let m = sample_at(spectrum, i as f32 / n as f32);
            let amp = (0.2 + m * 0.8) * (0.35 + lvl * 0.65) * self.intensity;
            let bh = (h * 0.85 * amp).clamp(1.0, h);
            let x = i as f32 * bw + bw * 0.1;
            let wid = (bw * 0.8).max(1.0);
            push(
                &mut scene.nodes,
                limit,
                Node::Rect {
                    x,
                    y: h - bh,
                    w: wid,
                    h: bh,
                    color: self.colour(i as f32 / n as f32 * 0.35, 0.3 + 0.7 * m),
                },
            );
        }
    }

    fn scene_tunnel(&self, scene: &mut Scene, w: f32, h: f32, lvl: f32, phase: f32, limit: usize) {
        let n = (self.complexity as usize * 8).clamp(8, 128);
        let cx = w * 0.5;
        let cy = h * 0.5;
        let base = w.min(h) * 0.55 * self.zoom;
        for i in 0..n {
            let t = i as f32 / n as f32;
            let z = (t + phase * 0.08).rem_euclid(1.0);
            let size = (base * (0.1 + z * 0.95)).max(2.0);
            let wob = (phase * 0.9 + t * std::f32::consts::TAU).sin() * w * 0.02 * self.intensity;
            push(
                &mut scene.nodes,
                limit,
                Node::Rect {
                    x: cx - size * 0.5 + wob,
                    y: cy - size * 0.5 + wob * 0.5,
                    w: size,
                    h: size,
                    color: self.colour(t * 0.5, (0.15 + 0.75 * (1.0 - z)) * (0.4 + 0.6 * lvl)),
                },
            );
        }
    }

    fn scene_particles(
        &self,
        scene: &mut Scene,
        w: f32,
        h: f32,
        lvl: f32,
        phase: f32,
        limit: usize,
    ) {
        let n = (self.complexity as usize * 24).clamp(24, 240);
        let mut rng = Rng::new(0x5EED_0001 ^ self.preset.index());
        for i in 0..n {
            let bx = rng.next_unit();
            let by = rng.next_unit();
            let sp = rng.next_unit();
            let drift = phase * (0.03 + sp * 0.12);
            let x = (bx + drift * 0.1).rem_euclid(1.0) * w;
            let y = (by - drift * 0.07).rem_euclid(1.0) * h;
            let r = ((1.0 + sp * 3.5) * (0.5 + lvl) * self.intensity * self.zoom).max(0.5);
            let _ = i;
            push(
                &mut scene.nodes,
                limit,
                Node::Circle {
                    x,
                    y,
                    r: r.min(w.max(h)),
                    color: self.colour(sp * 0.6, 0.35 + 0.65 * lvl),
                },
            );
        }
    }

    fn scene_rings(&self, scene: &mut Scene, w: f32, h: f32, lvl: f32, phase: f32, limit: usize) {
        let n = (self.complexity as usize * 6).clamp(6, 96);
        let cx = w * 0.5;
        let cy = h * 0.5;
        let base = w.min(h) * 0.48 * self.zoom;
        for i in 0..n {
            let t = i as f32 / n as f32;
            let pulse = (phase * 1.3 + t * std::f32::consts::TAU).sin() * 0.5 + 0.5;
            let r = (base * (0.08 + t * 0.92) * (0.85 + pulse * 0.15 * self.intensity)).max(0.5);
            push(
                &mut scene.nodes,
                limit,
                Node::Circle {
                    x: cx,
                    y: cy,
                    r,
                    color: self.colour(t * 0.7, (0.25 + 0.6 * (1.0 - t)) * (0.45 + 0.55 * lvl)),
                },
            );
        }
    }

    fn scene_bars(
        &self,
        scene: &mut Scene,
        spectrum: &[f32],
        w: f32,
        h: f32,
        lvl: f32,
        limit: usize,
    ) {
        let n = (self.complexity as usize * 10).clamp(10, 160);
        let bw = w / n as f32;
        let cy = h * 0.5;
        for i in 0..n {
            let m = sample_at(spectrum, i as f32 / n as f32);
            let amp = (0.12 + m * 0.88) * (0.3 + lvl * 0.7) * self.intensity;
            let bh = (h * 0.44 * amp).max(1.0);
            let x = i as f32 * bw + bw * 0.15;
            let wid = (bw * 0.7).max(1.0);
            let col = self.colour(i as f32 / n as f32 * 0.25, 0.35 + 0.65 * m);
            push(
                &mut scene.nodes,
                limit,
                Node::Rect {
                    x,
                    y: cy - bh,
                    w: wid,
                    h: bh,
                    color: col,
                },
            );
            push(
                &mut scene.nodes,
                limit,
                Node::Rect {
                    x,
                    y: cy,
                    w: wid,
                    h: bh,
                    color: col,
                },
            );
        }
    }

    fn scene_waveform(
        &self,
        scene: &mut Scene,
        spectrum: &[f32],
        w: f32,
        h: f32,
        lvl: f32,
        limit: usize,
    ) {
        let n = (self.complexity as usize * 24).clamp(24, 256);
        let cy = h * 0.5;
        let amp = h * 0.36 * self.intensity * (0.4 + 0.6 * lvl);
        let mut prev = sample_at(spectrum, 0.0);
        for i in 1..n {
            let t = i as f32 / (n - 1) as f32;
            let cur = sample_at(spectrum, t);
            let y0 = cy + (prev * 2.0 - 1.0) * amp;
            let y1 = cy + (cur * 2.0 - 1.0) * amp;
            let x0 = (i - 1) as f32 / (n - 1) as f32 * w;
            let x1 = t * w;
            push(
                &mut scene.nodes,
                limit,
                Node::Line {
                    x1: x0,
                    y1: y0,
                    x2: x1,
                    y2: y1,
                    width: 1.5 + lvl * 2.5,
                    color: self.colour(t * 0.4, 0.4 + 0.6 * lvl),
                },
            );
            prev = cur;
        }
    }

    fn scene_grid(&self, scene: &mut Scene, w: f32, h: f32, lvl: f32, phase: f32, limit: usize) {
        let n = (self.complexity as usize * 2).clamp(2, 20);
        let col = self.colour(0.0, 0.25 + 0.5 * lvl);
        for i in 0..=n {
            let x = i as f32 / n as f32 * w;
            push(
                &mut scene.nodes,
                limit,
                Node::Line {
                    x1: x,
                    y1: 0.0,
                    x2: x,
                    y2: h,
                    width: 1.0,
                    color: col,
                },
            );
        }
        let shift = (phase * 0.05).rem_euclid(1.0);
        for j in 0..=n {
            let y = ((j as f32 / n as f32 + shift).rem_euclid(1.0)) * h;
            push(
                &mut scene.nodes,
                limit,
                Node::Line {
                    x1: 0.0,
                    y1: y,
                    x2: w,
                    y2: y,
                    width: 1.0,
                    color: col,
                },
            );
        }
        push(
            &mut scene.nodes,
            limit,
            Node::Text {
                x: w * 0.04,
                y: h * 0.12,
                size: (h * 0.05).max(8.0),
                content: format!("{}  {:.0}%", self.preset.label(), lvl * 100.0),
                color: self.colour(0.1, 0.9),
            },
        );
    }

    fn scene_orb(&self, scene: &mut Scene, w: f32, h: f32, lvl: f32, phase: f32, limit: usize) {
        let cx = w * 0.5;
        let cy = h * 0.5;
        let base = w.min(h) * 0.4 * self.zoom;
        let core = (base * (0.28 + 0.42 * lvl)).max(0.5);
        push(
            &mut scene.nodes,
            limit,
            Node::Circle {
                x: cx,
                y: cy,
                r: core,
                color: self.colour(0.0, 0.55 + 0.45 * lvl),
            },
        );
        let rays = (self.complexity as usize * 16).clamp(16, 240);
        for i in 0..rays {
            let t = i as f32 / rays as f32;
            let a = t * std::f32::consts::TAU + phase * 0.5;
            let inner = core * 1.05;
            let outer = base
                * (0.55 + 0.45 * lvl)
                * (0.7 + 0.3 * (t * std::f32::consts::TAU + phase).sin());
            let outer = outer.max(inner + 1.0);
            push(
                &mut scene.nodes,
                limit,
                Node::Line {
                    x1: cx + a.cos() * inner,
                    y1: cy + a.sin() * inner,
                    x2: cx + a.cos() * outer,
                    y2: cy + a.sin() * outer,
                    width: 1.0 + lvl * 2.0,
                    color: self.colour(t * 0.5, 0.3 + 0.7 * lvl),
                },
            );
        }
    }
}

impl Processor for VisualizerProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {
        if self.spectrum.capacity() == 0 {
            self.spectrum.reserve_exact(256);
        }
    }

    fn process(&mut self, mut buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        // Level only — never writes to the buffer.
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let mut peak = 0.0f32;
        for i in 0..frames {
            let l = buffer.left[i].abs();
            let r = buffer.right[i].abs();
            let m = if l > r { l } else { r };
            if m > peak {
                peak = m;
            }
        }
        let target = if peak.is_finite() { peak.min(1.0) } else { 0.0 };
        self.level += (target - self.level) * 0.25;
        if !self.level.is_finite() {
            self.level = 0.0;
        }
        let _ = &mut buffer;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_PRESET => self.preset = Preset::from_index(value.max(0.0) as u32),
            P_INTENSITY => self.intensity = crate::finite_or(value, 1.0).clamp(0.0, 2.0),
            P_SPEED => self.speed = crate::finite_or(value, 1.0).clamp(0.0, 4.0),
            P_COMPLEXITY => {
                let v = crate::finite_or(value, 4.0).clamp(1.0, 8.0).round();
                self.complexity = v as u32;
            }
            P_HUE => self.hue = crate::finite_or(value, 0.55).rem_euclid(1.0),
            P_SATURATION => self.saturation = crate::finite_or(value, 0.75).clamp(0.0, 1.0),
            P_BACKGROUND => self.background_mode = (value.max(0.0) as u32).min(2),
            P_ZOOM => self.zoom = crate::finite_or(value, 1.0).clamp(0.25, 4.0),
            P_NODE_LIMIT => {
                let v = crate::finite_or(value, 256.0).clamp(16.0, MAX_NODES as f32);
                self.node_limit = v as usize;
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_PRESET => self.preset.index() as f32,
            P_INTENSITY => self.intensity,
            P_SPEED => self.speed,
            P_COMPLEXITY => self.complexity as f32,
            P_HUE => self.hue,
            P_SATURATION => self.saturation,
            P_BACKGROUND => self.background_mode as f32,
            P_ZOOM => self.zoom,
            P_NODE_LIMIT => self.node_limit as f32,
            _ => 0.0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(beats: f64) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames: 128,
            bpm: 120.0,
            position_beats: beats,
            playing: true,
        }
    }

    fn spectrum(n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| {
                let t = i as f32 / n as f32;
                (t * 9.0).sin().abs() * 0.8 + 0.1
            })
            .collect()
    }

    fn visualizer_for(preset: Preset) -> VisualizerProcessor {
        let mut v = VisualizerProcessor::new();
        v.prepare(48_000.0, 128);
        v.set_param(P_PRESET, preset.index() as f32);
        v
    }

    #[test]
    fn all_presets_are_listed_and_labelled() {
        let all = Preset::all();
        assert_eq!(all.len(), 8);
        for (i, p) in all.iter().enumerate() {
            assert_eq!(p.index(), i as u32);
            assert_eq!(Preset::from_index(i as u32), *p);
            assert!(!p.label().is_empty());
        }
    }

    #[test]
    fn every_preset_produces_a_bounded_finite_scene() {
        let spec = spectrum(64);
        for preset in Preset::all() {
            let v = visualizer_for(preset);
            let scene = v.build_scene(&ctx(12.0), 0.7, &spec, 1920, 1080);
            assert!(!scene.nodes.is_empty(), "{} empty", preset.label());
            assert!(
                scene.nodes.len() <= MAX_NODES,
                "{} over cap",
                preset.label()
            );
            for n in &scene.nodes {
                assert!(
                    n.is_finite(),
                    "{} produced a non-finite node",
                    preset.label()
                );
            }
            assert!(scene.background.iter().all(|c| c.is_finite()));
        }
    }

    #[test]
    fn presets_differ_from_one_another() {
        let spec = spectrum(64);
        let base = visualizer_for(Preset::Spectrum).build_scene(&ctx(4.0), 0.5, &spec, 800, 600);
        for preset in Preset::all() {
            if preset == Preset::Spectrum {
                continue;
            }
            let other = visualizer_for(preset).build_scene(&ctx(4.0), 0.5, &spec, 800, 600);
            let differs =
                other.nodes.len() != base.nodes.len() || other.nodes.first() != base.nodes.first();
            assert!(differs, "{} matches Spectrum", preset.label());
        }
    }

    #[test]
    fn node_limit_is_respected() {
        let spec = spectrum(256);
        for preset in Preset::all() {
            let mut v = visualizer_for(preset);
            v.set_param(P_NODE_LIMIT, 16.0);
            let scene = v.build_scene(&ctx(1.0), 1.0, &spec, 400, 300);
            assert!(
                scene.nodes.len() <= 16,
                "{} -> {}",
                preset.label(),
                scene.nodes.len()
            );
            assert!(!scene.nodes.is_empty());
        }
    }

    #[test]
    fn extreme_params_stay_finite() {
        let spec = spectrum(32);
        for preset in Preset::all() {
            let mut v = visualizer_for(preset);
            for (id, val) in [
                (P_INTENSITY, 2.0),
                (P_SPEED, 4.0),
                (P_COMPLEXITY, 8.0),
                (P_HUE, 1.0),
                (P_SATURATION, 1.0),
                (P_BACKGROUND, 2.0),
                (P_ZOOM, 4.0),
                (P_NODE_LIMIT, 512.0),
            ] {
                v.set_param(id, val);
            }
            let scene = v.build_scene(&ctx(999.0), 1.0, &spec, 1, 1);
            assert!(scene.nodes.len() <= MAX_NODES);
            for n in &scene.nodes {
                assert!(n.is_finite());
            }
        }
    }

    #[test]
    fn degenerate_inputs_do_not_panic() {
        let v = visualizer_for(Preset::Waveform);
        let scene = v.build_scene(&ctx(0.0), f32::NAN, &[], 0, 0);
        assert!(!scene.nodes.is_empty());
        for n in &scene.nodes {
            assert!(n.is_finite());
        }
    }

    #[test]
    fn background_modes_differ() {
        let mut v = visualizer_for(Preset::Rings);
        let a = v.build_scene(&ctx(0.0), 0.2, &[], 100, 100).background;
        v.set_param(P_BACKGROUND, 2.0);
        let b = v.build_scene(&ctx(0.0), 0.2, &[], 100, 100).background;
        assert_ne!(a, b);
    }

    #[test]
    fn params_roundtrip() {
        let mut v = VisualizerProcessor::new();
        v.set_param(P_PRESET, 7.0);
        assert_eq!(v.preset(), Preset::Orb);
        v.set_param(P_COMPLEXITY, 6.0);
        assert_eq!(v.get_param(P_COMPLEXITY), 6.0);
        v.set_param(P_ZOOM, 2.0);
        assert_eq!(v.get_param(P_ZOOM), 2.0);
        v.set_param(P_NODE_LIMIT, 512.0);
        assert_eq!(v.get_param(P_NODE_LIMIT), 512.0);
    }

    #[test]
    fn level_tracks_the_block() {
        let mut v = VisualizerProcessor::new();
        v.prepare(48_000.0, 128);
        let mut l = vec![0.5f32; 128];
        let mut r = vec![0.5f32; 128];
        for _ in 0..64 {
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            v.process(buf, &ctx(0.0));
            l.fill(0.5);
            r.fill(0.5);
        }
        assert!(v.level() > 0.4 && v.level() <= 1.0, "level {}", v.level());
    }
}
