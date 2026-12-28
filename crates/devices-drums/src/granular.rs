//! `studio.ferrous.granular` — free-running granular texture engine.
//!
//! A pool of 128 grains is preallocated in [`Plugin::create`]. Grains spawn at
//! the density rate, read the buffer with linear interpolation, are shaped by a
//! Hann, triangle or rectangular window, and are spread across the stereo field
//! by the width control.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{pan_gains, soft_clip, Rng, TAU};

/// Size of the preallocated grain pool.
pub const GRAIN_POOL: usize = 128;

/// Parameter id of the grain length.
pub const PARAM_SIZE: u32 = 0;
/// Parameter id of the grain density.
pub const PARAM_DENSITY: u32 = 1;
/// Parameter id of the read position.
pub const PARAM_POSITION: u32 = 2;
/// Parameter id of the position randomisation.
pub const PARAM_SPRAY: u32 = 3;
/// Parameter id of the transposition.
pub const PARAM_PITCH: u32 = 4;
/// Parameter id of the grain window shape.
pub const PARAM_SHAPE: u32 = 5;
/// Parameter id of the stereo width.
pub const PARAM_WIDTH: u32 = 6;
/// Parameter id of the output gain.
pub const PARAM_GAIN: u32 = 7;

const PARAM_COUNT: usize = 8;

fn build_params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: PARAM_SIZE,
            name: String::from("Grain Size"),
            unit: String::from("ms"),
            min: 5.0,
            max: 500.0,
            default: 90.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_DENSITY,
            name: String::from("Density"),
            unit: String::from("g/s"),
            min: 1.0,
            max: 100.0,
            default: 24.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_POSITION,
            name: String::from("Position"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.35,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_SPRAY,
            name: String::from("Spray"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.25,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_PITCH,
            name: String::from("Pitch"),
            unit: String::from("st"),
            min: -24.0,
            max: 24.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR | PARAM_STEPPED,
            steps: 49,
        },
        ParamInfo {
            id: PARAM_SHAPE,
            name: String::from("Grain Shape"),
            unit: String::new(),
            min: 0.0,
            max: 2.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 3,
        },
        ParamInfo {
            id: PARAM_WIDTH,
            name: String::from("Width"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.6,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_GAIN,
            name: String::from("Gain"),
            unit: String::new(),
            min: 0.0,
            max: 1.5,
            default: 0.8,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
    ]
}

#[derive(Clone, Copy)]
struct Grain {
    active: bool,
    pos: f64,
    rate: f64,
    age: u32,
    len: u32,
    shape: u8,
    amp_l: f32,
    amp_r: f32,
}

impl Grain {
    fn idle() -> Self {
        Self {
            active: false,
            pos: 0.0,
            rate: 1.0,
            age: 0,
            len: 0,
            shape: 0,
            amp_l: 0.0,
            amp_r: 0.0,
        }
    }

    fn window(&self) -> f32 {
        let t = (self.age as f32 / self.len.max(1) as f32).clamp(0.0, 1.0);
        match self.shape {
            0 => 0.5 * (1.0 - (TAU * t).cos()),
            1 => 1.0 - (2.0 * t - 1.0).abs(),
            _ => 1.0,
        }
    }
}

/// Plugin descriptor for the granular engine.
pub struct Granular {
    info: PluginInfo,
}

impl Default for Granular {
    fn default() -> Self {
        Self::new()
    }
}

impl Granular {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.granular"),
                name: String::from("Granular"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Sampler"),
                description: String::from(
                    "Free-running granular playback: 128 grains, windowed, stereo-spread, 5..500 ms.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for Granular {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(GranularProcessor::new())
    }
}

/// Live granular engine.
pub struct GranularProcessor {
    sample_rate: f32,
    params: [f32; PARAM_COUNT],
    data: Vec<f32>,
    data_rate: f32,
    loaded: bool,
    grains: [Grain; GRAIN_POOL],
    spawn_acc: f32,
    gate: f32,
    gate_target: f32,
    rng: Rng,
    cursor: usize,
}

impl Default for GranularProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl GranularProcessor {
    /// Builds a processor with an empty buffer and a full grain pool.
    pub fn new() -> Self {
        let mut params = [0.0f32; PARAM_COUNT];
        for info in build_params() {
            params[info.id as usize] = info.default;
        }
        Self {
            sample_rate: 48_000.0,
            params,
            data: Vec::new(),
            data_rate: 48_000.0,
            loaded: false,
            grains: [Grain::idle(); GRAIN_POOL],
            spawn_acc: 0.0,
            gate: 1.0,
            gate_target: 1.0,
            rng: Rng::new(0x51ED_270B),
            cursor: 0,
        }
    }

    /// Installs a mono buffer. The buffer is copied into the device.
    pub fn load_sample(&mut self, data: Vec<f32>, sample_rate: f32) {
        self.data = data;
        self.data_rate = sample_rate.max(1.0);
        self.loaded = !self.data.is_empty();
        for g in self.grains.iter_mut() {
            *g = Grain::idle();
        }
        self.spawn_acc = 0.0;
    }

    /// True when a buffer is installed and non-empty.
    pub fn is_loaded(&self) -> bool {
        self.loaded && !self.data.is_empty()
    }

    /// Opens the amplitude gate with the given velocity.
    pub fn note_on(&mut self, _note: u8, velocity: u8) {
        self.gate_target = (velocity.max(1) as f32) / 127.0;
    }

    /// Closes the amplitude gate.
    pub fn note_off(&mut self, _note: u8) {
        self.gate_target = 0.0;
    }

    /// Number of grains currently sounding.
    pub fn active_grains(&self) -> usize {
        self.grains.iter().filter(|g| g.active).count()
    }

    fn spawn(&mut self) {
        if self.data.is_empty() {
            return;
        }
        let slot = match self.grains.iter().position(|g| !g.active) {
            Some(i) => i,
            None => {
                self.cursor = (self.cursor + 1) % GRAIN_POOL;
                self.cursor
            }
        };

        let size_ms = self.params[PARAM_SIZE as usize].clamp(5.0, 500.0);
        let len = ((size_ms * 0.001) * self.sample_rate).max(8.0) as u32;
        let pitch = self.params[PARAM_PITCH as usize].clamp(-24.0, 24.0);
        let rate = (2.0f32).powf(pitch / 12.0) as f64
            * (self.data_rate / self.sample_rate.max(1.0)) as f64;
        let position = self.params[PARAM_POSITION as usize].clamp(0.0, 1.0);
        let spray = self.params[PARAM_SPRAY as usize].clamp(0.0, 1.0);
        let width = self.params[PARAM_WIDTH as usize].clamp(0.0, 1.0);
        let shape = self.params[PARAM_SHAPE as usize].round().clamp(0.0, 2.0) as u8;

        let offset = position + spray * self.rng.bipolar() * 0.5;
        let last = (self.data.len() - 1) as f64;
        let start = (offset.clamp(0.0, 1.0) as f64) * last;
        let pan = width * self.rng.bipolar();
        let (amp_l, amp_r) = pan_gains(pan);

        let g = &mut self.grains[slot];
        g.active = true;
        g.pos = start;
        g.rate = rate;
        g.age = 0;
        g.len = len;
        g.shape = shape;
        g.amp_l = amp_l;
        g.amp_r = amp_r;
    }
}

impl Processor for GranularProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        for g in self.grains.iter_mut() {
            *g = Grain::idle();
        }
        self.spawn_acc = 0.0;
        self.gate = self.gate_target;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if !self.is_loaded() {
            buffer.left[..frames].fill(0.0);
            buffer.right[..frames].fill(0.0);
            return;
        }

        let density = self.params[PARAM_DENSITY as usize].clamp(1.0, 100.0);
        let gain = self.params[PARAM_GAIN as usize].clamp(0.0, 1.5);
        let gate_coeff = 1.0 - (-1.0 / (0.005 * self.sample_rate)).exp();
        let len = self.data.len();
        let inv_sr = 1.0 / self.sample_rate;

        for i in 0..frames {
            self.spawn_acc += density * inv_sr;
            let mut spawned = 0;
            while self.spawn_acc >= 1.0 && spawned < 8 {
                self.spawn_acc -= 1.0;
                self.spawn();
                spawned += 1;
            }

            self.gate += (self.gate_target - self.gate) * gate_coeff;

            let mut left = 0.0f32;
            let mut right = 0.0f32;
            for g in self.grains.iter_mut() {
                if !g.active {
                    continue;
                }
                if g.pos < 0.0 || g.pos >= len as f64 {
                    g.active = false;
                    continue;
                }
                let i0 = g.pos.floor() as usize;
                let frac = (g.pos - i0 as f64) as f32;
                let a = self.data[i0.min(len - 1)];
                let b = self.data[(i0 + 1).min(len - 1)];
                let s = (a + (b - a) * frac) * g.window();
                left += s * g.amp_l;
                right += s * g.amp_r;
                g.pos += g.rate;
                g.age += 1;
                if g.age >= g.len {
                    g.active = false;
                }
            }

            let g = self.gate * gain;
            buffer.left[i] = soft_clip(left * g);
            buffer.right[i] = soft_clip(right * g);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (id as usize) < PARAM_COUNT {
            self.params[id as usize] = value;
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (id as usize) < PARAM_COUNT {
            self.params[id as usize]
        } else {
            0.0
        }
    }

    fn reset(&mut self) {
        for g in self.grains.iter_mut() {
            *g = Grain::idle();
        }
        self.spawn_acc = 0.0;
        self.gate = 1.0;
        self.gate_target = 1.0;
    }

    fn tail_seconds(&self) -> f32 {
        0.5
    }

    fn save_state(&self) -> Vec<u8> {
        crate::util::encode_params(b"GRN1", &self.params)
    }

    fn load_state(&mut self, data: &[u8]) {
        let _ = crate::util::decode_params(b"GRN1", &mut self.params, data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::MAX_BLOCK;

    fn ctx() -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames: MAX_BLOCK,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn sine(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| (i as f32 / 48_000.0 * 220.0 * std::f32::consts::TAU).sin() * 0.5)
            .collect()
    }

    fn render(proc: &mut GranularProcessor, frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let c = ctx();
        let mut buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &c);
        (l, r)
    }

    #[test]
    fn descriptor_is_complete() {
        let p = Granular::new();
        assert_eq!(p.info().params.len(), 8);
        assert_eq!(p.info().category, "Sampler");
        assert_eq!(GRAIN_POOL, 128);
    }

    #[test]
    fn free_running_after_load() {
        let mut proc = GranularProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.load_sample(sine(48_000), 48_000.0);
        let (l, r) = render(&mut proc, 2048);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak > 1.0e-4, "silent");
        assert!(proc.active_grains() > 0);
    }

    #[test]
    fn gate_closes_on_note_off() {
        let mut proc = GranularProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.load_sample(sine(48_000), 48_000.0);
        proc.note_on(60, 100);
        let (l, _) = render(&mut proc, 4096);
        assert!(l.iter().any(|v| v.abs() > 1.0e-4));
        proc.note_off(60);
        for _ in 0..40 {
            render(&mut proc, 512);
        }
        let (l, r) = render(&mut proc, 512);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1.0e-3, "gate still open: {peak}");
    }

    #[test]
    fn finite_and_bounded_over_a_second() {
        let mut proc = GranularProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.load_sample(sine(48_000), 48_000.0);
        for block in 0..94 {
            if block == 10 {
                proc.set_param(PARAM_POSITION, 0.8);
                proc.set_param(PARAM_DENSITY, 100.0);
            }
            if block == 50 {
                proc.set_param(PARAM_DENSITY, 60.0);
            }
            let (l, r) = render(&mut proc, 512);
            for v in l.iter().chain(r.iter()) {
                assert!(v.is_finite());
                assert!(v.abs() <= 4.0);
            }
        }
    }

    #[test]
    fn every_param_at_extremes_is_safe() {
        let p = Granular::new();
        for info in p.info().params.iter() {
            for value in [info.min, info.max] {
                let mut proc = GranularProcessor::new();
                proc.prepare(48_000.0, MAX_BLOCK);
                proc.load_sample(sine(8192), 48_000.0);
                proc.set_param(info.id, value);
                let (l, r) = render(&mut proc, 1024);
                for v in l.iter().chain(r.iter()) {
                    assert!(v.is_finite(), "param {} value {value} -> {v}", info.id);
                }
            }
        }
    }

    #[test]
    fn state_roundtrip() {
        let mut a = GranularProcessor::new();
        a.set_param(PARAM_SIZE, 250.0);
        a.set_param(PARAM_PITCH, -12.0);
        let blob = a.save_state();
        let mut b = GranularProcessor::new();
        b.load_state(&blob);
        assert!((b.get_param(PARAM_SIZE) - 250.0).abs() < 1.0e-6);
        assert!((b.get_param(PARAM_PITCH) + 12.0).abs() < 1.0e-6);
    }
}
