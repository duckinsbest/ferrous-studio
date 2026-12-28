//! `studio.ferrous.grainfx` — granular *effect*.
//!
//! A two-second stereo ring holds the recent input. A fixed pool of 96 grains
//! reads from it, scheduled at the density rate, each with its own position
//! offset, scatter, playback rate and direction. The pool is allocated once, in
//! [`Processor::prepare`], and grains are recycled rather than created.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH,
};

use crate::util::{hann, lerp, wrap_index, Rng};

/// Ring length in seconds.
pub const BUFFER_SECONDS: f32 = 2.0;
/// Number of grain slots.
pub const GRAIN_POOL: usize = 96;

/// Parameter ids.
pub mod ids {
    /// Grain length.
    pub const SIZE: u32 = 0;
    /// Grains spawned per second.
    pub const DENSITY: u32 = 1;
    /// Read offset into the ring.
    pub const POSITION: u32 = 2;
    /// Random scatter of the read offset.
    pub const SPRAY: u32 = 3;
    /// Per-grain transposition.
    pub const PITCH: u32 = 4;
    /// Probability a grain plays backwards.
    pub const REVERSE: u32 = 5;
    /// Dry/wet.
    pub const MIX: u32 = 6;
}

/// Builds the parameter table.
fn params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: ids::SIZE,
            name: String::from("Grain Size"),
            unit: String::from("ms"),
            min: 10.0,
            max: 500.0,
            default: 80.0,
            flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::DENSITY,
            name: String::from("Density"),
            unit: String::from("/s"),
            min: 1.0,
            max: 50.0,
            default: 12.0,
            flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::POSITION,
            name: String::from("Position"),
            unit: String::from("ms"),
            min: -1_000.0,
            max: 1_000.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::SPRAY,
            name: String::from("Spray"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.2,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::PITCH,
            name: String::from("Pitch"),
            unit: String::from("st"),
            min: -12.0,
            max: 12.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::REVERSE,
            name: String::from("Reverse"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.15,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::MIX,
            name: String::from("Mix"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
    ]
}

/// One voice in the pool.
#[derive(Clone, Copy, Debug, Default)]
struct Grain {
    active: bool,
    /// Absolute ring position, fractional.
    pos: f32,
    /// Playback step per sample; negative when reversed.
    step: f32,
    /// Total length in samples.
    len: f32,
    /// Samples elapsed.
    age: f32,
}

/// Descriptor for the granular effect.
pub struct GrainPlugin {
    info: PluginInfo,
}

impl Default for GrainPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl GrainPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.grainfx"),
                name: String::from("Grain FX"),
                vendor: String::from("Ferrous Studio"),
                version: (0, 1, 0),
                kind: PluginKind::Effect,
                category: String::from("Time"),
                description: String::from(
                    "Granular insert: 96-voice grain pool reading a two-second \
                     input ring, with scatter, transposition and reverse.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for GrainPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(GrainProcessor::new())
    }
}

/// Live granular instance.
pub struct GrainProcessor {
    size_ms: f32,
    density: f32,
    position_ms: f32,
    spray: f32,
    pitch: f32,
    reverse: f32,
    mix: f32,

    s_size: SmoothedParam,
    s_density: SmoothedParam,
    s_position: SmoothedParam,
    s_spray: SmoothedParam,
    s_pitch: SmoothedParam,
    s_reverse: SmoothedParam,
    s_mix: SmoothedParam,

    ring_l: Vec<f32>,
    ring_r: Vec<f32>,
    write: usize,

    grains: [Grain; GRAIN_POOL],
    spawn_accum: f32,
    rng: Rng,
    sample_rate: f32,
    started: bool,
}

impl GrainProcessor {
    /// Fresh instance; ring and pool are set up in `prepare`.
    pub fn new() -> Self {
        Self {
            size_ms: 80.0,
            density: 12.0,
            position_ms: 0.0,
            spray: 0.2,
            pitch: 0.0,
            reverse: 0.15,
            mix: 0.5,
            s_size: SmoothedParam::new(80.0, 48_000.0, 30.0),
            s_density: SmoothedParam::new(12.0, 48_000.0, 50.0),
            s_position: SmoothedParam::new(0.0, 48_000.0, 40.0),
            s_spray: SmoothedParam::new(0.2, 48_000.0, 40.0),
            s_pitch: SmoothedParam::new(0.0, 48_000.0, 40.0),
            s_reverse: SmoothedParam::new(0.15, 48_000.0, 40.0),
            s_mix: SmoothedParam::new(0.5, 48_000.0, 20.0),
            ring_l: Vec::new(),
            ring_r: Vec::new(),
            write: 0,
            grains: [Grain::default(); GRAIN_POOL],
            spawn_accum: 0.0,
            rng: Rng::new(0x5EED_1234),
            sample_rate: 48_000.0,
            started: false,
        }
    }

    /// Claims a free slot, or returns `None` when the pool is saturated.
    fn claim(&mut self) -> Option<usize> {
        for (i, g) in self.grains.iter().enumerate() {
            if !g.active {
                return Some(i);
            }
        }
        None
    }

    /// Fractional read from a ring.
    fn read_ring(ring: &[f32], pos: f32) -> f32 {
        let n = ring.len();
        if n < 4 {
            return 0.0;
        }
        let i = wrap_index(pos, n);
        let j = wrap_index(pos + 1.0, n);
        let frac = if pos.is_finite() {
            pos - pos.floor()
        } else {
            0.0
        };
        lerp(ring[i], ring[j], frac)
    }
}

impl Default for GrainProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for GrainProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        let sr = if sample_rate.is_finite() && sample_rate > 1_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.sample_rate = sr;
        let n = (sr * BUFFER_SECONDS) as usize + 8;
        self.ring_l = vec![0.0; n];
        self.ring_r = vec![0.0; n];
        self.write = 0;
        self.grains = [Grain::default(); GRAIN_POOL];
        self.spawn_accum = 0.0;
        self.s_size = SmoothedParam::new(self.size_ms, sr, 30.0);
        self.s_density = SmoothedParam::new(self.density, sr, 50.0);
        self.s_position = SmoothedParam::new(self.position_ms, sr, 40.0);
        self.s_spray = SmoothedParam::new(self.spray, sr, 40.0);
        self.s_pitch = SmoothedParam::new(self.pitch, sr, 40.0);
        self.s_reverse = SmoothedParam::new(self.reverse, sr, 40.0);
        self.s_mix = SmoothedParam::new(self.mix, sr, 20.0);
        self.started = false;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 || self.ring_l.len() < 16 {
            return;
        }
        let sr = self.sample_rate;
        let ring_len = self.ring_l.len() as f32;

        for i in 0..frames {
            let size_ms = self.s_size.next().clamp(10.0, 500.0);
            let density = self.s_density.next().clamp(1.0, 50.0);
            let pos_ms = self.s_position.next().clamp(-1_000.0, 1_000.0);
            let spray = self.s_spray.next().clamp(0.0, 1.0);
            let pitch = self.s_pitch.next().clamp(-12.0, 12.0);
            let rev_prob = self.s_reverse.next().clamp(0.0, 1.0);
            let mix = self.s_mix.next().clamp(0.0, 1.0);

            // Record first so freshly spawned grains can read the current sample.
            let in_l = buffer.left[i];
            let in_r = buffer.right[i];
            self.ring_l[self.write] = if in_l.is_finite() { in_l } else { 0.0 };
            self.ring_r[self.write] = if in_r.is_finite() { in_r } else { 0.0 };
            self.write += 1;
            if self.write >= self.ring_l.len() {
                self.write = 0;
            }

            // Schedule.
            self.spawn_accum += density / sr;
            while self.spawn_accum >= 1.0 {
                self.spawn_accum -= 1.0;
                if let Some(slot) = self.claim() {
                    let grain_len = (size_ms * 0.001 * sr).clamp(16.0, ring_len * 0.5);
                    // Positive offset reaches further back, negative nearer now.
                    let base_delay = pos_ms * 0.001 * sr;
                    let scatter = spray * self.rng.next_bipolar() * ring_len * 0.35;
                    let delay =
                        (base_delay + scatter + grain_len).clamp(0.0, ring_len - grain_len - 2.0);
                    let reversed = self.rng.next_f32() < rev_prob;
                    let jitter = 1.0 + spray * self.rng.next_bipolar() * 0.02;
                    let rate = 2.0f32.powf(pitch / 12.0) * jitter;
                    let start = self.write as f32 - 1.0 - delay;
                    self.grains[slot] = Grain {
                        active: true,
                        pos: if reversed { start + grain_len } else { start },
                        step: if reversed { -rate } else { rate },
                        len: grain_len,
                        age: 0.0,
                    };
                }
            }

            // Render the pool.
            let mut acc_l = 0.0f32;
            let mut acc_r = 0.0f32;
            let mut live = 0.0f32;
            for g in self.grains.iter_mut() {
                if !g.active {
                    continue;
                }
                let t = g.age / g.len;
                if t >= 1.0 {
                    g.active = false;
                    continue;
                }
                let w = hann(t);
                acc_l += Self::read_ring(&self.ring_l, g.pos) * w;
                acc_r += Self::read_ring(&self.ring_r, g.pos) * w;
                live += w;
                g.pos += g.step;
                g.age += 1.0;
            }

            // Normalise by the windowed overlap so the level stays stable.
            let norm = if live > 1e-3 { 1.0 / live.sqrt() } else { 0.0 };
            let wet_l = (acc_l * norm).clamp(-4.0, 4.0);
            let wet_r = (acc_r * norm).clamp(-4.0, 4.0);

            let out_l = in_l * (1.0 - mix) + wet_l * mix;
            let out_r = in_r * (1.0 - mix) + wet_r * mix;
            buffer.left[i] = if out_l.is_finite() { out_l } else { 0.0 };
            buffer.right[i] = if out_r.is_finite() { out_r } else { 0.0 };
        }

        self.started = true;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        let (field, target): (&mut f32, f32) = match id {
            ids::SIZE => (&mut self.size_ms, v.clamp(10.0, 500.0)),
            ids::DENSITY => (&mut self.density, v.clamp(1.0, 50.0)),
            ids::POSITION => (&mut self.position_ms, v.clamp(-1_000.0, 1_000.0)),
            ids::SPRAY => (&mut self.spray, v.clamp(0.0, 1.0)),
            ids::PITCH => (&mut self.pitch, v.clamp(-12.0, 12.0)),
            ids::REVERSE => (&mut self.reverse, v.clamp(0.0, 1.0)),
            ids::MIX => (&mut self.mix, v.clamp(0.0, 1.0)),
            _ => return,
        };
        *field = target;

        let smooth = match id {
            ids::SIZE => &mut self.s_size,
            ids::DENSITY => &mut self.s_density,
            ids::POSITION => &mut self.s_position,
            ids::SPRAY => &mut self.s_spray,
            ids::PITCH => &mut self.s_pitch,
            ids::REVERSE => &mut self.s_reverse,
            _ => &mut self.s_mix,
        };
        if self.started {
            smooth.set_target(target);
        } else {
            smooth.set_immediate(target);
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::SIZE => self.size_ms,
            ids::DENSITY => self.density,
            ids::POSITION => self.position_ms,
            ids::SPRAY => self.spray,
            ids::PITCH => self.pitch,
            ids::REVERSE => self.reverse,
            ids::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ring_l.fill(0.0);
        self.ring_r.fill(0.0);
        self.write = 0;
        self.grains = [Grain::default(); GRAIN_POOL];
        self.spawn_accum = 0.0;
    }

    fn latency_samples(&self) -> usize {
        0
    }

    /// Grains can still be reading from the ring after the input stops.
    fn tail_seconds(&self) -> f32 {
        self.size_ms * 0.001
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
    fn info_is_well_formed() {
        let p = GrainPlugin::new();
        let info = p.info();
        assert_eq!(info.id, "studio.ferrous.grainfx");
        assert_eq!(info.category, "Time");
        assert_eq!(info.params.len(), 7);
        let pos = info.param(ids::POSITION).unwrap();
        assert!(pos.flags & PARAM_BIPOLAR != 0);
        assert_eq!(pos.min, -1_000.0);
        assert_eq!(pos.max, 1_000.0);
    }

    #[test]
    fn pool_never_overflows_and_output_is_audible() {
        let mut proc = GrainProcessor::new();
        proc.prepare(48_000.0, 128);
        proc.set_param(ids::DENSITY, 50.0);
        proc.set_param(ids::SIZE, 500.0);
        proc.set_param(ids::MIX, 1.0);

        let block = 128;
        let mut l = vec![0.0f32; block];
        let mut r = vec![0.0f32; block];
        let mut energy = 0.0f64;
        let mut n = 0usize;
        while n < 48_000 {
            for i in 0..block {
                let t = (n + i) as f32 / 48_000.0;
                let s = (core::f32::consts::TAU * 220.0 * t).sin() * 0.6;
                l[i] = s;
                r[i] = s;
            }
            let c = ctx(block);
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &c);
            for v in l.iter().chain(r.iter()) {
                assert!(v.is_finite());
                energy += (*v as f64) * (*v as f64);
            }
            n += block;
        }
        let rms = (energy / (48_000.0 * 2.0)).sqrt();
        assert!(rms > 0.01, "grain output silent, rms {rms}");
        let live = proc.grains.iter().filter(|g| g.active).count();
        assert!(live <= GRAIN_POOL);
    }

    #[test]
    fn reverse_and_pitch_extremes_stay_finite() {
        let p = GrainPlugin::new();
        for (rev, pitch) in [(1.0, 12.0), (1.0, -12.0), (0.0, 12.0)] {
            let mut proc = p.create();
            proc.prepare(48_000.0, 128);
            proc.set_param(ids::REVERSE, rev);
            proc.set_param(ids::PITCH, pitch);
            proc.set_param(ids::MIX, 1.0);
            proc.set_param(ids::POSITION, 1_000.0);
            proc.set_param(ids::SPRAY, 1.0);
            let mut l = vec![0.5f32; 128];
            let mut r = vec![0.5f32; 128];
            for _ in 0..200 {
                let c = ctx(128);
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &c);
                assert!(l.iter().chain(r.iter()).all(|v| v.is_finite()));
            }
        }
    }

    #[test]
    fn all_params_extremes_are_finite() {
        let p = GrainPlugin::new();
        let info = p.info().clone();
        for prm in &info.params {
            for v in [prm.min, prm.max] {
                let mut proc = p.create();
                proc.prepare(48_000.0, 64);
                proc.set_param(prm.id, v);
                let mut l = vec![0.35f32; 64];
                let mut r = vec![0.35f32; 64];
                let c = ctx(64);
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &c);
                assert!(l.iter().chain(r.iter()).all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn reset_empties_the_pool() {
        let mut proc = GrainProcessor::new();
        proc.prepare(48_000.0, 64);
        proc.set_param(ids::DENSITY, 50.0);
        let mut l = vec![0.5f32; 64];
        let mut r = vec![0.5f32; 64];
        let c = ctx(64);
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &c);
        proc.reset();
        assert!(proc.grains.iter().all(|g| !g.active));
        assert!(proc.ring_l.iter().all(|v| *v == 0.0));
    }
}
