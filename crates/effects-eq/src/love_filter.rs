//! `studio.ferrous.love_filter` — two modulated filter stages.
//!
//! Two independent filter stages in series, each with its own shape, cutoff,
//! resonance and drive. A free-running LFO and an envelope follower can be
//! routed to either stage, both, or neither, so a single instance covers
//! everything from a slow auto-wah to a hard rhythmic gate.
//!
//! Modulation is summed in the log-frequency domain — octaves, not hertz — so a
//! swept cutoff moves musically instead of racing through the top of the band.
//! Routing is a bitmask: bit 0 is stage one, bit 1 is stage two.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::biquad::{design, Biquad, FilterType};
use crate::modulation::{modulated_cutoff, soft_clip, EnvFollower, Lfo, LfoShape};

/// Samples between coefficient refreshes.
const CONTROL_INTERVAL: u32 = 16;

/// Octaves of cutoff swing at full LFO depth.
const LFO_OCTAVES: f32 = 5.0;
/// Octaves of cutoff swing at full envelope depth.
const ENV_OCTAVES: f32 = 5.0;

/// Stages in the chain.
pub const STAGE_COUNT: usize = 2;

/// Parameter ids.
mod pid {
    /// Stage one shape.
    pub const S1_TYPE: u32 = 0;
    /// Stage one cutoff.
    pub const S1_CUTOFF: u32 = 1;
    /// Stage one resonance.
    pub const S1_RES: u32 = 2;
    /// Stage one drive.
    pub const S1_DRIVE: u32 = 3;
    /// Stage two shape.
    pub const S2_TYPE: u32 = 4;
    /// Stage two cutoff.
    pub const S2_CUTOFF: u32 = 5;
    /// Stage two resonance.
    pub const S2_RES: u32 = 6;
    /// Stage two drive.
    pub const S2_DRIVE: u32 = 7;
    /// LFO rate.
    pub const LFO_RATE: u32 = 8;
    /// LFO shape.
    pub const LFO_SHAPE: u32 = 9;
    /// LFO depth.
    pub const LFO_DEPTH: u32 = 10;
    /// Envelope attack.
    pub const ENV_ATTACK: u32 = 11;
    /// Envelope release.
    pub const ENV_RELEASE: u32 = 12;
    /// Envelope depth.
    pub const ENV_DEPTH: u32 = 13;
    /// LFO routing mask.
    pub const LFO_TARGET: u32 = 14;
    /// Envelope routing mask.
    pub const ENV_TARGET: u32 = 15;
    /// Dry/wet blend.
    pub const MIX: u32 = 16;
}

/// Maps the stepped type parameter onto a cookbook shape.
fn shape_from_index(index: u32) -> FilterType {
    match index {
        0 => FilterType::LowPass,
        1 => FilterType::HighPass,
        2 => FilterType::BandPass,
        _ => FilterType::Notch,
    }
}

/// Maps a shape back onto its menu index.
fn index_from_shape(kind: FilterType) -> u32 {
    match kind {
        FilterType::LowPass => 0,
        FilterType::HighPass => 1,
        FilterType::BandPass => 2,
        _ => 3,
    }
}

/// One modulated filter stage.
#[derive(Debug, Clone, Copy)]
struct Stage {
    kind: FilterType,
    cutoff: f32,
    resonance: f32,
    drive_db: f32,
    filters: [Biquad; 2],
    modulated_cutoff: f32,
}

impl Stage {
    fn new(kind: FilterType, cutoff: f32) -> Self {
        Self {
            kind,
            cutoff,
            resonance: 0.2,
            drive_db: 0.0,
            filters: [Biquad::default(); 2],
            modulated_cutoff: cutoff,
        }
    }

    fn q(&self) -> f32 {
        (std::f32::consts::FRAC_1_SQRT_2 + self.resonance.clamp(0.0, 1.0) * 15.0).clamp(0.05, 30.0)
    }

    fn refresh(&mut self, octave_offset: f32, sample_rate: f32) {
        let fc = modulated_cutoff(self.cutoff, octave_offset, sample_rate);
        self.modulated_cutoff = fc;
        let coeffs = design(self.kind, fc, self.q(), 0.0, sample_rate);
        self.filters[0].set_coeffs(coeffs);
        self.filters[1].set_coeffs(coeffs);
    }

    fn reset(&mut self) {
        self.filters[0].reset();
        self.filters[1].reset();
    }

    #[inline]
    fn process(&mut self, l: f32, r: f32) -> (f32, f32) {
        (self.filters[0].process(l), self.filters[1].process(r))
    }
}

/// Descriptor for the modulated dual filter.
#[derive(Debug)]
pub struct LovePhilterPlugin {
    info: PluginInfo,
}

impl Default for LovePhilterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl LovePhilterPlugin {
    /// Builds the descriptor and its parameter table.
    pub fn new() -> Self {
        let mut params = Vec::with_capacity(17);
        let stage_defs: [(u32, &str, u32, f32); 2] = [
            (pid::S1_TYPE, "Stage 1", 0, 900.0),
            (pid::S2_TYPE, "Stage 2", 0, 3_200.0),
        ];
        for (base, label, ty_default, cutoff_default) in stage_defs {
            params.push(ParamInfo {
                id: base,
                name: format!("{label} Type"),
                unit: String::new(),
                min: 0.0,
                max: 3.0,
                default: ty_default as f32,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: 4,
            });
            params.push(ParamInfo {
                id: base + 1,
                name: format!("{label} Cutoff"),
                unit: String::from("Hz"),
                min: 20.0,
                max: 20_000.0,
                default: cutoff_default,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 2,
                name: format!("{label} Reso"),
                unit: String::new(),
                min: 0.0,
                max: 1.0,
                default: 0.2,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 3,
                name: format!("{label} Drive"),
                unit: String::from("dB"),
                min: 0.0,
                max: 24.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            });
        }

        params.push(ParamInfo {
            id: pid::LFO_RATE,
            name: String::from("LFO Rate"),
            unit: String::from("Hz"),
            min: 0.01,
            max: 20.0,
            default: 0.8,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        params.push(ParamInfo {
            id: pid::LFO_SHAPE,
            name: String::from("LFO Shape"),
            unit: String::new(),
            min: 0.0,
            max: 4.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 5,
        });
        params.push(ParamInfo {
            id: pid::LFO_DEPTH,
            name: String::from("LFO Depth"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });
        params.push(ParamInfo {
            id: pid::ENV_ATTACK,
            name: String::from("Env Attack"),
            unit: String::from("ms"),
            min: 0.5,
            max: 500.0,
            default: 10.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        params.push(ParamInfo {
            id: pid::ENV_RELEASE,
            name: String::from("Env Release"),
            unit: String::from("ms"),
            min: 1.0,
            max: 2_000.0,
            default: 120.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        params.push(ParamInfo {
            id: pid::ENV_DEPTH,
            name: String::from("Env Depth"),
            unit: String::new(),
            min: -1.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
            steps: 0,
        });
        params.push(ParamInfo {
            id: pid::LFO_TARGET,
            name: String::from("LFO Target"),
            unit: String::new(),
            min: 0.0,
            max: 3.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 4,
        });
        params.push(ParamInfo {
            id: pid::ENV_TARGET,
            name: String::from("Env Target"),
            unit: String::new(),
            min: 0.0,
            max: 3.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 4,
        });
        params.push(ParamInfo {
            id: pid::MIX,
            name: String::from("Mix"),
            unit: String::from("%"),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });

        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.love_filter"),
                name: String::from("Love Philter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Filter"),
                description: String::from(
                    "Two filter stages with routable LFO and envelope follower modulation.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for LovePhilterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(LovePhilterProcessor::new())
    }
}

/// Live instance of the modulated dual filter.
#[derive(Debug, Clone)]
pub struct LovePhilterProcessor {
    stages: [Stage; STAGE_COUNT],
    lfo_rate: f32,
    lfo_shape: LfoShape,
    lfo_depth: f32,
    env_attack_ms: f32,
    env_release_ms: f32,
    env_depth: f32,
    lfo_target: u32,
    env_target: u32,
    mix: f32,
    lfo: Lfo,
    lfo_value: f32,
    env: EnvFollower,
    sample_rate: f32,
    countdown: u32,
}

impl Default for LovePhilterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LovePhilterProcessor {
    /// Fresh instance at the factory defaults.
    pub fn new() -> Self {
        let mut this = Self {
            stages: [
                Stage::new(FilterType::LowPass, 900.0),
                Stage::new(FilterType::LowPass, 3_200.0),
            ],
            lfo_rate: 0.8,
            lfo_shape: LfoShape::Sine,
            lfo_depth: 0.0,
            env_attack_ms: 10.0,
            env_release_ms: 120.0,
            env_depth: 0.0,
            lfo_target: 1,
            env_target: 0,
            mix: 1.0,
            lfo: Lfo::new(),
            lfo_value: 0.0,
            env: EnvFollower::new(),
            sample_rate: 48_000.0,
            countdown: 0,
        };
        this.refresh(48_000.0);
        this
    }

    /// The cutoff one stage is currently running at, modulation included.
    pub fn stage_cutoff(&self, index: usize) -> Option<f32> {
        self.stages.get(index).map(|s| s.modulated_cutoff)
    }

    /// Current LFO output, in `-1.0..=1.0`.
    pub fn lfo_value(&self) -> f32 {
        self.lfo_value
    }

    /// Current envelope follower output, in `0.0..=1.0` nominally.
    pub fn envelope_value(&self) -> f32 {
        self.env.value()
    }

    fn refresh(&mut self, sample_rate: f32) {
        let lfo_oct = self.lfo_value * self.lfo_depth * LFO_OCTAVES;
        let env_oct = self.env.value() * self.env_depth * ENV_OCTAVES;
        for (index, stage) in self.stages.iter_mut().enumerate() {
            let bit = 1u32 << index;
            let mut oct = 0.0f32;
            if self.lfo_target & bit != 0 {
                oct += lfo_oct;
            }
            if self.env_target & bit != 0 {
                oct += env_oct;
            }
            stage.refresh(oct, sample_rate);
        }
    }
}

impl Processor for LovePhilterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate >= 8_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.countdown = 0;
        self.refresh(self.sample_rate);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = if ctx.sample_rate.is_finite() && ctx.sample_rate >= 8_000.0 {
            ctx.sample_rate
        } else {
            self.sample_rate
        };
        if (sr - self.sample_rate).abs() > 0.5 {
            self.sample_rate = sr;
            self.refresh(sr);
        }

        let mix = self.mix.clamp(0.0, 1.0);
        let drive_gain = [
            10f32.powf(self.stages[0].drive_db / 20.0),
            10f32.powf(self.stages[1].drive_db / 20.0),
        ];
        let driven = [
            self.stages[0].drive_db > 0.01,
            self.stages[1].drive_db > 0.01,
        ];
        let attack_s = (self.env_attack_ms * 0.001).max(0.000_05);
        let release_s = (self.env_release_ms * 0.001).max(0.000_1);

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];

            self.env
                .process((dry_l + dry_r) * 0.5, attack_s, release_s, sr);

            if self.countdown == 0 {
                self.lfo_value = self.lfo.tick(self.lfo_rate, self.lfo_shape, sr);
                self.refresh(sr);
                self.countdown = CONTROL_INTERVAL;
            }
            self.countdown -= 1;

            let mut l = dry_l;
            let mut r = dry_r;
            for stage in 0..STAGE_COUNT {
                if driven[stage] {
                    let g = drive_gain[stage];
                    l = soft_clip(l, g);
                    r = soft_clip(r, g);
                }
                let (nl, nr) = self.stages[stage].process(l, r);
                l = nl;
                r = nr;
            }

            buffer.left[i] = dry_l + (l - dry_l) * mix;
            buffer.right[i] = dry_r + (r - dry_r) * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            pid::S1_TYPE => {
                self.stages[0].kind = shape_from_index(v.clamp(0.0, 3.0).round() as u32)
            }
            pid::S1_CUTOFF => self.stages[0].cutoff = v.clamp(20.0, 20_000.0),
            pid::S1_RES => self.stages[0].resonance = v.clamp(0.0, 1.0),
            pid::S1_DRIVE => self.stages[0].drive_db = v.clamp(0.0, 24.0),
            pid::S2_TYPE => {
                self.stages[1].kind = shape_from_index(v.clamp(0.0, 3.0).round() as u32)
            }
            pid::S2_CUTOFF => self.stages[1].cutoff = v.clamp(20.0, 20_000.0),
            pid::S2_RES => self.stages[1].resonance = v.clamp(0.0, 1.0),
            pid::S2_DRIVE => self.stages[1].drive_db = v.clamp(0.0, 24.0),
            pid::LFO_RATE => self.lfo_rate = v.clamp(0.01, 20.0),
            pid::LFO_SHAPE => {
                self.lfo_shape = LfoShape::from_index(v.clamp(0.0, 4.0).round() as u32)
            }
            pid::LFO_DEPTH => self.lfo_depth = v.clamp(0.0, 1.0),
            pid::ENV_ATTACK => self.env_attack_ms = v.clamp(0.5, 500.0),
            pid::ENV_RELEASE => self.env_release_ms = v.clamp(1.0, 2_000.0),
            pid::ENV_DEPTH => self.env_depth = v.clamp(-1.0, 1.0),
            pid::LFO_TARGET => self.lfo_target = v.clamp(0.0, 3.0).round() as u32,
            pid::ENV_TARGET => self.env_target = v.clamp(0.0, 3.0).round() as u32,
            pid::MIX => self.mix = v.clamp(0.0, 1.0),
            _ => {}
        }
        self.refresh(self.sample_rate);
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            pid::S1_TYPE => index_from_shape(self.stages[0].kind) as f32,
            pid::S1_CUTOFF => self.stages[0].cutoff,
            pid::S1_RES => self.stages[0].resonance,
            pid::S1_DRIVE => self.stages[0].drive_db,
            pid::S2_TYPE => index_from_shape(self.stages[1].kind) as f32,
            pid::S2_CUTOFF => self.stages[1].cutoff,
            pid::S2_RES => self.stages[1].resonance,
            pid::S2_DRIVE => self.stages[1].drive_db,
            pid::LFO_RATE => self.lfo_rate,
            pid::LFO_SHAPE => self.lfo_shape.index() as f32,
            pid::LFO_DEPTH => self.lfo_depth,
            pid::ENV_ATTACK => self.env_attack_ms,
            pid::ENV_RELEASE => self.env_release_ms,
            pid::ENV_DEPTH => self.env_depth,
            pid::LFO_TARGET => self.lfo_target as f32,
            pid::ENV_TARGET => self.env_target as f32,
            pid::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for stage in self.stages.iter_mut() {
            stage.reset();
        }
        self.lfo.reset();
        self.lfo_value = 0.0;
        self.env.reset();
        self.countdown = 0;
        self.refresh(self.sample_rate);
    }
}

/// Registers the modulated filter, returning how many plugins were added.
pub fn register(registry: &mut Registry) -> usize {
    if registry.register(std::sync::Arc::new(LovePhilterPlugin::new())) {
        1
    } else {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{measure_gain_db, passthrough_error, run_silent_and_sine};

    const SR: f32 = 48_000.0;

    fn fresh() -> LovePhilterProcessor {
        let mut p = LovePhilterProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn plugin_metadata_is_complete() {
        let p = LovePhilterPlugin::new();
        let info = p.info();
        assert_eq!(info.id, "studio.ferrous.love_filter");
        assert_eq!(info.name, "Love Philter");
        assert_eq!(info.category, "Filter");
        assert_eq!(info.params.len(), 17);

        let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), 17, "duplicate ids");

        for id in [pid::S1_CUTOFF, pid::S2_CUTOFF] {
            let f = info.param(id).expect("cutoff");
            assert!(f.flags & PARAM_LOG != 0);
            assert_eq!(f.unit, "Hz");
        }
        let shape = info.param(pid::LFO_SHAPE).expect("shape");
        assert!(shape.is_stepped());
        assert_eq!(shape.steps, 5);
        for id in [pid::LFO_TARGET, pid::ENV_TARGET] {
            let t = info.param(id).expect("target");
            assert!(t.is_stepped());
            assert_eq!(t.steps, 4);
        }
    }

    #[test]
    fn full_dry_is_a_passthrough() {
        let mut p = fresh();
        p.set_param(pid::MIX, 0.0);
        p.set_param(pid::S1_CUTOFF, 300.0);
        p.set_param(pid::S2_CUTOFF, 600.0);
        p.set_param(pid::LFO_DEPTH, 1.0);
        let err = passthrough_error(&mut p, SR);
        assert!(err < 1e-4, "dry error {err}");
    }

    #[test]
    fn lowpass_stage_attenuates_five_kilohertz() {
        let mut p = fresh();
        p.set_param(pid::S1_TYPE, 0.0);
        p.set_param(pid::S1_CUTOFF, 500.0);
        p.set_param(pid::S1_RES, 0.0);
        p.set_param(pid::S2_TYPE, 1.0); // high pass, out of the way
        p.set_param(pid::S2_CUTOFF, 20.0);
        let gain = measure_gain_db(&mut p, 5_000.0, SR, 0.25);
        assert!(gain < -20.0, "5 kHz gain {gain}");
    }

    #[test]
    fn two_stages_cascade() {
        let mut p = fresh();
        p.set_param(pid::S1_TYPE, 0.0);
        p.set_param(pid::S2_TYPE, 0.0);
        p.set_param(pid::S1_CUTOFF, 1_000.0);
        p.set_param(pid::S2_CUTOFF, 1_000.0);
        p.set_param(pid::S1_RES, 0.0);
        p.set_param(pid::S2_RES, 0.0);
        let gain = measure_gain_db(&mut p, 8_000.0, SR, 0.25);
        assert!(gain < -50.0, "cascaded gain {gain}");
    }

    #[test]
    fn lfo_routes_only_to_its_target() {
        let mut p = fresh();
        p.set_param(pid::LFO_DEPTH, 1.0);
        p.set_param(pid::LFO_RATE, 5.0);
        p.set_param(pid::LFO_TARGET, 1.0); // stage one only
        p.prepare(SR, 512);

        let mut l = [0.0f32; 64];
        let mut r = [0.0f32; 64];
        let ctx = ProcessContext {
            sample_rate: SR,
            frames: 64,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let mut s1_min = f32::MAX;
        let mut s1_max = f32::MIN;
        let mut s2_min = f32::MAX;
        let mut s2_max = f32::MIN;
        for i in 0..400 {
            for k in 0..64 {
                let n = (i * 64 + k) as f32;
                let s = (2.0 * std::f32::consts::PI * 440.0 * n / SR).sin() * 0.3;
                l[k] = s;
                r[k] = s;
            }
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx);
            let c1 = p.stage_cutoff(0).expect("stage 1");
            let c2 = p.stage_cutoff(1).expect("stage 2");
            s1_min = s1_min.min(c1);
            s1_max = s1_max.max(c1);
            s2_min = s2_min.min(c2);
            s2_max = s2_max.max(c2);
        }
        assert!(
            s1_max - s1_min > 100.0,
            "stage 1 did not move: {s1_min}..{s1_max}"
        );
        assert!(
            (s2_max - s2_min).abs() < 1.0,
            "stage 2 moved: {s2_min}..{s2_max}"
        );
    }

    #[test]
    fn envelope_targets_both_stages() {
        let mut p = fresh();
        p.set_param(pid::ENV_DEPTH, 1.0);
        p.set_param(pid::ENV_TARGET, 3.0); // both
        p.set_param(pid::ENV_ATTACK, 1.0);
        p.set_param(pid::ENV_RELEASE, 50.0);
        p.prepare(SR, 512);
        let before = (p.stage_cutoff(0).unwrap(), p.stage_cutoff(1).unwrap());

        let mut l = [0.0f32; 256];
        let mut r = [0.0f32; 256];
        let ctx = ProcessContext {
            sample_rate: SR,
            frames: 256,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        for _ in 0..40 {
            l.fill(0.8);
            r.fill(0.8);
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            p.process(buf, &ctx);
        }
        let after = (p.stage_cutoff(0).unwrap(), p.stage_cutoff(1).unwrap());
        assert!(after.0 > before.0 * 2.0, "stage 1 {before:?} -> {after:?}");
        assert!(after.1 > before.1 * 2.0, "stage 2 {before:?} -> {after:?}");
    }

    #[test]
    fn every_lfo_shape_is_bounded() {
        for shape in 0..5 {
            let mut p = fresh();
            p.set_param(pid::LFO_SHAPE, shape as f32);
            p.set_param(pid::LFO_DEPTH, 1.0);
            p.set_param(pid::LFO_RATE, 12.0);
            p.set_param(pid::LFO_TARGET, 3.0);
            p.set_param(pid::S1_RES, 0.9);
            p.set_param(pid::S2_RES, 0.9);
            assert!(run_silent_and_sine(&mut p, SR, 24_000), "shape {shape}");
        }
    }

    #[test]
    fn max_resonance_does_not_self_oscillate() {
        let mut p = fresh();
        p.set_param(pid::S1_RES, 1.0);
        p.set_param(pid::S2_RES, 1.0);
        p.set_param(pid::S1_CUTOFF, 300.0);
        p.set_param(pid::S2_CUTOFF, 1_200.0);
        p.reset();

        assert!(run_silent_and_sine(&mut p, SR, 8_192));
        p.reset();
        assert!(
            crate::testutil::impulse_decays(&mut p, SR, 48_000),
            "philter kept ringing after the impulse"
        );
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let plugin = LovePhilterPlugin::new();
        let info = plugin.info().clone();
        for param in &info.params {
            for value in [param.min, param.max] {
                let mut p = fresh();
                p.set_param(param.id, value);
                assert!(p.get_param(param.id).is_finite(), "{}", param.name);
                assert!(
                    run_silent_and_sine(&mut p, SR, 4_096),
                    "{} = {value}",
                    param.name
                );
            }
        }
    }

    #[test]
    fn register_adds_exactly_one() {
        let mut reg = Registry::new();
        assert_eq!(register(&mut reg), 1);
        assert_eq!(register(&mut reg), 0);
        assert!(reg.find("studio.ferrous.love_filter").is_some());
    }
}
