//! `studio.ferrous.trance_gate` — a tempo-synced rhythmic gate.
//!
//! Sixteen steps with individual on/off and level, locked to the host transport
//! through `ctx.bpm` and `ctx.position_beats`. Attack and release shape each
//! step, depth sets how far the gate closes and mix blends the result.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::{one_pole, param, stepped, unit, unit_norm};

/// Number of gate steps.
pub const STEPS: usize = 16;

/// Parameter id of the first on/off switch.
pub const P_ON0: u32 = 0;
/// Parameter id of the first step level.
pub const P_LEVEL0: u32 = STEPS as u32;
/// Parameter id: rate division.
pub const P_RATE: u32 = (STEPS * 2) as u32;
/// Parameter id: attack time.
pub const P_ATTACK: u32 = P_RATE + 1;
/// Parameter id: release time.
pub const P_RELEASE: u32 = P_ATTACK + 1;
/// Parameter id: gate depth.
pub const P_DEPTH: u32 = P_RELEASE + 1;
/// Parameter id: dry/wet mix.
pub const P_MIX: u32 = P_DEPTH + 1;

/// Descriptor for the Trance Gate plugin.
pub struct TranceGatePlugin {
    info: PluginInfo,
}

impl Default for TranceGatePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl TranceGatePlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let mut params: Vec<ParamInfo> = Vec::with_capacity(STEPS * 2 + 5);
        for i in 0..STEPS {
            params.push(stepped(
                P_ON0 + i as u32,
                &format!("Step {} On", i + 1),
                0.0,
                1.0,
                1.0,
                2,
            ));
        }
        for i in 0..STEPS {
            params.push(unit_norm(
                P_LEVEL0 + i as u32,
                &format!("Step {} Level", i + 1),
                1.0,
            ));
        }
        params.push(param(
            P_RATE,
            "Rate",
            "",
            0.0,
            3.0,
            2.0,
            PARAM_AUTOMATABLE | PARAM_STEPPED,
            4,
        ));
        params.push(param(
            P_ATTACK,
            "Attack",
            "ms",
            0.0,
            200.0,
            2.0,
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
            0,
        ));
        params.push(param(
            P_RELEASE,
            "Release",
            "ms",
            0.0,
            500.0,
            60.0,
            PARAM_AUTOMATABLE | PARAM_SMOOTH,
            0,
        ));
        params.push(unit_norm(P_DEPTH, "Depth", 1.0));
        params.push(unit_norm(P_MIX, "Mix", 1.0));
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.trance_gate"),
                name: String::from("Trance Gate"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Performance"),
                description: String::from(
                    "Sixteen-step tempo-synced gate with per-step level, rate division, attack, release, depth and mix.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for TranceGatePlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        let mut p = TranceGateProcessor::new();
        p.prepare(48_000.0, fs_plugin_api::MAX_BLOCK);
        Box::new(p)
    }
}

/// Live Trance Gate instance.
pub struct TranceGateProcessor {
    on: [bool; STEPS],
    level: [f32; STEPS],
    rate: u32,
    attack: f32,
    release: f32,
    depth: f32,
    mix: f32,
    gain: f32,
    sr: f32,
    attack_coef: f32,
    release_coef: f32,
}

impl Default for TranceGateProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl TranceGateProcessor {
    /// Builds a gate with every step on at unity level.
    pub fn new() -> Self {
        Self {
            on: [true; STEPS],
            level: [1.0; STEPS],
            rate: 2,
            attack: 2.0,
            release: 60.0,
            depth: 1.0,
            mix: 1.0,
            gain: 1.0,
            sr: 48_000.0,
            attack_coef: 1.0,
            release_coef: 1.0,
        }
    }

    /// Beat length of one step for the current rate division.
    pub fn step_beats(&self) -> f64 {
        let div = 4u32 << self.rate.min(3);
        4.0 / div as f64
    }

    /// Returns the step index active at a given transport position.
    pub fn step_at(&self, position_beats: f64) -> usize {
        let sb = self.step_beats().max(1e-9);
        let idx = (position_beats / sb).floor() as i64;
        (idx.rem_euclid(STEPS as i64)) as usize
    }
}

impl Processor for TranceGateProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.attack_coef = one_pole(self.attack, self.sr);
        self.release_coef = one_pole(self.release, self.sr);
        self.gain = 1.0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        let sr = self.sr;
        let step_beats = self.step_beats().max(1e-9);
        let beats_per_sample = (ctx.bpm.max(1.0) as f64 / 60.0) / sr as f64;
        let mut pos = if ctx.playing {
            ctx.position_beats.max(0.0)
        } else {
            0.0
        };

        for i in 0..frames {
            let idx = ((pos / step_beats).floor() as i64).rem_euclid(STEPS as i64) as usize;
            let target = if self.on[idx] { self.level[idx] } else { 0.0 };

            let coef = if target > self.gain {
                self.attack_coef
            } else {
                self.release_coef
            };
            self.gain += (target - self.gain) * coef;
            if !self.gain.is_finite() {
                self.gain = 0.0;
            }

            let g = 1.0 - self.depth * (1.0 - self.gain);
            let in_l = buffer.left[i];
            let in_r = buffer.right[i];
            let wet_l = in_l * g;
            let wet_r = in_r * g;
            buffer.left[i] = in_l + (wet_l - in_l) * self.mix;
            buffer.right[i] = in_r + (wet_r - in_r) * self.mix;

            pos += beats_per_sample;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (P_ON0..P_ON0 + STEPS as u32).contains(&id) {
            self.on[(id - P_ON0) as usize] = value >= 0.5;
        } else if (P_LEVEL0..P_LEVEL0 + STEPS as u32).contains(&id) {
            self.level[(id - P_LEVEL0) as usize] = unit(value);
        } else {
            match id {
                P_RATE => self.rate = (value.round().max(0.0) as u32).min(3),
                P_ATTACK => {
                    self.attack = value.clamp(0.0, 200.0);
                    self.attack_coef = one_pole(self.attack, self.sr);
                }
                P_RELEASE => {
                    self.release = value.clamp(0.0, 500.0);
                    self.release_coef = one_pole(self.release, self.sr);
                }
                P_DEPTH => self.depth = unit(value),
                P_MIX => self.mix = unit(value),
                _ => {}
            }
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (P_ON0..P_ON0 + STEPS as u32).contains(&id) {
            if self.on[(id - P_ON0) as usize] {
                1.0
            } else {
                0.0
            }
        } else if (P_LEVEL0..P_LEVEL0 + STEPS as u32).contains(&id) {
            self.level[(id - P_LEVEL0) as usize]
        } else {
            match id {
                P_RATE => self.rate as f32,
                P_ATTACK => self.attack,
                P_RELEASE => self.release,
                P_DEPTH => self.depth,
                P_MIX => self.mix,
                _ => 0.0,
            }
        }
    }

    fn reset(&mut self) {
        self.gain = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, ProcessContext};

    const SR: f32 = 48_000.0;
    const BPM: f32 = 120.0;

    fn ctx(frames: usize, beats: f64) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: BPM,
            position_beats: beats,
            playing: true,
        }
    }

    fn build() -> TranceGateProcessor {
        let mut p = TranceGateProcessor::new();
        p.prepare(SR, 512);
        p.set_param(P_RATE, 2.0); // 1/16 -> 0.25 beats per step
        p.set_param(P_ATTACK, 0.0);
        p.set_param(P_RELEASE, 0.0);
        p.set_param(P_MIX, 1.0);
        p.set_param(P_DEPTH, 1.0);
        for i in 0..STEPS {
            p.set_param(P_LEVEL0 + i as u32, 1.0);
        }
        p
    }

    fn run(p: &mut TranceGateProcessor, frames: usize, beats: f64) -> Vec<f32> {
        let mut l = vec![1.0f32; frames];
        let mut r = vec![1.0f32; frames];
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(frames, beats));
        l
    }

    #[test]
    fn off_step_is_silent_and_on_step_is_not() {
        let mut p = build();
        p.set_param(P_ON0 + 1, 0.0); // step 2 off

        // 1/16 at 120 bpm -> 0.25 beats per step -> 6000 samples per step.
        let step_samples = 6000usize;
        let out = run(&mut p, step_samples * 4, 0.0);

        let step0 = &out[100..1000];
        assert!(
            step0.iter().all(|v| (*v - 1.0).abs() < 1e-3),
            "step 0 should pass"
        );

        let step1 = &out[step_samples + 100..step_samples + 1000];
        assert!(
            step1.iter().all(|v| v.abs() < 1e-3),
            "step 1 should be silent"
        );

        let step2 = &out[step_samples * 2 + 100..step_samples * 2 + 1000];
        assert!(
            step2.iter().all(|v| (*v - 1.0).abs() < 1e-3),
            "step 2 should pass"
        );
    }

    #[test]
    fn step_boundaries_follow_bpm() {
        let mut p = build();
        // 1/4 note division: 1 beat per step, 0.5 s at 120 bpm.
        p.set_param(P_RATE, 0.0);
        p.set_param(P_ON0 + 1, 0.0);
        let step_samples = (SR * 0.5) as usize;
        let out = run(&mut p, step_samples * 2 + 200, 0.0);
        assert!(
            (out[step_samples - 10] - 1.0).abs() < 1e-3,
            "still step 0 before boundary"
        );
        assert!(
            out[step_samples + 20].abs() < 1e-3,
            "step 1 off after boundary"
        );
    }

    #[test]
    fn step_index_is_correct() {
        let p = build();
        assert_eq!(p.step_at(0.0), 0);
        assert_eq!(p.step_at(0.26), 1);
        assert_eq!(p.step_at(4.0), 0, "16 steps of 0.25 beats = 4 beats");
        assert_eq!(p.step_at(-0.1), STEPS - 1, "negative position wraps");
    }

    #[test]
    fn depth_and_mix_scale_output() {
        let mut p = build();
        p.set_param(P_DEPTH, 0.0);
        let out = run(&mut p, 1024, 0.0);
        assert!(
            out.iter().all(|v| (*v - 1.0).abs() < 1e-3),
            "depth 0 leaves dry"
        );

        let mut p = build();
        p.set_param(P_MIX, 0.0);
        let out = run(&mut p, 1024, 0.0);
        assert!(
            out.iter().all(|v| (*v - 1.0).abs() < 1e-3),
            "mix 0 leaves dry"
        );
    }
}
