//! Transient Processor — attack/sustain shaping from a dual envelope follower.
//!
//! A fast follower and a slow follower run over the linked input level. The
//! difference between them is the transient content; the attack control scales
//! that difference into a gain curve, while the sustain control scales the slow
//! envelope's own level. The gain is applied to a delayed copy of the input so
//! it can anticipate the transient instead of lagging behind it.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH,
};

use crate::util::{db_to_lin, lin_to_db, param, sane, DelayLine, EnvFollower};

/// Stable plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.transient";

const P_ATTACK: u32 = 0;
const P_SUSTAIN: u32 = 1;
const P_SENSITIVITY: u32 = 2;
const P_OUTPUT: u32 = 3;
const P_MIX: u32 = 4;
const P_LOOKAHEAD: u32 = 5;

/// Static descriptor for the Transient Processor.
pub struct TransientPlugin {
    info: PluginInfo,
}

impl Default for TransientPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl TransientPlugin {
    /// Builds the plugin descriptor and its parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from(PLUGIN_ID),
                name: String::from("Transient Processor"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Dynamics"),
                description: String::from(
                    "Attack and sustain shaper driven by a fast/slow envelope ratio.",
                ),
                params: vec![
                    param(
                        P_ATTACK,
                        "Attack",
                        "%",
                        -100.0,
                        100.0,
                        0.0,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        0,
                    ),
                    param(
                        P_SUSTAIN,
                        "Sustain",
                        "%",
                        -100.0,
                        100.0,
                        0.0,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        0,
                    ),
                    param(
                        P_SENSITIVITY,
                        "Sensitivity",
                        "x",
                        0.0,
                        2.0,
                        1.0,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        0,
                    ),
                    param(
                        P_OUTPUT,
                        "Output",
                        "dB",
                        -24.0,
                        24.0,
                        0.0,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        0,
                    ),
                    param(
                        P_MIX,
                        "Mix",
                        "%",
                        0.0,
                        1.0,
                        1.0,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        0,
                    ),
                    param(
                        P_LOOKAHEAD,
                        "Lookahead",
                        "ms",
                        0.0,
                        10.0,
                        2.0,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        0,
                    ),
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for TransientPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(TransientProcessor::new())
    }
}

struct TransientProcessor {
    attack: f32,
    sustain: f32,
    sensitivity: f32,
    output_db: f32,
    mix: f32,
    lookahead_ms: f32,

    sample_rate: f32,
    fast: EnvFollower,
    slow: EnvFollower,
    delay_l: DelayLine,
    delay_r: DelayLine,
    out_gain: SmoothedParam,
    mix_smooth: SmoothedParam,
}

impl TransientProcessor {
    fn new() -> Self {
        Self {
            attack: 0.0,
            sustain: 0.0,
            sensitivity: 1.0,
            output_db: 0.0,
            mix: 1.0,
            lookahead_ms: 2.0,
            sample_rate: 48_000.0,
            fast: EnvFollower::new(1.5, 80.0, 48_000.0),
            slow: EnvFollower::new(25.0, 350.0, 48_000.0),
            delay_l: DelayLine::new(2),
            delay_r: DelayLine::new(2),
            out_gain: SmoothedParam::new(1.0, 48_000.0, 20.0),
            mix_smooth: SmoothedParam::new(1.0, 48_000.0, 20.0),
        }
    }

    fn lookahead_samples(&self) -> usize {
        let n = self.lookahead_ms.max(0.0) * 0.001 * self.sample_rate;
        (n as usize).min(self.delay_l.capacity().saturating_sub(1))
    }
}

impl Processor for TransientProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.fast.set_times(1.5, 80.0, self.sample_rate);
        self.slow.set_times(25.0, 350.0, self.sample_rate);
        self.fast.reset();
        self.slow.reset();
        let cap = (0.010 * self.sample_rate) as usize + 2;
        self.delay_l.resize(cap);
        self.delay_r.resize(cap);
        self.out_gain = SmoothedParam::new(db_to_lin(self.output_db), self.sample_rate, 20.0);
        self.mix_smooth = SmoothedParam::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let la = self.lookahead_samples();
        let atk = sane(self.attack, -100.0, 100.0) * 0.01;
        let sus = sane(self.sustain, -100.0, 100.0) * 0.01;
        let sens = sane(self.sensitivity, 0.0, 2.0);

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];
            if !dry_l.is_finite() || !dry_r.is_finite() {
                buffer.left[i] = 0.0;
                buffer.right[i] = 0.0;
                continue;
            }

            let det = dry_l.abs().max(dry_r.abs());
            let fdb = lin_to_db(self.fast.process(det));
            let sdb = lin_to_db(self.slow.process(det));

            // Transient term: the fast/slow gap, scaled by attack.
            let transient_db = ((fdb - sdb) * sens * atk * 1.5).clamp(-24.0, 24.0);
            // Sustain term: the slow envelope's own level, scaled by sustain.
            let sustain_db = (((sdb + 40.0).clamp(0.0, 30.0)) * sus * 0.6).clamp(-18.0, 18.0);

            let g = db_to_lin(transient_db + sustain_db) * self.out_gain.next();
            let mix = self.mix_smooth.next().clamp(0.0, 1.0);

            let wet_l = self.delay_l.write_read(dry_l, la) * g;
            let wet_r = self.delay_r.write_read(dry_r, la) * g;

            buffer.left[i] = dry_l * (1.0 - mix) + wet_l * mix;
            buffer.right[i] = dry_r * (1.0 - mix) + wet_r * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_ATTACK => self.attack = sane(value, -100.0, 100.0),
            P_SUSTAIN => self.sustain = sane(value, -100.0, 100.0),
            P_SENSITIVITY => self.sensitivity = sane(value, 0.0, 2.0),
            P_OUTPUT => {
                self.output_db = sane(value, -24.0, 24.0);
                self.out_gain.set_target(db_to_lin(self.output_db));
            }
            P_MIX => {
                self.mix = sane(value, 0.0, 1.0);
                self.mix_smooth.set_target(self.mix);
            }
            P_LOOKAHEAD => self.lookahead_ms = sane(value, 0.0, 10.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_ATTACK => self.attack,
            P_SUSTAIN => self.sustain,
            P_SENSITIVITY => self.sensitivity,
            P_OUTPUT => self.output_db,
            P_MIX => self.mix,
            P_LOOKAHEAD => self.lookahead_ms,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.fast.reset();
        self.slow.reset();
        self.delay_l.reset();
        self.delay_r.reset();
    }

    fn latency_samples(&self) -> usize {
        self.lookahead_samples()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{all_finite, rms, run_stereo, SR};

    fn click_track(frames: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; frames];
        let period = (0.25 * SR) as usize;
        let mut start = 0;
        while start < frames {
            for i in 0..period.min(frames - start) {
                let t = i as f32 / SR;
                out[start + i] = (-t / 0.02).exp() * if i == 0 { 1.0 } else { 0.8 };
            }
            start += period;
        }
        out
    }

    fn ratio_of_windows(x: &[f32]) -> f32 {
        // Energy in the first 8 ms after each hit vs the following 40 ms.
        let period = (0.25 * SR) as usize;
        let hit = (0.008 * SR) as usize;
        let tail = (0.040 * SR) as usize;
        let mut head_e = 0.0f64;
        let mut tail_e = 0.0f64;
        let mut start = 0;
        while start + hit + tail < x.len() {
            for i in 0..hit {
                let v = x[start + i] as f64;
                head_e += v * v;
            }
            for i in hit..hit + tail {
                let v = x[start + i] as f64;
                tail_e += v * v;
            }
            start += period;
        }
        let head = (head_e / 1.0).max(1e-12);
        let tail = (tail_e / 1.0).max(1e-12);
        (head / tail) as f32
    }

    #[test]
    fn registers_five_total() {
        let mut r = fs_plugin_api::Registry::new();
        assert_eq!(crate::register_all(&mut r), 5);
        assert!(r.find(PLUGIN_ID).is_some());
    }

    #[test]
    fn sharper_at_plus_hundred() {
        let plugin = TransientPlugin::new();
        let input = click_track((SR * 2.0) as usize);

        let mut sharp = plugin.create();
        sharp.prepare(SR, 512);
        sharp.set_param(P_ATTACK, 100.0);
        sharp.set_param(P_SUSTAIN, 0.0);
        sharp.set_param(P_MIX, 1.0);
        let out_sharp = run_stereo(sharp.as_mut(), &input, 256);

        let mut soft = plugin.create();
        soft.prepare(SR, 512);
        soft.set_param(P_ATTACK, -100.0);
        soft.set_param(P_SUSTAIN, 0.0);
        soft.set_param(P_MIX, 1.0);
        let out_soft = run_stereo(soft.as_mut(), &input, 256);

        let r_sharp = ratio_of_windows(&out_sharp);
        let r_soft = ratio_of_windows(&out_soft);
        assert!(
            r_sharp > r_soft * 1.5,
            "sharp {r_sharp} should exceed soft {r_soft}"
        );
        assert!(all_finite(&out_sharp) && all_finite(&out_soft));
    }

    #[test]
    fn finite_over_long_run() {
        let plugin = TransientPlugin::new();
        let mut p = plugin.create();
        p.prepare(SR, 512);
        let input: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f32 / SR;
                0.6 * (2.0 * std::f32::consts::PI * 110.0 * t).sin()
            })
            .collect();
        let out = run_stereo(p.as_mut(), &input, 512);
        assert_eq!(out.len(), 48_000);
        assert!(all_finite(&out));
        assert!(rms(&out) > 0.01);
    }

    #[test]
    fn extremes_are_finite_and_quiet_safe() {
        let plugin = TransientPlugin::new();
        let input: Vec<f32> = (0..48_000)
            .map(|i| {
                let t = i as f32 / SR;
                0.5 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
            })
            .collect();
        for &v in &[-100.0f32, 100.0] {
            let mut p = plugin.create();
            p.prepare(SR, 512);
            p.set_param(P_ATTACK, v);
            p.set_param(P_SUSTAIN, -v);
            p.set_param(P_SENSITIVITY, if v > 0.0 { 2.0 } else { 0.0 });
            p.set_param(P_OUTPUT, -v * 0.24);
            p.set_param(P_MIX, 1.0);
            p.set_param(P_LOOKAHEAD, if v > 0.0 { 10.0 } else { 0.0 });
            let out = run_stereo(p.as_mut(), &input, 256);
            assert!(all_finite(&out), "non-finite at {v}");
        }
    }
}
