//! `studio.ferrous.emphasis` — three-stage mastering compressor plus limiter.
//!
//! Emphasis is the "finish it" chain: three serial soft-knee compressors with
//! independent timing, then a look-ahead brickwall limiter. The whole chain can
//! run at 1×, 2× or 4× with an in-house half-band oversampler, so the limiter
//! reacts to inter-sample peaks rather than to the base-rate samples alone.
//!
//! ```text
//! in ─► ×input ─► comp1 ─► comp2 ─► comp3 ─► [look-ahead] limiter ─► mix ─► out
//! ```

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{db_to_lin, flush, lin_to_db, param, sane, time_coeff, DelayLine, OverSampler};

/// Stable parameter ids.
pub mod ids {
    /// Input trim in dB.
    pub const INPUT_GAIN: u32 = 0;
    /// Output ceiling in dBFS.
    pub const CEILING: u32 = 1;
    /// Dry/wet mix in percent.
    pub const MIX: u32 = 2;
    /// Oversampling selector (1×, 2×, 4×).
    pub const OVERSAMPLE: u32 = 3;
    /// Stage 1 threshold.
    pub const S1_THRESHOLD: u32 = 4;
    /// Stage 1 ratio.
    pub const S1_RATIO: u32 = 5;
    /// Stage 1 attack.
    pub const S1_ATTACK: u32 = 6;
    /// Stage 1 release.
    pub const S1_RELEASE: u32 = 7;
    /// Stage 2 threshold.
    pub const S2_THRESHOLD: u32 = 8;
    /// Stage 2 ratio.
    pub const S2_RATIO: u32 = 9;
    /// Stage 2 attack.
    pub const S2_ATTACK: u32 = 10;
    /// Stage 2 release.
    pub const S2_RELEASE: u32 = 11;
    /// Stage 3 threshold.
    pub const S3_THRESHOLD: u32 = 12;
    /// Stage 3 ratio.
    pub const S3_RATIO: u32 = 13;
    /// Stage 3 attack.
    pub const S3_ATTACK: u32 = 14;
    /// Stage 3 release.
    pub const S3_RELEASE: u32 = 15;
    /// Limiter release.
    pub const LIMITER_RELEASE: u32 = 16;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.emphasis";

/// Limiter look-ahead, in milliseconds.
const LOOKAHEAD_MS: f32 = 2.0;

/// Oversampling factors, in parameter order.
pub const OVERSAMPLING: [usize; 3] = [1, 2, 4];

fn info() -> PluginInfo {
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Emphasis"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("Dynamics"),
        description: String::from(
            "Mastering chain: three serial compressors followed by a \
             look-ahead brickwall limiter, with 1×/2×/4× oversampling and a \
             reported latency.",
        ),
        params: vec![
            param(
                ids::INPUT_GAIN,
                "Input Gain",
                "dB",
                -24.0,
                24.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            ),
            param(
                ids::CEILING,
                "Ceiling",
                "dBFS",
                -12.0,
                0.0,
                -0.3,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::MIX,
                "Mix",
                "%",
                0.0,
                100.0,
                100.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::OVERSAMPLE,
                "Oversampling",
                "×",
                0.0,
                2.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                3,
            ),
            param(
                ids::S1_THRESHOLD,
                "Stage 1 Threshold",
                "dB",
                -48.0,
                0.0,
                -18.0,
                PARAM_AUTOMATABLE,
                0,
            ),
            param(
                ids::S1_RATIO,
                "Stage 1 Ratio",
                ":1",
                1.0,
                20.0,
                3.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::S1_ATTACK,
                "Stage 1 Attack",
                "ms",
                0.1,
                200.0,
                20.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::S1_RELEASE,
                "Stage 1 Release",
                "ms",
                10.0,
                2000.0,
                200.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::S2_THRESHOLD,
                "Stage 2 Threshold",
                "dB",
                -48.0,
                0.0,
                -12.0,
                PARAM_AUTOMATABLE,
                0,
            ),
            param(
                ids::S2_RATIO,
                "Stage 2 Ratio",
                ":1",
                1.0,
                20.0,
                3.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::S2_ATTACK,
                "Stage 2 Attack",
                "ms",
                0.1,
                200.0,
                10.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::S2_RELEASE,
                "Stage 2 Release",
                "ms",
                10.0,
                2000.0,
                150.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::S3_THRESHOLD,
                "Stage 3 Threshold",
                "dB",
                -48.0,
                0.0,
                -6.0,
                PARAM_AUTOMATABLE,
                0,
            ),
            param(
                ids::S3_RATIO,
                "Stage 3 Ratio",
                ":1",
                1.0,
                20.0,
                4.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::S3_ATTACK,
                "Stage 3 Attack",
                "ms",
                0.1,
                200.0,
                5.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::S3_RELEASE,
                "Stage 3 Release",
                "ms",
                10.0,
                2000.0,
                100.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::LIMITER_RELEASE,
                "Limiter Release",
                "ms",
                10.0,
                2000.0,
                80.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
        ],
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Registry-facing plugin handle.
pub struct EmphasisPlugin {
    info: PluginInfo,
}

impl EmphasisPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for EmphasisPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for EmphasisPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(EmphasisProcessor::new())
    }
}

#[derive(Debug, Clone, Copy)]
struct Stage {
    threshold: f32,
    ratio: f32,
    attack: f32,
    release: f32,
    env: f32,
    gr: f32,
    ac: f32,
    rc: f32,
    det_c: f32,
}

impl Stage {
    fn new(threshold: f32, ratio: f32, attack: f32, release: f32) -> Self {
        Self {
            threshold,
            ratio,
            attack,
            release,
            env: 0.0,
            gr: 0.0,
            ac: 0.5,
            rc: 0.01,
            det_c: 0.01,
        }
    }

    fn update(&mut self, sr: f32) {
        self.ac = time_coeff(self.attack, sr);
        self.rc = time_coeff(self.release, sr);
        self.det_c = time_coeff(60.0, sr);
    }

    #[inline]
    fn gain(&mut self, det: f32) -> f32 {
        let a = det.abs();
        if a > self.env {
            self.env = a;
        } else {
            self.env += (a - self.env) * self.det_c;
        }
        let level = lin_to_db(self.env.max(1e-7));
        let over = level - self.threshold;
        let knee = 6.0;
        let slope = 1.0 - 1.0 / self.ratio.max(1.0);
        let target = if over > knee * 0.5 {
            -slope * over
        } else if over > -knee * 0.5 {
            let t = over + knee * 0.5;
            -slope * t * t / (2.0 * knee)
        } else {
            0.0
        };
        if target < self.gr {
            self.gr += (target - self.gr) * self.ac;
        } else {
            self.gr += (target - self.gr) * self.rc;
        }
        self.gr = sane(self.gr, -60.0, 0.0);
        db_to_lin(self.gr)
    }
}

/// Live instance of the mastering chain.
pub struct EmphasisProcessor {
    sr: f32,
    internal_sr: f32,
    os_index: usize,
    input_db: f32,
    ceiling_db: f32,
    mix: f32,
    limiter_release: f32,
    stages: [Stage; 3],
    os_l: OverSampler,
    os_r: OverSampler,
    la_l: DelayLine,
    la_r: DelayLine,
    la_samples: usize,
    lim_env: f32,
    lim_rc: f32,
}

impl EmphasisProcessor {
    /// Builds an instance with the descriptor defaults at 48 kHz.
    pub fn new() -> Self {
        let sr = 48_000.0f32;
        let la = (LOOKAHEAD_MS * 0.001 * sr) as usize + 4;
        let mut p = Self {
            sr,
            internal_sr: sr,
            os_index: 0,
            input_db: 0.0,
            ceiling_db: -0.3,
            mix: 1.0,
            limiter_release: 80.0,
            stages: [
                Stage::new(-18.0, 3.0, 20.0, 200.0),
                Stage::new(-12.0, 3.0, 10.0, 150.0),
                Stage::new(-6.0, 4.0, 5.0, 100.0),
            ],
            os_l: OverSampler::new(1),
            os_r: OverSampler::new(1),
            la_l: DelayLine::with_capacity(la),
            la_r: DelayLine::with_capacity(la),
            la_samples: 0,
            lim_env: 0.0,
            lim_rc: 0.01,
        };
        p.update();
        p
    }

    fn update(&mut self) {
        let factor = OVERSAMPLING[self.os_index.min(2)];
        self.internal_sr = self.sr * factor as f32;
        for s in self.stages.iter_mut() {
            s.update(self.internal_sr);
        }
        self.lim_rc = time_coeff(self.limiter_release, self.internal_sr);
        let la = (LOOKAHEAD_MS * 0.001 * self.internal_sr).round() as usize;
        self.la_samples = la.min(self.la_l.len().saturating_sub(1));
    }

    #[inline]
    fn chain_gain(&mut self, det: f32) -> f32 {
        let mut g = 1.0;
        for s in self.stages.iter_mut() {
            g *= s.gain(det);
        }
        g
    }
}

impl Default for EmphasisProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for EmphasisProcessor {
    fn prepare(&mut self, sample_rate: f32, max_block: usize) {
        self.sr = sane(sample_rate, 8_000.0, 384_000.0);
        let factor = OVERSAMPLING[self.os_index.min(2)];
        let internal = self.sr * factor as f32;
        let cap = (LOOKAHEAD_MS * 0.001 * internal) as usize + max_block.max(1) * factor + 16;
        self.la_l.resize(cap);
        self.la_r.resize(cap);
        self.os_l.set_factor(factor);
        self.os_r.set_factor(factor);
        self.os_l.reset();
        self.os_r.reset();
        self.update();
        self.lim_env = 0.0;
        for s in self.stages.iter_mut() {
            s.env = 0.0;
            s.gr = 0.0;
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let n = buffer.frames();
        let in_gain = db_to_lin(self.input_db);
        let ceil = db_to_lin(self.ceiling_db).max(1e-4);
        let mix = self.mix.clamp(0.0, 1.0);
        let mut tl = [0.0f32; 4];
        let mut tr = [0.0f32; 4];

        for i in 0..n {
            let dry_l = flush(buffer.left[i]) * in_gain;
            let dry_r = flush(buffer.right[i]) * in_gain;

            let nl = self.os_l.upsample(dry_l, &mut tl);
            let nr = self.os_r.upsample(dry_r, &mut tr);
            let count = nl.min(nr);

            for j in 0..count {
                let det = tl[j].abs().max(tr[j].abs());
                let g = self.chain_gain(det);
                let sl = tl[j] * g;
                let sr_ = tr[j] * g;

                if det > self.lim_env {
                    self.lim_env = det;
                } else {
                    self.lim_env += (det - self.lim_env) * self.lim_rc;
                }
                let lg = if self.lim_env > ceil {
                    ceil / self.lim_env
                } else {
                    1.0
                };
                self.la_l.write(sl);
                self.la_r.write(sr_);
                let dl = self.la_l.read(self.la_samples) * lg;
                let dr = self.la_r.read(self.la_samples) * lg;
                tl[j] = dl.clamp(-ceil, ceil);
                tr[j] = dr.clamp(-ceil, ceil);
            }

            let wl = self.os_l.downsample(&tl[..count]);
            let wr = self.os_r.downsample(&tr[..count]);

            let o_l = (dry_l + (wl - dry_l) * mix).clamp(-ceil, ceil);
            let o_r = (dry_r + (wr - dry_r) * mix).clamp(-ceil, ceil);
            buffer.left[i] = flush(o_l);
            buffer.right[i] = flush(o_r);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            ids::INPUT_GAIN => self.input_db = sane(value, -24.0, 24.0),
            ids::CEILING => self.ceiling_db = sane(value, -12.0, 0.0),
            ids::MIX => self.mix = sane(value, 0.0, 100.0) * 0.01,
            ids::OVERSAMPLE => {
                let idx = sane(value, 0.0, 2.0) as usize;
                if idx != self.os_index {
                    self.os_index = idx;
                    let factor = OVERSAMPLING[idx.min(2)];
                    self.os_l.set_factor(factor);
                    self.os_r.set_factor(factor);
                    self.update();
                }
            }
            ids::S1_THRESHOLD => self.stages[0].threshold = sane(value, -48.0, 0.0),
            ids::S1_RATIO => self.stages[0].ratio = sane(value, 1.0, 20.0),
            ids::S1_ATTACK => self.stages[0].attack = sane(value, 0.1, 200.0),
            ids::S1_RELEASE => self.stages[0].release = sane(value, 10.0, 2000.0),
            ids::S2_THRESHOLD => self.stages[1].threshold = sane(value, -48.0, 0.0),
            ids::S2_RATIO => self.stages[1].ratio = sane(value, 1.0, 20.0),
            ids::S2_ATTACK => self.stages[1].attack = sane(value, 0.1, 200.0),
            ids::S2_RELEASE => self.stages[1].release = sane(value, 10.0, 2000.0),
            ids::S3_THRESHOLD => self.stages[2].threshold = sane(value, -48.0, 0.0),
            ids::S3_RATIO => self.stages[2].ratio = sane(value, 1.0, 20.0),
            ids::S3_ATTACK => self.stages[2].attack = sane(value, 0.1, 200.0),
            ids::S3_RELEASE => self.stages[2].release = sane(value, 10.0, 2000.0),
            ids::LIMITER_RELEASE => self.limiter_release = sane(value, 10.0, 2000.0),
            _ => {}
        }
        self.update();
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::INPUT_GAIN => self.input_db,
            ids::CEILING => self.ceiling_db,
            ids::MIX => self.mix * 100.0,
            ids::OVERSAMPLE => self.os_index as f32,
            ids::S1_THRESHOLD => self.stages[0].threshold,
            ids::S1_RATIO => self.stages[0].ratio,
            ids::S1_ATTACK => self.stages[0].attack,
            ids::S1_RELEASE => self.stages[0].release,
            ids::S2_THRESHOLD => self.stages[1].threshold,
            ids::S2_RATIO => self.stages[1].ratio,
            ids::S2_ATTACK => self.stages[1].attack,
            ids::S2_RELEASE => self.stages[1].release,
            ids::S3_THRESHOLD => self.stages[2].threshold,
            ids::S3_RATIO => self.stages[2].ratio,
            ids::S3_ATTACK => self.stages[2].attack,
            ids::S3_RELEASE => self.stages[2].release,
            ids::LIMITER_RELEASE => self.limiter_release,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.la_l.clear();
        self.la_r.clear();
        self.os_l.reset();
        self.os_r.reset();
        self.lim_env = 0.0;
        for s in self.stages.iter_mut() {
            s.env = 0.0;
            s.gr = 0.0;
        }
    }

    fn latency_samples(&self) -> usize {
        self.la_samples + self.os_l.latency_samples()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use crate::util::lin_to_db;

    fn prepared() -> Box<dyn Processor> {
        let p = EmphasisPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 1024);
        proc
    }

    #[test]
    fn loud_input_is_attenuated() {
        let mut proc = prepared();
        let sig = sine(48_000, 48_000.0, 997.0, 0.7);
        let (out, _) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        let in_db = lin_to_db(rms(&sig[24_000..]));
        let out_db = lin_to_db(rms(&out[24_000..]));
        assert!(out_db < in_db - 3.0, "in {in_db} out {out_db}");
    }

    #[test]
    fn quiet_input_passes_within_point_two_db() {
        let mut proc = prepared();
        let sig = sine(48_000, 48_000.0, 997.0, 0.01);
        let (out, _) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        let in_db = lin_to_db(rms(&sig[24_000..]));
        let out_db = lin_to_db(rms(&out[24_000..]));
        assert!((out_db - in_db).abs() < 0.2, "in {in_db} out {out_db}");
    }

    #[test]
    fn limiter_never_exceeds_ceiling() {
        for os in 0..3 {
            let mut proc = prepared();
            proc.set_param(ids::OVERSAMPLE, os as f32);
            proc.set_param(ids::CEILING, -0.3);
            let sq = square(48_000, 48_000.0, 220.0, 1.0);
            let (ol, or) = run_stereo(proc.as_mut(), &sq, &sq, 512, 48_000.0);
            let ceil = db_to_lin(-0.3);
            assert!(peak(&ol) <= ceil + 1e-6, "os {os} peak {}", peak(&ol));
            assert!(peak(&or) <= ceil + 1e-6);
        }
    }

    #[test]
    fn latency_reported_with_lookahead_and_oversampling() {
        let mut proc = prepared();
        let base = proc.latency_samples();
        assert!(base > 0);
        proc.set_param(ids::OVERSAMPLE, 2.0);
        assert!(proc.latency_samples() > base);
    }

    #[test]
    fn no_nan_over_48k_samples() {
        let mut proc = prepared();
        proc.set_param(ids::OVERSAMPLE, 2.0);
        let l = noise(48_000, 7);
        let r = noise(48_000, 99);
        let (ol, or) = run_stereo(proc.as_mut(), &l, &r, 256, 48_000.0);
        assert!(all_finite(&ol) && all_finite(&or));
        assert!(peak(&ol) < 100.0);
    }

    #[test]
    fn params_at_extremes_are_safe() {
        let plugin = EmphasisPlugin::new();
        let info = plugin.info().clone();
        let mut proc = prepared();
        sweep_params(proc.as_mut(), &info, 48_000.0);
    }
}
