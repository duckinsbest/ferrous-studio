//! `studio.ferrous.pressure` — eleven-algorithm stereo mastering compressor.
//!
//! Pressure is one signal path with a pluggable detector and gain computer.
//! The algorithm selector changes the ratio curve, knee softness, attack and
//! release scaling, and the amount of program-dependent saturation in the gain
//! path. The architecture selector moves the detector between the input
//! (feed-forward), the previous output (feedback) and a high-passed key
//! (external side-chain).
//!
//! ```text
//! in ─┬──────────────────────► [look-ahead] ─► ×gain ─► sat ─► mix ─► out
//!     └─► detector ─► envelope ─► gain computer ─► attack/release ─┘
//! ```
//!
//! The `upward` algorithm inverts the gain computer: material *below* the
//! threshold is lifted instead of reduced, which is how the plugin raises
//! quiet beds without touching peaks.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, MAX_BLOCK,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_READONLY, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{db_to_lin, flush, lin_to_db, param, sane, time_coeff, DelayLine};

/// Stable parameter ids.
pub mod ids {
    /// Algorithm selector, `0..=10`.
    pub const ALGORITHM: u32 = 0;
    /// Detector architecture, `0..=2`.
    pub const ARCHITECTURE: u32 = 1;
    /// Threshold in dBFS.
    pub const THRESHOLD: u32 = 2;
    /// Compression ratio.
    pub const RATIO: u32 = 3;
    /// Attack time in milliseconds.
    pub const ATTACK: u32 = 4;
    /// Release time in milliseconds.
    pub const RELEASE: u32 = 5;
    /// Adaptive (program-dependent) attack.
    pub const ADAPTIVE_ATTACK: u32 = 6;
    /// Adaptive (program-dependent) release.
    pub const ADAPTIVE_RELEASE: u32 = 7;
    /// Knee width in dB.
    pub const KNEE: u32 = 8;
    /// Look-ahead time in milliseconds.
    pub const LOOKAHEAD: u32 = 9;
    /// Automatic threshold tracking.
    pub const AUTO_THRESHOLD: u32 = 10;
    /// Automatic make-up gain.
    pub const AUTO_GAIN: u32 = 11;
    /// Dry/wet mix in percent.
    pub const MIX: u32 = 12;
    /// Output trim in dB.
    pub const OUTPUT: u32 = 13;
    /// Read-only gain-reduction meter in dB.
    pub const GAIN_REDUCTION: u32 = 14;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.pressure";

/// Algorithm names, in parameter order.
pub const ALGORITHMS: [&str; 11] = [
    "clean",
    "optical",
    "fet",
    "vca",
    "vari-mu",
    "punch",
    "smooth",
    "glue",
    "bus",
    "aggressive",
    "upward",
];

/// Architecture names, in parameter order.
pub const ARCHITECTURES: [&str; 3] = ["feedforward", "feedback", "external"];

/// Index of the upward algorithm in [`ALGORITHMS`].
pub const ALGORITHM_UPWARD: usize = 10;

/// Largest supported look-ahead, in milliseconds.
const MAX_LOOKAHEAD_MS: f32 = 20.0;

struct AlgoSpec {
    attack_mult: f32,
    release_mult: f32,
    knee_mult: f32,
    ratio_mult: f32,
    sat: f32,
    upward: bool,
}

const ALGOS: [AlgoSpec; 11] = [
    AlgoSpec {
        attack_mult: 1.0,
        release_mult: 1.0,
        knee_mult: 1.0,
        ratio_mult: 1.0,
        sat: 0.00,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 1.4,
        release_mult: 1.25,
        knee_mult: 1.2,
        ratio_mult: 0.85,
        sat: 0.05,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 0.6,
        release_mult: 0.8,
        knee_mult: 0.7,
        ratio_mult: 1.2,
        sat: 0.08,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 0.9,
        release_mult: 0.9,
        knee_mult: 0.8,
        ratio_mult: 1.0,
        sat: 0.03,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 2.0,
        release_mult: 1.6,
        knee_mult: 1.5,
        ratio_mult: 0.9,
        sat: 0.12,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 0.5,
        release_mult: 1.1,
        knee_mult: 0.9,
        ratio_mult: 1.1,
        sat: 0.04,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 1.2,
        release_mult: 1.3,
        knee_mult: 2.0,
        ratio_mult: 0.8,
        sat: 0.02,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 2.2,
        release_mult: 1.8,
        knee_mult: 1.6,
        ratio_mult: 0.7,
        sat: 0.05,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 1.0,
        release_mult: 1.2,
        knee_mult: 1.1,
        ratio_mult: 0.9,
        sat: 0.03,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 0.4,
        release_mult: 0.7,
        knee_mult: 0.5,
        ratio_mult: 1.5,
        sat: 0.15,
        upward: false,
    },
    AlgoSpec {
        attack_mult: 1.0,
        release_mult: 1.4,
        knee_mult: 1.0,
        ratio_mult: 1.0,
        sat: 0.00,
        upward: true,
    },
];

fn info() -> PluginInfo {
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Pressure"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("Dynamics"),
        description: String::from(
            "Stereo mastering compressor with eleven algorithms, three detector \
             architectures, look-ahead, adaptive timing and a read-only gain \
             reduction meter.",
        ),
        params: vec![
            param(
                ids::ALGORITHM,
                "Algorithm",
                "",
                0.0,
                10.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                11,
            ),
            param(
                ids::ARCHITECTURE,
                "Architecture",
                "",
                0.0,
                2.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                3,
            ),
            param(
                ids::THRESHOLD,
                "Threshold",
                "dB",
                -60.0,
                0.0,
                -12.0,
                PARAM_AUTOMATABLE,
                0,
            ),
            param(
                ids::RATIO,
                "Ratio",
                ":1",
                1.0,
                20.0,
                4.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::ATTACK,
                "Attack",
                "ms",
                0.1,
                200.0,
                10.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::RELEASE,
                "Release",
                "ms",
                10.0,
                2000.0,
                150.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::ADAPTIVE_ATTACK,
                "Adaptive Attack",
                "",
                0.0,
                1.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                2,
            ),
            param(
                ids::ADAPTIVE_RELEASE,
                "Adaptive Release",
                "",
                0.0,
                1.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                2,
            ),
            param(
                ids::KNEE,
                "Knee",
                "dB",
                0.0,
                24.0,
                6.0,
                PARAM_AUTOMATABLE,
                0,
            ),
            param(
                ids::LOOKAHEAD,
                "Lookahead",
                "ms",
                0.0,
                MAX_LOOKAHEAD_MS,
                2.0,
                PARAM_AUTOMATABLE,
                0,
            ),
            param(
                ids::AUTO_THRESHOLD,
                "Auto Threshold",
                "",
                0.0,
                3.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                4,
            ),
            param(
                ids::AUTO_GAIN,
                "Auto Gain",
                "",
                0.0,
                2.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                3,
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
                ids::OUTPUT,
                "Output",
                "dB",
                -24.0,
                24.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            ),
            param(
                ids::GAIN_REDUCTION,
                "Gain Reduction",
                "dB",
                0.0,
                48.0,
                0.0,
                PARAM_READONLY,
                0,
            ),
        ],
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Registry-facing plugin handle.
pub struct PressurePlugin {
    info: PluginInfo,
}

impl PressurePlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for PressurePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for PressurePlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(PressureProcessor::new())
    }
}

/// Live compressor instance.
pub struct PressureProcessor {
    sr: f32,
    algorithm: usize,
    architecture: usize,
    threshold: f32,
    ratio: f32,
    attack: f32,
    release: f32,
    adaptive_attack: bool,
    adaptive_release: bool,
    knee: f32,
    lookahead_ms: f32,
    auto_threshold: usize,
    auto_gain: usize,
    mix: f32,
    output_db: f32,

    la_l: DelayLine,
    la_r: DelayLine,
    la_samples: usize,
    max_la: usize,

    env: f32,
    gr: f32,
    gr_meter: f32,
    fb_l: f32,
    fb_r: f32,
    key_low_l: f32,
    key_low_r: f32,
    prev_level: f32,
    auto_level: f32,
    makeup: f32,

    atk_c: f32,
    rel_c: f32,
    rel_slow_c: f32,
    fast_c: f32,
    det_c: f32,
    key_c: f32,
    auto_c: f32,
    ag_c: f32,
}

impl PressureProcessor {
    /// Builds an instance with the descriptor defaults at 48 kHz.
    pub fn new() -> Self {
        let sr = 48_000.0f32;
        let max_la = (MAX_LOOKAHEAD_MS * 0.001 * sr) as usize + 4;
        let cap = max_la + MAX_BLOCK + 8;
        let mut p = Self {
            sr,
            algorithm: 0,
            architecture: 0,
            threshold: -12.0,
            ratio: 4.0,
            attack: 10.0,
            release: 150.0,
            adaptive_attack: false,
            adaptive_release: false,
            knee: 6.0,
            lookahead_ms: 2.0,
            auto_threshold: 0,
            auto_gain: 0,
            mix: 1.0,
            output_db: 0.0,
            la_l: DelayLine::with_capacity(cap),
            la_r: DelayLine::with_capacity(cap),
            la_samples: 0,
            max_la,
            env: 0.0,
            gr: 0.0,
            gr_meter: 0.0,
            fb_l: 0.0,
            fb_r: 0.0,
            key_low_l: 0.0,
            key_low_r: 0.0,
            prev_level: -200.0,
            auto_level: -30.0,
            makeup: 0.0,
            atk_c: 0.5,
            rel_c: 0.01,
            rel_slow_c: 0.005,
            fast_c: 0.5,
            det_c: 0.01,
            key_c: 0.02,
            auto_c: 0.01,
            ag_c: 0.01,
        };
        p.recalc();
        p
    }

    fn recalc(&mut self) {
        let spec = self.algorithm_spec();
        let atk = self.attack * spec.attack_mult;
        let rel = self.release * spec.release_mult;
        self.atk_c = time_coeff(atk, self.sr);
        self.rel_c = time_coeff(rel, self.sr);
        self.rel_slow_c = time_coeff(rel * 1.8, self.sr);
        self.fast_c = time_coeff(atk * 0.2, self.sr);
        self.det_c = time_coeff(80.0, self.sr);
        self.key_c = time_coeff(200.0, self.sr);
        let auto_ms = match self.auto_threshold {
            0 => 1000.0,
            1 => 500.0,
            2 => 200.0,
            _ => 80.0,
        };
        self.auto_c = time_coeff(auto_ms, self.sr);
        let ag_ms = match self.auto_gain {
            0 => 1000.0,
            1 => 500.0,
            _ => 150.0,
        };
        self.ag_c = time_coeff(ag_ms, self.sr);
        self.la_samples = ((self.lookahead_ms * 0.001 * self.sr).round() as usize).min(self.max_la);
    }

    fn algorithm_spec(&self) -> &'static AlgoSpec {
        &ALGOS[self.algorithm.min(ALGOS.len() - 1)]
    }
}

impl Default for PressureProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for PressureProcessor {
    fn prepare(&mut self, sample_rate: f32, max_block: usize) {
        self.sr = sane(sample_rate, 8_000.0, 384_000.0);
        self.max_la = (MAX_LOOKAHEAD_MS * 0.001 * self.sr) as usize + 4;
        let cap = self.max_la + max_block.max(1) + 8;
        self.la_l.resize(cap);
        self.la_r.resize(cap);
        self.recalc();
        self.env = 0.0;
        self.gr = 0.0;
        self.gr_meter = 0.0;
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.key_low_l = 0.0;
        self.key_low_r = 0.0;
        self.prev_level = -200.0;
        self.auto_level = -30.0;
        self.makeup = 0.0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let n = buffer.frames();
        let spec = self.algorithm_spec();
        let upward = spec.upward;
        let ratio = (self.ratio * spec.ratio_mult).clamp(1.0, 40.0);
        let knee = (self.knee * spec.knee_mult).clamp(0.0, 48.0);
        let sat = spec.sat;
        let slope = 1.0 - 1.0 / ratio;
        let mix = self.mix.clamp(0.0, 1.0);
        let out_gain = db_to_lin(self.output_db);
        let la = self.la_samples;

        for i in 0..n {
            let in_l = flush(buffer.left[i]);
            let in_r = flush(buffer.right[i]);

            let det = match self.architecture {
                1 => self.fb_l.abs().max(self.fb_r.abs()),
                2 => {
                    let c = self.key_c;
                    let low_l = self.key_low_l + (in_l - self.key_low_l) * c;
                    let low_r = self.key_low_r + (in_r - self.key_low_r) * c;
                    let hp_l = in_l - low_l;
                    let hp_r = in_r - low_r;
                    self.key_low_l = low_l;
                    self.key_low_r = low_r;
                    hp_l.abs().max(hp_r.abs())
                }
                _ => in_l.abs().max(in_r.abs()),
            };

            if det > self.env {
                self.env = det;
            } else {
                self.env += (det - self.env) * self.det_c;
            }
            let level = lin_to_db(self.env.max(1e-7));

            let mut thr = self.threshold;
            if self.auto_threshold > 0 {
                self.auto_level += (level - self.auto_level) * self.auto_c;
                thr = (self.auto_level - 6.0).clamp(-60.0, 0.0);
            }

            let target = if upward {
                if level > -90.0 && level < thr {
                    ((thr - level) * slope).min(30.0)
                } else {
                    0.0
                }
            } else {
                let over = level - thr;
                if knee > 0.0 && over > -knee * 0.5 && over < knee * 0.5 {
                    let t = over + knee * 0.5;
                    -slope * t * t / (2.0 * knee)
                } else if over >= knee * 0.5 {
                    -slope * over
                } else {
                    0.0
                }
            };

            let rising = level > self.prev_level + 3.0;
            self.prev_level = level;
            let ac = if self.adaptive_attack && rising {
                self.fast_c
            } else {
                self.atk_c
            };
            let rc = if self.adaptive_release && self.gr < -6.0 {
                self.rel_slow_c
            } else {
                self.rel_c
            };

            if target < self.gr {
                self.gr += (target - self.gr) * ac;
            } else {
                self.gr += (target - self.gr) * rc;
            }
            self.gr = sane(self.gr, -60.0, 40.0);

            self.la_l.write(in_l);
            self.la_r.write(in_r);
            let d_l = self.la_l.read(la);
            let d_r = self.la_r.read(la);

            let g = db_to_lin(self.gr);
            let mut w_l = d_l * g;
            let mut w_r = d_r * g;

            if sat > 0.0 {
                w_l = w_l * (1.0 - sat) + sat * (w_l / (1.0 + w_l.abs()));
                w_r = w_r * (1.0 - sat) + sat * (w_r / (1.0 + w_r.abs()));
            }

            if self.auto_gain > 0 && !upward {
                let want = (-self.gr).clamp(0.0, 24.0);
                self.makeup += (want - self.makeup) * self.ag_c;
            }
            let mk = db_to_lin(self.makeup.clamp(0.0, 24.0));

            let o_l = (d_l + (w_l * mk - d_l) * mix) * out_gain;
            let o_r = (d_r + (w_r * mk - d_r) * mix) * out_gain;

            buffer.left[i] = flush(o_l);
            buffer.right[i] = flush(o_r);

            self.fb_l = o_l;
            self.fb_r = o_r;
            self.gr_meter += (self.gr.abs() - self.gr_meter) * 0.002;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            ids::ALGORITHM => self.algorithm = sane(value, 0.0, 10.0) as usize,
            ids::ARCHITECTURE => self.architecture = sane(value, 0.0, 2.0) as usize,
            ids::THRESHOLD => self.threshold = sane(value, -60.0, 0.0),
            ids::RATIO => self.ratio = sane(value, 1.0, 20.0),
            ids::ATTACK => self.attack = sane(value, 0.1, 200.0),
            ids::RELEASE => self.release = sane(value, 10.0, 2000.0),
            ids::ADAPTIVE_ATTACK => self.adaptive_attack = value >= 0.5,
            ids::ADAPTIVE_RELEASE => self.adaptive_release = value >= 0.5,
            ids::KNEE => self.knee = sane(value, 0.0, 24.0),
            ids::LOOKAHEAD => self.lookahead_ms = sane(value, 0.0, MAX_LOOKAHEAD_MS),
            ids::AUTO_THRESHOLD => self.auto_threshold = sane(value, 0.0, 3.0) as usize,
            ids::AUTO_GAIN => self.auto_gain = sane(value, 0.0, 2.0) as usize,
            ids::MIX => self.mix = sane(value, 0.0, 100.0) * 0.01,
            ids::OUTPUT => self.output_db = sane(value, -24.0, 24.0),
            _ => {}
        }
        self.recalc();
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::ALGORITHM => self.algorithm as f32,
            ids::ARCHITECTURE => self.architecture as f32,
            ids::THRESHOLD => self.threshold,
            ids::RATIO => self.ratio,
            ids::ATTACK => self.attack,
            ids::RELEASE => self.release,
            ids::ADAPTIVE_ATTACK => bool_f(self.adaptive_attack),
            ids::ADAPTIVE_RELEASE => bool_f(self.adaptive_release),
            ids::KNEE => self.knee,
            ids::LOOKAHEAD => self.lookahead_ms,
            ids::AUTO_THRESHOLD => self.auto_threshold as f32,
            ids::AUTO_GAIN => self.auto_gain as f32,
            ids::MIX => self.mix * 100.0,
            ids::OUTPUT => self.output_db,
            ids::GAIN_REDUCTION => self.gr_meter,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.la_l.clear();
        self.la_r.clear();
        self.env = 0.0;
        self.gr = 0.0;
        self.gr_meter = 0.0;
        self.fb_l = 0.0;
        self.fb_r = 0.0;
        self.key_low_l = 0.0;
        self.key_low_r = 0.0;
        self.prev_level = -200.0;
        self.makeup = 0.0;
    }

    fn latency_samples(&self) -> usize {
        self.la_samples
    }
}

fn bool_f(b: bool) -> f32 {
    if b {
        1.0
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use crate::util::lin_to_db;

    fn prepared() -> Box<dyn Processor> {
        let p = PressurePlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 1024);
        proc
    }

    #[test]
    fn loud_input_is_attenuated() {
        let mut proc = prepared();
        proc.set_param(ids::ALGORITHM, 0.0);
        let sig = sine(48_000, 48_000.0, 997.0, 0.7); // ≈ -3 dBFS
        let (out, _) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        let tail = &out[24_000..];
        let in_db = lin_to_db(rms(&sig[24_000..]));
        let out_db = lin_to_db(rms(tail));
        assert!(out_db < in_db - 3.0, "in {in_db} out {out_db}");
    }

    #[test]
    fn quiet_input_passes_within_point_two_db() {
        let mut proc = prepared();
        let sig = sine(48_000, 48_000.0, 997.0, 0.01); // -40 dBFS
        let (out, _) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        let tail = &out[24_000..];
        let in_db = lin_to_db(rms(&sig[24_000..]));
        let out_db = lin_to_db(rms(tail));
        assert!((out_db - in_db).abs() < 0.2, "in {in_db} out {out_db}");
    }

    #[test]
    fn upward_algorithm_raises_quiet_signal() {
        let mut proc = prepared();
        proc.set_param(ids::ALGORITHM, ALGORITHM_UPWARD as f32);
        proc.set_param(ids::MIX, 100.0);
        let sig = sine(96_000, 48_000.0, 200.0, 0.01); // -40 dBFS
        let (out, _) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        let tail_in = &sig[48_000..];
        let tail_out = &out[48_000..];
        let gain = lin_to_db(rms(tail_out)) - lin_to_db(rms(tail_in));
        assert!(gain > 3.0, "upward gain only {gain} dB");
    }

    #[test]
    fn gain_reduction_is_reported() {
        let mut proc = prepared();
        let sig = sine(48_000, 48_000.0, 200.0, 0.9);
        let _ = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        assert!(proc.get_param(ids::GAIN_REDUCTION) > 1.0);
    }

    #[test]
    fn lookahead_reports_latency() {
        let mut proc = prepared();
        proc.set_param(ids::LOOKAHEAD, 5.0);
        assert_eq!(proc.latency_samples(), 240);
        proc.set_param(ids::LOOKAHEAD, 0.0);
        assert_eq!(proc.latency_samples(), 0);
    }

    #[test]
    fn all_algorithms_and_architectures_stay_finite() {
        for algo in 0..ALGORITHMS.len() {
            for arch in 0..ARCHITECTURES.len() {
                let mut proc = prepared();
                proc.set_param(ids::ALGORITHM, algo as f32);
                proc.set_param(ids::ARCHITECTURE, arch as f32);
                let l = sine(8_192, 48_000.0, 997.0, 0.9);
                let r = sine(8_192, 48_000.0, 311.0, 0.9);
                let (ol, or) = run_stereo(proc.as_mut(), &l, &r, 256, 48_000.0);
                assert!(
                    all_finite(&ol) && all_finite(&or),
                    "algo {algo} arch {arch}"
                );
            }
        }
    }

    #[test]
    fn no_nan_over_48k_samples() {
        let mut proc = prepared();
        let mut sig = sine(48_000, 48_000.0, 110.0, 0.9);
        for (i, v) in sig.iter_mut().enumerate() {
            if (i / 4_000) % 2 == 0 {
                *v = 0.0;
            }
        }
        let (ol, or) = run_stereo(proc.as_mut(), &sig, &sig, 300, 48_000.0);
        assert!(all_finite(&ol) && all_finite(&or));
        assert!(peak(&ol) < 100.0);
    }

    #[test]
    fn params_at_extremes_are_safe() {
        let plugin = PressurePlugin::new();
        let info = plugin.info().clone();
        let mut proc = prepared();
        sweep_params(proc.as_mut(), &info, 48_000.0);
    }
}
