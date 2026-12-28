//! `studio.ferrous.compressor` — stereo-linked soft-knee compressor.
//!
//! Signal flow:
//!
//! ```text
//! in ──┬──────────────────────────────► [look-ahead delay] ──► ×gain ──► mix ──► out
//!      │                                        ▲
//!      └─► [side-chain HPF] ─► peak ─► envelope ─┘ (gain computer, dB domain)
//! ```
//!
//! The detector runs on the *undelayed* signal while the gain is applied to
//! the delayed signal, which is what makes look-ahead possible: the envelope
//! reaches its attack target before the transient actually arrives.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_READONLY, PARAM_SMOOTH,
};

use crate::util::{
    db_to_lin, flush, lin_to_db, sane, soft_knee_gr, stereo_peak, time_coeff, DelayLine,
    EnvFollower, OnePoleHp,
};

/// Stable parameter ids.
pub mod ids {
    /// Compression threshold in dBFS.
    pub const THRESHOLD: u32 = 0;
    /// Compression ratio (`1` = off).
    pub const RATIO: u32 = 1;
    /// Attack time in milliseconds.
    pub const ATTACK: u32 = 2;
    /// Release time in milliseconds.
    pub const RELEASE: u32 = 3;
    /// Soft-knee width in dB.
    pub const KNEE: u32 = 4;
    /// Output makeup gain in dB.
    pub const MAKEUP: u32 = 5;
    /// Dry/wet blend.
    pub const MIX: u32 = 6;
    /// Side-chain high-pass corner in Hz.
    pub const SC_HPF: u32 = 7;
    /// Look-ahead time in milliseconds.
    pub const LOOKAHEAD: u32 = 8;
    /// Read-only gain-reduction meter in dB.
    pub const GAIN_REDUCTION: u32 = 9;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.compressor";

/// Largest look-ahead supported, in milliseconds.
const MAX_LOOKAHEAD_MS: f32 = 10.0;

/// Builds the static descriptor.
fn info() -> PluginInfo {
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Compressor"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("Dynamics"),
        description: String::from(
            "Stereo-linked soft-knee compressor with look-ahead, side-chain high-pass \
             and gain-reduction metering.",
        ),
        params: vec![
            ParamInfo {
                id: ids::THRESHOLD,
                name: String::from("Threshold"),
                unit: String::from("dB"),
                min: -60.0,
                max: 0.0,
                default: -20.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
            ParamInfo {
                id: ids::RATIO,
                name: String::from("Ratio"),
                unit: String::from(":1"),
                min: 1.0,
                max: 20.0,
                default: 4.0,
                flags: PARAM_AUTOMATABLE,
                steps: 0,
            },
            ParamInfo {
                id: ids::ATTACK,
                name: String::from("Attack"),
                unit: String::from("ms"),
                min: 0.1,
                max: 200.0,
                default: 10.0,
                flags: PARAM_AUTOMATABLE | PARAM_LOG,
                steps: 0,
            },
            ParamInfo {
                id: ids::RELEASE,
                name: String::from("Release"),
                unit: String::from("ms"),
                min: 5.0,
                max: 2000.0,
                default: 100.0,
                flags: PARAM_AUTOMATABLE | PARAM_LOG,
                steps: 0,
            },
            ParamInfo {
                id: ids::KNEE,
                name: String::from("Knee"),
                unit: String::from("dB"),
                min: 0.0,
                max: 40.0,
                default: 6.0,
                flags: PARAM_AUTOMATABLE,
                steps: 0,
            },
            ParamInfo {
                id: ids::MAKEUP,
                name: String::from("Makeup"),
                unit: String::from("dB"),
                min: -24.0,
                max: 24.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                steps: 0,
            },
            ParamInfo {
                id: ids::MIX,
                name: String::from("Mix"),
                unit: String::from("%"),
                min: 0.0,
                max: 1.0,
                default: 1.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
            ParamInfo {
                id: ids::SC_HPF,
                name: String::from("Sidechain HPF"),
                unit: String::from("Hz"),
                min: 20.0,
                max: 500.0,
                default: 20.0,
                flags: PARAM_AUTOMATABLE | PARAM_LOG,
                steps: 0,
            },
            ParamInfo {
                id: ids::LOOKAHEAD,
                name: String::from("Lookahead"),
                unit: String::from("ms"),
                min: 0.0,
                max: MAX_LOOKAHEAD_MS,
                default: 2.0,
                flags: PARAM_AUTOMATABLE,
                steps: 0,
            },
            ParamInfo {
                id: ids::GAIN_REDUCTION,
                name: String::from("Gain Reduction"),
                unit: String::from("dB"),
                min: 0.0,
                max: 60.0,
                default: 0.0,
                flags: PARAM_READONLY,
                steps: 0,
            },
        ],
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Registry-facing plugin handle.
pub struct CompressorPlugin {
    info: PluginInfo,
}

impl CompressorPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for CompressorPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for CompressorPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(CompressorProcessor::new())
    }
}

/// Live compressor instance.
pub struct CompressorProcessor {
    threshold_db: f32,
    ratio: f32,
    attack_ms: f32,
    release_ms: f32,
    knee_db: f32,
    makeup_db: f32,
    mix: f32,
    sc_hpf_hz: f32,
    lookahead_ms: f32,

    sample_rate: f32,
    lookahead_samples: usize,

    delay_l: DelayLine,
    delay_r: DelayLine,
    sc_hp_l: OnePoleHp,
    sc_hp_r: OnePoleHp,
    env: EnvFollower,

    makeup_sm: SmoothedParam,
    mix_sm: SmoothedParam,

    gain_reduction_db: f32,
    attack_coeff: f32,
    release_coeff: f32,
}

impl CompressorProcessor {
    /// Builds an instance with default parameters.
    pub fn new() -> Self {
        Self {
            threshold_db: -20.0,
            ratio: 4.0,
            attack_ms: 10.0,
            release_ms: 100.0,
            knee_db: 6.0,
            makeup_db: 0.0,
            mix: 1.0,
            sc_hpf_hz: 20.0,
            lookahead_ms: 2.0,
            sample_rate: 48_000.0,
            lookahead_samples: 96,
            delay_l: DelayLine::with_capacity(512),
            delay_r: DelayLine::with_capacity(512),
            sc_hp_l: OnePoleHp::new(48_000.0, 20.0),
            sc_hp_r: OnePoleHp::new(48_000.0, 20.0),
            env: EnvFollower::new(10.0, 100.0, 48_000.0),
            makeup_sm: SmoothedParam::new(1.0, 48_000.0, 20.0),
            mix_sm: SmoothedParam::new(1.0, 48_000.0, 20.0),
            gain_reduction_db: 0.0,
            attack_coeff: time_coeff(10.0, 48_000.0),
            release_coeff: time_coeff(100.0, 48_000.0),
        }
    }

    /// Recomputes the look-ahead length from the current sample rate.
    fn refresh_lookahead(&mut self) {
        let ms = sane(self.lookahead_ms, 0.0, MAX_LOOKAHEAD_MS);
        let n = (ms * 0.001 * self.sample_rate).round() as usize;
        let cap = (MAX_LOOKAHEAD_MS * 0.001 * self.sample_rate).ceil() as usize + 8;
        if self.delay_l.capacity() < cap {
            self.delay_l.resize(cap);
            self.delay_r.resize(cap);
        }
        self.lookahead_samples = n.min(self.delay_l.capacity());
    }
}

impl Default for CompressorProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for CompressorProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.refresh_lookahead();
        self.delay_l.reset();
        self.delay_r.reset();
        self.sc_hp_l = OnePoleHp::new(self.sample_rate, self.sc_hpf_hz);
        self.sc_hp_r = OnePoleHp::new(self.sample_rate, self.sc_hpf_hz);
        self.env
            .set_times(self.attack_ms, self.release_ms, self.sample_rate);
        self.env.reset();
        self.attack_coeff = time_coeff(self.attack_ms, self.sample_rate);
        self.release_coeff = time_coeff(self.release_ms, self.sample_rate);
        self.makeup_sm = SmoothedParam::new(db_to_lin(self.makeup_db), self.sample_rate, 15.0);
        self.mix_sm = SmoothedParam::new(self.mix, self.sample_rate, 15.0);
        self.gain_reduction_db = 0.0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let la = self.lookahead_samples;
        let threshold = self.threshold_db;
        let ratio = self.ratio;
        let knee = self.knee_db;
        let mut peak_gr = 0.0f32;

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];

            // Stereo-linked detection on the filtered side-chain signal.
            let sl = self.sc_hp_l.tick(l);
            let sr = self.sc_hp_r.tick(r);
            let peak = stereo_peak(sl, sr);
            let env = self.env.tick(peak);

            // Gain computer in dB.
            let env_db = lin_to_db(env);
            let gr = soft_knee_gr(env_db, threshold, ratio, knee);
            if gr > peak_gr {
                peak_gr = gr;
            }
            let gain = db_to_lin(-gr);

            // Apply to the delayed signal.
            let dl = self.delay_l.push(l, la);
            let dr = self.delay_r.push(r, la);

            let makeup = self.makeup_sm.next();
            let mix = self.mix_sm.next();
            let wet_l = flush(dl * gain * makeup);
            let wet_r = flush(dr * gain * makeup);
            let dry_l = flush(l * makeup);
            let dry_r = flush(r * makeup);

            buffer.left[i] = dry_l + (wet_l - dry_l) * mix;
            buffer.right[i] = dry_r + (wet_r - dry_r) * mix;
        }

        // Meter ballistics: instant attack, ~300 ms release at 48 kHz.
        let rel = time_coeff(300.0, self.sample_rate);
        self.gain_reduction_db += (peak_gr - self.gain_reduction_db)
            * if peak_gr > self.gain_reduction_db {
                1.0
            } else {
                rel
            };
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            ids::THRESHOLD => self.threshold_db = sane(value, -60.0, 0.0),
            ids::RATIO => self.ratio = sane(value, 1.0, 20.0),
            ids::ATTACK => {
                self.attack_ms = sane(value, 0.1, 200.0);
                self.attack_coeff = time_coeff(self.attack_ms, self.sample_rate);
                self.env
                    .set_times(self.attack_ms, self.release_ms, self.sample_rate);
            }
            ids::RELEASE => {
                self.release_ms = sane(value, 5.0, 2000.0);
                self.release_coeff = time_coeff(self.release_ms, self.sample_rate);
                self.env
                    .set_times(self.attack_ms, self.release_ms, self.sample_rate);
            }
            ids::KNEE => self.knee_db = sane(value, 0.0, 40.0),
            ids::MAKEUP => {
                self.makeup_db = sane(value, -24.0, 24.0);
                self.makeup_sm.set_target(db_to_lin(self.makeup_db));
            }
            ids::MIX => {
                self.mix = sane(value, 0.0, 1.0);
                self.mix_sm.set_target(self.mix);
            }
            ids::SC_HPF => {
                self.sc_hpf_hz = sane(value, 20.0, 500.0);
                self.sc_hp_l = OnePoleHp::new(self.sample_rate, self.sc_hpf_hz);
                self.sc_hp_r = OnePoleHp::new(self.sample_rate, self.sc_hpf_hz);
            }
            ids::LOOKAHEAD => {
                self.lookahead_ms = sane(value, 0.0, MAX_LOOKAHEAD_MS);
                self.refresh_lookahead();
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::THRESHOLD => self.threshold_db,
            ids::RATIO => self.ratio,
            ids::ATTACK => self.attack_ms,
            ids::RELEASE => self.release_ms,
            ids::KNEE => self.knee_db,
            ids::MAKEUP => self.makeup_db,
            ids::MIX => self.mix,
            ids::SC_HPF => self.sc_hpf_hz,
            ids::LOOKAHEAD => self.lookahead_ms,
            ids::GAIN_REDUCTION => self.gain_reduction_db,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.delay_l.reset();
        self.delay_r.reset();
        self.sc_hp_l.reset();
        self.sc_hp_r.reset();
        self.env.reset();
        self.gain_reduction_db = 0.0;
    }

    fn latency_samples(&self) -> usize {
        self.lookahead_samples
    }

    fn tail_seconds(&self) -> f32 {
        self.release_ms * 0.001 + self.lookahead_ms * 0.001
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{all_finite, ctx, rms, run_mono, sine, SR};
    use fs_plugin_api::{AudioBuffer, PARAM_LOG, PARAM_READONLY};

    fn make(threshold: f32, ratio: f32) -> Box<dyn Processor> {
        let mut p = CompressorProcessor::new();
        p.set_param(ids::THRESHOLD, threshold);
        p.set_param(ids::RATIO, ratio);
        p.set_param(ids::MAKEUP, 0.0);
        p.set_param(ids::MIX, 1.0);
        p.prepare(SR, 512);
        Box::new(p)
    }

    #[test]
    fn param_table_is_complete() {
        let info = info();
        assert_eq!(info.params.len(), 10);
        assert_eq!(info.category, "Dynamics");
        let att = info.param(ids::ATTACK).unwrap();
        assert_ne!(att.flags & PARAM_LOG, 0, "attack must be log-scaled");
        let rel = info.param(ids::RELEASE).unwrap();
        assert_ne!(rel.flags & PARAM_LOG, 0, "release must be log-scaled");
        let gr = info.param(ids::GAIN_REDUCTION).unwrap();
        assert_ne!(gr.flags & PARAM_READONLY, 0, "GR meter must be read-only");
    }

    #[test]
    fn loud_input_is_attenuated() {
        let mut proc = make(-20.0, 20.0);
        let input = sine(220.0, 0.5, 24_000); // -6 dBFS
        let out = run_mono(&mut proc, &input, 256);
        let skip = 4_800;
        let r_in = rms(&input[skip..]);
        let r_out = rms(&out[skip..]);
        assert!(r_out < r_in, "expected attenuation: in {r_in} out {r_out}");
        assert!(
            r_out < r_in * 0.7,
            "expected >3 dB reduction: in {r_in} out {r_out}"
        );
    }

    #[test]
    fn quiet_input_passes_through() {
        let mut proc = make(-20.0, 8.0);
        let input = sine(220.0, 0.01, 24_000); // -40 dBFS, well below threshold
        let out = run_mono(&mut proc, &input, 256);
        let skip = 4_800;
        let r_in = rms(&input[skip..]);
        let r_out = rms(&out[skip..]);
        let err_db = (20.0 * (r_out / r_in).log10()).abs();
        assert!(err_db < 0.1, "quiet signal changed by {err_db} dB");
    }

    #[test]
    fn gain_reduction_meter_tracks_work() {
        let mut proc = make(-20.0, 20.0);
        let input = sine(220.0, 0.5, 24_000);
        let _ = run_mono(&mut proc, &input, 256);
        let gr = proc.get_param(ids::GAIN_REDUCTION);
        assert!(gr > 3.0, "expected the meter to show reduction, got {gr}");
        assert!(gr < 60.0);
    }

    #[test]
    fn lookahead_reports_latency() {
        let mut proc = CompressorProcessor::new();
        proc.set_param(ids::LOOKAHEAD, 5.0);
        proc.prepare(SR, 512);
        let expected = (0.005 * SR) as usize;
        assert!(proc.latency_samples() > 0);
        assert!((proc.latency_samples() as i64 - expected as i64).abs() <= 1);
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc = make(-30.0, 12.0);
        let input = sine(110.0, 0.9, SR as usize);
        let out = run_mono(&mut proc, &input, 512);
        assert!(all_finite(&out), "non-finite sample in compressor output");
    }

    #[test]
    fn all_params_at_extremes_are_finite() {
        let info = info();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = CompressorProcessor::new();
                p.set_param(param.id, v);
                p.prepare(SR, 256);
                let input = sine(440.0, 0.5, 2_048);
                let mut l = input.clone();
                let mut r = input.clone();
                let c = ctx(2_048);
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                p.process(buf, &c);
                assert!(all_finite(&l), "param {} at {v} produced NaN", param.name);
                assert!(all_finite(&r));
            }
        }
    }
}
