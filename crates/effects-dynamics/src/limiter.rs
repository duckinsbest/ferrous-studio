//! `studio.ferrous.limiter` — look-ahead brickwall limiter.
//!
//! The detector runs ahead of the audio by the look-ahead amount, so the gain
//! has already come down by the time a transient reaches the output. A final
//! clamp against the ceiling guarantees the brickwall property even for
//! inter-sample peaks and pathological input (square waves, DC steps).
//!
//! ```text
//! in ─► ×input ─┬──────────────────────────► [look-ahead] ─► ×gain ─► clamp ─► out
//!               └─► ISP peak ─► instant-attack envelope ─► gain computer
//! ```

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_READONLY, PARAM_SMOOTH,
};

use crate::util::{db_to_lin, flush, lin_to_db, sane, stereo_peak, DelayLine, EnvFollower};

/// Stable parameter ids.
pub mod ids {
    /// Look-ahead time in milliseconds.
    pub const LOOKAHEAD: u32 = 0;
    /// Output ceiling in dBFS.
    pub const CEILING: u32 = 1;
    /// Release time in milliseconds.
    pub const RELEASE: u32 = 2;
    /// Input level at which reduction begins.
    pub const THRESHOLD: u32 = 3;
    /// Input trim in dB.
    pub const INPUT_GAIN: u32 = 4;
    /// Read-only gain-reduction meter in dB.
    pub const GAIN_REDUCTION: u32 = 5;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.limiter";

/// Largest look-ahead supported, in milliseconds.
const MAX_LOOKAHEAD_MS: f32 = 20.0;

/// Builds the static descriptor.
fn info() -> PluginInfo {
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Limiter"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("Dynamics"),
        description: String::from(
            "Look-ahead brickwall limiter with inter-sample peak detection, \
             adjustable ceiling and reported latency.",
        ),
        params: vec![
            ParamInfo {
                id: ids::LOOKAHEAD,
                name: String::from("Lookahead"),
                unit: String::from("ms"),
                min: 1.0,
                max: MAX_LOOKAHEAD_MS,
                default: 5.0,
                flags: PARAM_AUTOMATABLE | PARAM_LOG,
                steps: 0,
            },
            ParamInfo {
                id: ids::CEILING,
                name: String::from("Ceiling"),
                unit: String::from("dBFS"),
                min: -12.0,
                max: 0.0,
                default: -0.3,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
            ParamInfo {
                id: ids::RELEASE,
                name: String::from("Release"),
                unit: String::from("ms"),
                min: 5.0,
                max: 2000.0,
                default: 50.0,
                flags: PARAM_AUTOMATABLE | PARAM_LOG,
                steps: 0,
            },
            ParamInfo {
                id: ids::THRESHOLD,
                name: String::from("Threshold"),
                unit: String::from("dB"),
                min: -60.0,
                max: 0.0,
                default: -6.0,
                flags: PARAM_AUTOMATABLE,
                steps: 0,
            },
            ParamInfo {
                id: ids::INPUT_GAIN,
                name: String::from("Input Gain"),
                unit: String::from("dB"),
                min: -12.0,
                max: 24.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                steps: 0,
            },
            ParamInfo {
                id: ids::GAIN_REDUCTION,
                name: String::from("Gain Reduction"),
                unit: String::from("dB"),
                min: 0.0,
                max: 48.0,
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
pub struct LimiterPlugin {
    info: PluginInfo,
}

impl LimiterPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for LimiterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for LimiterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(LimiterProcessor::new())
    }
}

/// Live limiter instance.
pub struct LimiterProcessor {
    lookahead_ms: f32,
    ceiling_db: f32,
    release_ms: f32,
    threshold_db: f32,
    input_gain_db: f32,

    sample_rate: f32,
    lookahead_samples: usize,

    delay_l: DelayLine,
    delay_r: DelayLine,
    env: EnvFollower,

    input_sm: SmoothedParam,
    ceiling_sm: SmoothedParam,

    prev_l: f32,
    prev_r: f32,
    gain_reduction_db: f32,
}

impl LimiterProcessor {
    /// Builds an instance with default parameters.
    pub fn new() -> Self {
        Self {
            lookahead_ms: 5.0,
            ceiling_db: -0.3,
            release_ms: 50.0,
            threshold_db: -6.0,
            input_gain_db: 0.0,
            sample_rate: 48_000.0,
            lookahead_samples: 240,
            delay_l: DelayLine::with_capacity(1024),
            delay_r: DelayLine::with_capacity(1024),
            env: EnvFollower::new(0.01, 50.0, 48_000.0),
            input_sm: SmoothedParam::new(1.0, 48_000.0, 20.0),
            ceiling_sm: SmoothedParam::new(db_to_lin(-0.3), 48_000.0, 20.0),
            prev_l: 0.0,
            prev_r: 0.0,
            gain_reduction_db: 0.0,
        }
    }

    /// Recomputes the look-ahead length from the current sample rate.
    fn refresh_lookahead(&mut self) {
        let ms = sane(self.lookahead_ms, 1.0, MAX_LOOKAHEAD_MS);
        let n = (ms * 0.001 * self.sample_rate).round() as usize;
        let cap = (MAX_LOOKAHEAD_MS * 0.001 * self.sample_rate).ceil() as usize + 8;
        if self.delay_l.capacity() < cap {
            self.delay_l.resize(cap);
            self.delay_r.resize(cap);
        }
        self.lookahead_samples = n.clamp(1, self.delay_l.capacity());
    }
}

impl Default for LimiterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for LimiterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.refresh_lookahead();
        self.delay_l.reset();
        self.delay_r.reset();
        self.env = EnvFollower::new(0.01, self.release_ms, self.sample_rate);
        self.input_sm = SmoothedParam::new(db_to_lin(self.input_gain_db), self.sample_rate, 20.0);
        self.ceiling_sm = SmoothedParam::new(db_to_lin(self.ceiling_db), self.sample_rate, 20.0);
        self.prev_l = 0.0;
        self.prev_r = 0.0;
        self.gain_reduction_db = 0.0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let la = self.lookahead_samples;
        let threshold_lin = db_to_lin(self.threshold_db);
        let mut peak_gr = 0.0f32;

        for i in 0..frames {
            let in_gain = self.input_sm.next();
            let ceiling = self.ceiling_sm.next().max(1e-6);

            let l = buffer.left[i] * in_gain;
            let r = buffer.right[i] * in_gain;

            // Inter-sample peak estimate: the linear midpoint between the
            // previous and current sample catches most of the overshoot a
            // sample-peak detector misses.
            let mid_l = 0.5 * (self.prev_l + l);
            let mid_r = 0.5 * (self.prev_r + r);
            let peak = stereo_peak(l, r).max(stereo_peak(mid_l, mid_r));
            self.prev_l = if l.is_finite() { l } else { 0.0 };
            self.prev_r = if r.is_finite() { r } else { 0.0 };

            let env = self.env.tick(peak);

            // Brickwall gain: never boost, always pull the envelope down to
            // the ceiling.
            let mut gain = if env > 1e-9 {
                (ceiling / env).min(1.0)
            } else {
                1.0
            };
            if env > threshold_lin && gain > 1.0 {
                gain = 1.0;
            }
            if gain < 1.0 {
                let gr = -lin_to_db(gain);
                if gr > peak_gr {
                    peak_gr = gr;
                }
            }

            let dl = self.delay_l.push(l, la);
            let dr = self.delay_r.push(r, la);

            // Hard safety clamp — the brickwall contract.
            let out_l = (flush(dl * gain)).clamp(-ceiling, ceiling);
            let out_r = (flush(dr * gain)).clamp(-ceiling, ceiling);
            buffer.left[i] = out_l;
            buffer.right[i] = out_r;
        }

        let rel = crate::util::time_coeff(250.0, self.sample_rate);
        if peak_gr > self.gain_reduction_db {
            self.gain_reduction_db = peak_gr;
        } else {
            self.gain_reduction_db += (peak_gr - self.gain_reduction_db) * rel;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            ids::LOOKAHEAD => {
                self.lookahead_ms = sane(value, 1.0, MAX_LOOKAHEAD_MS);
                self.refresh_lookahead();
            }
            ids::CEILING => {
                self.ceiling_db = sane(value, -12.0, 0.0);
                self.ceiling_sm.set_target(db_to_lin(self.ceiling_db));
            }
            ids::RELEASE => {
                self.release_ms = sane(value, 5.0, 2000.0);
                self.env.set_times(0.01, self.release_ms, self.sample_rate);
            }
            ids::THRESHOLD => self.threshold_db = sane(value, -60.0, 0.0),
            ids::INPUT_GAIN => {
                self.input_gain_db = sane(value, -12.0, 24.0);
                self.input_sm.set_target(db_to_lin(self.input_gain_db));
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::LOOKAHEAD => self.lookahead_ms,
            ids::CEILING => self.ceiling_db,
            ids::RELEASE => self.release_ms,
            ids::THRESHOLD => self.threshold_db,
            ids::INPUT_GAIN => self.input_gain_db,
            ids::GAIN_REDUCTION => self.gain_reduction_db,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.delay_l.reset();
        self.delay_r.reset();
        self.env.reset();
        self.prev_l = 0.0;
        self.prev_r = 0.0;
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

    fn make(ceiling_db: f32) -> Box<dyn Processor> {
        let mut p = LimiterProcessor::new();
        p.set_param(ids::CEILING, ceiling_db);
        p.set_param(ids::INPUT_GAIN, 0.0);
        p.prepare(SR, 512);
        Box::new(p)
    }

    /// A 0 dBFS square wave at `freq`.
    fn square(freq: f32, frames: usize) -> Vec<f32> {
        let period = (SR / freq).round() as usize;
        (0..frames)
            .map(|i| {
                if (i / (period / 2).max(1)) % 2 == 0 {
                    1.0
                } else {
                    -1.0
                }
            })
            .collect()
    }

    #[test]
    fn param_table_is_complete() {
        let info = info();
        assert_eq!(info.params.len(), 6);
        assert_eq!(info.category, "Dynamics");
        let la = info.param(ids::LOOKAHEAD).unwrap();
        assert_ne!(la.flags & PARAM_LOG, 0, "lookahead must be log-scaled");
        assert!(la.min > 0.0, "lookahead minimum must be positive");
        let gr = info.param(ids::GAIN_REDUCTION).unwrap();
        assert_ne!(gr.flags & PARAM_READONLY, 0, "GR meter must be read-only");
    }

    #[test]
    fn never_exceeds_ceiling_on_square_wave() {
        let ceiling_db = -0.3f32;
        let ceiling = db_to_lin(ceiling_db);
        let mut proc = make(ceiling_db);
        // Nasty case: +12 dB input gain on a full-scale square.
        proc.set_param(ids::INPUT_GAIN, 12.0);
        proc.prepare(SR, 512);
        let input = square(100.0, SR as usize);
        let out = run_mono(&mut proc, &input, 512);
        let peak = out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert!(
            peak <= ceiling + 1e-4,
            "brickwall breached: peak {peak} > ceiling {ceiling}"
        );
    }

    #[test]
    fn never_exceeds_ceiling_at_any_setting() {
        for ceiling_db in [-12.0f32, -6.0, -1.0, 0.0] {
            let ceiling = db_to_lin(ceiling_db);
            for gain_db in [-12.0f32, 0.0, 24.0] {
                let mut proc = make(ceiling_db);
                proc.set_param(ids::INPUT_GAIN, gain_db);
                proc.prepare(SR, 256);
                let input = square(60.0, 24_000);
                let out = run_mono(&mut proc, &input, 256);
                let peak = out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
                assert!(
                    peak <= ceiling + 1e-4,
                    "ceiling {ceiling_db} dB, gain {gain_db} dB: peak {peak} > {ceiling}"
                );
            }
        }
    }

    #[test]
    fn loud_input_is_attenuated() {
        let mut proc = make(-0.3);
        let input = sine(220.0, 1.0, 24_000);
        let out = run_mono(&mut proc, &input, 256);
        let skip = 4_800;
        let r_in = rms(&input[skip..]);
        let r_out = rms(&out[skip..]);
        assert!(r_out < r_in, "expected limiting: in {r_in} out {r_out}");
    }

    #[test]
    fn quiet_input_passes_through() {
        let mut proc = make(-0.3);
        let input = sine(220.0, 0.01, 24_000);
        let out = run_mono(&mut proc, &input, 256);
        let skip = 4_800;
        let err_db = (20.0 * (rms(&out[skip..]) / rms(&input[skip..])).log10()).abs();
        assert!(err_db < 0.1, "quiet signal changed by {err_db} dB");
    }

    #[test]
    fn lookahead_reports_latency() {
        let mut proc = LimiterProcessor::new();
        proc.set_param(ids::LOOKAHEAD, 10.0);
        proc.prepare(SR, 512);
        let expected = (0.010 * SR) as usize;
        assert!(proc.latency_samples() > 0);
        assert!((proc.latency_samples() as i64 - expected as i64).abs() <= 1);
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc = make(-1.0);
        let input = sine(80.0, 1.0, SR as usize);
        let out = run_mono(&mut proc, &input, 512);
        assert!(all_finite(&out), "non-finite sample in limiter output");
    }

    #[test]
    fn all_params_at_extremes_are_finite() {
        let info = info();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = LimiterProcessor::new();
                p.set_param(param.id, v);
                p.prepare(SR, 256);
                let input = square(120.0, 4_096);
                let mut l = input.clone();
                let mut r = input.clone();
                let c = ctx(4_096);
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
