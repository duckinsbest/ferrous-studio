//! `studio.ferrous.ott` — "over the top" upward + downward multiband
//! compressor.
//!
//! Each of the three bands runs two gain computers against the same envelope:
//!
//! * **downward** — pulls down anything above the downward threshold,
//! * **upward** — lifts anything below the upward threshold.
//!
//! Running both at once squashes the dynamic range from both ends, which is
//! the aggressive, loud, "OTT" character. `depth` scales how much of the
//! computed gain is applied; `time` scales attack and release together.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_SMOOTH,
};

use crate::util::{
    db_to_lin, flush, lin_to_db, sane, soft_knee_gr, stereo_peak, upward_gain_db, EnvFollower,
    LinkwitzRiley4,
};

/// Stable parameter ids.
pub mod ids {
    /// First id of the per-band block; band `b` owns `base + b * 4 .. + 4`.
    pub const BAND_BASE: u32 = 0;
    /// Parameters per band.
    pub const BAND_STRIDE: u32 = 4;
    /// Global effect depth.
    pub const DEPTH: u32 = 12;
    /// Global time scaling.
    pub const TIME: u32 = 13;
    /// Dry/wet blend.
    pub const MIX: u32 = 14;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.ott";

/// Low-band crossover, in Hz.
pub const LOW_HZ: f32 = 150.0;
/// High-band crossover, in Hz.
pub const HIGH_HZ: f32 = 2_000.0;

/// Number of bands.
pub const BANDS: usize = 3;

/// Maximum upward boost, in dB. Keeps silence from exploding.
const MAX_UP_DB: f32 = 24.0;

/// Builds the per-band parameter block for `band`.
fn band_params(band: u32) -> Vec<ParamInfo> {
    let base = ids::BAND_BASE + band * ids::BAND_STRIDE;
    let label = match band {
        0 => "Low",
        1 => "Mid",
        _ => "High",
    };
    let defaults = [
        (-34.0f32, 4.0f32, -46.0f32, 2.5f32),
        (-30.0, 4.0, -42.0, 2.5),
        (-28.0, 3.0, -40.0, 2.0),
    ];
    let d = defaults[band as usize];
    vec![
        ParamInfo {
            id: base,
            name: format!("{label} Down Threshold"),
            unit: String::from("dB"),
            min: -60.0,
            max: 0.0,
            default: d.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: base + 1,
            name: format!("{label} Down Ratio"),
            unit: String::from(":1"),
            min: 1.0,
            max: 20.0,
            default: d.1,
            flags: PARAM_AUTOMATABLE,
            steps: 0,
        },
        ParamInfo {
            id: base + 2,
            name: format!("{label} Up Threshold"),
            unit: String::from("dB"),
            min: -60.0,
            max: 0.0,
            default: d.2,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: base + 3,
            name: format!("{label} Up Ratio"),
            unit: String::from(":1"),
            min: 1.0,
            max: 20.0,
            default: d.3,
            flags: PARAM_AUTOMATABLE,
            steps: 0,
        },
    ]
}

/// Builds the static descriptor.
fn info() -> PluginInfo {
    let mut params = Vec::with_capacity(15);
    for b in 0..BANDS as u32 {
        params.extend(band_params(b));
    }
    params.push(ParamInfo {
        id: ids::DEPTH,
        name: String::from("Depth"),
        unit: String::from("%"),
        min: 0.0,
        max: 1.0,
        default: 0.6,
        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
        steps: 0,
    });
    params.push(ParamInfo {
        id: ids::TIME,
        name: String::from("Time"),
        unit: String::from("%"),
        min: 0.0,
        max: 1.0,
        default: 0.5,
        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
        steps: 0,
    });
    params.push(ParamInfo {
        id: ids::MIX,
        name: String::from("Mix"),
        unit: String::from("%"),
        min: 0.0,
        max: 1.0,
        default: 1.0,
        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
        steps: 0,
    });
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("OTT"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("Dynamics"),
        description: String::from(
            "Aggressive three-band upward and downward compression — the \
             over-the-top loudness character, with depth and time scaling.",
        ),
        params,
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Per-band parameters.
#[derive(Debug, Clone, Copy)]
struct BandParams {
    down_threshold_db: f32,
    down_ratio: f32,
    up_threshold_db: f32,
    up_ratio: f32,
}

impl BandParams {
    fn defaults(band: usize) -> Self {
        let d = [
            (-34.0f32, 4.0f32, -46.0f32, 2.5f32),
            (-30.0, 4.0, -42.0, 2.5),
            (-28.0, 3.0, -40.0, 2.0),
        ];
        let v = d[band.min(2)];
        Self {
            down_threshold_db: v.0,
            down_ratio: v.1,
            up_threshold_db: v.2,
            up_ratio: v.3,
        }
    }
}

/// One band's detector.
#[derive(Debug, Clone, Copy)]
struct BandState {
    env: EnvFollower,
}

/// Registry-facing plugin handle.
pub struct OttPlugin {
    info: PluginInfo,
}

impl OttPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for OttPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for OttPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(OttProcessor::new())
    }
}

/// Live OTT instance.
pub struct OttProcessor {
    sample_rate: f32,

    low_l: LinkwitzRiley4,
    low_r: LinkwitzRiley4,
    high_l: LinkwitzRiley4,
    high_r: LinkwitzRiley4,

    params: [BandParams; BANDS],
    state: [BandState; BANDS],

    depth: f32,
    time: f32,
    mix: f32,
    depth_sm: SmoothedParam,
    mix_sm: SmoothedParam,
}

impl OttProcessor {
    /// Builds an instance with default parameters.
    pub fn new() -> Self {
        let mut params = [BandParams::defaults(0); BANDS];
        for (b, p) in params.iter_mut().enumerate() {
            *p = BandParams::defaults(b);
        }
        let state = [BandState {
            env: EnvFollower::new(20.0, 160.0, 48_000.0),
        }; BANDS];
        Self {
            sample_rate: 48_000.0,
            low_l: LinkwitzRiley4::lowpass(48_000.0, LOW_HZ),
            low_r: LinkwitzRiley4::lowpass(48_000.0, LOW_HZ),
            high_l: LinkwitzRiley4::highpass(48_000.0, HIGH_HZ),
            high_r: LinkwitzRiley4::highpass(48_000.0, HIGH_HZ),
            params,
            state,
            depth: 0.6,
            time: 0.5,
            mix: 1.0,
            depth_sm: SmoothedParam::new(0.6, 48_000.0, 15.0),
            mix_sm: SmoothedParam::new(1.0, 48_000.0, 15.0),
        }
    }

    /// Attack and release implied by the current `time` control.
    fn times(&self) -> (f32, f32) {
        let t = self.time.clamp(0.0, 1.0);
        (0.05 + t * 40.0, 5.0 + t * 300.0)
    }

    /// Retunes every band's follower.
    fn retune(&mut self) {
        let (a, r) = self.times();
        for s in self.state.iter_mut() {
            s.env.set_times(a, r, self.sample_rate);
        }
    }

    /// Sets a per-band parameter from a flat id.
    fn set_band_param(&mut self, band: usize, slot: u32, value: f32) {
        let p = &mut self.params[band];
        match slot {
            0 => p.down_threshold_db = sane(value, -60.0, 0.0),
            1 => p.down_ratio = sane(value, 1.0, 20.0),
            2 => p.up_threshold_db = sane(value, -60.0, 0.0),
            3 => p.up_ratio = sane(value, 1.0, 20.0),
            _ => {}
        }
    }
}

impl Default for OttProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for OttProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.low_l = LinkwitzRiley4::lowpass(self.sample_rate, LOW_HZ);
        self.low_r = LinkwitzRiley4::lowpass(self.sample_rate, LOW_HZ);
        self.high_l = LinkwitzRiley4::highpass(self.sample_rate, HIGH_HZ);
        self.high_r = LinkwitzRiley4::highpass(self.sample_rate, HIGH_HZ);
        let (a, r) = self.times();
        for s in self.state.iter_mut() {
            s.env = EnvFollower::new(a, r, self.sample_rate);
        }
        self.depth_sm = SmoothedParam::new(self.depth, self.sample_rate, 15.0);
        self.mix_sm = SmoothedParam::new(self.mix, self.sample_rate, 15.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];

            let low_l = self.low_l.tick(dry_l);
            let low_r = self.low_r.tick(dry_r);
            let high_l = self.high_l.tick(dry_l);
            let high_r = self.high_r.tick(dry_r);
            let mid_l = dry_l - low_l - high_l;
            let mid_r = dry_r - low_r - high_r;

            let bands_in = [(low_l, low_r), (mid_l, mid_r), (high_l, high_r)];

            let depth = self.depth_sm.next();
            let mut sum_l = 0.0f32;
            let mut sum_r = 0.0f32;

            for b in 0..BANDS {
                let (bl, br) = bands_in[b];
                let p = self.params[b];
                let env = self.state[b].env.tick(stereo_peak(bl, br));
                let env_db = lin_to_db(env);

                let down = soft_knee_gr(env_db, p.down_threshold_db, p.down_ratio, 6.0);
                let up = upward_gain_db(env_db, p.up_threshold_db, p.up_ratio).min(MAX_UP_DB);

                // Downward pulls down, upward lifts; both scaled by depth.
                let total_db = (up - down) * depth;
                let g = db_to_lin(total_db);
                sum_l += flush(bl * g);
                sum_r += flush(br * g);
            }

            let mix = self.mix_sm.next();
            buffer.left[i] = dry_l + (sum_l - dry_l) * mix;
            buffer.right[i] = dry_r + (sum_r - dry_r) * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id < ids::DEPTH {
            let band = (id / ids::BAND_STRIDE) as usize;
            let slot = id % ids::BAND_STRIDE;
            if band < BANDS {
                self.set_band_param(band, slot, value);
            }
            return;
        }
        match id {
            ids::DEPTH => {
                self.depth = sane(value, 0.0, 1.0);
                self.depth_sm.set_target(self.depth);
            }
            ids::TIME => {
                self.time = sane(value, 0.0, 1.0);
                self.retune();
            }
            ids::MIX => {
                self.mix = sane(value, 0.0, 1.0);
                self.mix_sm.set_target(self.mix);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if id < ids::DEPTH {
            let band = (id / ids::BAND_STRIDE) as usize;
            let slot = id % ids::BAND_STRIDE;
            if band >= BANDS {
                return 0.0;
            }
            let p = &self.params[band];
            return match slot {
                0 => p.down_threshold_db,
                1 => p.down_ratio,
                2 => p.up_threshold_db,
                3 => p.up_ratio,
                _ => 0.0,
            };
        }
        match id {
            ids::DEPTH => self.depth,
            ids::TIME => self.time,
            ids::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.low_l.reset();
        self.low_r.reset();
        self.high_l.reset();
        self.high_r.reset();
        for s in self.state.iter_mut() {
            s.env.reset();
        }
    }

    fn tail_seconds(&self) -> f32 {
        let (_, r) = self.times();
        r * 0.001
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{all_finite, ctx, rms, run_mono, sine, SR};
    use fs_plugin_api::AudioBuffer;

    #[test]
    fn param_table_is_complete() {
        let info = info();
        assert_eq!(info.params.len(), 15);
        assert_eq!(info.category, "Dynamics");
        for b in 0..BANDS as u32 {
            let base = ids::BAND_BASE + b * ids::BAND_STRIDE;
            assert_eq!(info.param(base).unwrap().unit, "dB");
            assert_eq!(info.param(base + 1).unwrap().unit, ":1");
            assert_eq!(info.param(base + 2).unwrap().unit, "dB");
            assert_eq!(info.param(base + 3).unwrap().unit, ":1");
        }
    }

    #[test]
    fn depth_zero_is_transparent() {
        let mut p = OttProcessor::new();
        p.set_param(ids::DEPTH, 0.0);
        p.set_param(ids::MIX, 1.0);
        p.prepare(SR, 512);
        let mut proc: Box<dyn Processor> = Box::new(p);
        let n = 12_000usize;
        let mut input = vec![0.0f32; n];
        for (f, a) in [(60.0f32, 0.2f32), (600.0, 0.2), (6_000.0, 0.2)] {
            let s = sine(f, a, n);
            for (i, v) in s.iter().enumerate() {
                input[i] += v;
            }
        }
        let out = run_mono(&mut proc, &input, 256);
        let mut max_err = 0.0f32;
        for i in 0..n {
            max_err = max_err.max((out[i] - input[i]).abs());
        }
        assert!(max_err < 1e-5, "depth 0 was not transparent: {max_err}");
    }

    #[test]
    fn quiet_input_is_lifted_upward() {
        let mut p = OttProcessor::new();
        p.set_param(ids::DEPTH, 1.0);
        p.prepare(SR, 512);
        let mut proc: Box<dyn Processor> = Box::new(p);
        let input = sine(600.0, 0.004, 24_000); // -48 dBFS
        let out = run_mono(&mut proc, &input, 256);
        let skip = 9_600;
        let r_in = rms(&input[skip..]);
        let r_out = rms(&out[skip..]);
        assert!(
            r_out > r_in * 1.2,
            "expected upward compression to lift the quiet band: in {r_in} out {r_out}"
        );
    }

    #[test]
    fn loud_input_is_pushed_down() {
        let mut p = OttProcessor::new();
        p.set_param(ids::DEPTH, 1.0);
        p.prepare(SR, 512);
        let mut proc: Box<dyn Processor> = Box::new(p);
        let input = sine(600.0, 0.5, 24_000);
        let out = run_mono(&mut proc, &input, 256);
        let skip = 9_600;
        let r_in = rms(&input[skip..]);
        let r_out = rms(&out[skip..]);
        assert!(
            r_out < r_in * 0.9,
            "expected downward compression: in {r_in} out {r_out}"
        );
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc: Box<dyn Processor> = Box::new(OttProcessor::new());
        let input = sine(300.0, 0.9, SR as usize);
        let out = run_mono(&mut proc, &input, 512);
        assert!(all_finite(&out), "non-finite sample in OTT output");
    }

    #[test]
    fn all_params_at_extremes_are_finite() {
        let info = info();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = OttProcessor::new();
                p.set_param(param.id, v);
                p.prepare(SR, 256);
                let input = sine(300.0, 0.7, 2_048);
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
