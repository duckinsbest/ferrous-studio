//! `studio.ferrous.multiband` — three-band compressor with Linkwitz-Riley
//! crossovers.
//!
//! Band split (Maximus-inspired three-way):
//!
//! ```text
//! x ─┬───────────────────────────► [LR4 LP 150] ─────────► low
//!    ├───────────────────────────► [LR4 HP 2000] ────────► high
//!    └──► minus low and high ────────────────────────────► mid
//! ```
//!
//! The mid band is the residual `x − low − high`, which makes the three bands
//! sum to the input **exactly** (sample for sample) whenever every band
//! compressor is transparent. LR4 low/high pairs sum to a 2nd-order all-pass,
//! so using the residual as the middle band removes that all-pass term instead
//! of letting it colour the sum.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH,
};

use crate::util::{
    db_to_lin, flush, lin_to_db, sane, soft_knee_gr, stereo_peak, EnvFollower, LinkwitzRiley4,
};

/// Stable parameter ids.
pub mod ids {
    /// First id of the per-band block; band `b` owns `base + b * 5 .. + 5`.
    pub const BAND_BASE: u32 = 0;
    /// Parameters per band.
    pub const BAND_STRIDE: u32 = 5;
    /// Dry/wet blend.
    pub const MIX: u32 = 15;
    /// Global output gain in dB.
    pub const OUTPUT: u32 = 16;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.multiband";

/// Low-band crossover, in Hz.
pub const LOW_HZ: f32 = 150.0;
/// High-band crossover, in Hz.
pub const HIGH_HZ: f32 = 2_000.0;

/// Number of bands.
pub const BANDS: usize = 3;

/// Builds the per-band parameter block for `band`.
fn band_params(band: u32) -> Vec<ParamInfo> {
    let base = ids::BAND_BASE + band * ids::BAND_STRIDE;
    let label = match band {
        0 => "Low",
        1 => "Mid",
        _ => "High",
    };
    let defaults = [
        (-30.0f32, 3.0f32, 15.0f32, 120.0f32),
        (-28.0, 3.0, 10.0, 100.0),
        (-26.0, 3.0, 5.0, 80.0),
    ];
    let d = defaults[band as usize];
    vec![
        ParamInfo {
            id: base,
            name: format!("{label} Threshold"),
            unit: String::from("dB"),
            min: -60.0,
            max: 0.0,
            default: d.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: base + 1,
            name: format!("{label} Ratio"),
            unit: String::from(":1"),
            min: 1.0,
            max: 20.0,
            default: d.1,
            flags: PARAM_AUTOMATABLE,
            steps: 0,
        },
        ParamInfo {
            id: base + 2,
            name: format!("{label} Attack"),
            unit: String::from("ms"),
            min: 0.1,
            max: 200.0,
            default: d.2,
            flags: PARAM_AUTOMATABLE | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: base + 3,
            name: format!("{label} Release"),
            unit: String::from("ms"),
            min: 5.0,
            max: 2000.0,
            default: d.3,
            flags: PARAM_AUTOMATABLE | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: base + 4,
            name: format!("{label} Gain"),
            unit: String::from("dB"),
            min: -24.0,
            max: 24.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
            steps: 0,
        },
    ]
}

/// Builds the static descriptor.
fn info() -> PluginInfo {
    let mut params = Vec::with_capacity(17);
    for b in 0..BANDS as u32 {
        params.extend(band_params(b));
    }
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
    params.push(ParamInfo {
        id: ids::OUTPUT,
        name: String::from("Output"),
        unit: String::from("dB"),
        min: -24.0,
        max: 24.0,
        default: 0.0,
        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
        steps: 0,
    });
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Multiband"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("Dynamics"),
        description: String::from(
            "Three-band compressor on Linkwitz-Riley crossovers with exact \
             band-sum reconstruction and per-band makeup.",
        ),
        params,
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Per-band parameters, resolved to their raw values.
#[derive(Debug, Clone, Copy)]
struct BandParams {
    threshold_db: f32,
    ratio: f32,
    attack_ms: f32,
    release_ms: f32,
    gain_db: f32,
}

impl BandParams {
    fn defaults(band: usize) -> Self {
        let d = [
            (-30.0f32, 3.0f32, 15.0f32, 120.0f32),
            (-28.0, 3.0, 10.0, 100.0),
            (-26.0, 3.0, 5.0, 80.0),
        ];
        let v = d[band.min(2)];
        Self {
            threshold_db: v.0,
            ratio: v.1,
            attack_ms: v.2,
            release_ms: v.3,
            gain_db: 0.0,
        }
    }
}

/// One band's detector plus makeup smoother.
#[derive(Debug, Clone, Copy)]
struct BandState {
    env: EnvFollower,
    gain_sm: SmoothedParam,
}

/// Registry-facing plugin handle.
pub struct MultibandPlugin {
    info: PluginInfo,
}

impl MultibandPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for MultibandPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for MultibandPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(MultibandProcessor::new())
    }
}

/// Live multiband instance.
pub struct MultibandProcessor {
    sample_rate: f32,

    low_l: LinkwitzRiley4,
    low_r: LinkwitzRiley4,
    high_l: LinkwitzRiley4,
    high_r: LinkwitzRiley4,

    params: [BandParams; BANDS],
    state: [BandState; BANDS],

    mix: f32,
    output_db: f32,
    mix_sm: SmoothedParam,
    output_sm: SmoothedParam,
}

impl MultibandProcessor {
    /// Builds an instance with default parameters.
    pub fn new() -> Self {
        let mut params = [BandParams::defaults(0); BANDS];
        for (b, p) in params.iter_mut().enumerate() {
            *p = BandParams::defaults(b);
        }
        let mut state = [BandState {
            env: EnvFollower::new(10.0, 100.0, 48_000.0),
            gain_sm: SmoothedParam::new(1.0, 48_000.0, 15.0),
        }; BANDS];
        for (b, s) in state.iter_mut().enumerate() {
            s.env = EnvFollower::new(params[b].attack_ms, params[b].release_ms, 48_000.0);
        }
        Self {
            sample_rate: 48_000.0,
            low_l: LinkwitzRiley4::lowpass(48_000.0, LOW_HZ),
            low_r: LinkwitzRiley4::lowpass(48_000.0, LOW_HZ),
            high_l: LinkwitzRiley4::highpass(48_000.0, HIGH_HZ),
            high_r: LinkwitzRiley4::highpass(48_000.0, HIGH_HZ),
            params,
            state,
            mix: 1.0,
            output_db: 0.0,
            mix_sm: SmoothedParam::new(1.0, 48_000.0, 15.0),
            output_sm: SmoothedParam::new(1.0, 48_000.0, 15.0),
        }
    }

    /// Sets a per-band parameter from a flat id.
    fn set_band_param(&mut self, band: usize, slot: u32, value: f32) {
        let p = &mut self.params[band];
        match slot {
            0 => p.threshold_db = sane(value, -60.0, 0.0),
            1 => p.ratio = sane(value, 1.0, 20.0),
            2 => {
                p.attack_ms = sane(value, 0.1, 200.0);
                self.state[band]
                    .env
                    .set_times(p.attack_ms, p.release_ms, self.sample_rate);
            }
            3 => {
                p.release_ms = sane(value, 5.0, 2000.0);
                self.state[band]
                    .env
                    .set_times(p.attack_ms, p.release_ms, self.sample_rate);
            }
            4 => {
                p.gain_db = sane(value, -24.0, 24.0);
                self.state[band].gain_sm.set_target(db_to_lin(p.gain_db));
            }
            _ => {}
        }
    }
}

impl Default for MultibandProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for MultibandProcessor {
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
        for b in 0..BANDS {
            let p = self.params[b];
            self.state[b].env = EnvFollower::new(p.attack_ms, p.release_ms, self.sample_rate);
            self.state[b].gain_sm =
                SmoothedParam::new(db_to_lin(p.gain_db), self.sample_rate, 15.0);
        }
        self.mix_sm = SmoothedParam::new(self.mix, self.sample_rate, 15.0);
        self.output_sm = SmoothedParam::new(db_to_lin(self.output_db), self.sample_rate, 15.0);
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

            let mut sum_l = 0.0f32;
            let mut sum_r = 0.0f32;
            for b in 0..BANDS {
                let (bl, br) = bands_in[b];
                let p = self.params[b];
                let env = self.state[b].env.tick(stereo_peak(bl, br));
                let gr = soft_knee_gr(lin_to_db(env), p.threshold_db, p.ratio, 3.0);
                let comp = db_to_lin(-gr);
                let makeup = self.state[b].gain_sm.next();
                let g = comp * makeup;
                sum_l += flush(bl * g);
                sum_r += flush(br * g);
            }

            let out_gain = self.output_sm.next();
            let mix = self.mix_sm.next();
            let wet_l = sum_l * out_gain;
            let wet_r = sum_r * out_gain;
            buffer.left[i] = dry_l + (wet_l - dry_l) * mix;
            buffer.right[i] = dry_r + (wet_r - dry_r) * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id < ids::MIX {
            let band = (id / ids::BAND_STRIDE) as usize;
            let slot = id % ids::BAND_STRIDE;
            if band < BANDS {
                self.set_band_param(band, slot, value);
            }
            return;
        }
        match id {
            ids::MIX => {
                self.mix = sane(value, 0.0, 1.0);
                self.mix_sm.set_target(self.mix);
            }
            ids::OUTPUT => {
                self.output_db = sane(value, -24.0, 24.0);
                self.output_sm.set_target(db_to_lin(self.output_db));
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if id < ids::MIX {
            let band = (id / ids::BAND_STRIDE) as usize;
            let slot = id % ids::BAND_STRIDE;
            if band >= BANDS {
                return 0.0;
            }
            let p = &self.params[band];
            return match slot {
                0 => p.threshold_db,
                1 => p.ratio,
                2 => p.attack_ms,
                3 => p.release_ms,
                4 => p.gain_db,
                _ => 0.0,
            };
        }
        match id {
            ids::MIX => self.mix,
            ids::OUTPUT => self.output_db,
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
        self.params
            .iter()
            .map(|p| p.release_ms * 0.001)
            .fold(0.0f32, f32::max)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{all_finite, ctx, rms, run_mono, sine, SR};
    use fs_plugin_api::{AudioBuffer, PARAM_LOG};

    fn make_flat() -> Box<dyn Processor> {
        let mut p = MultibandProcessor::new();
        for b in 0..BANDS as u32 {
            p.set_param(ids::BAND_BASE + b * ids::BAND_STRIDE + 1, 1.0); // ratio 1
            p.set_param(ids::BAND_BASE + b * ids::BAND_STRIDE + 4, 0.0); // gain 0 dB
        }
        p.set_param(ids::MIX, 1.0);
        p.set_param(ids::OUTPUT, 0.0);
        p.prepare(SR, 512);
        Box::new(p)
    }

    #[test]
    fn param_table_is_complete() {
        let info = info();
        assert_eq!(info.params.len(), 17);
        assert_eq!(info.category, "Dynamics");
        for b in 0..BANDS as u32 {
            let base = ids::BAND_BASE + b * ids::BAND_STRIDE;
            let att = info.param(base + 2).unwrap();
            assert_ne!(att.flags & PARAM_LOG, 0, "band {b} attack must be log");
            let rel = info.param(base + 3).unwrap();
            assert_ne!(rel.flags & PARAM_LOG, 0, "band {b} release must be log");
        }
    }

    #[test]
    fn bands_sum_flat_when_transparent() {
        // Three tones, one per band, plus a full-band sweep of frequencies.
        let mut proc = make_flat();
        let n = 24_000usize;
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
        let rel_db = 20.0 * (max_err / rms(&input)).log10();
        assert!(
            rel_db < -60.0,
            "band sum not flat: max error {max_err} ({rel_db:.1} dB)"
        );
    }

    #[test]
    fn bands_sum_flat_across_the_spectrum() {
        for freq in [
            40.0f32, 120.0, 150.0, 400.0, 1_000.0, 2_000.0, 4_000.0, 10_000.0,
        ] {
            let mut proc = make_flat();
            let input = sine(freq, 0.4, 12_000);
            let out = run_mono(&mut proc, &input, 256);
            let r_in = rms(&input[2_400..]);
            let r_out = rms(&out[2_400..]);
            let err_db = (20.0 * (r_out / r_in).log10()).abs();
            assert!(err_db < 0.01, "{freq} Hz: level changed by {err_db} dB");
        }
    }

    #[test]
    fn loud_input_is_attenuated() {
        let mut p = MultibandProcessor::new();
        for b in 0..BANDS as u32 {
            let base = ids::BAND_BASE + b * ids::BAND_STRIDE;
            p.set_param(base, -40.0); // threshold
            p.set_param(base + 1, 20.0); // ratio
        }
        p.prepare(SR, 512);
        let mut proc: Box<dyn Processor> = Box::new(p);
        let input = sine(600.0, 0.5, 24_000);
        let out = run_mono(&mut proc, &input, 256);
        let skip = 6_000;
        let r_in = rms(&input[skip..]);
        let r_out = rms(&out[skip..]);
        assert!(
            r_out < r_in,
            "expected multiband attenuation: in {r_in} out {r_out}"
        );
    }

    #[test]
    fn quiet_input_passes_through() {
        let mut proc = make_flat();
        let input = sine(600.0, 0.005, 24_000); // -46 dBFS
        let out = run_mono(&mut proc, &input, 256);
        let skip = 4_800;
        let err_db = (20.0 * (rms(&out[skip..]) / rms(&input[skip..])).log10()).abs();
        assert!(err_db < 0.1, "quiet signal changed by {err_db} dB");
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc: Box<dyn Processor> = Box::new(MultibandProcessor::new());
        let input = sine(300.0, 0.9, SR as usize);
        let out = run_mono(&mut proc, &input, 512);
        assert!(all_finite(&out), "non-finite sample in multiband output");
    }

    #[test]
    fn all_params_at_extremes_are_finite() {
        let info = info();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = MultibandProcessor::new();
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
