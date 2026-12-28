//! Spreader — mono-compatible stereo widening.
//!
//! The mid signal is never touched; all widening happens on the side signal,
//! which is split by a low-pass so the bass stays mono, then decorated with a
//! pair of allpasses. A block-rate energy check keeps the summed (mono) energy
//! of the output matched to the input, so the effect collapses cleanly.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{db_to_lin, param, sane, Allpass1, Biquad};

/// Stable plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.spreader";

const P_AMOUNT: u32 = 0;
const P_LOW_MONO: u32 = 1;
const P_DECORR: u32 = 2;
const P_OUTPUT: u32 = 3;
const P_MONO_SAFE: u32 = 4;
const P_MIX: u32 = 5;

/// Static descriptor for the Spreader.
pub struct SpreaderPlugin {
    info: PluginInfo,
}

impl Default for SpreaderPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl SpreaderPlugin {
    /// Builds the plugin descriptor and its parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from(PLUGIN_ID),
                name: String::from("Spreader"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Spatial"),
                description: String::from(
                    "Frequency-dependent stereo width with low-mono bass and a mono-safety check.",
                ),
                params: vec![
                    param(
                        P_AMOUNT,
                        "Amount",
                        "%",
                        0.0,
                        1.0,
                        0.5,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        0,
                    ),
                    param(
                        P_LOW_MONO,
                        "Low Mono",
                        "Hz",
                        20.0,
                        500.0,
                        120.0,
                        PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
                        0,
                    ),
                    param(
                        P_DECORR,
                        "Decorrelation",
                        "%",
                        0.0,
                        1.0,
                        0.3,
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
                        PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        0,
                    ),
                    param(
                        P_MONO_SAFE,
                        "Mono Safe",
                        "",
                        0.0,
                        1.0,
                        1.0,
                        PARAM_AUTOMATABLE | PARAM_STEPPED,
                        2,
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
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for SpreaderPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SpreaderProcessor::new())
    }
}

/// Live Spreader instance.
pub struct SpreaderProcessor {
    amount: f32,
    low_mono: f32,
    decorr: f32,
    output_db: f32,
    mono_safe: bool,
    mix: f32,

    sample_rate: f32,
    side_lp: Biquad,
    ap1: Allpass1,
    ap2: Allpass1,
    correction: f32,
    out_gain: SmoothedParam,
    mix_smooth: SmoothedParam,
}

impl Default for SpreaderProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SpreaderProcessor {
    /// Builds a processor with default parameters.
    pub fn new() -> Self {
        Self {
            amount: 0.5,
            low_mono: 120.0,
            decorr: 0.3,
            output_db: 0.0,
            mono_safe: true,
            mix: 1.0,
            sample_rate: 48_000.0,
            side_lp: Biquad::identity(),
            ap1: Allpass1::new(0.15),
            ap2: Allpass1::new(-0.12),
            correction: 1.0,
            out_gain: SmoothedParam::new(1.0, 48_000.0, 20.0),
            mix_smooth: SmoothedParam::new(1.0, 48_000.0, 20.0),
        }
    }
}

impl Processor for SpreaderProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.side_lp = Biquad::lowpass(self.sample_rate, self.low_mono);
        self.ap1 = Allpass1::new(0.15);
        self.ap2 = Allpass1::new(-0.12);
        self.correction = 1.0;
        self.out_gain = SmoothedParam::new(db_to_lin(self.output_db), self.sample_rate, 20.0);
        self.mix_smooth = SmoothedParam::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let amount = sane(self.amount, 0.0, 1.0);
        let width = 1.0 + amount;
        let low_keep = 1.0 - amount;
        let decorr = sane(self.decorr, 0.0, 1.0);
        self.ap1.set_coeff(0.15 + decorr * 0.55);
        self.ap2.set_coeff(-0.12 - decorr * 0.50);

        let mut e_in = 0.0f64;
        let mut e_out = 0.0f64;

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            if !l.is_finite() || !r.is_finite() {
                buffer.left[i] = 0.0;
                buffer.right[i] = 0.0;
                continue;
            }
            let m = (l + r) * 0.5;
            let s = (l - r) * 0.5;

            let s_low = self.side_lp.process(s);
            let s_high = s - s_low;
            let mut side = s_high * width + s_low * low_keep;
            side = self.ap2.process(self.ap1.process(side));

            let g = self.correction * self.out_gain.next();
            let wet_l = (m + side) * g;
            let wet_r = (m - side) * g;

            e_in += ((l + r) as f64) * ((l + r) as f64);
            e_out += ((wet_l + wet_r) as f64) * ((wet_l + wet_r) as f64);

            let mix = self.mix_smooth.next().clamp(0.0, 1.0);
            buffer.left[i] = l * (1.0 - mix) + wet_l * mix;
            buffer.right[i] = r * (1.0 - mix) + wet_r * mix;
        }

        if self.mono_safe && e_out > 1e-9 && e_in > 1e-9 {
            let ratio = ((e_in / e_out).sqrt() as f32).clamp(0.25, 4.0);
            self.correction += (ratio - self.correction) * 0.25;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_AMOUNT => self.amount = sane(value, 0.0, 1.0),
            P_LOW_MONO => {
                self.low_mono = sane(value, 20.0, 500.0);
                self.side_lp = Biquad::lowpass(self.sample_rate, self.low_mono);
            }
            P_DECORR => self.decorr = sane(value, 0.0, 1.0),
            P_OUTPUT => {
                self.output_db = sane(value, -24.0, 24.0);
                self.out_gain.set_target(db_to_lin(self.output_db));
            }
            P_MONO_SAFE => self.mono_safe = value >= 0.5,
            P_MIX => {
                self.mix = sane(value, 0.0, 1.0);
                self.mix_smooth.set_target(self.mix);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_AMOUNT => self.amount,
            P_LOW_MONO => self.low_mono,
            P_DECORR => self.decorr,
            P_OUTPUT => self.output_db,
            P_MONO_SAFE => {
                if self.mono_safe {
                    1.0
                } else {
                    0.0
                }
            }
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.side_lp.reset();
        self.ap1.reset();
        self.ap2.reset();
        self.correction = 1.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{all_finite, run_stereo, SR};

    fn wide_input(frames: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = Vec::with_capacity(frames);
        let mut r = Vec::with_capacity(frames);
        for i in 0..frames {
            let t = i as f32 / SR;
            let a = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.4;
            let b = (2.0 * std::f32::consts::PI * 880.0 * t + 0.6).sin() * 0.35;
            l.push(a + b);
            r.push(a - b);
        }
        (l, r)
    }

    fn sum_energy(l: &[f32], r: &[f32]) -> f64 {
        l.iter()
            .zip(r.iter())
            .map(|(a, b)| {
                let s = (*a as f64) + (*b as f64);
                s * s
            })
            .sum()
    }

    #[test]
    fn registers_five_total() {
        let mut r = fs_plugin_api::Registry::new();
        assert_eq!(crate::register_all(&mut r), 5);
        assert!(r.find(PLUGIN_ID).is_some());
    }

    #[test]
    fn mono_sum_energy_is_preserved() {
        let frames = 24_000;
        let (l, r) = wide_input(frames);
        let mut p = SpreaderProcessor::new();
        p.prepare(SR, 256);
        p.set_param(P_AMOUNT, 0.5);
        p.set_param(P_MONO_SAFE, 1.0);
        p.set_param(P_MIX, 1.0);
        p.set_param(P_OUTPUT, 0.0);

        let mut out_l = Vec::with_capacity(frames);
        let mut out_r = Vec::with_capacity(frames);
        let c = crate::testutil::ctx(256);
        let mut pos = 0;
        while pos < frames {
            let n = 256.min(frames - pos);
            let mut bl = l[pos..pos + n].to_vec();
            let mut br = r[pos..pos + n].to_vec();
            let buf = AudioBuffer {
                left: &mut bl,
                right: &mut br,
            };
            p.process(buf, &c);
            out_l.extend_from_slice(&bl);
            out_r.extend_from_slice(&br);
            pos += n;
        }
        // Skip the correction's settling window.
        let skip = 4800;
        let ein = sum_energy(&l[skip..], &r[skip..]);
        let eout = sum_energy(&out_l[skip..], &out_r[skip..]);
        let db = 10.0 * (eout / ein).log10();
        assert!(db.abs() < 1.0, "mono sum moved {db} dB");
        assert!(all_finite(&out_l) && all_finite(&out_r));
    }

    #[test]
    fn widening_changes_the_side_signal() {
        let frames = 12_000;
        let (l, r) = wide_input(frames);
        let mut p = SpreaderProcessor::new();
        p.prepare(SR, 256);
        p.set_param(P_AMOUNT, 1.0);
        p.set_param(P_MIX, 1.0);
        let out_l = run_stereo(&mut p, &l, 256);
        let side_in: f64 = l
            .iter()
            .zip(r.iter())
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum();
        let side_out: f64 = out_l
            .iter()
            .zip(r.iter())
            .map(|(a, b)| ((a - b) as f64).powi(2))
            .sum();
        assert!(
            side_out > side_in * 0.5,
            "side collapsed: {side_out} vs {side_in}"
        );
    }

    #[test]
    fn finite_over_long_run() {
        let (l, r) = wide_input(48_000);
        let mut p = SpreaderProcessor::new();
        p.prepare(SR, 512);
        let mut bl = l.clone();
        let mut br = r.clone();
        let c = crate::testutil::ctx(512);
        for chunk in 0..(48_000 / 512) {
            let start = chunk * 512;
            let mut sl = bl[start..start + 512].to_vec();
            let mut sr = br[start..start + 512].to_vec();
            let buf = AudioBuffer {
                left: &mut sl,
                right: &mut sr,
            };
            p.process(buf, &c);
            bl[start..start + 512].copy_from_slice(&sl);
            br[start..start + 512].copy_from_slice(&sr);
        }
        assert!(all_finite(&bl) && all_finite(&br));
    }

    #[test]
    fn extremes_are_finite() {
        let (l, _r) = wide_input(48_000);
        for &v in &[0.0f32, 1.0] {
            let mut p = SpreaderProcessor::new();
            p.prepare(SR, 256);
            p.set_param(P_AMOUNT, v);
            p.set_param(P_LOW_MONO, if v > 0.5 { 500.0 } else { 20.0 });
            p.set_param(P_DECORR, if v > 0.5 { 1.0 } else { 0.0 });
            p.set_param(P_OUTPUT, if v > 0.5 { 24.0 } else { -24.0 });
            p.set_param(P_MONO_SAFE, v);
            p.set_param(P_MIX, 1.0);
            let out = run_stereo(&mut p, &l, 256);
            assert!(all_finite(&out), "non-finite at {v}");
        }
    }
}
