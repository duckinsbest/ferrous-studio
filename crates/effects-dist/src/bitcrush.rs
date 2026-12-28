//! `studio.ferrous.bitcrush` — bit depth and sample-rate reduction.
//!
//! Squeeze-inspired. A sample-and-hold runs on a fractional phase accumulator so
//! the effective hold rate is `sample_rate / rate` regardless of the oversampling
//! factor, then the held value is quantised to `bits` and optionally dithered
//! with TPDF noise. Both stages run inside the 4x domain, so the quantisation
//! stair-steps are band-limited on the way back down instead of splattering
//! aliases across the spectrum.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::oversample::{Os4, OS4_LATENCY};
use crate::util::{clamp_out, db_to_gain, DryDelay};

/// Lowest selectable bit depth.
pub const BITS_MIN: u32 = 1;

/// Highest selectable bit depth.
pub const BITS_MAX: u32 = 16;

/// Highest selectable rate reduction factor.
pub const RATE_MAX: u32 = 64;

/// Oversampling factor of the processing domain.
const OS: f32 = 4.0;

/// Xorshift32 step used for the TPDF dither source.
#[inline]
fn xorshift(state: &mut u32) -> u32 {
    let mut x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    x
}

/// Uniform noise in `-1..1` from the running state.
#[inline]
fn noise(state: &mut u32) -> f32 {
    (xorshift(state) as f32 / u32::MAX as f32) * 2.0 - 1.0
}

/// Per-channel sample-and-hold with a fractional phase accumulator.
#[derive(Clone, Copy)]
struct SampleHold {
    acc: f32,
    held: f32,
}

impl SampleHold {
    fn new(step: f32) -> Self {
        Self {
            acc: step,
            held: 0.0,
        }
    }

    #[inline]
    fn process(&mut self, x: f32, step: f32) -> f32 {
        self.acc += 1.0;
        if self.acc >= step {
            self.acc -= step;
            if self.acc >= step {
                self.acc = 0.0;
            }
            self.held = x;
        }
        self.held
    }
}

/// Plugin descriptor for the bitcrusher.
pub struct Bitcrush {
    info: PluginInfo,
}

impl Bitcrush {
    /// Builds the descriptor with its full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.bitcrush"),
                name: String::from("Bitcrush"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Distortion"),
                description: String::from(
                    "Sample-and-hold rate reduction and bit-depth quantisation with TPDF dither, 4x oversampled.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Bits"),
                        unit: String::from("bit"),
                        min: BITS_MIN as f32,
                        max: BITS_MAX as f32,
                        default: 8.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: BITS_MAX - BITS_MIN + 1,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Rate"),
                        unit: String::from("x"),
                        min: 1.0,
                        max: RATE_MAX as f32,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: RATE_MAX,
                    },
                    ParamInfo {
                        id: 2,
                        name: String::from("Dither"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 3,
                        name: String::from("Drive"),
                        unit: String::from("dB"),
                        min: 0.0,
                        max: 36.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
                        name: String::from("Mix"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 1.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for Bitcrush {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for Bitcrush {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(BitcrushProcessor::new())
    }
}

/// One live bitcrusher instance.
pub struct BitcrushProcessor {
    bits: u32,
    rate: u32,
    dither: f32,
    drive_db: f32,
    mix: f32,

    drive_s: SmoothedParam,
    mix_s: SmoothedParam,
    dither_s: SmoothedParam,

    os: Os4,
    hold: [SampleHold; 2],
    rng: [u32; 2],
    dry: [DryDelay; 2],
}

impl BitcrushProcessor {
    /// Builds a processor at the default 48 kHz rate.
    pub fn new() -> Self {
        Self {
            bits: 8,
            rate: 1,
            dither: 0.0,
            drive_db: 0.0,
            mix: 1.0,
            drive_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            dither_s: SmoothedParam::new(0.0, 48_000.0, 15.0),
            os: Os4::new(),
            hold: [SampleHold::new(OS), SampleHold::new(OS)],
            rng: [0x1234_5678, 0x9E37_79B9],
            dry: [DryDelay::new(), DryDelay::new()],
        }
    }

    fn levels(&self) -> f32 {
        let b = self.bits.clamp(BITS_MIN, BITS_MAX);
        2f32.powi(b as i32 - 1)
    }

    fn step(&self) -> f32 {
        self.rate.clamp(1, RATE_MAX) as f32 * OS
    }
}

impl Default for BitcrushProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for BitcrushProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.drive_s = SmoothedParam::new(db_to_gain(self.drive_db), sample_rate.max(1.0), 15.0);
        self.mix_s = SmoothedParam::new(self.mix.clamp(0.0, 1.0), sample_rate.max(1.0), 15.0);
        self.dither_s = SmoothedParam::new(self.dither, sample_rate.max(1.0), 15.0);
        self.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let levels = self.levels();
        let step = self.step();

        for i in 0..frames {
            let mix = self.mix_s.next();
            let drive = self.drive_s.next();
            let dith = self.dither_s.next();

            for ch in 0..2 {
                let dry_in = if ch == 0 {
                    buffer.left[i]
                } else {
                    buffer.right[i]
                };
                let dry = self.dry[ch].process(dry_in);

                let up = self.os.up(ch, dry_in);
                let mut shaped = [0.0f32; 4];
                for k in 0..4 {
                    let driven = up[k] * drive;
                    let held = self.hold[ch].process(driven, step);

                    let d = if dith > 1e-4 {
                        let tpdf = noise(&mut self.rng[ch]) - noise(&mut self.rng[ch]);
                        (held + tpdf * dith / levels) * levels
                    } else {
                        held * levels
                    };
                    shaped[k] = d.round() / levels;
                }
                let w = self.os.down(ch, shaped);

                let y = clamp_out(dry + (w - dry) * mix, 4.0);
                if ch == 0 {
                    buffer.left[i] = y;
                } else {
                    buffer.right[i] = y;
                }
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => self.bits = (value.round().clamp(BITS_MIN as f32, BITS_MAX as f32)) as u32,
            1 => {
                let r = (value.round().clamp(1.0, RATE_MAX as f32)) as u32;
                if r != self.rate {
                    self.rate = r;
                    self.hold = [SampleHold::new(self.step()), SampleHold::new(self.step())];
                }
            }
            2 => {
                self.dither = value;
                self.dither_s.set_target(value);
            }
            3 => {
                self.drive_db = value;
                self.drive_s.set_target(db_to_gain(value));
            }
            4 => {
                self.mix = value;
                self.mix_s.set_target(value.clamp(0.0, 1.0));
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.bits as f32,
            1 => self.rate as f32,
            2 => self.dither,
            3 => self.drive_db,
            4 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.os.reset();
        self.hold = [SampleHold::new(self.step()), SampleHold::new(self.step())];
        self.dry[0].reset();
        self.dry[1].reset();
    }

    fn latency_samples(&self) -> usize {
        OS4_LATENCY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn registers() {
        let p = Bitcrush::new();
        assert_eq!(p.info().id, "studio.ferrous.bitcrush");
        assert_eq!(p.info().params.len(), 5);
        assert_eq!(p.info().category, "Distortion");
        let bits = p.info().param(0).unwrap();
        assert!(bits.is_stepped());
        assert_eq!(bits.steps, 16);
        let rate = p.info().param(1).unwrap();
        assert_eq!(rate.steps, 64);
    }

    #[test]
    fn sixteen_bits_at_rate_one_is_near_passthrough() {
        let p = Bitcrush::new();
        let mut proc = p.create();
        proc.set_param(0, 16.0);
        proc.set_param(1, 1.0);
        proc.set_param(2, 0.0);
        proc.set_param(3, 0.0);
        proc.set_param(4, 1.0);
        let sig = run_sine(&mut *proc, 1_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        assert!(
            (f1 - 0.25).abs() < 1e-3,
            "16-bit path is not transparent: {f1}"
        );
    }

    #[test]
    fn third_harmonic_present_at_high_drive() {
        let p = Bitcrush::new();
        let mut proc = p.create();
        proc.set_param(0, 3.0);
        proc.set_param(1, 1.0);
        proc.set_param(3, 24.0);
        proc.set_param(4, 1.0);
        let sig = run_sine(&mut *proc, 1_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        let f3 = bin_mag(tail, 3_000.0, SR);
        assert!(f3 > 0.005, "third harmonic too small: {f3}");
        assert!(f3 > 0.01 * f1, "third harmonic {f3} vs fundamental {f1}");
    }

    #[test]
    fn aliasing_stays_low_at_rate_one() {
        let p = Bitcrush::new();
        let mut proc = p.create();
        proc.set_param(0, 4.0);
        proc.set_param(1, 1.0);
        proc.set_param(3, 18.0);
        proc.set_param(4, 1.0);
        let sig = run_sine(&mut *proc, 7_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f0 = bin_mag(tail, 7_000.0, SR);
        let alias = bin_mag(tail, 1_000.0, SR);
        assert!(alias < 0.03 * f0, "alias {alias} vs fundamental {f0}");
    }

    #[test]
    fn rate_reduction_changes_the_spectrum() {
        let mut a = BitcrushProcessor::new();
        a.set_param(0, 16.0);
        a.set_param(1, 1.0);
        let flat = run_sine(&mut a, 1_000.0, 0.5, 32_000);

        let mut b = BitcrushProcessor::new();
        b.set_param(0, 16.0);
        b.set_param(1, 8.0);
        let held = run_sine(&mut b, 1_000.0, 0.5, 32_000);

        // Holding at 6 kHz mirrors the 1 kHz tone to 5 kHz and 7 kHz; neither
        // bin carries anything when the hold rate is the base rate.
        let ha = bin_mag(&flat[SETTLE..], 5_000.0, SR);
        let hb = bin_mag(&held[SETTLE..], 5_000.0, SR);
        assert!(
            (ha - hb).abs() > 1e-3,
            "rate reduction did nothing: {ha} vs {hb}"
        );
    }

    #[test]
    fn output_is_bounded_at_max_drive() {
        let p = Bitcrush::new();
        let mut proc = p.create();
        proc.set_param(0, 1.0);
        proc.set_param(1, 64.0);
        proc.set_param(3, 36.0);
        proc.set_param(4, 1.0);
        let sig = run_sine(&mut *proc, 1_000.0, 1.0, 48_000);
        assert!(peak(&sig) <= 4.0 + 1e-5, "peak {}", peak(&sig));
    }

    #[test]
    fn output_is_finite_over_48000_samples() {
        let p = Bitcrush::new();
        let mut proc = p.create();
        proc.set_param(0, 1.0);
        proc.set_param(1, 64.0);
        proc.set_param(3, 36.0);
        let sig = run_sine(&mut *proc, 220.0, 1.0, 48_000);
        assert!(all_finite(&sig));
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let p = Bitcrush::new();
        let info = p.info().clone();
        sweep_params_finite(&info, || p.create());
    }

    #[test]
    fn dither_is_deterministic_and_bounded() {
        let mut a = BitcrushProcessor::new();
        a.set_param(0, 4.0);
        a.set_param(2, 1.0);
        let x = run_sine(&mut a, 500.0, 0.5, 8_000);

        let mut b = BitcrushProcessor::new();
        b.set_param(0, 4.0);
        b.set_param(2, 1.0);
        let y = run_sine(&mut b, 500.0, 0.5, 8_000);

        assert!(all_finite(&x));
        assert!(peak(&x) <= 4.0);
        for (p, q) in x.iter().zip(y.iter()) {
            assert!((p - q).abs() < 1e-6, "dither is not reproducible");
        }
    }
}
