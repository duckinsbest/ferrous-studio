//! `studio.ferrous.distortion` — stepped multi-curve distortion.
//!
//! Fast Dist-inspired: one drive control feeding six interchangeable transfer
//! functions, each with its own harmonic signature, followed by a tone low-pass,
//! an output trim and a dry/wet mix. The curve runs 4x oversampled so the
//! discontinuous shapes (fold, wrap, crush) do not fold back into the band.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::oversample::{Os4, OS4_LATENCY};
use crate::util::{clamp_out, db_to_gain, exp_hz, fold, wrap, DcBlocker, DryDelay, OnePole};

/// Number of selectable curve types.
pub const TYPE_COUNT: usize = 6;

/// Display names of the curve types, in parameter order.
pub const TYPE_NAMES: [&str; TYPE_COUNT] = ["soft", "hard", "fold", "wrap", "crush", "rectify"];

/// Applies one of the six transfer functions.
///
/// Every branch is bounded, so a huge drive gain cannot escape the curve.
#[inline]
pub fn shape(kind: u32, x: f32) -> f32 {
    match kind {
        1 => x.clamp(-1.0, 1.0),
        2 => fold(x),
        3 => wrap(x),
        4 => {
            let s = x.tanh();
            (s * 8.0).round() * 0.125
        }
        5 => {
            let a = x.abs();
            (a / (1.0 + a)) * 2.0 - 0.6
        }
        _ => x.tanh(),
    }
}

/// Plugin descriptor for the stepped distortion.
pub struct Distortion {
    info: PluginInfo,
}

impl Distortion {
    /// Builds the descriptor with its full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.distortion"),
                name: String::from("Distortion"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Distortion"),
                description: String::from(
                    "Six interchangeable distortion curves — soft, hard, fold, wrap, crush and rectify — 4x oversampled.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Drive"),
                        unit: String::from("dB"),
                        min: 0.0,
                        max: 60.0,
                        default: 20.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Type"),
                        unit: String::new(),
                        min: 0.0,
                        max: (TYPE_COUNT - 1) as f32,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: TYPE_COUNT as u32,
                    },
                    ParamInfo {
                        id: 2,
                        name: String::from("Tone"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 3,
                        name: String::from("Output"),
                        unit: String::from("dB"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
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

impl Default for Distortion {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for Distortion {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(DistortionProcessor::new())
    }
}

/// One live distortion instance.
pub struct DistortionProcessor {
    drive_db: f32,
    kind: u32,
    tone: f32,
    out_db: f32,
    mix: f32,

    drive_s: SmoothedParam,
    out_s: SmoothedParam,
    mix_s: SmoothedParam,

    os: Os4,
    tone_a: [OnePole; 2],
    tone_b: [OnePole; 2],
    dc: [DcBlocker; 2],
    dry: [DryDelay; 2],
    sr: f32,
}

impl DistortionProcessor {
    /// Builds a processor at the default 48 kHz rate.
    pub fn new() -> Self {
        let mut p = Self {
            drive_db: 20.0,
            kind: 0,
            tone: 0.5,
            out_db: 0.0,
            mix: 1.0,
            drive_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            out_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            os: Os4::new(),
            tone_a: [OnePole::new(); 2],
            tone_b: [OnePole::new(); 2],
            dc: [DcBlocker::new(); 2],
            dry: [DryDelay::new(), DryDelay::new()],
            sr: 48_000.0,
        };
        p.retune();
        p
    }

    fn retune(&mut self) {
        let hz = exp_hz(self.tone, 280.0, 14_000.0);
        for c in 0..2 {
            self.tone_a[c].set_cutoff(hz, self.sr);
            self.tone_b[c].set_cutoff(hz, self.sr);
        }
    }
}

impl Default for DistortionProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for DistortionProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1.0);
        self.drive_s = SmoothedParam::new(db_to_gain(self.drive_db), self.sr, 15.0);
        self.out_s = SmoothedParam::new(db_to_gain(self.out_db), self.sr, 15.0);
        self.mix_s = SmoothedParam::new(self.mix.clamp(0.0, 1.0), self.sr, 15.0);
        self.retune();
        self.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();

        for i in 0..frames {
            let mix = self.mix_s.next();
            let out_g = self.out_s.next();
            let g = self.drive_s.next();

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
                    shaped[k] = shape(self.kind, up[k] * g);
                }
                let mut w = self.os.down(ch, shaped);

                w = self.dc[ch].process(w);
                w = self.tone_a[ch].process(w);
                w = self.tone_b[ch].process(w);
                w *= out_g;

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
            0 => {
                self.drive_db = value;
                self.drive_s.set_target(db_to_gain(value));
            }
            1 => self.kind = (value.round().clamp(0.0, (TYPE_COUNT - 1) as f32)) as u32,
            2 => {
                self.tone = value;
                self.retune();
            }
            3 => {
                self.out_db = value;
                self.out_s.set_target(db_to_gain(value));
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
            0 => self.drive_db,
            1 => self.kind as f32,
            2 => self.tone,
            3 => self.out_db,
            4 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.os.reset();
        for c in 0..2 {
            self.tone_a[c].reset();
            self.tone_b[c].reset();
            self.dc[c].reset();
            self.dry[c].reset();
        }
    }

    fn latency_samples(&self) -> usize {
        OS4_LATENCY
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn render(kind: u32, drive: f32) -> Vec<f32> {
        let p = Distortion::new();
        let mut proc = p.create();
        proc.set_param(0, drive);
        proc.set_param(1, kind as f32);
        proc.set_param(2, 1.0);
        proc.set_param(4, 1.0);
        run_sine(&mut *proc, 1_000.0, 0.5, 56_000)
    }

    #[test]
    fn registers() {
        let p = Distortion::new();
        assert_eq!(p.info().id, "studio.ferrous.distortion");
        assert_eq!(p.info().params.len(), 5);
        assert_eq!(p.info().category, "Distortion");
        assert!(p.info().param(1).unwrap().is_stepped());
        assert_eq!(p.info().param(1).unwrap().steps, 6);
    }

    #[test]
    fn third_harmonic_present_at_high_drive() {
        let sig = render(0, 40.0);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        let f3 = bin_mag(tail, 3_000.0, SR);
        assert!(f3 > 0.005, "third harmonic too small: {f3}");
        assert!(f3 > 0.01 * f1, "third harmonic {f3} vs fundamental {f1}");
    }

    #[test]
    fn aliasing_stays_low() {
        // Tone is opened fully here so the post-distortion low-pass does not
        // reweight the alias against the fundamental and flatter the result.
        // A hard-clipped square wave always folds its ~55th harmonic down to
        // 1 kHz inside the 4x domain, which lands around -36 dB.
        let p = Distortion::new();
        let mut proc = p.create();
        proc.set_param(0, 48.0);
        proc.set_param(1, 0.0);
        proc.set_param(2, 1.0);
        proc.set_param(4, 1.0);
        let sig = run_sine(&mut *proc, 7_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f0 = bin_mag(tail, 7_000.0, SR);
        let alias = bin_mag(tail, 1_000.0, SR);
        assert!(alias < 0.03 * f0, "alias {alias} vs fundamental {f0}");
    }

    #[test]
    fn every_type_has_a_distinct_spectrum() {
        let probes = [
            2_000.0f32, 3_000.0, 4_000.0, 5_000.0, 6_000.0, 7_000.0, 9_000.0,
        ];
        let mut feats: Vec<[f32; 7]> = Vec::new();
        for kind in 0..TYPE_COUNT {
            let sig = render(kind as u32, 14.0);
            let tail = &sig[SETTLE..];
            let mut f = [0.0f32; 7];
            for (i, &hz) in probes.iter().enumerate() {
                f[i] = bin_mag(tail, hz, SR);
            }
            feats.push(f);
        }
        for a in 0..TYPE_COUNT {
            for b in (a + 1)..TYPE_COUNT {
                let diff: f32 = (0..7)
                    .map(|i| (feats[a][i] - feats[b][i]).abs())
                    .fold(0.0, f32::max);
                assert!(
                    diff > 1e-3,
                    "types {} ({}) and {} ({}) are too similar: {diff}",
                    a,
                    TYPE_NAMES[a],
                    b,
                    TYPE_NAMES[b]
                );
            }
        }
    }

    #[test]
    fn output_is_bounded_at_max_drive_for_every_type() {
        for kind in 0..TYPE_COUNT {
            let p = Distortion::new();
            let mut proc = p.create();
            proc.set_param(0, 60.0);
            proc.set_param(1, kind as f32);
            proc.set_param(3, 24.0);
            proc.set_param(4, 1.0);
            let sig = run_sine(&mut *proc, 1_000.0, 1.0, 48_000);
            assert!(peak(&sig) <= 4.0 + 1e-5, "type {kind} peak {}", peak(&sig));
        }
    }

    #[test]
    fn output_is_finite_over_48000_samples() {
        for kind in 0..TYPE_COUNT {
            let p = Distortion::new();
            let mut proc = p.create();
            proc.set_param(0, 60.0);
            proc.set_param(1, kind as f32);
            let sig = run_sine(&mut *proc, 220.0, 1.0, 48_000);
            assert!(all_finite(&sig), "type {kind} went non-finite");
        }
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let p = Distortion::new();
        let info = p.info().clone();
        sweep_params_finite(&info, || p.create());
    }

    #[test]
    fn stepped_type_quantises() {
        let p = Distortion::new();
        let info = p.info();
        let tp = info.param(1).unwrap();
        assert_eq!(tp.sanitize(0.4), 0.0);
        assert_eq!(tp.sanitize(2.6), 3.0);
        assert_eq!(tp.sanitize(99.0), 5.0);
    }
}
