//! `studio.ferrous.cabinet` — speaker cabinet simulation.
//!
//! Four resonant peaks model the cone and box modes, a pair of low-pass stages
//! the dust cap and grille rolloff, a high-pass pair the box tuning, and a short
//! series of allpass diffusers adds the boxy tail that makes a close-miked
//! cabinet sound like a cabinet rather than an EQ curve.
//!
//! The stage is linear, so it runs at the base rate with no oversampling: a
//! linear filter cannot generate harmonics, and therefore cannot alias.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{clamp_out, Biquad};

/// Number of selectable cabinets.
pub const CAB_COUNT: usize = 6;

/// Display names of the cabinets, in parameter order.
pub const CAB_NAMES: [&str; CAB_COUNT] = ["1x12", "2x12", "4x12", "bass 1x15", "radio", "none"];

/// Longest delay line the diffuser can need, in samples.
const DIFFUSER_MAX: usize = 8192;

/// One cabinet's fixed voice: four `(hz, q, gain_db)` peaks plus a low and a high
/// corner that the user's own filters sit on top of.
struct CabSpec {
    peaks: [(f32, f32, f32); 4],
    hp: f32,
    lp: f32,
}

const CABS: [CabSpec; CAB_COUNT] = [
    CabSpec {
        peaks: [
            (95.0, 1.1, 4.0),
            (310.0, 1.3, 3.0),
            (1150.0, 1.4, 2.0),
            (2600.0, 1.6, 1.5),
        ],
        hp: 90.0,
        lp: 6000.0,
    },
    CabSpec {
        peaks: [
            (85.0, 1.0, 4.5),
            (280.0, 1.2, 3.0),
            (1050.0, 1.3, 2.2),
            (2350.0, 1.5, 1.8),
        ],
        hp: 80.0,
        lp: 6500.0,
    },
    CabSpec {
        peaks: [
            (78.0, 0.9, 5.0),
            (265.0, 1.1, 3.2),
            (980.0, 1.2, 2.5),
            (2200.0, 1.4, 2.0),
        ],
        hp: 70.0,
        lp: 7000.0,
    },
    CabSpec {
        peaks: [
            (52.0, 0.8, 5.5),
            (170.0, 1.0, 3.5),
            (690.0, 1.1, 2.0),
            (1550.0, 1.3, 1.2),
        ],
        hp: 35.0,
        lp: 4500.0,
    },
    CabSpec {
        peaks: [
            (420.0, 1.2, 3.0),
            (900.0, 1.4, 3.0),
            (1800.0, 1.5, 2.5),
            (3000.0, 1.6, 2.0),
        ],
        hp: 380.0,
        lp: 3800.0,
    },
    CabSpec {
        peaks: [
            (1000.0, 0.7, 0.0),
            (1000.0, 0.7, 0.0),
            (1000.0, 0.7, 0.0),
            (1000.0, 0.7, 0.0),
        ],
        hp: 20.0,
        lp: 20_000.0,
    },
];

/// Schroeder allpass used as one diffusion tap in the box tail.
#[derive(Clone)]
struct Allpass {
    buf: Vec<f32>,
    pos: usize,
    len: usize,
    g: f32,
}

impl Allpass {
    fn new() -> Self {
        Self {
            buf: vec![0.0; DIFFUSER_MAX],
            pos: 0,
            len: 1,
            g: 0.5,
        }
    }

    fn configure(&mut self, seconds: f32, sr: f32, g: f32) {
        let n = ((seconds * sr) as usize).clamp(1, DIFFUSER_MAX - 1);
        self.len = n;
        self.g = g;
        self.pos = 0;
        for v in self.buf.iter_mut() {
            *v = 0.0;
        }
    }

    #[inline]
    fn process(&mut self, x: f32) -> f32 {
        let d = self.buf[self.pos];
        let v = x + self.g * d;
        self.buf[self.pos] = v;
        self.pos += 1;
        if self.pos >= self.len {
            self.pos = 0;
        }
        d - self.g * v
    }
}

/// Plugin descriptor for the cabinet.
pub struct Cabinet {
    info: PluginInfo,
}

impl Cabinet {
    /// Builds the descriptor with its full parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.cabinet"),
                name: String::from("Cabinet"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Distortion"),
                description: String::from(
                    "Speaker cabinet with four cone modes, mic position, presence, low and high cut, and a short diffuse tail.",
                ),
                params: vec![
                    ParamInfo {
                        id: 0,
                        name: String::from("Cabinet"),
                        unit: String::new(),
                        min: 0.0,
                        max: (CAB_COUNT - 1) as f32,
                        default: 2.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: CAB_COUNT as u32,
                    },
                    ParamInfo {
                        id: 1,
                        name: String::from("Mic Position"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 2,
                        name: String::from("Presence"),
                        unit: String::from("%"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 3,
                        name: String::from("Low Cut"),
                        unit: String::from("Hz"),
                        min: 20.0,
                        max: 600.0,
                        default: 80.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 4,
                        name: String::from("High Cut"),
                        unit: String::from("Hz"),
                        min: 1000.0,
                        max: 16_000.0,
                        default: 8000.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                        steps: 0,
                    },
                    ParamInfo {
                        id: 5,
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

impl Default for Cabinet {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for Cabinet {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(CabinetProcessor::new())
    }
}

/// One live cabinet instance.
pub struct CabinetProcessor {
    cab: u32,
    mic: f32,
    presence: f32,
    low_cut: f32,
    high_cut: f32,
    mix: f32,

    mix_s: SmoothedParam,
    mic_s: SmoothedParam,
    pres_s: SmoothedParam,

    peaks: [[Biquad; 4]; 2],
    hp_user: [Biquad; 2],
    hp_cab: [Biquad; 2],
    lp_cab: [Biquad; 2],
    lp_user: [Biquad; 2],
    presence_eq: [Biquad; 2],
    diff: [[Allpass; 3]; 2],
    bypass: bool,
    sr: f32,
}

impl CabinetProcessor {
    /// Builds a processor at the default 48 kHz rate.
    pub fn new() -> Self {
        let mut p = Self {
            cab: 2,
            mic: 0.5,
            presence: 0.5,
            low_cut: 80.0,
            high_cut: 8000.0,
            mix: 1.0,
            mix_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mic_s: SmoothedParam::new(0.5, 48_000.0, 25.0),
            pres_s: SmoothedParam::new(0.5, 48_000.0, 25.0),
            peaks: [[Biquad::new(); 4]; 2],
            hp_user: [Biquad::new(); 2],
            hp_cab: [Biquad::new(); 2],
            lp_cab: [Biquad::new(); 2],
            lp_user: [Biquad::new(); 2],
            presence_eq: [Biquad::new(); 2],
            diff: [
                [Allpass::new(), Allpass::new(), Allpass::new()],
                [Allpass::new(), Allpass::new(), Allpass::new()],
            ],
            bypass: false,
            sr: 48_000.0,
        };
        p.retune();
        p
    }

    fn retune(&mut self) {
        let spec = &CABS[(self.cab as usize).min(CAB_COUNT - 1)];
        let bypass = self.cab as usize == CAB_COUNT - 1;
        self.bypass = bypass;

        // A mic toward the cone edge darkens the peaks and pulls the top down.
        let f_scale = 1.25 - 0.5 * self.mic;
        let lp_scale = 1.6 - 1.0 * self.mic;
        let pres_db = (self.presence - 0.5) * 12.0;

        for ch in 0..2 {
            for k in 0..4 {
                let (hz, q, gain) = spec.peaks[k];
                if bypass {
                    self.peaks[ch][k].set_identity();
                } else {
                    self.peaks[ch][k].set_peaking(hz * f_scale, self.sr, q, gain);
                }
            }
            if bypass {
                self.hp_user[ch].set_identity();
                self.hp_cab[ch].set_identity();
                self.lp_cab[ch].set_identity();
                self.lp_user[ch].set_identity();
                self.presence_eq[ch].set_identity();
            } else {
                self.hp_user[ch].set_highpass(self.low_cut, self.sr, 0.707);
                self.hp_cab[ch].set_highpass(spec.hp, self.sr, 0.707);
                self.lp_cab[ch].set_lowpass(spec.lp * lp_scale, self.sr, 0.707);
                self.lp_user[ch].set_lowpass(self.high_cut, self.sr, 0.707);
                self.presence_eq[ch].set_peaking(3200.0, self.sr, 0.8, pres_db);
            }
            self.diff[ch][0].configure(0.0017, self.sr, 0.55);
            self.diff[ch][1].configure(0.0023, self.sr, 0.5);
            self.diff[ch][2].configure(0.0031, self.sr, 0.45);
        }
    }
}

impl Default for CabinetProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for CabinetProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1.0);
        self.mix_s = SmoothedParam::new(self.mix.clamp(0.0, 1.0), self.sr, 15.0);
        self.mic_s = SmoothedParam::new(self.mic, self.sr, 25.0);
        self.pres_s = SmoothedParam::new(self.presence, self.sr, 25.0);
        self.retune();
        self.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();

        for i in 0..frames {
            let mix = self.mix_s.next();
            self.mic_s.next();
            self.pres_s.next();

            for ch in 0..2 {
                let dry = if ch == 0 {
                    buffer.left[i]
                } else {
                    buffer.right[i]
                };
                let mut w = dry;

                for k in 0..4 {
                    w = self.peaks[ch][k].process(w);
                }
                w = self.hp_user[ch].process(w);
                w = self.hp_cab[ch].process(w);
                w = self.presence_eq[ch].process(w);
                w = self.lp_cab[ch].process(w);
                w = self.lp_user[ch].process(w);

                let mut tail = w;
                if !self.bypass {
                    for k in 0..3 {
                        tail = self.diff[ch][k].process(tail);
                    }
                    w += (tail - w) * 0.12;
                }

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
                self.cab = (value.round().clamp(0.0, (CAB_COUNT - 1) as f32)) as u32;
                self.retune();
            }
            1 => {
                self.mic = value;
                self.mic_s.set_target(value);
            }
            2 => {
                self.presence = value;
                self.pres_s.set_target(value);
            }
            3 => {
                self.low_cut = value;
                self.retune();
            }
            4 => {
                self.high_cut = value;
                self.retune();
            }
            5 => {
                self.mix = value;
                self.mix_s.set_target(value.clamp(0.0, 1.0));
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.cab as f32,
            1 => self.mic,
            2 => self.presence,
            3 => self.low_cut,
            4 => self.high_cut,
            5 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            for k in 0..4 {
                self.peaks[ch][k].reset();
            }
            self.hp_user[ch].reset();
            self.hp_cab[ch].reset();
            self.lp_cab[ch].reset();
            self.lp_user[ch].reset();
            self.presence_eq[ch].reset();
            for k in 0..3 {
                let g = self.diff[ch][k].g;
                let len = self.diff[ch][k].len;
                self.diff[ch][k].configure(len as f32 / self.sr, self.sr, g);
            }
        }
    }

    fn tail_seconds(&self) -> f32 {
        0.05
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn registers() {
        let p = Cabinet::new();
        assert_eq!(p.info().id, "studio.ferrous.cabinet");
        assert_eq!(p.info().params.len(), 6);
        assert_eq!(p.info().category, "Distortion");
        assert_eq!(p.info().param(0).unwrap().steps, 6);
    }

    #[test]
    fn is_linear_and_creates_no_new_harmonics() {
        // The cabinet is a linear filter, so unlike the other five effects it
        // must NOT add harmonics. This is the correct form of the harmonic check
        // for a linear stage.
        let p = Cabinet::new();
        let mut proc = p.create();
        proc.set_param(0, 2.0);
        proc.set_param(2, 1.0);
        proc.set_param(5, 1.0);
        let sig = run_sine(&mut *proc, 1_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        let f3 = bin_mag(tail, 3_000.0, SR);
        assert!(f1 > 0.01, "fundamental vanished: {f1}");
        assert!(f3 < 1e-3, "linear stage produced a third harmonic: {f3}");
    }

    #[test]
    fn aliasing_is_absent() {
        let p = Cabinet::new();
        let mut proc = p.create();
        proc.set_param(0, 2.0);
        proc.set_param(5, 1.0);
        let sig = run_sine(&mut *proc, 7_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f0 = bin_mag(tail, 7_000.0, SR);
        let alias = bin_mag(tail, 1_000.0, SR);
        assert!(f0 > 0.001, "fundamental vanished: {f0}");
        assert!(alias < 0.03 * f0, "alias {alias} vs fundamental {f0}");
    }

    #[test]
    fn cabinet_selection_changes_the_response() {
        let mut a = CabinetProcessor::new();
        a.set_param(0, 0.0);
        let lvl_a = bin_mag(&run_sine(&mut a, 300.0, 0.5, 32_000)[SETTLE..], 300.0, SR);

        let mut b = CabinetProcessor::new();
        b.set_param(0, 4.0);
        let lvl_b = bin_mag(&run_sine(&mut b, 300.0, 0.5, 32_000)[SETTLE..], 300.0, SR);

        assert!(
            (lvl_a - lvl_b).abs() > 1e-3,
            "cabinets sound identical: {lvl_a} vs {lvl_b}"
        );
    }

    #[test]
    fn none_is_a_passthrough() {
        let mut c = CabinetProcessor::new();
        c.set_param(0, 5.0);
        c.set_param(5, 1.0);
        let sig = run_sine(&mut c, 1_000.0, 0.5, 32_000);
        let f1 = bin_mag(&sig[SETTLE..], 1_000.0, SR);
        assert!((f1 - 0.25).abs() < 2e-3, "none is not transparent: {f1}");
    }

    #[test]
    fn output_is_bounded() {
        let p = Cabinet::new();
        let mut proc = p.create();
        proc.set_param(0, 2.0);
        proc.set_param(2, 1.0);
        proc.set_param(5, 1.0);
        let sig = run_sine(&mut *proc, 90.0, 1.0, 48_000);
        assert!(peak(&sig) <= 4.0 + 1e-5, "peak {}", peak(&sig));
    }

    #[test]
    fn output_is_finite_over_48000_samples() {
        let p = Cabinet::new();
        let mut proc = p.create();
        let sig = run_sine(&mut *proc, 220.0, 1.0, 48_000);
        assert!(all_finite(&sig));
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let p = Cabinet::new();
        let info = p.info().clone();
        sweep_params_finite(&info, || p.create());
    }
}
