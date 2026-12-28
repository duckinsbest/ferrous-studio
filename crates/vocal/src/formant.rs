//! `studio.ferrous.formant` — three-peak vowel filter bank.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{BiquadCoeffs, BiquadState, Rng};

const P_VOWEL: u32 = 0;
const P_MORPH: u32 = 1;
const P_SHIFT: u32 = 2;
const P_RESONANCE: u32 = 3;
const P_BREATH: u32 = 4;
const P_MIX: u32 = 5;

/// Formant triples in hertz for A, E, I, O, U and a neutral custom slot.
pub const VOWELS: [[f32; 3]; 6] = [
    [800.0, 1_150.0, 2_900.0],
    [400.0, 1_600.0, 2_700.0],
    [350.0, 1_700.0, 2_700.0],
    [450.0, 800.0, 2_830.0],
    [325.0, 700.0, 2_530.0],
    [500.0, 1_500.0, 2_500.0],
];

/// Display names matching [`VOWELS`].
pub const VOWEL_NAMES: [&str; 6] = ["A", "E", "I", "O", "U", "custom"];

const PEAK_GAINS: [f32; 3] = [10.0, 8.0, 6.0];

/// Factory for the formant filter.
pub struct FormantPlugin {
    info: PluginInfo,
}

impl FormantPlugin {
    /// Builds the plugin descriptor and parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.formant"),
                name: String::from("Formant"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Vocal"),
                description: String::from(
                    "Vowel filter bank with morphing formant peaks, resonance and breath noise.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_VOWEL,
                        name: String::from("Vowel"),
                        unit: String::new(),
                        min: 0.0,
                        max: 5.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 6,
                    },
                    ParamInfo {
                        id: P_MORPH,
                        name: String::from("Morph"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_SHIFT,
                        name: String::from("Shift"),
                        unit: String::from("st"),
                        min: -24.0,
                        max: 24.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_RESONANCE,
                        name: String::from("Resonance"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.5,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_BREATH,
                        name: String::from("Breath"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_MIX,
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

impl Default for FormantPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for FormantPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(FormantProcessor::new())
    }
}

/// Live formant-filter instance.
pub struct FormantProcessor {
    sample_rate: f32,
    vowel: usize,
    morph: f32,
    shift: f32,
    resonance: f32,
    breath: f32,
    mix: SmoothedParam,
    mix_target: f32,
    coeffs: [BiquadCoeffs; 3],
    state_l: [BiquadState; 3],
    state_r: [BiquadState; 3],
    breath_coeffs: BiquadCoeffs,
    breath_state: BiquadState,
    rng: Rng,
}

impl FormantProcessor {
    /// Builds a processor with the default parameter values.
    pub fn new() -> Self {
        let mut p = Self {
            sample_rate: 48_000.0,
            vowel: 0,
            morph: 0.0,
            shift: 0.0,
            resonance: 0.5,
            breath: 0.0,
            mix: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_target: 1.0,
            coeffs: [BiquadCoeffs::default(); 3],
            state_l: [BiquadState::default(); 3],
            state_r: [BiquadState::default(); 3],
            breath_coeffs: BiquadCoeffs::default(),
            breath_state: BiquadState::default(),
            rng: Rng::new(0x00C0_FFEE),
        };
        p.update_coeffs();
        p
    }

    fn formants(&self) -> [f32; 3] {
        let a = self.vowel.min(5);
        let b = (a + 1) % 6;
        let t = self.morph.clamp(0.0, 1.0);
        let mut out = [0.0f32; 3];
        for i in 0..3 {
            out[i] = VOWELS[a][i] * (1.0 - t) + VOWELS[b][i] * t;
        }
        out
    }

    fn update_coeffs(&mut self) {
        let q = 1.0 + self.resonance.clamp(0.0, 1.0) * 11.0;
        let shift = 2.0f32.powf(self.shift / 12.0);
        let f = self.formants();
        for k in 0..3 {
            let hz = (f[k] * shift).clamp(30.0, self.sample_rate * 0.45);
            self.coeffs[k] = BiquadCoeffs::peaking(self.sample_rate, hz, q, PEAK_GAINS[k]);
        }
        self.breath_coeffs = BiquadCoeffs::bandpass(self.sample_rate, 3_500.0, 0.7);
    }
}

impl Default for FormantProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for FormantProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 1.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.mix = SmoothedParam::new(self.mix_target, self.sample_rate, 15.0);
        self.update_coeffs();
        self.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            let mut wl = l;
            let mut wr = r;
            for k in 0..3 {
                wl = self.state_l[k].process(&self.coeffs[k], wl);
                wr = self.state_r[k].process(&self.coeffs[k], wr);
            }
            if self.breath > 0.0 {
                let nz = self
                    .breath_state
                    .process(&self.breath_coeffs, self.rng.next_f32());
                let add = nz * self.breath * 0.25;
                wl += add;
                wr += add;
            }
            let mix = self.mix.next();
            buffer.left[i] = l * (1.0 - mix) + wl * mix;
            buffer.right[i] = r * (1.0 - mix) + wr * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_VOWEL => {
                self.vowel = value.round().clamp(0.0, 5.0) as usize;
                self.update_coeffs();
            }
            P_MORPH => {
                self.morph = value.clamp(0.0, 1.0);
                self.update_coeffs();
            }
            P_SHIFT => {
                self.shift = value.clamp(-24.0, 24.0);
                self.update_coeffs();
            }
            P_RESONANCE => {
                self.resonance = value.clamp(0.0, 1.0);
                self.update_coeffs();
            }
            P_BREATH => self.breath = value.clamp(0.0, 1.0),
            P_MIX => {
                self.mix_target = value.clamp(0.0, 1.0);
                self.mix.set_target(self.mix_target);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_VOWEL => self.vowel as f32,
            P_MORPH => self.morph,
            P_SHIFT => self.shift,
            P_RESONANCE => self.resonance,
            P_BREATH => self.breath,
            P_MIX => self.mix_target,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for k in 0..3 {
            self.state_l[k].reset();
            self.state_r[k].reset();
        }
        self.breath_state.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{energy_at, finite, noise, probe_signal, run, sweep_params};

    fn render_vowel(v: f32) -> Vec<f32> {
        let mut p = FormantProcessor::new();
        p.prepare(48_000.0, 512);
        p.set_param(P_VOWEL, v);
        p.set_param(P_MIX, 1.0);
        let input = noise(16_384, 0x1234_5678);
        let out = run(&mut p, &input, 512);
        out[8_192..].to_vec()
    }

    #[test]
    fn vowel_shapes_differ() {
        let freqs = [350.0f32, 500.0, 800.0, 1_200.0, 1_700.0, 2_500.0];
        let feats: Vec<[f32; 6]> = (0..6)
            .map(|v| {
                let out = render_vowel(v as f32);
                freqs.map(|f| energy_at(&out, f))
            })
            .collect();
        for i in 0..feats.len() {
            for j in (i + 1)..feats.len() {
                let a = &feats[i];
                let b = &feats[j];
                let dist: f32 = a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs()).sum();
                let norm = a.iter().sum::<f32>().max(b.iter().sum::<f32>()) + 1.0e-9;
                assert!(
                    dist / norm > 0.05,
                    "vowels {i} and {j} are too similar: {}",
                    dist / norm
                );
            }
        }
        let a = &feats[0];
        let i = &feats[2];
        assert!(a[2] > i[2] * 1.15, "A should boost 800 Hz more than I");
        assert!(i[0] > a[0] * 1.15, "I should boost 350 Hz more than A");
    }

    #[test]
    fn nan_free_and_param_extremes() {
        let info = FormantPlugin::new().info().clone();
        let mut p = FormantProcessor::new();
        p.prepare(48_000.0, 512);
        let input = probe_signal(48_000);
        let out = run(&mut p, &input, 512);
        assert!(finite(&out), "non-finite sample in 48k block");
        sweep_params(&mut p, &info);
    }
}
