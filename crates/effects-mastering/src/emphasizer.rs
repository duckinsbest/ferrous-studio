//! `studio.ferrous.emphasizer` — dynamic presence and clarity enhancer.
//!
//! Three stacked actions share one detector:
//!
//! * a **high shelf** that lifts air above the focus frequency,
//! * a **mid bell** that lifts the focus band itself,
//! * a **harmonic exciter** that rectifies the focus band and adds the
//!   resulting upper harmonics back.
//!
//! The dynamics control scales both filters by how quiet the band is, so loud
//! material keeps its balance while quiet detail is pushed forward. The output
//! is soft-clipped and hard-clamped at 0 dBFS, so a full-scale input can never
//! leave the plugin above unity.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH,
};

use crate::util::{flush, octaves_to_q, param, sane, time_coeff, Biquad};

/// Stable parameter ids.
pub mod ids {
    /// Overall effect amount in percent.
    pub const AMOUNT: u32 = 0;
    /// Focus frequency in Hz.
    pub const FREQUENCY: u32 = 1;
    /// Bandwidth in octaves.
    pub const BANDWIDTH: u32 = 2;
    /// Dynamic (quiet-only) boost depth in percent.
    pub const DYNAMICS: u32 = 3;
    /// Harmonic excitation in percent.
    pub const HARMONICS: u32 = 4;
    /// Output trim in dB.
    pub const OUTPUT: u32 = 5;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.emphasizer";

/// Reference band level (-20 dBFS) above which the dynamic boost backs off.
const QUIET_REF: f32 = 0.1;

fn info() -> PluginInfo {
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Emphasizer"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("EQ"),
        description: String::from(
            "Dynamic presence enhancer: high shelf, focus bell and harmonic \
             exciter driven by band level, with a guaranteed 0 dBFS ceiling.",
        ),
        params: vec![
            param(
                ids::AMOUNT,
                "Amount",
                "%",
                0.0,
                100.0,
                50.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::FREQUENCY,
                "Frequency",
                "Hz",
                1_000.0,
                12_000.0,
                4_500.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::BANDWIDTH,
                "Bandwidth",
                "oct",
                0.2,
                3.0,
                1.0,
                PARAM_AUTOMATABLE,
                0,
            ),
            param(
                ids::DYNAMICS,
                "Dynamics",
                "%",
                0.0,
                100.0,
                50.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::HARMONICS,
                "Harmonics",
                "%",
                0.0,
                100.0,
                25.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::OUTPUT,
                "Output",
                "dB",
                -12.0,
                12.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            ),
        ],
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Registry-facing plugin handle.
pub struct EmphasizerPlugin {
    info: PluginInfo,
}

impl EmphasizerPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for EmphasizerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for EmphasizerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(EmphasizerProcessor::new())
    }
}

/// Live instance.
pub struct EmphasizerProcessor {
    sr: f32,
    amount: f32,
    freq: f32,
    bandwidth: f32,
    dynamics: f32,
    harmonics: f32,
    output_db: f32,
    shelf: [Biquad; 2],
    bell: [Biquad; 2],
    band: [Biquad; 2],
    harm_hp: [Biquad; 2],
    env: [f32; 2],
    env_c: f32,
    dirty: bool,
}

impl EmphasizerProcessor {
    /// Builds an instance with the descriptor defaults at 48 kHz.
    pub fn new() -> Self {
        let mut p = Self {
            sr: 48_000.0,
            amount: 0.5,
            freq: 4_500.0,
            bandwidth: 1.0,
            dynamics: 0.5,
            harmonics: 0.25,
            output_db: 0.0,
            shelf: [Biquad::identity(); 2],
            bell: [Biquad::identity(); 2],
            band: [Biquad::identity(); 2],
            harm_hp: [Biquad::identity(); 2],
            env: [0.0; 2],
            env_c: 0.01,
            dirty: true,
        };
        p.redesign();
        p
    }

    fn redesign(&mut self) {
        let sr = self.sr;
        let f = self.freq.clamp(200.0, sr * 0.45);
        let q = octaves_to_q(self.bandwidth);
        let shelf_gain = self.amount * 12.0;
        let bell_gain = self.amount * 6.0;
        let shelf_f = (f * 1.5).min(sr * 0.45);
        let hp_f = (f * 0.7).min(sr * 0.45);
        for ch in 0..2 {
            self.shelf[ch] = Biquad::highshelf(sr, shelf_f, shelf_gain, 0.707);
            self.bell[ch] = Biquad::peaking(sr, f, q, bell_gain);
            self.band[ch] = Biquad::bandpass(sr, f, q);
            self.harm_hp[ch] = Biquad::highpass(sr, hp_f, 0.707);
        }
        self.env_c = time_coeff(50.0, sr);
        self.dirty = false;
    }
}

impl Default for EmphasizerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for EmphasizerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sane(sample_rate, 8_000.0, 384_000.0);
        self.dirty = true;
        self.env = [0.0; 2];
        self.redesign();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        if self.dirty {
            self.redesign();
        }
        let n = buffer.frames();
        let out_gain = crate::util::db_to_lin(self.output_db);
        let harm_amt = self.harmonics;

        for i in 0..n {
            let in_l = flush(buffer.left[i]);
            let in_r = flush(buffer.right[i]);
            let input = [in_l, in_r];
            let mut out = [0.0f32; 2];

            for ch in 0..2 {
                let x = input[ch];
                let band = self.band[ch].process(x);
                let a = band.abs();
                if a > self.env[ch] {
                    self.env[ch] = a;
                } else {
                    self.env[ch] += (a - self.env[ch]) * self.env_c;
                }
                let quiet = (1.0 - (self.env[ch] / QUIET_REF).min(1.0)).clamp(0.0, 1.0);
                let dyn_gain = 1.0 - self.dynamics * (1.0 - quiet) * 0.85;

                let s = self.shelf[ch].process(x);
                let b = self.bell[ch].process(x);
                let mut y = x + (s - x) * dyn_gain + (b - x) * dyn_gain;

                if harm_amt > 0.0 {
                    let driven = (band * 2.5).tanh();
                    let h = self.harm_hp[ch].process(driven);
                    y += h * harm_amt * self.amount * 0.6;
                }

                out[ch] = y * out_gain;
            }

            buffer.left[i] = flush(out[0].tanh().clamp(-1.0, 1.0));
            buffer.right[i] = flush(out[1].tanh().clamp(-1.0, 1.0));
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            ids::AMOUNT => self.amount = sane(value, 0.0, 100.0) * 0.01,
            ids::FREQUENCY => self.freq = sane(value, 1_000.0, 12_000.0),
            ids::BANDWIDTH => self.bandwidth = sane(value, 0.2, 3.0),
            ids::DYNAMICS => self.dynamics = sane(value, 0.0, 100.0) * 0.01,
            ids::HARMONICS => self.harmonics = sane(value, 0.0, 100.0) * 0.01,
            ids::OUTPUT => self.output_db = sane(value, -12.0, 12.0),
            _ => {}
        }
        self.dirty = true;
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::AMOUNT => self.amount * 100.0,
            ids::FREQUENCY => self.freq,
            ids::BANDWIDTH => self.bandwidth,
            ids::DYNAMICS => self.dynamics * 100.0,
            ids::HARMONICS => self.harmonics * 100.0,
            ids::OUTPUT => self.output_db,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            self.shelf[ch].reset();
            self.bell[ch].reset();
            self.band[ch].reset();
            self.harm_hp[ch].reset();
        }
        self.env = [0.0; 2];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use crate::util::lin_to_db;

    fn prepared() -> Box<dyn Processor> {
        let p = EmphasizerPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 1024);
        proc
    }

    #[test]
    fn full_scale_input_never_clips() {
        let mut proc = prepared();
        proc.set_param(ids::AMOUNT, 100.0);
        proc.set_param(ids::HARMONICS, 100.0);
        proc.set_param(ids::OUTPUT, 12.0);
        let sq = square(48_000, 48_000.0, 220.0, 1.0);
        let (ol, or) = run_stereo(proc.as_mut(), &sq, &sq, 512, 48_000.0);
        assert!(peak(&ol) <= 1.0 + 1e-6, "peak {}", peak(&ol));
        assert!(peak(&or) <= 1.0 + 1e-6);
        assert!(all_finite(&ol) && all_finite(&or));
    }

    #[test]
    fn boosts_presence_band() {
        let mut proc = prepared();
        proc.set_param(ids::AMOUNT, 100.0);
        proc.set_param(ids::DYNAMICS, 0.0);
        proc.set_param(ids::FREQUENCY, 4_500.0);
        let sig = sine(48_000, 48_000.0, 4_500.0, 0.1);
        let (out, _) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        let gain = lin_to_db(rms(&out[24_000..])) - lin_to_db(rms(&sig[24_000..]));
        assert!(gain > 2.0, "gain {gain}");
    }

    #[test]
    fn no_nan_over_48k_samples() {
        let mut proc = prepared();
        proc.set_param(ids::HARMONICS, 100.0);
        let l = noise(48_000, 3);
        let r = noise(48_000, 11);
        let (ol, or) = run_stereo(proc.as_mut(), &l, &r, 256, 48_000.0);
        assert!(all_finite(&ol) && all_finite(&or));
    }

    #[test]
    fn params_at_extremes_are_safe() {
        let plugin = EmphasizerPlugin::new();
        let info = plugin.info().clone();
        let mut proc = prepared();
        sweep_params(proc.as_mut(), &info, 48_000.0);
    }
}
