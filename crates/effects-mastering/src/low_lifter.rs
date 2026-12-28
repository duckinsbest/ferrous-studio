//! `studio.ferrous.low_lifter` — clipping-safe sub-bass enhancer.
//!
//! Low Lifter splits the signal at a crossover, saturates only the low band
//! with a band-limited harmonic generator, and folds the result back with
//! automatic gain compensation. A final clamp guarantees the output can never
//! leave the plugin above 0 dBFS, even with a full-scale sine sitting exactly on
//! the crossover.
//!
//! ```text
//! in ─┬─ LP ─► mono-below ─► ×drive ─► tanh ─► HP ─► harmonics ─┐
//!     ├─ LP ─► ×amount ──────────────────────────────────────────┤
//!     └─ (in − LP) ──────────────────────────────────────────────┴─► clamp
//! ```

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH,
};

use crate::util::{db_to_lin, flush, param, sane, Biquad};

/// Stable parameter ids.
pub mod ids {
    /// Crossover between the low and high bands, in Hz.
    pub const FREQUENCY: u32 = 0;
    /// Low-band lift in percent.
    pub const AMOUNT: u32 = 1;
    /// Harmonic generator depth in percent.
    pub const HARMONICS: u32 = 2;
    /// Saturation drive in dB.
    pub const DRIVE: u32 = 3;
    /// Output trim in dB.
    pub const OUTPUT: u32 = 4;
    /// Frequency below which the low band is collapsed to mono.
    pub const MONO_BELOW: u32 = 5;
    /// Dry/wet mix in percent.
    pub const MIX: u32 = 6;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.low_lifter";

fn info() -> PluginInfo {
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Low Lifter"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("EQ"),
        description: String::from(
            "Sub-bass enhancer that extracts the low band, saturates it with a \
             band-limited harmonic generator and mixes it back with automatic \
             gain compensation and a hard 0 dBFS ceiling.",
        ),
        params: vec![
            param(
                ids::FREQUENCY,
                "Frequency",
                "Hz",
                30.0,
                200.0,
                80.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::AMOUNT,
                "Amount",
                "%",
                0.0,
                100.0,
                60.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::HARMONICS,
                "Harmonics",
                "%",
                0.0,
                100.0,
                40.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::DRIVE,
                "Drive",
                "dB",
                0.0,
                24.0,
                6.0,
                PARAM_AUTOMATABLE,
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
            param(
                ids::MONO_BELOW,
                "Mono Below",
                "Hz",
                0.0,
                200.0,
                120.0,
                PARAM_AUTOMATABLE | PARAM_LOG,
                0,
            ),
            param(
                ids::MIX,
                "Mix",
                "%",
                0.0,
                100.0,
                100.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
        ],
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Registry-facing plugin handle.
pub struct LowLifterPlugin {
    info: PluginInfo,
}

impl LowLifterPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for LowLifterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for LowLifterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(LowLifterProcessor::new())
    }
}

/// Live instance.
pub struct LowLifterProcessor {
    sr: f32,
    frequency: f32,
    amount: f32,
    harmonics: f32,
    drive_db: f32,
    output_db: f32,
    mono_below: f32,
    mix: f32,
    lp1: [Biquad; 2],
    lp2: [Biquad; 2],
    hp1: [Biquad; 2],
    hp2: [Biquad; 2],
    side_hp: [Biquad; 2],
    harm_hp: [Biquad; 2],
    dirty: bool,
}

impl LowLifterProcessor {
    /// Builds an instance with the descriptor defaults at 48 kHz.
    pub fn new() -> Self {
        let mut p = Self {
            sr: 48_000.0,
            frequency: 80.0,
            amount: 0.6,
            harmonics: 0.4,
            drive_db: 6.0,
            output_db: 0.0,
            mono_below: 120.0,
            mix: 1.0,
            lp1: [Biquad::identity(); 2],
            lp2: [Biquad::identity(); 2],
            hp1: [Biquad::identity(); 2],
            hp2: [Biquad::identity(); 2],
            side_hp: [Biquad::identity(); 2],
            harm_hp: [Biquad::identity(); 2],
            dirty: true,
        };
        p.redesign();
        p
    }

    fn redesign(&mut self) {
        let sr = self.sr;
        let f = self.frequency.clamp(20.0, sr * 0.45);
        let mono_f = self.mono_below.clamp(10.0, sr * 0.45);
        for ch in 0..2 {
            self.lp1[ch] = Biquad::lowpass(sr, f, 0.707);
            self.lp2[ch] = Biquad::lowpass(sr, f, 0.707);
            self.hp1[ch] = Biquad::highpass(sr, f, 0.707);
            self.hp2[ch] = Biquad::highpass(sr, f, 0.707);
            self.side_hp[ch] = Biquad::highpass(sr, mono_f, 0.707);
            self.harm_hp[ch] = Biquad::highpass(sr, f, 0.707);
        }
        self.dirty = false;
    }
}

impl Default for LowLifterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for LowLifterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sane(sample_rate, 8_000.0, 384_000.0);
        self.dirty = true;
        self.redesign();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        if self.dirty {
            self.redesign();
        }
        let n = buffer.frames();
        let drive = db_to_lin(self.drive_db);
        let out_gain = db_to_lin(self.output_db);
        let amount = self.amount;
        let harm_amt = self.harmonics;
        let mix = self.mix;
        let comp = 1.0 / (1.0 + amount * 0.15 + harm_amt * amount * 0.1);

        for i in 0..n {
            let in_l = flush(buffer.left[i]);
            let in_r = flush(buffer.right[i]);

            let low_l = self.lp2[0].process(self.lp1[0].process(in_l));
            let low_r = self.lp2[1].process(self.lp1[1].process(in_r));
            let high_l = self.hp2[0].process(self.hp1[0].process(in_l));
            let high_r = self.hp2[1].process(self.hp1[1].process(in_r));

            let mono = (low_l + low_r) * 0.5;
            let side = (low_l - low_r) * 0.5;
            let side_hp_l = self.side_hp[0].process(side);
            let side_hp_r = self.side_hp[1].process(side);
            let low_m_l = mono + side_hp_l;
            let low_m_r = mono - side_hp_r;

            let harm_l = if harm_amt > 0.0 {
                let driven = (low_m_l * drive).tanh();
                self.harm_hp[0].process(driven) * harm_amt * amount * 0.8
            } else {
                0.0
            };
            let harm_r = if harm_amt > 0.0 {
                let driven = (low_m_r * drive).tanh();
                self.harm_hp[1].process(driven) * harm_amt * amount * 0.8
            } else {
                0.0
            };

            let wet_l = (high_l + low_m_l * (1.0 + amount * 0.6) + harm_l) * comp;
            let wet_r = (high_r + low_m_r * (1.0 + amount * 0.6) + harm_r) * comp;

            let o_l = (in_l + (wet_l - in_l) * mix) * out_gain;
            let o_r = (in_r + (wet_r - in_r) * mix) * out_gain;

            buffer.left[i] = flush(o_l.clamp(-1.0, 1.0));
            buffer.right[i] = flush(o_r.clamp(-1.0, 1.0));
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            ids::FREQUENCY => self.frequency = sane(value, 30.0, 200.0),
            ids::AMOUNT => self.amount = sane(value, 0.0, 100.0) * 0.01,
            ids::HARMONICS => self.harmonics = sane(value, 0.0, 100.0) * 0.01,
            ids::DRIVE => self.drive_db = sane(value, 0.0, 24.0),
            ids::OUTPUT => self.output_db = sane(value, -12.0, 12.0),
            ids::MONO_BELOW => self.mono_below = sane(value, 0.0, 200.0),
            ids::MIX => self.mix = sane(value, 0.0, 100.0) * 0.01,
            _ => {}
        }
        self.dirty = true;
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::FREQUENCY => self.frequency,
            ids::AMOUNT => self.amount * 100.0,
            ids::HARMONICS => self.harmonics * 100.0,
            ids::DRIVE => self.drive_db,
            ids::OUTPUT => self.output_db,
            ids::MONO_BELOW => self.mono_below,
            ids::MIX => self.mix * 100.0,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            self.lp1[ch].reset();
            self.lp2[ch].reset();
            self.hp1[ch].reset();
            self.hp2[ch].reset();
            self.side_hp[ch].reset();
            self.harm_hp[ch].reset();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    fn prepared() -> Box<dyn Processor> {
        let p = LowLifterPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 1024);
        proc
    }

    #[test]
    fn full_scale_sine_never_exceeds_unity() {
        let mut proc = prepared();
        let sig = sine(48_000, 48_000.0, 60.0, 1.0);
        let (ol, or) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        assert!(peak(&ol) <= 1.0 + 1e-6, "peak {}", peak(&ol));
        assert!(peak(&or) <= 1.0 + 1e-6);
        assert!(all_finite(&ol) && all_finite(&or));
    }

    #[test]
    fn low_band_energy_is_raised() {
        let mut proc = prepared();
        let sig = sine(48_000, 48_000.0, 60.0, 0.5);
        let (out, _) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        let in_rms = rms(&sig[24_000..]);
        let out_rms = rms(&out[24_000..]);
        assert!(out_rms > in_rms, "in {in_rms} out {out_rms}");
        assert!(peak(&out) <= 1.0 + 1e-6);
    }

    #[test]
    fn no_nan_over_48k_samples() {
        let mut proc = prepared();
        proc.set_param(ids::HARMONICS, 100.0);
        proc.set_param(ids::DRIVE, 24.0);
        let l = noise(48_000, 17);
        let r = noise(48_000, 23);
        let (ol, or) = run_stereo(proc.as_mut(), &l, &r, 256, 48_000.0);
        assert!(all_finite(&ol) && all_finite(&or));
    }

    #[test]
    fn params_at_extremes_are_safe() {
        let plugin = LowLifterPlugin::new();
        let info = plugin.info().clone();
        let mut proc = prepared();
        sweep_params(proc.as_mut(), &info, 48_000.0);
    }
}
