//! `studio.ferrous.equo` — 16-band morphing graphic EQ.
//!
//! EQUO holds two complete sixteen-band curves and crossfades between them with
//! a single morph control. The crossfade happens on the band gains, not on the
//! audio, so there is no phase cancellation between the two curves: the result
//! is exactly one cascade of sixteen peaking sections whose gains are
//! interpolated.
//!
//! ```text
//! A[16] ─┐
//!        ├─ lerp(morph) ─► 16 peaking sections ─► M/S ─► out
//! B[16] ─┘
//! ```

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH,
};

use crate::util::{flush, param, sane, Biquad};

/// Number of bands per curve.
pub const BANDS: usize = 16;

/// Centre frequencies of the sixteen bands, in Hz.
pub const FREQUENCIES: [f32; BANDS] = [
    25.0, 39.0, 61.0, 95.0, 149.0, 232.0, 363.0, 567.0, 886.0, 1_383.0, 2_161.0, 3_375.0, 5_272.0,
    8_233.0, 12_859.0, 20_000.0,
];

/// Peaking-section Q used for every band (about one octave wide).
pub const BAND_Q: f32 = 1.4;

/// Stable parameter ids.
pub mod ids {
    /// First band of curve A; bands occupy `BAND_A .. BAND_A + 16`.
    pub const BAND_A: u32 = 0;
    /// First band of curve B; bands occupy `BAND_B .. BAND_B + 16`.
    pub const BAND_B: u32 = 16;
    /// A/B morph position, `0.0` = A, `1.0` = B.
    pub const MORPH: u32 = 32;
    /// Output trim in dB.
    pub const OUTPUT: u32 = 33;
    /// Side-channel processing depth in percent.
    pub const MID_SIDE: u32 = 34;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.equo";

fn info() -> PluginInfo {
    let mut params = Vec::with_capacity(35);
    for i in 0..BANDS {
        params.push(param(
            ids::BAND_A + i as u32,
            &format!("Band A {}", i + 1),
            "dB",
            -18.0,
            18.0,
            0.0,
            PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            0,
        ));
    }
    for i in 0..BANDS {
        params.push(param(
            ids::BAND_B + i as u32,
            &format!("Band B {}", i + 1),
            "dB",
            -18.0,
            18.0,
            0.0,
            PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            0,
        ));
    }
    params.push(param(
        ids::MORPH,
        "Morph",
        "",
        0.0,
        1.0,
        0.0,
        PARAM_AUTOMATABLE | PARAM_SMOOTH,
        0,
    ));
    params.push(param(
        ids::OUTPUT,
        "Output",
        "dB",
        -24.0,
        24.0,
        0.0,
        PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
        0,
    ));
    params.push(param(
        ids::MID_SIDE,
        "Mid/Side",
        "%",
        0.0,
        100.0,
        100.0,
        PARAM_AUTOMATABLE | PARAM_SMOOTH,
        0,
    ));

    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("EQUO"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("EQ"),
        description: String::from(
            "Sixteen-band graphic EQ with two complete curves and an A/B morph \
             slider that interpolates band gains without phase cancellation.",
        ),
        params,
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Registry-facing plugin handle.
pub struct EquoPlugin {
    info: PluginInfo,
}

impl EquoPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for EquoPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for EquoPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(EquoProcessor::new())
    }
}

/// Live instance of the morphing EQ.
pub struct EquoProcessor {
    sr: f32,
    gains_a: [f32; BANDS],
    gains_b: [f32; BANDS],
    morph: f32,
    output_db: f32,
    mid_side: f32,
    filters: [[Biquad; BANDS]; 2],
    dirty: bool,
}

impl EquoProcessor {
    /// Builds an instance with flat curves at 48 kHz.
    pub fn new() -> Self {
        let mut p = Self {
            sr: 48_000.0,
            gains_a: [0.0; BANDS],
            gains_b: [0.0; BANDS],
            morph: 0.0,
            output_db: 0.0,
            mid_side: 1.0,
            filters: [[Biquad::identity(); BANDS]; 2],
            dirty: true,
        };
        p.redesign();
        p
    }

    /// Interpolated gain of band `i`, in dB.
    pub fn band_gain(&self, i: usize) -> f32 {
        if i >= BANDS {
            return 0.0;
        }
        self.gains_a[i] + (self.gains_b[i] - self.gains_a[i]) * self.morph
    }

    /// Sets a band of curve A.
    pub fn set_band_a(&mut self, i: usize, db: f32) {
        if i < BANDS {
            self.gains_a[i] = sane(db, -18.0, 18.0);
            self.dirty = true;
        }
    }

    /// Sets a band of curve B.
    pub fn set_band_b(&mut self, i: usize, db: f32) {
        if i < BANDS {
            self.gains_b[i] = sane(db, -18.0, 18.0);
            self.dirty = true;
        }
    }

    /// Analytic magnitude response of the current curve, in dB.
    ///
    /// Includes the output trim so it matches what the plugin actually does.
    pub fn response_db(&self, hz: f32, sample_rate: f32) -> f32 {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            self.sr
        };
        let mut db = self.output_db;
        for i in 0..BANDS {
            let f = FREQUENCIES[i].min(sr * 0.45);
            let section = Biquad::peaking(sr, f, BAND_Q, self.band_gain(i));
            db += 20.0 * section.magnitude(hz, sr).max(1e-12).log10();
        }
        db
    }

    fn redesign(&mut self) {
        let sr = self.sr;
        for i in 0..BANDS {
            let f = FREQUENCIES[i].min(sr * 0.45);
            let section = Biquad::peaking(sr, f, BAND_Q, self.band_gain(i));
            self.filters[0][i] = section;
            self.filters[1][i] = section;
        }
        self.dirty = false;
    }
}

impl Default for EquoProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for EquoProcessor {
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
        let out_gain = crate::util::db_to_lin(self.output_db);
        let ms = self.mid_side.clamp(0.0, 1.0);

        for i in 0..n {
            let l = flush(buffer.left[i]);
            let r = flush(buffer.right[i]);
            let m = (l + r) * 0.5;
            let s = (l - r) * 0.5;

            let mut me = m;
            for f in self.filters[0].iter_mut() {
                me = f.process(me);
            }
            let mut se = s;
            for f in self.filters[1].iter_mut() {
                se = f.process(se);
            }
            let s_out = s + (se - s) * ms;

            let o_l = (me + s_out) * out_gain;
            let o_r = (me - s_out) * out_gain;
            buffer.left[i] = flush(o_l);
            buffer.right[i] = flush(o_r);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id >= ids::BAND_A && id < ids::BAND_A + BANDS as u32 {
            self.gains_a[(id - ids::BAND_A) as usize] = sane(value, -18.0, 18.0);
            self.dirty = true;
        } else if id >= ids::BAND_B && id < ids::BAND_B + BANDS as u32 {
            self.gains_b[(id - ids::BAND_B) as usize] = sane(value, -18.0, 18.0);
            self.dirty = true;
        } else {
            match id {
                ids::MORPH => {
                    self.morph = sane(value, 0.0, 1.0);
                    self.dirty = true;
                }
                ids::OUTPUT => self.output_db = sane(value, -24.0, 24.0),
                ids::MID_SIDE => self.mid_side = sane(value, 0.0, 100.0) * 0.01,
                _ => {}
            }
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if id >= ids::BAND_A && id < ids::BAND_A + BANDS as u32 {
            self.gains_a[(id - ids::BAND_A) as usize]
        } else if id >= ids::BAND_B && id < ids::BAND_B + BANDS as u32 {
            self.gains_b[(id - ids::BAND_B) as usize]
        } else {
            match id {
                ids::MORPH => self.morph,
                ids::OUTPUT => self.output_db,
                ids::MID_SIDE => self.mid_side * 100.0,
                _ => 0.0,
            }
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            for f in self.filters[ch].iter_mut() {
                f.reset();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use crate::util::lin_to_db;

    fn prepared() -> EquoProcessor {
        let mut p = EquoProcessor::new();
        p.prepare(48_000.0, 1024);
        p
    }

    #[test]
    fn morph_blends_the_two_curves() {
        let mut p = prepared();
        p.set_band_a(5, 18.0);
        p.set_band_b(5, -18.0);
        let f = FREQUENCIES[5];

        p.set_param(ids::MORPH, 0.0);
        let a = p.response_db(f, 48_000.0);
        p.set_param(ids::MORPH, 1.0);
        let b = p.response_db(f, 48_000.0);
        p.set_param(ids::MORPH, 0.5);
        let mid = p.response_db(f, 48_000.0);

        assert!((a - 18.0).abs() < 1.5, "A response {a}");
        assert!((b + 18.0).abs() < 1.5, "B response {b}");
        assert!(mid.abs() < 1.0, "midpoint {mid}");
        assert!((mid - (a + b) * 0.5).abs() < 0.5);
    }

    #[test]
    fn morph_zero_matches_curve_a_processing() {
        let mut p = prepared();
        p.set_band_a(2, 12.0);
        p.set_band_b(2, -12.0);
        p.set_param(ids::MORPH, 0.0);
        let sig = sine(24_000, 48_000.0, FREQUENCIES[2], 0.1);
        let (out, _) = run_stereo(&mut p, &sig, &sig, 512, 48_000.0);
        let gain = lin_to_db(rms(&out[12_000..])) - lin_to_db(rms(&sig[12_000..]));
        assert!((gain - 12.0).abs() < 1.5, "gain {gain}");
    }

    #[test]
    fn flat_curve_is_unity() {
        let p = prepared();
        for f in [50.0, 200.0, 1_000.0, 5_000.0, 15_000.0] {
            let db = p.response_db(f, 48_000.0);
            assert!(db.abs() < 0.01, "flat at {f} Hz is {db} dB");
        }
    }

    #[test]
    fn no_nan_over_48k_samples() {
        let mut p = prepared();
        p.set_param(ids::BAND_A + 4, 18.0);
        p.set_param(ids::BAND_B + 9, -18.0);
        p.set_param(ids::MORPH, 0.5);
        let l = noise(48_000, 5);
        let r = noise(48_000, 13);
        let (ol, or) = run_stereo(&mut p, &l, &r, 256, 48_000.0);
        assert!(all_finite(&ol) && all_finite(&or));
    }

    #[test]
    fn params_at_extremes_are_safe() {
        let plugin = EquoPlugin::new();
        let info = plugin.info().clone();
        let mut p = prepared();
        sweep_params(&mut p, &info, 48_000.0);
    }
}
