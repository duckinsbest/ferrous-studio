//! `studio.ferrous.waveshaper` — user-editable transfer curve.
//!
//! The curve is 64 control points spanning `-1..1`, linearly interpolated and
//! applied 4x oversampled. Eight bipolar "shape" macros deform the curve around
//! whatever the user drew, so a hand-drawn shape can be pushed toward even
//! harmonics, odd harmonics, asymmetry, bias, compression, expansion,
//! quantisation or smoothing without redrawing it.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH,
};

use crate::oversample::{Os4, OS4_LATENCY};
use crate::util::{clamp_out, db_to_gain, DryDelay};

/// Number of control points on the transfer curve.
pub const CURVE_POINTS: usize = 64;

/// Parameter id of the first shape macro.
pub const SHAPE_FIRST_ID: u32 = 3;

/// Number of shape macros.
pub const SHAPE_COUNT: usize = 8;

/// Names of the eight shape macros, in parameter order.
pub const SHAPE_NAMES: [&str; SHAPE_COUNT] = [
    "Even",
    "Odd",
    "Asymmetry",
    "Bias",
    "Compress",
    "Expand",
    "Quantise",
    "Smooth",
];

/// The identity curve: a straight line from -1 to 1.
pub fn identity_curve() -> [f32; CURVE_POINTS] {
    let mut c = [0.0f32; CURVE_POINTS];
    for (i, slot) in c.iter_mut().enumerate() {
        *slot = -1.0 + 2.0 * i as f32 / (CURVE_POINTS - 1) as f32;
    }
    c
}

/// Evaluates a curve with linear interpolation, clamping outside `-1..1`.
#[inline]
pub fn eval_curve(curve: &[f32; CURVE_POINTS], x: f32) -> f32 {
    let t = (x + 1.0) * 0.5 * (CURVE_POINTS - 1) as f32;
    if t <= 0.0 {
        return curve[0];
    }
    let last = (CURVE_POINTS - 1) as f32;
    if t >= last {
        return curve[CURVE_POINTS - 1];
    }
    let i = t as usize;
    let f = t - i as f32;
    curve[i] * (1.0 - f) + curve[i + 1] * f
}

/// Applies the eight shape macros to a base curve, writing into `out`.
///
/// Every macro is a no-op at exactly zero, so an identity base curve with all
/// macros at rest reproduces the input sample for sample.
pub fn deform(
    base: &[f32; CURVE_POINTS],
    out: &mut [f32; CURVE_POINTS],
    shapes: &[f32; SHAPE_COUNT],
) {
    let even = shapes[0];
    let odd = shapes[1];
    let asym = shapes[2];
    let bias = shapes[3];
    let comp = shapes[4];
    let expand = shapes[5];
    let quant = shapes[6];
    let smooth = shapes[7];

    let exponent = (1.0 + comp * 0.9) * (1.0 - expand * 0.5);
    let use_exp = (exponent - 1.0).abs() > 1e-6;
    let q_amount = quant.abs();
    let q_levels = 64.0 / (1.0 + 15.0 * q_amount);
    let sm_amount = smooth.abs();

    for i in 0..CURVE_POINTS {
        let x = -1.0 + 2.0 * i as f32 / (CURVE_POINTS - 1) as f32;
        let xs = (x + bias * 0.3).clamp(-1.0, 1.0);
        let mut y = eval_curve(base, xs);

        if even != 0.0 {
            y += even * (x.abs() - 0.5);
        }
        if odd != 0.0 {
            y += odd * x * x * x;
        }
        if asym != 0.0 {
            y *= if x >= 0.0 {
                1.0 + asym * 0.5
            } else {
                1.0 - asym * 0.5
            };
        }
        if use_exp {
            let a = y.abs().powf(exponent.clamp(0.2, 5.0));
            y = if y < 0.0 { -a } else { a };
        }
        if q_amount > 1e-4 {
            let q = (y * q_levels).round() / q_levels;
            y += (q - y) * q_amount;
        }
        out[i] = y;
    }

    if sm_amount > 1e-4 {
        let mut tmp = *out;
        for i in 1..(CURVE_POINTS - 1) {
            tmp[i] = out[i - 1] * 0.25 + out[i] * 0.5 + out[i + 1] * 0.25;
        }
        for i in 0..CURVE_POINTS {
            out[i] += (tmp[i] - out[i]) * sm_amount;
        }
    }

    for v in out.iter_mut() {
        *v = if v.is_finite() {
            v.clamp(-2.0, 2.0)
        } else {
            0.0
        };
    }
}

/// Plugin descriptor for the wave shaper.
pub struct WaveShaper {
    info: PluginInfo,
}

impl WaveShaper {
    /// Builds the descriptor with its full parameter table.
    pub fn new() -> Self {
        let mut params = vec![
            ParamInfo {
                id: 0,
                name: String::from("Drive"),
                unit: String::from("dB"),
                min: 0.0,
                max: 48.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
            ParamInfo {
                id: 1,
                name: String::from("Output"),
                unit: String::from("dB"),
                min: -24.0,
                max: 24.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                steps: 0,
            },
            ParamInfo {
                id: 2,
                name: String::from("Mix"),
                unit: String::from("%"),
                min: 0.0,
                max: 1.0,
                default: 1.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
        ];
        for (i, name) in SHAPE_NAMES.iter().enumerate() {
            params.push(ParamInfo {
                id: SHAPE_FIRST_ID + i as u32,
                name: String::from(*name),
                unit: String::from("%"),
                min: -1.0,
                max: 1.0,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                steps: 0,
            });
        }
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.waveshaper"),
                name: String::from("WaveShaper"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Distortion"),
                description: String::from(
                    "64-point editable transfer curve with eight shape macros, 4x oversampled.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Default for WaveShaper {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for WaveShaper {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(WaveShaperProcessor::new())
    }
}

/// One live wave shaper instance.
pub struct WaveShaperProcessor {
    drive_db: f32,
    out_db: f32,
    mix: f32,
    shapes: [f32; SHAPE_COUNT],

    drive_s: SmoothedParam,
    out_s: SmoothedParam,
    mix_s: SmoothedParam,

    base: [f32; CURVE_POINTS],
    eff: [f32; CURVE_POINTS],
    dirty: bool,

    os: Os4,
    dry: [DryDelay; 2],
    sr: f32,
}

impl WaveShaperProcessor {
    /// Builds a processor holding the identity curve.
    pub fn new() -> Self {
        let base = identity_curve();
        Self {
            drive_db: 0.0,
            out_db: 0.0,
            mix: 1.0,
            shapes: [0.0; SHAPE_COUNT],
            drive_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            out_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            mix_s: SmoothedParam::new(1.0, 48_000.0, 15.0),
            base,
            eff: base,
            dirty: false,
            os: Os4::new(),
            dry: [DryDelay::new(), DryDelay::new()],
            sr: 48_000.0,
        }
    }

    /// Replaces the user curve. Values outside `-2..2` are clamped.
    pub fn set_curve(&mut self, curve: &[f32; CURVE_POINTS]) {
        self.base = *curve;
        for v in self.base.iter_mut() {
            *v = if v.is_finite() {
                v.clamp(-2.0, 2.0)
            } else {
                0.0
            };
        }
        self.dirty = true;
    }

    /// The user curve as currently stored.
    pub fn curve(&self) -> &[f32; CURVE_POINTS] {
        &self.base
    }

    /// The curve actually applied, after the shape macros.
    pub fn effective_curve(&self) -> &[f32; CURVE_POINTS] {
        &self.eff
    }

    fn rebuild(&mut self) {
        deform(&self.base, &mut self.eff, &self.shapes);
        self.dirty = false;
    }
}

impl Default for WaveShaperProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for WaveShaperProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(1.0);
        self.drive_s = SmoothedParam::new(db_to_gain(self.drive_db), self.sr, 15.0);
        self.out_s = SmoothedParam::new(db_to_gain(self.out_db), self.sr, 15.0);
        self.mix_s = SmoothedParam::new(self.mix.clamp(0.0, 1.0), self.sr, 15.0);
        self.rebuild();
        self.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        if self.dirty {
            self.rebuild();
        }
        let frames = buffer.frames();
        let curve = self.eff;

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
                    shaped[k] = eval_curve(&curve, up[k] * g);
                }
                let w = self.os.down(ch, shaped) * out_g;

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
            1 => {
                self.out_db = value;
                self.out_s.set_target(db_to_gain(value));
            }
            2 => {
                self.mix = value;
                self.mix_s.set_target(value.clamp(0.0, 1.0));
            }
            _ => {
                let idx = id.wrapping_sub(SHAPE_FIRST_ID) as usize;
                if idx < SHAPE_COUNT {
                    self.shapes[idx] = value.clamp(-1.0, 1.0);
                    self.dirty = true;
                }
            }
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.drive_db,
            1 => self.out_db,
            2 => self.mix,
            _ => {
                let idx = id.wrapping_sub(SHAPE_FIRST_ID) as usize;
                if idx < SHAPE_COUNT {
                    self.shapes[idx]
                } else {
                    0.0
                }
            }
        }
    }

    fn reset(&mut self) {
        self.os.reset();
        for c in 0..2 {
            self.dry[c].reset();
        }
    }

    fn latency_samples(&self) -> usize {
        OS4_LATENCY
    }

    fn save_state(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(CURVE_POINTS * 4 + 4 * 4 + SHAPE_COUNT * 4);
        for v in self.base.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in [self.drive_db, self.out_db, self.mix] {
            out.extend_from_slice(&v.to_le_bytes());
        }
        for v in self.shapes.iter() {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn load_state(&mut self, data: &[u8]) {
        let need = CURVE_POINTS * 4 + 3 * 4 + SHAPE_COUNT * 4;
        if data.len() < need {
            return;
        }
        let mut off = 0usize;
        for i in 0..CURVE_POINTS {
            let mut b = [0u8; 4];
            b.copy_from_slice(&data[off..off + 4]);
            self.base[i] = f32::from_le_bytes(b).clamp(-2.0, 2.0);
            off += 4;
        }
        for slot in [&mut self.drive_db, &mut self.out_db, &mut self.mix] {
            let mut b = [0u8; 4];
            b.copy_from_slice(&data[off..off + 4]);
            *slot = f32::from_le_bytes(b);
            off += 4;
        }
        for i in 0..SHAPE_COUNT {
            let mut b = [0u8; 4];
            b.copy_from_slice(&data[off..off + 4]);
            self.shapes[i] = f32::from_le_bytes(b).clamp(-1.0, 1.0);
            off += 4;
        }
        self.dirty = true;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;

    #[test]
    fn registers() {
        let p = WaveShaper::new();
        assert_eq!(p.info().id, "studio.ferrous.waveshaper");
        assert_eq!(p.info().params.len(), 3 + SHAPE_COUNT);
        assert_eq!(p.info().category, "Distortion");
        for i in 0..SHAPE_COUNT {
            assert_eq!(
                p.info().param(SHAPE_FIRST_ID + i as u32).unwrap().name,
                SHAPE_NAMES[i]
            );
        }
    }

    #[test]
    fn identity_curve_is_a_passthrough() {
        let p = WaveShaper::new();
        let mut proc = p.create();
        proc.set_param(0, 0.0);
        proc.set_param(1, 0.0);
        proc.set_param(2, 1.0);
        let sig = run_sine(&mut *proc, 1_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        assert!((f1 - 0.25).abs() < 1e-4, "identity changed level: {f1}");
        for hz in [2_000.0f32, 3_000.0, 5_000.0, 7_000.0] {
            let h = bin_mag(tail, hz, SR);
            assert!(h < 1e-4, "identity produced energy at {hz}: {h}");
        }
    }

    #[test]
    fn identity_curve_is_exact_pointwise() {
        let c = identity_curve();
        for i in 0..CURVE_POINTS {
            let x = -1.0 + 2.0 * i as f32 / (CURVE_POINTS - 1) as f32;
            assert!((eval_curve(&c, x) - x).abs() < 1e-6, "at {x}");
        }
        assert!((eval_curve(&c, 0.25) - 0.25).abs() < 1e-6);
        assert!((eval_curve(&c, -0.75) + 0.75).abs() < 1e-6);
    }

    #[test]
    fn deform_is_identity_when_macros_rest() {
        let base = identity_curve();
        let mut out = [0.0f32; CURVE_POINTS];
        deform(&base, &mut out, &[0.0; SHAPE_COUNT]);
        for i in 0..CURVE_POINTS {
            assert!((out[i] - base[i]).abs() < 1e-6, "point {i}");
        }
    }

    #[test]
    fn third_harmonic_present_at_high_drive() {
        // Fold the curve into a soft S so a driven sine picks up odd harmonics.
        let mut c = identity_curve();
        for v in c.iter_mut() {
            *v = v.tanh();
        }
        let mut ws = WaveShaperProcessor::new();
        ws.set_curve(&c);
        ws.set_param(0, 40.0);
        ws.set_param(2, 1.0);
        let sig = run_sine(&mut ws, 1_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f1 = bin_mag(tail, 1_000.0, SR);
        let f3 = bin_mag(tail, 3_000.0, SR);
        assert!(f3 > 0.005, "third harmonic too small: {f3}");
        assert!(f3 > 0.01 * f1, "third harmonic {f3} vs fundamental {f1}");
    }

    #[test]
    fn shape_macros_change_the_spectrum() {
        let mut ws = WaveShaperProcessor::new();
        ws.set_param(0, 20.0);
        let clean = run_sine(&mut ws, 1_000.0, 0.5, 32_000);

        let mut ws2 = WaveShaperProcessor::new();
        ws2.set_param(0, 20.0);
        ws2.set_param(SHAPE_FIRST_ID, 1.0); // even
        let bent = run_sine(&mut ws2, 1_000.0, 0.5, 32_000);

        let a = bin_mag(&clean[SETTLE..], 2_000.0, SR);
        let b = bin_mag(&bent[SETTLE..], 2_000.0, SR);
        assert!(b > a + 1e-3, "even macro did nothing: {a} -> {b}");
    }

    #[test]
    fn aliasing_stays_low() {
        let mut ws = WaveShaperProcessor::new();
        let mut c = identity_curve();
        for v in c.iter_mut() {
            *v = v.tanh();
        }
        ws.set_curve(&c);
        ws.set_param(0, 48.0);
        ws.set_param(2, 1.0);
        let sig = run_sine(&mut ws, 7_000.0, 0.5, 56_000);
        let tail = &sig[SETTLE..];
        let f0 = bin_mag(tail, 7_000.0, SR);
        let alias = bin_mag(tail, 1_000.0, SR);
        assert!(alias < 0.03 * f0, "alias {alias} vs fundamental {f0}");
    }

    #[test]
    fn output_is_bounded_at_max_drive() {
        let mut ws = WaveShaperProcessor::new();
        let mut c = identity_curve();
        for v in c.iter_mut() {
            *v = v.clamp(-1.0, 1.0) * 2.0;
        }
        ws.set_curve(&c);
        ws.set_param(0, 48.0);
        ws.set_param(1, 24.0);
        ws.set_param(2, 1.0);
        let sig = run_sine(&mut ws, 1_000.0, 1.0, 48_000);
        assert!(peak(&sig) <= 4.0 + 1e-5, "peak {}", peak(&sig));
    }

    #[test]
    fn output_is_finite_over_48000_samples() {
        let p = WaveShaper::new();
        let mut proc = p.create();
        for id in 0..=10u32 {
            proc.set_param(id, 1.0);
        }
        let sig = run_sine(&mut *proc, 220.0, 1.0, 48_000);
        assert!(all_finite(&sig));
    }

    #[test]
    fn every_param_extreme_is_safe() {
        let p = WaveShaper::new();
        let info = p.info().clone();
        sweep_params_finite(&info, || p.create());
    }

    #[test]
    fn state_roundtrips() {
        let mut a = WaveShaperProcessor::new();
        let mut c = identity_curve();
        c[10] = 0.42;
        a.set_curve(&c);
        a.set_param(SHAPE_FIRST_ID + 3, 0.5);
        let blob = a.save_state();

        let mut b = WaveShaperProcessor::new();
        b.load_state(&blob);
        assert!((b.curve()[10] - 0.42).abs() < 1e-6);
        assert!((b.get_param(SHAPE_FIRST_ID + 3) - 0.5).abs() < 1e-6);
        b.load_state(&[0u8; 4]);
    }
}
