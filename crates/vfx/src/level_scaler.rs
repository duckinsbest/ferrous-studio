//! `studio.ferrous.vfx_level_scaler` — gain with a curve and a control link.
//!
//! The scaler is the one plugin in this crate that touches the audio path. It
//! multiplies the bus by a gain that is the product of:
//!
//! * the static fader (`-60..+24 dB`),
//! * the curve applied to the linked control signal,
//! * the `min..max` clamp window,
//! * the polarity switch.
//!
//! With the defaults (0 dB, linear curve, zero control amount, window `0..1`,
//! no invert) the gain is exactly `1.0`, so the processor is bit-transparent
//! until the user asks it not to be. Multiplying by `1.0` is exact in IEEE-754,
//! which the tests pin down.
//!
//! The gain is smoothed per sample, so a fader move cannot click.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam,
};

use crate::util::{db_to_lin, finite_or_zero, lin_to_db, param, stepped, toggle, unit};

/// Parameter id: static gain in decibels.
pub const P_GAIN: u32 = 0;
/// Parameter id: curve selector.
pub const P_CURVE: u32 = 1;
/// Parameter id: how much the control input drives the gain.
pub const P_CONTROL: u32 = 2;
/// Parameter id: lower edge of the clamp window, in decibels.
pub const P_MIN: u32 = 3;
/// Parameter id: upper edge of the clamp window, in decibels.
pub const P_MAX: u32 = 4;
/// Parameter id: polarity invert.
pub const P_INVERT: u32 = 5;

/// Curve names, in parameter order.
pub const CURVES: [&str; 4] = ["linear", "log", "exp", "s-curve"];

/// Smoothing time for the audio gain ramp, in milliseconds.
const SMOOTH_MS: f32 = 12.0;

/// Shapes a unit control value.
///
/// * `linear` passes the value through,
/// * `log` is `log10(1 + 9x)` normalised, so small moves near zero are fine,
/// * `exp` is `x²`, so the top of the range dominates,
/// * `s-curve` is a smoothstep with zero slope at both ends.
pub fn apply_curve(curve: usize, x: f32) -> f32 {
    let x = unit(x);
    match curve {
        1 => (1.0 + 9.0 * x).log10().clamp(0.0, 1.0),
        2 => x * x,
        3 => x * x * (3.0 - 2.0 * x),
        _ => x,
    }
}

/// Builds the parameter table.
pub fn params() -> Vec<ParamInfo> {
    vec![
        param(
            P_GAIN,
            "Gain",
            "dB",
            -60.0,
            24.0,
            0.0,
            fs_plugin_api::PARAM_AUTOMATABLE
                | fs_plugin_api::PARAM_SMOOTH
                | fs_plugin_api::PARAM_BIPOLAR,
            0,
        ),
        stepped(P_CURVE, "Curve", 0.0, 3.0, 0.0, 4),
        param(
            P_CONTROL,
            "Control Amount",
            "",
            0.0,
            1.0,
            0.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_SMOOTH,
            0,
        ),
        param(
            P_MIN,
            "Min",
            "dB",
            -60.0,
            24.0,
            -60.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_BIPOLAR,
            0,
        ),
        param(
            P_MAX,
            "Max",
            "dB",
            -60.0,
            24.0,
            24.0,
            fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_BIPOLAR,
            0,
        ),
        toggle(P_INVERT, "Invert", 0.0),
    ]
}

/// Descriptor for the level scaler.
pub struct LevelScalerPlugin {
    info: PluginInfo,
}

impl Default for LevelScalerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl LevelScalerPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vfx_level_scaler"),
                name: String::from("VFX Level Scaler"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Gain stage with a selectable curve, a control input link and a clamp window.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for LevelScalerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(LevelScalerProcessor::new())
    }
}

/// Live level scaler.
pub struct LevelScalerProcessor {
    gain_db: f32,
    curve: usize,
    control_amount: f32,
    min_db: f32,
    max_db: f32,
    invert: bool,
    control: f32,
    smoothed: SmoothedParam,
}

impl Default for LevelScalerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LevelScalerProcessor {
    /// Builds a transparent instance: 0 dB, linear, no control link.
    pub fn new() -> Self {
        Self {
            gain_db: 0.0,
            curve: 0,
            control_amount: 0.0,
            min_db: -60.0,
            max_db: 24.0,
            invert: false,
            control: 1.0,
            smoothed: SmoothedParam::new(1.0, 48_000.0, SMOOTH_MS),
        }
    }

    /// Feeds the control input, `0..1`.
    ///
    /// A host wires a peak follower or an envelope here; the value is combined
    /// with the fader by [`P_CONTROL`].
    pub fn set_control(&mut self, v: f32) {
        self.control = unit(v);
        self.retarget();
    }

    /// Current control input value.
    pub fn control(&self) -> f32 {
        self.control
    }

    /// The effective gain in decibels after curve, clamp and invert.
    pub fn effective_db(&self) -> f32 {
        let shaped = apply_curve(self.curve, self.control);
        let modulated = self.gain_db + self.control_amount * 24.0 * (shaped - 1.0);
        let (lo, hi) = if self.min_db <= self.max_db {
            (self.min_db, self.max_db)
        } else {
            (self.max_db, self.min_db)
        };
        modulated.clamp(lo, hi)
    }

    /// The effective linear gain, including polarity.
    pub fn effective_gain(&self) -> f32 {
        let g = db_to_lin(self.effective_db());
        if self.invert {
            -g
        } else {
            g
        }
    }

    fn retarget(&mut self) {
        let g = finite_or_zero(self.effective_gain());
        self.smoothed.set_target(g);
    }
}

impl Processor for LevelScalerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        let sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let g = finite_or_zero(self.effective_gain());
        self.smoothed = SmoothedParam::new(g, sr, SMOOTH_MS);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let n = buffer.frames();
        for i in 0..n {
            let g = self.smoothed.next();
            buffer.left[i] *= g;
            buffer.right[i] *= g;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_GAIN => self.gain_db = value.clamp(-60.0, 24.0),
            P_CURVE => self.curve = (value.round().clamp(0.0, 3.0)) as usize,
            P_CONTROL => self.control_amount = unit(value),
            P_MIN => self.min_db = value.clamp(-60.0, 24.0),
            P_MAX => self.max_db = value.clamp(-60.0, 24.0),
            P_INVERT => self.invert = value >= 0.5,
            _ => {}
        }
        self.retarget();
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_GAIN => self.gain_db,
            P_CURVE => self.curve as f32,
            P_CONTROL => self.control_amount,
            P_MIN => self.min_db,
            P_MAX => self.max_db,
            P_INVERT => {
                if self.invert {
                    1.0
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.smoothed
            .set_immediate(finite_or_zero(self.effective_gain()));
    }
}

/// Convenience: the scaler's current gain in decibels, for a meter label.
pub fn gain_label(db: f32) -> String {
    format!("{:.1} dB", lin_to_db(db_to_lin(db)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::Registry;

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    #[test]
    fn registered() {
        let mut r = Registry::new();
        assert_eq!(crate::register_all(&mut r), 9);
        assert!(r.find("studio.ferrous.vfx_level_scaler").is_some());
    }

    #[test]
    fn param_table_complete() {
        let p = LevelScalerPlugin::new();
        assert_eq!(p.info().params.len(), 6);
        assert!(p.info().param(P_CURVE).unwrap().is_stepped());
        assert_eq!(p.info().param(P_CURVE).unwrap().steps, 4);
        assert!(p.info().param(P_INVERT).unwrap().is_stepped());
        assert_eq!(p.info().param(P_GAIN).unwrap().min, -60.0);
        assert_eq!(p.info().param(P_GAIN).unwrap().max, 24.0);
    }

    #[test]
    fn default_is_bit_transparent() {
        let mut proc = LevelScalerPlugin::new().create();
        proc.prepare(48_000.0, 512);
        proc.reset();
        let mut l: Vec<f32> = (0..512).map(|i| (i as f32 * 0.013).sin() * 0.5).collect();
        let mut r: Vec<f32> = (0..512).map(|i| (i as f32 * 0.027).cos() * 0.5).collect();
        let (lb, rb) = (l.clone(), r.clone());
        let c = ctx(512);
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert_eq!(l, lb, "0 dB must multiply by exactly 1.0");
        assert_eq!(r, rb);
    }

    #[test]
    fn applies_db_after_ramp() {
        let mut proc = LevelScalerPlugin::new().create();
        proc.prepare(48_000.0, 256);
        proc.set_param(P_GAIN, 6.0206); // ~2x
        let c = ctx(256);
        let mut l = vec![0.25f32; 256];
        let mut r = vec![0.25f32; 256];
        for _ in 0..80 {
            l.fill(0.25);
            r.fill(0.25);
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
        }
        assert!((l[255] - 0.5).abs() < 0.01, "got {}", l[255]);
    }

    #[test]
    fn invert_flips_polarity() {
        let mut proc = LevelScalerProcessor::new();
        proc.prepare(48_000.0, 64);
        proc.set_param(P_INVERT, 1.0);
        proc.reset();
        assert!(proc.effective_gain() < 0.0);
        assert_eq!(proc.get_param(P_INVERT), 1.0);
    }

    #[test]
    fn clamp_window_limits_gain() {
        let mut proc = LevelScalerProcessor::new();
        proc.set_param(P_GAIN, 24.0);
        proc.set_param(P_MIN, -6.0);
        proc.set_param(P_MAX, -3.0);
        let db = proc.effective_db();
        assert!((db + 3.0).abs() < 1e-4, "got {db}");
        // A reversed window is reordered rather than panicking.
        proc.set_param(P_GAIN, -30.0);
        proc.set_param(P_MIN, 0.0);
        proc.set_param(P_MAX, -6.0);
        let db = proc.effective_db();
        assert!((db + 6.0).abs() < 1e-4, "got {db}");
    }

    #[test]
    fn control_amount_modulates() {
        let mut proc = LevelScalerProcessor::new();
        proc.set_param(P_CONTROL, 1.0);
        proc.set_param(P_CURVE, 0.0);
        proc.set_control(1.0);
        assert!(
            (proc.effective_db() - 0.0).abs() < 1e-4,
            "full control is 0 dB"
        );
        proc.set_control(0.0);
        assert!(
            (proc.effective_db() + 24.0).abs() < 1e-4,
            "zero control is -24 dB"
        );
    }

    #[test]
    fn curves_are_monotonic() {
        for curve in 0..CURVES.len() {
            let mut prev = -1.0;
            for i in 0..=100 {
                let v = apply_curve(curve, i as f32 / 100.0);
                assert!(v.is_finite());
                assert!(
                    (0.0..=1.0).contains(&v),
                    "curve {curve} left the unit range"
                );
                assert!(v >= prev - 1e-6, "curve {curve} must not fold back");
                prev = v;
            }
            assert!((apply_curve(curve, 0.0)).abs() < 1e-6);
            assert!((apply_curve(curve, 1.0) - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc = LevelScalerPlugin::new().create();
        proc.prepare(48_000.0, 512);
        let c = ctx(512);
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        for i in 0..94 {
            proc.set_param(P_GAIN, -60.0 + (i as f32 % 85.0));
            proc.set_param(P_CONTROL, (i % 2) as f32);
            proc.set_param(P_CURVE, (i % 4) as f32);
            for s in l.iter_mut() {
                *s = 0.5;
            }
            for s in r.iter_mut() {
                *s = 0.5;
            }
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            for v in l.iter().chain(r.iter()) {
                assert!(v.is_finite(), "non-finite sample at iteration {i}");
            }
        }
    }

    #[test]
    fn gain_label_formats() {
        assert_eq!(gain_label(0.0), "0.0 dB");
        assert_eq!(gain_label(-120.0), "-120.0 dB");
    }
}
