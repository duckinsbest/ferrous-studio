//! Small numeric helpers shared by the utility plugins.
//!
//! Everything here is branch-light and allocation-free so it can be called from
//! [`fs_plugin_api::Processor::process`].

/// Converts decibels to a linear amplitude factor.
pub fn db_to_lin(db: f32) -> f32 {
    if db <= -120.0 {
        0.0
    } else {
        10f32.powf(db * 0.05)
    }
}

/// Converts a linear amplitude to decibels, clamping silence to `-120`.
pub fn lin_to_db(lin: f32) -> f32 {
    let a = lin.abs();
    if a <= 1e-6 {
        -120.0
    } else {
        20.0 * a.log10()
    }
}

/// One-pole coefficient for a time constant in milliseconds.
///
/// `1 - exp(-1 / (ms * 0.001 * sr))` is exactly sample-rate independent: the
/// same millisecond setting behaves identically at 44.1 kHz and 192 kHz.
pub fn one_pole_coeff(ms: f32, sample_rate: f32) -> f32 {
    if ms <= 0.0 || sample_rate <= 0.0 {
        1.0
    } else {
        1.0 - (-1.0 / (ms * 0.001 * sample_rate)).exp()
    }
}

/// Stereo balance law. `pan` is `-1.0` (hard left) to `1.0` (hard right).
///
/// Centre is unity on both channels, so a Gain instance at 0 dB and pan 0 is
/// bit-transparent apart from the fader ramp.
pub fn pan_gains(pan: f32) -> (f32, f32) {
    let p = pan.clamp(-1.0, 1.0);
    ((1.0 - p).min(1.0), (1.0 + p).min(1.0))
}

/// Replaces non-finite values with zero so a bad parameter can never poison
/// the audio stream.
pub fn finite_or_zero(v: f32) -> f32 {
    if v.is_finite() {
        v
    } else {
        0.0
    }
}

/// Builds a [`fs_plugin_api::ParamInfo`] without the boilerplate.
pub fn param(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
    flags: u32,
    steps: u32,
) -> fs_plugin_api::ParamInfo {
    fs_plugin_api::ParamInfo {
        id,
        name: String::from(name),
        unit: String::from(unit),
        min,
        max,
        default,
        flags,
        steps,
    }
}

/// Read-only telemetry parameter.
pub fn readonly(id: u32, name: &str, unit: &str, min: f32, max: f32) -> fs_plugin_api::ParamInfo {
    param(
        id,
        name,
        unit,
        min,
        max,
        0.0,
        fs_plugin_api::PARAM_READONLY,
        0,
    )
}

/// Stepped selector parameter.
pub fn stepped(
    id: u32,
    name: &str,
    min: f32,
    max: f32,
    default: f32,
    steps: u32,
) -> fs_plugin_api::ParamInfo {
    param(
        id,
        name,
        "",
        min,
        max,
        default,
        fs_plugin_api::PARAM_AUTOMATABLE | fs_plugin_api::PARAM_STEPPED,
        steps,
    )
}
