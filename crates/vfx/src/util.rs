//! Small numeric helpers shared by the VFX utilities.
//!
//! Everything here is branch-light and allocation-free so it can be called from
//! [`fs_plugin_api::Processor::process`].

use fs_plugin_api::{ParamInfo, PARAM_AUTOMATABLE, PARAM_READONLY, PARAM_SMOOTH, PARAM_STEPPED};

/// Control-rate period in samples. Every modulating utility in this crate
/// advances its internal clock once per this many frames.
pub const CONTROL_PERIOD: usize = 64;

/// Converts decibels to a linear amplitude factor.
///
/// Values at or below `-120 dB` collapse to exact silence, which keeps a muted
/// chain bit-transparent instead of leaving `1e-6` of dust on the bus.
pub fn db_to_lin(db: f32) -> f32 {
    if !db.is_finite() || db <= -120.0 {
        0.0
    } else {
        10f32.powf(db * 0.05)
    }
}

/// Converts a linear amplitude to decibels, clamping silence to `-120`.
pub fn lin_to_db(lin: f32) -> f32 {
    let a = lin.abs();
    if !a.is_finite() || a <= 1e-6 {
        -120.0
    } else {
        20.0 * a.log10()
    }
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

/// Clamps `v` into `0..1`.
///
/// Infinity lands on the rail it points at (`+inf` -> `1.0`, `-inf` -> `0.0`)
/// so an over-driven control signal saturates instead of collapsing to zero;
/// only `NaN`, which has no direction, becomes `0.0`.
pub fn unit(v: f32) -> f32 {
    if v.is_nan() {
        0.0
    } else {
        v.clamp(0.0, 1.0)
    }
}

/// Quantises `v` into `steps` evenly spaced values across `min..max`.
///
/// Used by the stepped parameters that carry a mode selector, so a host that
/// sends `0.7` lands on the same integer slot the UI drew.
pub fn quantise(v: f32, min: f32, max: f32, steps: u32) -> f32 {
    if steps < 2 {
        return finite_or_zero(v).clamp(min, max);
    }
    let span = (max - min).max(1e-9);
    let n = (steps - 1) as f32;
    let t = ((finite_or_zero(v) - min) / span).clamp(0.0, 1.0);
    min + (t * n).round() / n * span
}

/// Builds a [`ParamInfo`] without the boilerplate.
pub fn param(
    id: u32,
    name: &str,
    unit: &str,
    min: f32,
    max: f32,
    default: f32,
    flags: u32,
    steps: u32,
) -> ParamInfo {
    ParamInfo {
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

/// Continuous 0..1 automatable parameter.
pub fn norm(id: u32, name: &str, default: f32) -> ParamInfo {
    param(
        id,
        name,
        "",
        0.0,
        1.0,
        default,
        PARAM_AUTOMATABLE | PARAM_SMOOTH,
        0,
    )
}

/// Stepped selector parameter, `min..max` inclusive.
pub fn stepped(id: u32, name: &str, min: f32, max: f32, default: f32, steps: u32) -> ParamInfo {
    param(
        id,
        name,
        "",
        min,
        max,
        default,
        PARAM_AUTOMATABLE | PARAM_STEPPED,
        steps,
    )
}

/// Two-state switch parameter, `0.0` or `1.0`.
pub fn toggle(id: u32, name: &str, default: f32) -> ParamInfo {
    param(
        id,
        name,
        "",
        0.0,
        1.0,
        default,
        PARAM_AUTOMATABLE | PARAM_STEPPED,
        2,
    )
}

/// Read-only telemetry parameter.
pub fn readonly(id: u32, name: &str, unit: &str, min: f32, max: f32) -> ParamInfo {
    param(id, name, unit, min, max, 0.0, PARAM_READONLY, 0)
}

/// Writes `n` bytes of `u32` little-endian into `out`, growing it.
pub fn put_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// Reads a `u32` little-endian at `at`, or `None` when the slice is short.
pub fn get_u32(data: &[u8], at: usize) -> Option<u32> {
    let bytes = data.get(at..at.checked_add(4)?)?;
    let mut b = [0u8; 4];
    b.copy_from_slice(bytes);
    Some(u32::from_le_bytes(b))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn db_roundtrip() {
        for db in [-60.0f32, -12.0, 0.0, 6.0, 24.0] {
            let back = lin_to_db(db_to_lin(db));
            assert!((back - db).abs() < 1e-3, "db {db} -> {back}");
        }
        assert_eq!(db_to_lin(0.0), 1.0);
        assert_eq!(db_to_lin(-121.0), 0.0);
    }

    #[test]
    fn quantise_hits_slots() {
        assert_eq!(quantise(0.7, 0.0, 3.0, 4), 1.0);
        assert_eq!(quantise(1.7, 0.0, 3.0, 4), 2.0);
        assert_eq!(quantise(-9.0, 0.0, 3.0, 4), 0.0);
        assert_eq!(quantise(f32::NAN, 0.0, 3.0, 4), 0.0);
    }

    #[test]
    fn unit_clamps_and_scrubs() {
        assert_eq!(unit(f32::INFINITY), 1.0);
        assert_eq!(unit(f32::NEG_INFINITY), 0.0);
        assert_eq!(unit(f32::NAN), 0.0);
        assert_eq!(unit(0.25), 0.25);
    }

    #[test]
    fn byte_helpers_roundtrip() {
        let mut v = Vec::new();
        put_u32(&mut v, 0xDEAD_BEEF);
        assert_eq!(get_u32(&v, 0), Some(0xDEAD_BEEF));
        assert_eq!(get_u32(&v, 1), None);
    }
}
