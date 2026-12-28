//! Ferrous Studio — utility plugins.
//!
//! Six zero-latency utilities that share one ABI: a trim, a meter, an
//! oscilloscope, and three control-signal sources (peak follower, eight-stage
//! envelope, formula evaluator) that drive parameter links elsewhere in the
//! mixer.
//!
//! Every processor is allocation-free, lock-free and panic-free inside
//! [`fs_plugin_api::Processor::process`]. Formula source is compiled once by
//! [`FormulaProcessor::set_formula`], which is allowed to allocate.

#![forbid(unsafe_code)]
#![warn(missing_docs)]

use std::sync::Arc;

pub mod envelope;
pub mod formula;
pub mod gain;
pub mod meter;
pub mod peak;
pub mod scope;
pub mod util;

pub use envelope::{EnvelopeControllerPlugin, EnvelopeControllerProcessor};
pub use formula::{FormulaPlugin, FormulaProcessor};
pub use gain::{GainPlugin, GainProcessor};
pub use meter::{MeterPlugin, MeterProcessor};
pub use peak::{PeakControllerPlugin, PeakControllerProcessor};
pub use scope::{ScopePlugin, ScopeProcessor};

/// Registers all six utility plugins and returns how many were accepted.
///
/// Duplicate ids (a second registration into the same registry) are counted as
/// failures, so the return value is the number of new entries.
pub fn register_all(registry: &mut fs_plugin_api::Registry) -> usize {
    let mut n = 0;
    if registry.register(Arc::new(GainPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(MeterPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(ScopePlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(PeakControllerPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(EnvelopeControllerPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(FormulaPlugin::new())) {
        n += 1;
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, Plugin, PluginKind, ProcessContext, Processor, Registry};

    const SR: f32 = 48_000.0;
    const BLOCK: usize = 512;

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    /// Runs `frames` samples of a sine through a processor.
    fn run_sine(p: &mut dyn Processor, freq: f32, amp: f32, frames: usize) {
        let mut l = vec![0.0f32; BLOCK];
        let mut r = vec![0.0f32; BLOCK];
        let c = ctx(BLOCK);
        let mut n = 0usize;
        while n < frames {
            for i in 0..BLOCK {
                let v = amp * (2.0 * std::f32::consts::PI * freq * (n + i) as f32 / SR).sin();
                l[i] = v;
                r[i] = v;
            }
            p.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            n += BLOCK;
        }
    }

    fn run_dc(p: &mut dyn Processor, value: f32, frames: usize) {
        let mut l = vec![value; BLOCK];
        let mut r = vec![value; BLOCK];
        let c = ctx(BLOCK);
        let mut n = 0usize;
        while n < frames {
            l.fill(value);
            r.fill(value);
            p.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            n += BLOCK;
        }
    }

    #[test]
    fn register_all_registers_six() {
        let mut r = Registry::new();
        assert_eq!(register_all(&mut r), 6);
        assert_eq!(r.len(), 6);
        for id in [
            "studio.ferrous.gain",
            "studio.ferrous.meter",
            "studio.ferrous.scope",
            "studio.ferrous.peak_controller",
            "studio.ferrous.envelope_controller",
            "studio.ferrous.formula",
        ] {
            assert!(r.find(id).is_some(), "missing {id}");
        }
        assert_eq!(r.categories(), vec![String::from("Utility")]);
        assert_eq!(r.by_kind(PluginKind::Utility).len(), 6);
        assert_eq!(register_all(&mut r), 0, "duplicates must be rejected");
    }

    #[test]
    fn gain_minus_six_db_halves() {
        let p = GainPlugin::new();
        let mut proc = p.create();
        proc.prepare(SR, BLOCK);
        proc.set_param(gain::P_GAIN, -6.0);
        // 2 s of DC lets the 15 ms ramp settle completely.
        run_dc(proc.as_mut(), 0.5, 96_000);
        let mut l = vec![0.5f32; 8];
        let mut r = vec![0.5f32; 8];
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &ctx(8),
        );
        let expected = 0.5 * 10f32.powf(-6.0 / 20.0);
        let err_db = 20.0 * (l[7] / expected).log10().abs();
        assert!(err_db < 0.1, "out {} err {} dB", l[7], err_db);
        assert!((l[7] - r[7]).abs() < 1e-6, "link must keep channels equal");
    }

    #[test]
    fn meter_reports_peak_and_rms() {
        let mut m = MeterProcessor::new(SR);
        m.prepare(SR, BLOCK);
        run_sine(&mut m, 1_000.0, 0.5, 96_000);
        let (pl, pr) = m.peak();
        assert!((pl - 0.5).abs() < 0.025, "peak {pl}");
        assert!((pr - 0.5).abs() < 0.025, "peak {pr}");
        let (rl, rr) = m.rms();
        let ideal = 0.5 / std::f32::consts::SQRT_2;
        assert!((rl - ideal).abs() < ideal * 0.05, "rms {rl} vs {ideal}");
        assert!((rr - ideal).abs() < ideal * 0.05, "rms {rr} vs {ideal}");
    }

    #[test]
    fn meter_reports_correlation() {
        let mut m = MeterProcessor::new(SR);
        m.prepare(SR, BLOCK);

        let mut l = vec![0.0f32; BLOCK];
        let mut r = vec![0.0f32; BLOCK];
        let c = ctx(BLOCK);
        for _ in 0..200 {
            for i in 0..BLOCK {
                let v = 0.4 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SR).sin();
                l[i] = v;
                r[i] = v;
            }
            m.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
        }
        assert!(
            (m.correlation() - 1.0).abs() < 0.01,
            "corr {}",
            m.correlation()
        );

        let mut m2 = MeterProcessor::new(SR);
        m2.prepare(SR, BLOCK);
        for _ in 0..200 {
            for i in 0..BLOCK {
                let v = 0.4 * (2.0 * std::f32::consts::PI * 440.0 * i as f32 / SR).sin();
                l[i] = v;
                r[i] = -v;
            }
            m2.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
        }
        assert!(
            (m2.correlation() + 1.0).abs() < 0.01,
            "corr {}",
            m2.correlation()
        );
    }

    #[test]
    fn scope_captures_signal() {
        let mut sp = ScopeProcessor::new(SR);
        sp.prepare(SR, BLOCK);
        sp.set_trigger(0.0, true);

        let mut l = vec![0.0f32; BLOCK];
        let mut r = vec![0.0f32; BLOCK];
        let c = ctx(BLOCK);
        for _ in 0..40 {
            for i in 0..BLOCK {
                let v = 0.5 * (2.0 * std::f32::consts::PI * 1_000.0 * i as f32 / SR).sin();
                l[i] = v;
                r[i] = v;
            }
            sp.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
        }
        let cap = sp.capture();
        assert!(!cap.is_empty(), "empty capture");
        let peak = cap.iter().fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak > 0.4, "captured peak {peak}");
    }

    #[test]
    fn peak_controller_follows_level() {
        let mut p = PeakControllerProcessor::new(SR);
        p.prepare(SR, BLOCK);
        run_dc(&mut p, 0.8, 24_000);
        assert!(p.value() > 0.5, "value {}", p.value());
        run_dc(&mut p, 0.0, 96_000);
        assert!(p.value() < 0.1, "value {}", p.value());
    }

    #[test]
    fn envelope_reaches_stage_levels_in_order() {
        let mut p = EnvelopeControllerProcessor::new(SR);
        p.prepare(SR, BLOCK);
        for i in 0..envelope::STAGES {
            p.set_param(envelope::P_LEVEL0 + i as u32, (i as f32 + 1.0) / 10.0);
            p.set_param(envelope::P_TIME0 + i as u32, 1.0);
        }
        p.set_param(envelope::P_LOOP_ON, 0.0);
        p.trigger();

        let mut sl = vec![0.0f32; 8];
        let mut sr = vec![0.0f32; 8];
        let sc = ctx(8);
        for i in 0..envelope::STAGES {
            let want = (i as f32 + 1.0) / 10.0;
            let mut done = 0;
            while done < 48 {
                p.process(
                    AudioBuffer {
                        left: &mut sl,
                        right: &mut sr,
                    },
                    &sc,
                );
                done += 8;
            }
            assert!(
                (p.value() - want).abs() < 0.02,
                "stage {i}: value {} want {want}",
                p.value()
            );
        }
        run_dc(&mut p, 0.0, 480);
        assert!((p.value() - 0.8).abs() < 0.02, "held at {}", p.value());
    }

    #[test]
    fn formula_precedence_and_functions() {
        fn eval(src: &str) -> Result<f32, String> {
            let mut p = FormulaProcessor::new(SR);
            p.set_formula(src)?;
            p.prepare(SR, BLOCK);
            let mut l = vec![0.0f32; BLOCK];
            let mut r = vec![0.0f32; BLOCK];
            p.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &ctx(BLOCK),
            );
            Ok(p.value())
        }

        assert!((eval("1+2*3").unwrap() - 7.0).abs() < 1e-6);
        assert!((eval("(1+2)*3").unwrap() - 9.0).abs() < 1e-6);
        assert!(eval("sin(0)").unwrap().abs() < 1e-6);
        assert!((eval("max(1,2)+min(3,4)").unwrap() - 5.0).abs() < 1e-6);
        assert!((eval("2^3").unwrap() - 8.0).abs() < 1e-6);
        assert!(
            (eval("-2^2").unwrap() - 4.0).abs() < 1e-6,
            "unary binds tighter than ^"
        );
        assert!((eval("cos(0)").unwrap() - 1.0).abs() < 1e-6);
        assert!((eval("tan(0)").unwrap()).abs() < 1e-6);
        assert!((eval("abs(-3)").unwrap() - 3.0).abs() < 1e-6);
        assert!((eval("floor(2.7)").unwrap() - 2.0).abs() < 1e-6);
        assert!((eval("sqrt(9)").unwrap() - 3.0).abs() < 1e-6);
        assert!((eval("sqrt(-4)").unwrap()).abs() < 1e-6, "sqrt guard");
        assert!((eval("1/0").unwrap()).abs() < 1e-6, "div guard");
        assert!((eval("3-1-1").unwrap() - 1.0).abs() < 1e-6, "left assoc");
        assert!((eval("2^3^2").unwrap() - 512.0).abs() < 1e-3, "right assoc");

        assert!(eval("1+").is_err());
        assert!(eval("(1+2").is_err());
        assert!(eval("foo(1)").is_err());
        assert!(eval("x+1").is_err());
        assert!(eval("").is_err());
        assert!(eval("sin(1,2)").is_err());
    }

    #[test]
    fn formula_reads_variables() {
        let mut p = FormulaProcessor::new(SR);
        p.set_formula("p*2 + t*0").unwrap();
        p.prepare(SR, BLOCK);
        p.set_param(formula::P_PARAM, 0.25);
        let mut l = vec![0.0f32; BLOCK];
        let mut r = vec![0.0f32; BLOCK];
        p.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &ctx(BLOCK),
        );
        assert!((p.value() - 0.5).abs() < 1e-6);
        assert!((p.get_param(formula::P_VALUE) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn no_nan_or_inf_and_all_params_safe() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 6);

        for plugin in reg.all().iter() {
            let info = plugin.info();
            assert!(!info.params.is_empty(), "{} has no params", info.id);

            for param in &info.params {
                for extreme in [param.min, param.max] {
                    let mut proc = plugin.create();
                    proc.prepare(SR, BLOCK);
                    proc.set_param(param.id, extreme);

                    let mut l = vec![0.0f32; BLOCK];
                    let mut r = vec![0.0f32; BLOCK];
                    let c = ctx(BLOCK);
                    let mut n = 0;
                    while n < 48_000 {
                        for i in 0..BLOCK {
                            let v = 0.9
                                * (2.0 * std::f32::consts::PI * 220.0 * (n + i) as f32 / SR).sin();
                            l[i] = v;
                            r[i] = -v;
                        }
                        proc.process(
                            AudioBuffer {
                                left: &mut l,
                                right: &mut r,
                            },
                            &c,
                        );
                        for v in l.iter().chain(r.iter()) {
                            assert!(v.is_finite(), "{} p{} produced {v}", info.id, param.id);
                        }
                        n += BLOCK;
                    }
                    for p2 in &info.params {
                        let v = proc.get_param(p2.id);
                        assert!(v.is_finite(), "{} param {} non-finite: {v}", info.id, p2.id);
                    }
                }
            }
        }
    }

    #[test]
    fn params_have_sane_metadata() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all().iter() {
            let info = plugin.info();
            let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
            ids.sort();
            ids.dedup();
            assert_eq!(ids.len(), info.params.len(), "{} duplicate ids", info.id);
            for p in &info.params {
                assert!(p.min <= p.max, "{} {} range", info.id, p.name);
                assert!(
                    p.default >= p.min && p.default <= p.max,
                    "{} {} default",
                    info.id,
                    p.name
                );
                assert!(!p.name.is_empty(), "{} unnamed param", info.id);
            }
            assert_eq!(info.version_string(), "1.0.0");
            assert!(!info.description.is_empty(), "{} description", info.id);
        }
    }
}
