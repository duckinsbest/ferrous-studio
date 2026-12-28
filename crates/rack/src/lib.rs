//! Ferrous Studio — modular utility rack.
//!
//! Four utility plugins:
//!
//! * [`rack::RackPlugin`] — `studio.ferrous.rack`, a patchable container of
//!   other plugins processed in topological order.
//! * [`send::SendPlugin`] — `studio.ferrous.send`, a transparent routing tap.
//! * [`splitter::SplitterPlugin`] — `studio.ferrous.splitter`, a Linkwitz-Riley
//!   fourth-order multi-band splitter.
//! * [`matrix::MatrixPlugin`] — `studio.ferrous.matrix`, an 8×8 routing matrix.
//!
//! Everything in this crate is `#![forbid(unsafe_code)]`, and no processor
//! allocates, locks or panics inside [`fs_plugin_api::Processor::process`].

#![forbid(unsafe_code)]
#![warn(missing_docs)]

pub mod matrix;
pub mod rack;
pub mod send;
pub mod splitter;

use std::sync::Arc;

use fs_plugin_api::Registry;

/// Registers every plugin in this crate with `registry`.
///
/// Returns the number of plugins added (always four unless the registry
/// already contained one of the ids).
pub fn register_all(registry: &mut Registry) -> usize {
    let mut added = 0;
    if registry.register(Arc::new(rack::RackPlugin::new())) {
        added += 1;
    }
    if registry.register(Arc::new(send::SendPlugin::new())) {
        added += 1;
    }
    if registry.register(Arc::new(splitter::SplitterPlugin::new())) {
        added += 1;
    }
    if registry.register(Arc::new(matrix::MatrixPlugin::new())) {
        added += 1;
    }
    added
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, GainPlugin, Plugin, ProcessContext, Processor};
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    fn context(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn full_registry() -> Registry {
        let mut registry = Registry::new();
        assert!(registry.register(Arc::new(GainPlugin::new())));
        assert_eq!(register_all(&mut registry), 4);
        registry
    }

    fn gain_module(db: f32) -> rack::RackModule {
        rack::RackModule {
            plugin_id: String::from("studio.ferrous.gain"),
            params: vec![(0, db)],
            bypass: false,
        }
    }

    #[test]
    fn register_all_registers_four() {
        let mut registry = Registry::new();
        assert_eq!(register_all(&mut registry), 4);
        assert_eq!(registry.len(), 4);
        for id in [
            "studio.ferrous.rack",
            "studio.ferrous.send",
            "studio.ferrous.splitter",
            "studio.ferrous.matrix",
        ] {
            assert!(registry.find(id).is_some(), "missing {id}");
        }
        assert_eq!(register_all(&mut registry), 0);
    }

    #[test]
    fn rack_chain_compounds_gain() {
        let registry = full_registry();
        let patch = rack::RackPatch {
            modules: vec![gain_module(6.0), gain_module(-3.0), gain_module(6.0)],
            connections: vec![
                rack::RackConnection {
                    from: rack::RackNode::Input,
                    to: rack::RackNode::Module { slot: 0 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 0 },
                    to: rack::RackNode::Module { slot: 1 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 1 },
                    to: rack::RackNode::Module { slot: 2 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 2 },
                    to: rack::RackNode::Output,
                    gain: 1.0,
                },
            ],
        };
        let mut processor = rack::RackProcessor::new();
        processor
            .build_from(&patch, &registry, 48_000.0)
            .expect("valid patch");
        let ctx = context(256);
        let mut left = vec![0.25f32; 256];
        let mut right = vec![0.25f32; 256];
        for _ in 0..200 {
            left.fill(0.25);
            right.fill(0.25);
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            processor.process(buffer, &ctx);
        }
        let expected = 0.25 * 10f32.powf((6.0 - 3.0 + 6.0) / 20.0);
        let measured_db = 20.0 * (left[255] / 0.25).log10();
        let expected_db = 20.0 * (expected / 0.25).log10();
        assert!(
            (measured_db - expected_db).abs() < 0.5,
            "measured {measured_db} dB vs expected {expected_db} dB"
        );
    }

    #[test]
    fn rack_cycle_returns_error_without_hanging() {
        let registry = full_registry();
        let patch = rack::RackPatch {
            modules: vec![gain_module(0.0), gain_module(0.0)],
            connections: vec![
                rack::RackConnection {
                    from: rack::RackNode::Input,
                    to: rack::RackNode::Module { slot: 0 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 0 },
                    to: rack::RackNode::Module { slot: 1 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 1 },
                    to: rack::RackNode::Module { slot: 0 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 1 },
                    to: rack::RackNode::Output,
                    gain: 1.0,
                },
            ],
        };
        let (tx, rx) = mpsc::channel();
        thread::spawn(move || {
            let mut processor = rack::RackProcessor::new();
            let result = processor.build_from(&patch, &registry, 48_000.0);
            let _ = tx.send(result.is_err());
        });
        match rx.recv_timeout(Duration::from_secs(2)) {
            Ok(is_err) => assert!(is_err, "cycle should be rejected"),
            Err(_) => panic!("build_from hung on a cyclic patch"),
        }
    }

    #[test]
    fn rack_text_roundtrip() {
        let patch = rack::RackPatch {
            modules: vec![
                rack::RackModule {
                    plugin_id: String::from("studio.ferrous.gain"),
                    params: vec![(0, -6.0), (1, 1.0)],
                    bypass: false,
                },
                rack::RackModule {
                    plugin_id: String::from("studio.ferrous.send"),
                    params: vec![(0, 0.25)],
                    bypass: true,
                },
                gain_module(3.5),
            ],
            connections: vec![
                rack::RackConnection {
                    from: rack::RackNode::Input,
                    to: rack::RackNode::Module { slot: 0 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 0 },
                    to: rack::RackNode::Module { slot: 1 },
                    gain: 0.5,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 1 },
                    to: rack::RackNode::Module { slot: 2 },
                    gain: 0.75,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 2 },
                    to: rack::RackNode::Output,
                    gain: 1.0,
                },
            ],
        };
        let text = rack::patch_to_string(&patch);
        let parsed = rack::patch_from_string(&text).expect("parse");
        assert_eq!(parsed.modules.len(), patch.modules.len());
        for (a, b) in parsed.modules.iter().zip(patch.modules.iter()) {
            assert_eq!(a.plugin_id, b.plugin_id);
            assert_eq!(a.bypass, b.bypass);
            assert_eq!(a.params.len(), b.params.len());
        }
        assert_eq!(parsed.connections.len(), patch.connections.len());
        for (a, b) in parsed.connections.iter().zip(patch.connections.iter()) {
            assert_eq!(a.from, b.from);
            assert_eq!(a.to, b.to);
            assert!((a.gain - b.gain).abs() < 1e-6);
        }
        assert_eq!(parsed, patch);
    }

    #[test]
    fn rack_bypassed_module_is_transparent() {
        let registry = full_registry();
        let mut module = gain_module(12.0);
        module.bypass = true;
        let patch = rack::RackPatch {
            modules: vec![module],
            connections: vec![
                rack::RackConnection {
                    from: rack::RackNode::Input,
                    to: rack::RackNode::Module { slot: 0 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 0 },
                    to: rack::RackNode::Output,
                    gain: 1.0,
                },
            ],
        };
        let mut processor = rack::RackProcessor::new();
        processor
            .build_from(&patch, &registry, 48_000.0)
            .expect("valid patch");
        let ctx = context(128);
        let original: Vec<f32> = (0..128).map(|i| (i as f32 * 0.037).sin() * 0.5).collect();
        let mut left = original.clone();
        let mut right = original.clone();
        let buffer = AudioBuffer {
            left: &mut left,
            right: &mut right,
        };
        processor.process(buffer, &ctx);
        assert_eq!(left, original);
        assert_eq!(right, original);
    }

    #[test]
    fn send_passthrough_is_bit_exact() {
        let plugin = send::SendPlugin::new();
        let mut processor = plugin.create();
        processor.prepare(48_000.0, 256);
        processor.set_param(send::SEND_A, 0.3);
        processor.set_param(send::SEND_GAIN, -12.0);
        let ctx = context(256);
        let left_in: Vec<f32> = (0..256).map(|i| (i as f32 * 0.11).cos() * 0.9).collect();
        let right_in: Vec<f32> = (0..256).map(|i| (i as f32 * 0.07).sin() * 0.4).collect();
        let mut left = left_in.clone();
        let mut right = right_in.clone();
        let buffer = AudioBuffer {
            left: &mut left,
            right: &mut right,
        };
        processor.process(buffer, &ctx);
        assert_eq!(left, left_in);
        assert_eq!(right, right_in);
    }

    #[test]
    fn splitter_bands_reconstruct_input() {
        let plugin = splitter::SplitterPlugin::new();
        let mut processor = plugin.create();
        processor.prepare(48_000.0, 512);
        for id in 0..4 {
            processor.set_param(splitter::BAND_GAIN_BASE + id, 0.0);
        }
        processor.set_param(splitter::BAND_COUNT, 2.0);
        let ctx = context(512);

        // DC: Linkwitz-Riley low and high bands sum to unity at DC.
        let mut left = vec![0.25f32; 512];
        let mut right = vec![0.25f32; 512];
        let mut last = 0.0;
        for _ in 0..120 {
            left.fill(0.25);
            right.fill(0.25);
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            processor.process(buffer, &ctx);
            last = left[511];
        }
        let error_db = 20.0 * ((last - 0.25).abs() / 0.25).max(1e-12).log10();
        assert!(error_db < -60.0, "DC reconstruction error {error_db} dB");

        // Magnitude: the LR4 sum is allpass, so energy is preserved exactly.
        let sine: Vec<f32> = (0..512)
            .map(|i| (2.0 * std::f32::consts::PI * 440.0 * i as f32 / 48_000.0).sin())
            .collect();
        let mut rms_in = 0.0f64;
        let mut rms_out = 0.0f64;
        for block in 0..100 {
            left.copy_from_slice(&sine);
            right.copy_from_slice(&sine);
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            processor.process(buffer, &ctx);
            if block >= 50 {
                for i in 0..512 {
                    rms_in += (sine[i] as f64).powi(2);
                    rms_out += (left[i] as f64).powi(2);
                }
            }
        }
        let ratio_db = 20.0 * (rms_out / rms_in).log10();
        assert!(
            ratio_db.abs() < 0.05,
            "band sum magnitude error {ratio_db} dB"
        );
    }

    #[test]
    fn matrix_identity_diagonal_reproduces_inputs() {
        let mut processor = matrix::MatrixProcessor::new();
        processor.prepare(48_000.0, 256);
        let ctx = context(256);
        for channel in 0..matrix::MATRIX_INPUTS {
            let data: Vec<f32> = (0..256)
                .map(|i| 0.05 * (channel as f32 + 1.0) + (i as f32 * 0.001))
                .collect();
            processor.set_input(channel, &data);
        }
        let mut left = vec![0.0f32; 256];
        let mut right = vec![0.0f32; 256];
        let buffer = AudioBuffer {
            left: &mut left,
            right: &mut right,
        };
        processor.process(buffer, &ctx);
        for channel in 0..matrix::MATRIX_INPUTS {
            let expected: Vec<f32> = (0..256)
                .map(|i| 0.05 * (channel as f32 + 1.0) + (i as f32 * 0.001))
                .collect();
            let output = processor.output(channel);
            for i in 0..256 {
                assert!(
                    (output[i] - expected[i]).abs() < 1e-6,
                    "channel {channel} sample {i}: {} vs {}",
                    output[i],
                    expected[i]
                );
            }
        }
        assert!((left[10] - 0.06).abs() < 1e-6);
        assert!((right[10] - 0.11).abs() < 1e-6);
    }

    fn assert_finite(samples: &[f32]) {
        for &s in samples {
            assert!(s.is_finite(), "non-finite sample {s}");
        }
    }

    #[test]
    fn no_nan_or_inf_over_48000_samples() {
        let registry = full_registry();
        let ctx = context(256);
        let mut left = vec![0.0f32; 256];
        let mut right = vec![0.0f32; 256];

        // Rack: three gain modules pushed to both parameter extremes.
        let patch = rack::RackPatch {
            modules: vec![gain_module(-60.0), gain_module(24.0), gain_module(0.0)],
            connections: vec![
                rack::RackConnection {
                    from: rack::RackNode::Input,
                    to: rack::RackNode::Module { slot: 0 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 0 },
                    to: rack::RackNode::Module { slot: 1 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 1 },
                    to: rack::RackNode::Module { slot: 2 },
                    gain: 1.0,
                },
                rack::RackConnection {
                    from: rack::RackNode::Module { slot: 2 },
                    to: rack::RackNode::Output,
                    gain: 1.0,
                },
            ],
        };
        let mut rack_processor = rack::RackProcessor::new();
        rack_processor
            .build_from(&patch, &registry, 48_000.0)
            .expect("valid patch");
        for block in 0..188 {
            for i in 0..256 {
                let value = ((block * 256 + i) as f32 * 0.013).sin() * 0.8;
                left[i] = value;
                right[i] = value;
            }
            let buffer = AudioBuffer {
                left: &mut left,
                right: &mut right,
            };
            rack_processor.process(buffer, &ctx);
            assert_finite(&left);
            assert_finite(&right);
        }

        // Send at every parameter extreme.
        let send_plugin = send::SendPlugin::new();
        for &value in &[0.0f32, 1.0] {
            let mut processor = send_plugin.create();
            processor.prepare(48_000.0, 256);
            for id in 0..5 {
                processor.set_param(id, value);
            }
            for _ in 0..188 {
                left.fill(0.5);
                right.fill(-0.5);
                let buffer = AudioBuffer {
                    left: &mut left,
                    right: &mut right,
                };
                processor.process(buffer, &ctx);
                assert_finite(&left);
                assert_finite(&right);
            }
        }

        // Splitter with all parameters at min and at max.
        let splitter_plugin = splitter::SplitterPlugin::new();
        for &value in &[0.0f32, 1.0] {
            let mut processor = splitter_plugin.create();
            processor.prepare(48_000.0, 256);
            for id in 0..16 {
                processor.set_param(id, value);
            }
            for block in 0..188 {
                for i in 0..256 {
                    let value = ((block * 256 + i) as f32 * 0.02).sin();
                    left[i] = value;
                    right[i] = value;
                }
                let buffer = AudioBuffer {
                    left: &mut left,
                    right: &mut right,
                };
                processor.process(buffer, &ctx);
                assert_finite(&left);
                assert_finite(&right);
            }
        }

        // Matrix with every cell at min and at max.
        for &value in &[0.0f32, 1.0] {
            let mut processor = matrix::MatrixProcessor::new();
            processor.prepare(48_000.0, 256);
            for id in 0..64 {
                processor.set_param(id, value);
            }
            for channel in 0..matrix::MATRIX_INPUTS {
                let data: Vec<f32> = (0..256)
                    .map(|i| 0.1 * (i as f32 + channel as f32))
                    .collect();
                processor.set_input(channel, &data);
            }
            for _ in 0..188 {
                let buffer = AudioBuffer {
                    left: &mut left,
                    right: &mut right,
                };
                processor.process(buffer, &ctx);
                assert_finite(&left);
                assert_finite(&right);
            }
        }
    }
}
