//! Ferrous Studio DSP core.
//!
//! Everything here is `f32`, sample-rate agnostic (the rate is passed to every
//! constructor) and allocation-free in the audio path: buffers are sized once
//! in `new`/`prepare`/`load` and never resized while `tick`/`process` run.
//!
//! Modules:
//! - [`osc`] — polyBLEP oscillator and xorshift noise
//! - [`env`] — sample-accurate ADSR
//! - [`filter`] — TPT state-variable filter
//! - [`synth`] — two-oscillator synth voice
//! - [`drum`] — synthesised drum voice (all 8 kinds)
//! - [`sampler`] — interpolated mono sample playback
//! - [`effects`] — reverb, delay, chorus, distortion, compressor, bitcrush, EQ

pub mod drum;
pub mod effects;
pub mod env;
pub mod filter;
pub mod osc;
pub mod sampler;
pub mod synth;

pub use drum::DrumVoice;
pub use effects::{Bitcrush, Chorus, Compressor, Delay, Distortion, EffectState, Eq3, Reverb};
pub use env::{Adsr, AdsrStage};
pub use filter::Svf;
pub use osc::{Osc, Rng};
pub use sampler::Sampler;
pub use synth::SynthVoice;

use fs_model::Effect;

/* ─────────────────────────── unit conversions ────────────────────────── */

/// Converts a MIDI note number to frequency in Hz (`A4 = 69 = 440 Hz`).
#[inline]
pub fn midi_to_hz(note: u8) -> f32 {
    440.0 * ((note.min(127) as f32 - 69.0) / 12.0).exp2()
}

/// Converts decibels to a linear gain.
#[inline]
pub fn db_to_gain(db: f32) -> f32 {
    if db <= -120.0 {
        0.0
    } else {
        10.0f32.powf(db / 20.0)
    }
}

/// Converts a linear gain to decibels, floored at -120 dB.
#[inline]
pub fn gain_to_db(g: f32) -> f32 {
    if g <= 1e-6 || !g.is_finite() {
        -120.0
    } else {
        20.0 * g.log10()
    }
}

/// Maps a normalised cutoff (`0..1`) exponentially onto `20 Hz .. min(20000, sr*0.45)`.
#[inline]
pub fn normalized_cutoff_to_hz(c: f32, sr: f32) -> f32 {
    let sr = if sr > 0.0 { sr } else { 44_100.0 };
    let max = 20_000.0f32.min(sr * 0.45).max(40.0);
    let c = c.clamp(0.0, 1.0);
    20.0 * (max / 20.0).powf(c)
}

/* ─────────────────────────── effect dispatch ─────────────────────────── */

/// Applies one [`Effect`] to a sample, driving an [`EffectState`] slot.
///
/// If the state's kind does not match the effect, the state is rebuilt in
/// place (this happens on the audio thread only when a user changes an
/// effect's kind, which allocates once and then stays stable).
pub fn apply_effect(effect: &Effect, state: &mut EffectState, x: f32) -> f32 {
    if !effect.enabled {
        return x;
    }
    if state.kind() != effect.kind {
        let sr = state.sample_rate();
        *state = EffectState::make(effect.kind, sr);
    }
    state.set_params(effect.mix, effect.params);
    state.process(x)
}

/* ──────────────────────────────── tests ──────────────────────────────── */

#[cfg(test)]
mod tests {
    use super::*;
    use fs_model::{
        DrumKind, DrumSettings, EffectKind, Envelope, FilterKind, SamplerSettings, SynthSettings,
        Waveform,
    };

    const SR: f32 = 44_100.0;

    fn rms(buf: &[f32]) -> f32 {
        if buf.is_empty() {
            return 0.0;
        }
        let s: f32 = buf.iter().map(|x| x * x).sum();
        (s / buf.len() as f32).sqrt()
    }

    #[test]
    fn midi_a4_is_440() {
        let hz = midi_to_hz(69);
        assert!((hz - 440.0).abs() < 0.01, "got {hz}");
        assert!((midi_to_hz(81) - 880.0).abs() < 0.1);
        assert!((midi_to_hz(57) - 220.0).abs() < 0.1);
    }

    #[test]
    fn db_roundtrip() {
        for db in [-60.0f32, -12.0, -6.0, 0.0, 6.0] {
            let g = db_to_gain(db);
            let back = gain_to_db(g);
            assert!((back - db).abs() < 1e-3, "db {db} -> {g} -> {back}");
        }
        assert_eq!(db_to_gain(-140.0), 0.0);
        assert_eq!(gain_to_db(0.0), -120.0);
    }

    #[test]
    fn cutoff_map_is_exponential_and_clamped() {
        let lo = normalized_cutoff_to_hz(0.0, SR);
        let hi = normalized_cutoff_to_hz(1.0, SR);
        assert!((lo - 20.0).abs() < 1e-3);
        assert!((hi - 19_845.0).abs() < 1.0, "hi {hi}");
        assert_eq!(normalized_cutoff_to_hz(-5.0, SR), lo);
        assert_eq!(normalized_cutoff_to_hz(9.0, SR), hi);
        let mid = normalized_cutoff_to_hz(0.5, SR);
        assert!(mid > lo && mid < hi);
    }

    #[test]
    fn adsr_hits_sustain_then_releases() {
        let mut e = Adsr::new(SR);
        e.set_env(&Envelope {
            attack: 0.001,
            decay: 0.01,
            sustain: 0.5,
            release: 0.02,
            vel_sens: 0.0,
        });
        e.trigger(127);
        let mut last = 0.0;
        for _ in 0..(SR as usize / 10) {
            last = e.tick();
        }
        assert!((last - 0.5).abs() < 1e-2, "sustain level {last}");
        assert_eq!(e.stage(), AdsrStage::Sustain);
        assert!(e.is_active());

        e.release();
        for _ in 0..(SR as usize) {
            e.tick();
        }
        assert!(!e.is_active(), "env should be idle after release");
        assert_eq!(e.tick(), 0.0);
    }

    #[test]
    fn adsr_velocity_sensitivity() {
        let mut quiet = Adsr::new(SR);
        quiet.set_env(&Envelope {
            attack: 0.0005,
            decay: 0.001,
            sustain: 1.0,
            release: 0.01,
            vel_sens: 1.0,
        });
        quiet.trigger(0);
        let mut v = 0.0;
        for _ in 0..1000 {
            v = quiet.tick();
        }
        assert!(v < 0.01, "vel 0 should be near silent, got {v}");

        let mut loud = Adsr::new(SR);
        loud.set_env(&Envelope {
            attack: 0.0005,
            decay: 0.001,
            sustain: 1.0,
            release: 0.01,
            vel_sens: 1.0,
        });
        loud.trigger(127);
        let mut v = 0.0;
        for _ in 0..1000 {
            v = loud.tick();
        }
        assert!((v - 1.0).abs() < 0.01, "vel 127 should be full, got {v}");
    }

    #[test]
    fn svf_is_stable_at_high_resonance() {
        for kind in FilterKind::ALL {
            for cutoff in [20.0f32, 200.0, 2_000.0, 10_000.0, 19_000.0] {
                let mut f = Svf::new(SR);
                f.set(kind, cutoff, 1.0);
                for i in 0..10_000 {
                    let x = if i % 2 == 0 { 0.9 } else { -0.9 };
                    let y = f.process(x);
                    assert!(y.is_finite(), "{kind:?} {cutoff} produced {y} at {i}");
                    assert!(y.abs() < 1e4, "{kind:?} {cutoff} exploded to {y}");
                }
            }
        }
    }

    #[test]
    fn svf_lowpass_rejects_highs() {
        let mut f = Svf::new(SR);
        f.set(FilterKind::LowPass, 500.0, 0.0);
        let mut out = Vec::with_capacity(8192);
        for i in 0..8192 {
            let t = i as f32 / SR;
            let x = (t * 8_000.0 * core::f32::consts::TAU).sin();
            out.push(f.process(x));
        }
        let tail = &out[2048..];
        assert!(rms(tail) < 0.2, "lowpass let highs through: {}", rms(tail));
    }

    #[test]
    fn oscillator_stays_bounded() {
        for wave in Waveform::ALL {
            let mut o = Osc::new(SR);
            o.set_wave(wave);
            o.reset(0.0);
            let inc = 440.0 / SR;
            for i in 0..20_000 {
                let s = o.tick(inc);
                assert!(s.is_finite(), "{wave:?} non-finite at {i}");
                assert!(s.abs() <= 1.5, "{wave:?} out of range: {s}");
            }
        }
    }

    #[test]
    fn oscillator_saw_is_bandlimited_and_loud() {
        let mut o = Osc::new(SR);
        o.set_wave(Waveform::Saw);
        o.reset(0.0);
        let mut buf = Vec::with_capacity(4096);
        for _ in 0..4096 {
            buf.push(o.tick(220.0 / SR));
        }
        assert!(rms(&buf) > 0.3, "saw too quiet: {}", rms(&buf));
    }

    #[test]
    fn synth_voice_plays_and_releases() {
        let mut v = SynthVoice::new(SR);
        let s = SynthSettings::default();
        v.note_on(60, 100, &s);
        assert!(v.is_active());
        let mut buf = Vec::with_capacity(4096);
        for _ in 0..4096 {
            buf.push(v.tick(&s));
        }
        assert!(rms(&buf) > 1e-3, "voice silent: {}", rms(&buf));
        v.note_off();
        for _ in 0..(SR as usize * 2) {
            v.tick(&s);
        }
        assert!(!v.is_active(), "voice should be inactive after release");
    }

    #[test]
    fn synth_voice_starts_at_zero_phase() {
        let mut v = SynthVoice::new(SR);
        let s = SynthSettings {
            osc: [
                fs_model::OscSettings {
                    wave: Waveform::Sine,
                    level: 1.0,
                    ..Default::default()
                },
                fs_model::OscSettings {
                    level: 0.0,
                    ..Default::default()
                },
            ],
            amp_env: Envelope {
                attack: 0.01,
                decay: 0.01,
                sustain: 1.0,
                release: 0.1,
                vel_sens: 0.0,
            },
            filter: fs_model::FilterSettings {
                cutoff: 1.0,
                env_amount: 0.0,
                ..Default::default()
            },
            ..Default::default()
        };
        v.note_on(69, 127, &s);
        let first = v.tick(&s);
        assert!(first.abs() < 1e-3, "first sample should be ~0, got {first}");
    }

    #[test]
    fn every_drum_kind_sounds_then_goes_silent() {
        for kind in DrumKind::ALL {
            let settings = DrumSettings {
                kind,
                tone: 0.5,
                decay: 0.4,
                gain: 1.0,
            };
            let mut d = DrumVoice::new(SR);
            d.trigger(&settings);
            assert!(d.is_active(), "{kind:?} did not start");
            let mut buf = Vec::with_capacity(4096);
            for _ in 0..4096 {
                let s = d.tick(&settings);
                assert!(s.is_finite(), "{kind:?} produced non-finite output");
                buf.push(s);
            }
            assert!(rms(&buf) > 1e-4, "{kind:?} was silent, rms {}", rms(&buf));

            // long enough for the slowest drum (cymbal with decay 1.0)
            let long = DrumSettings {
                kind,
                tone: 0.5,
                decay: 1.0,
                gain: 1.0,
            };
            let mut d = DrumVoice::new(SR);
            d.trigger(&long);
            for _ in 0..(SR as usize * 10) {
                d.tick(&long);
            }
            assert!(!d.is_active(), "{kind:?} never went inactive");
        }
    }

    #[test]
    fn drum_decay_parameter_changes_length() {
        let short = DrumSettings {
            kind: DrumKind::HatOpen,
            tone: 0.5,
            decay: 0.0,
            gain: 1.0,
        };
        let long = DrumSettings {
            kind: DrumKind::HatOpen,
            tone: 0.5,
            decay: 1.0,
            gain: 1.0,
        };
        let mut a = DrumVoice::new(SR);
        let mut b = DrumVoice::new(SR);
        a.trigger(&short);
        b.trigger(&long);
        let n = ((SR as usize) / 2).min(1 << 20);
        let mut ea = 0.0;
        let mut eb = 0.0;
        for _ in 0..n {
            ea += a.tick(&short).abs();
            eb += b.tick(&long).abs();
        }
        assert!(
            eb > ea,
            "longer decay should carry more energy ({eb} vs {ea})"
        );
    }

    #[test]
    fn sampler_plays_buffer() {
        let mut s = Sampler::new(SR);
        let mut data = Vec::with_capacity(1000);
        for i in 0..1000 {
            data.push((i as f32 / SR * 440.0 * core::f32::consts::TAU).sin());
        }
        s.load(data);
        assert_eq!(s.len(), 1000);
        let settings = SamplerSettings {
            amp_env: Envelope {
                attack: 0.001,
                decay: 0.001,
                sustain: 1.0,
                release: 0.01,
                vel_sens: 0.0,
            },
            ..Default::default()
        };
        s.note_on(60, 127, &settings);
        assert!(s.is_active());
        let mut buf = Vec::with_capacity(500);
        for _ in 0..500 {
            buf.push(s.tick(&settings));
        }
        assert!(rms(&buf) > 0.1, "sampler silent: {}", rms(&buf));
        for _ in 0..5000 {
            s.tick(&settings);
        }
        assert!(!s.is_active(), "sampler should stop at buffer end");
    }

    #[test]
    fn sampler_reverse_plays() {
        let mut s = Sampler::new(SR);
        s.load(vec![1.0, 0.0, 0.0, 0.0]);
        let settings = SamplerSettings {
            reverse: true,
            amp_env: Envelope {
                attack: 0.0001,
                decay: 0.0001,
                sustain: 1.0,
                release: 0.001,
                vel_sens: 0.0,
            },
            ..Default::default()
        };
        s.note_on(60, 127, &settings);
        let first = s.tick(&settings);
        assert!(
            first.abs() < 1e-3,
            "reverse should start at the end, got {first}"
        );
    }

    #[test]
    fn reverb_and_delay_stay_finite() {
        let mut rv = Reverb::new(SR);
        rv.set_params(0.5, [0.9, 0.3, 0.5, 0.0]);
        let mut last = 0.0;
        for i in 0..40_000 {
            let x = if i < 4_000 {
                (i as f32 * 0.05).sin() * 0.8
            } else {
                0.0
            };
            last = rv.process(x);
            assert!(last.is_finite(), "reverb non-finite at {i}");
        }
        // tail must still exist after input stops (proves it is a reverb)
        assert!(last.abs() > 1e-5, "reverb tail died instantly: {last}");

        let mut dl = Delay::new(SR);
        dl.set_params(0.5, [0.2, 0.6, 0.3, 0.0]);
        for i in 0..40_000 {
            let x = if i < 2_000 {
                (i as f32 * 0.1).sin() * 0.8
            } else {
                0.0
            };
            let y = dl.process(x);
            assert!(y.is_finite(), "delay non-finite at {i}");
        }
    }

    #[test]
    fn compressor_reduces_loud_signal() {
        let mut c = Compressor::new(SR);
        c.set_params(1.0, [0.1, 0.9, 0.0, 0.1]);
        let mut out = Vec::with_capacity(20_000);
        for i in 0..20_000 {
            let x = (i as f32 * 440.0 / SR * core::f32::consts::TAU).sin() * 0.9;
            out.push(c.process(x));
        }
        let tail = &out[10_000..];
        let out_rms = rms(tail);
        assert!(
            out_rms < 0.9 * 0.707,
            "compressor did not reduce: {out_rms}"
        );
        assert!(c.gain() < 1.0, "gain reduction not applied: {}", c.gain());
    }

    #[test]
    fn all_effect_kinds_finite_and_mixed() {
        for kind in EffectKind::ALL {
            let mut st = EffectState::make(kind, SR);
            assert_eq!(st.kind(), kind);
            st.set_params(0.5, [0.5; 4]);
            for i in 0..10_000 {
                let x = (i as f32 * 220.0 / SR * core::f32::consts::TAU).sin() * 0.5;
                let y = st.process(x);
                assert!(y.is_finite(), "{kind:?} non-finite at {i}");
            }
            st.reset();
            let z = st.process(0.0);
            assert!(z.is_finite());
        }
    }

    #[test]
    fn apply_effect_respects_enabled_flag() {
        let mut st = EffectState::make(EffectKind::Distortion, SR);
        let mut fx = Effect::new(EffectKind::Distortion);
        fx.enabled = false;
        assert_eq!(apply_effect(&fx, &mut st, 0.42), 0.42);
        fx.enabled = true;
        fx.mix = 0.0;
        assert!((apply_effect(&fx, &mut st, 0.42) - 0.42).abs() < 1e-6);
    }

    #[test]
    fn apply_effect_rebuilds_on_kind_change() {
        let mut st = EffectState::make(EffectKind::Reverb, SR);
        let fx = Effect::new(EffectKind::Bitcrush);
        let y = apply_effect(&fx, &mut st, 0.5);
        assert!(y.is_finite());
        assert_eq!(st.kind(), EffectKind::Bitcrush);
    }

    #[test]
    fn no_nan_with_extreme_params() {
        for kind in EffectKind::ALL {
            let mut st = EffectState::make(kind, SR);
            st.set_params(1.0, [1.0, 1.0, 1.0, 1.0]);
            for i in 0..5_000 {
                let x = if i % 3 == 0 {
                    f32::INFINITY
                } else {
                    (i as f32 * 0.01).sin() * 2.0
                };
                let y = st.process(x);
                assert!(y.is_finite(), "{kind:?} broke on {x}");
            }
        }
    }
}
