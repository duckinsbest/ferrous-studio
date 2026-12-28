//! # fs-stems — pure-DSP source separation
//!
//! Splits a stereo mix into four mono stems — **vocals, drums, bass, other** —
//! using nothing but classical signal processing. No neural network, no ONNX
//! runtime, no external crates, no `unsafe`.
//!
//! ```text
//!   mid ──► STFT ──► HPSS ─┬─► percussive ────────────────────────► drums
//!                          └─► harmonic ──┬─► centre pull ────────► vocals
//!                                         └─► residual ──┬─► LR4 ─► bass
//!                                                        └─► rest ► other
//! ```
//!
//! ## What it is and is not
//!
//! **Classical DSP separation; below neural-network quality;
//! energy-conserving.** Those three clauses are the whole honest summary.
//!
//! * *Classical DSP* — median-filter harmonic/percussive separation, a
//!   coherence-based centre pull, and a Linkwitz-Riley 4th-order low-pass.
//! * *Below neural-network quality* — this will not match Demucs. It separates
//!   *sustained from transient* and *centred from wide*, not *voice from
//!   instrument*. Sibilance lands in drums, centred guitars land in vocals, low
//!   toms land in bass. Artefacts are audible by design of the method.
//! * *Energy-conserving* — the four stems sum back to the mono mid signal with
//!   measured error around `-130 dB`. Nothing is invented, nothing is lost.
//!   That is a property most neural separators do not have.
//!
//! ## Modules
//!
//! | module | what it does |
//! |---|---|
//! | [`stft`] | radix-2 FFT, Hann window, COLA-normalised analysis/synthesis |
//! | [`hpss`] | median-filter harmonic/percussive split with Wiener masks |
//! | [`center`] | coherence-based centre-channel (vocal) extraction |
//! | [`bass`] | Linkwitz-Riley 4th-order low-pass, complementary residual |
//! | [`separator`] | the pipeline, [`separator::Separation`], WAV writing |
//! | [`ml`] | the ONNX seam — a trait, not a fake implementation |
//! | [`plugin`] | `studio.ferrous.stem_separator`, `studio.ferrous.stem_player` |
//!
//! ## Quick start
//!
//! ```
//! use fs_stems::separator::{separate_stereo, SeparationOptions, Stem};
//!
//! let sr = 48_000u32;
//! let n = 4_800usize;
//! let left: Vec<f32> = (0..n)
//!     .map(|i| 0.4 * ((i as f32 / sr as f32) * 440.0 * std::f32::consts::TAU).sin())
//!     .collect();
//! let right = left.clone();
//!
//! let sep = separate_stereo(&left, &right, sr, &SeparationOptions::default());
//! assert_eq!(sep.stems[Stem::Vocals.index()].len(), n);
//!
//! // Energy conservation: the stems rebuild the mono mid signal.
//! let sum = sep.mixdown();
//! for i in 0..n {
//!     let mid = (left[i] + right[i]) * 0.5;
//!     assert!((sum[i] - mid).abs() < 1e-4);
//! }
//! ```
//!
//! ## Cost
//!
//! At the default `4096 / 1024` geometry the dominant cost is the median
//! filters: `O(frames · bins · kernel)`. A one-minute stereo file at 48 kHz
//! takes a few seconds in a release build. Everything allocates up front per
//! call; the plugins pre-allocate their capture buffers in `prepare`.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![warn(rust_2018_idioms)]

pub mod bass;
pub mod center;
pub mod hpss;
pub mod ml;
pub mod plugin;
pub mod separator;
pub mod stft;

pub use plugin::register_all;
pub use separator::{
    read_stem_wav, separate_mono, separate_stereo, write_stem_wav, Separation, SeparationOptions,
    Stem,
};

/// Glue for the Ferrous Studio project model ([`fs_model`]).
///
/// Turns a [`Separation`] into four [`fs_model::Channel`]s so the host can drop
/// stems straight into the channel rack without inventing its own mapping.
pub mod host {
    use super::{Separation, Stem};
    use fs_model::{Channel, ChannelKind, SamplerSettings, MAX_MIXER_TRACKS};

    /// Channel colour for each stem, matching the model's muted palette.
    pub const fn stem_color(stem: Stem) -> [u8; 3] {
        match stem {
            Stem::Vocals => [232, 168, 124],
            Stem::Drums => [198, 112, 104],
            Stem::Bass => [214, 178, 106],
            Stem::Other => [138, 158, 140],
        }
    }

    /// Default fader position for each stem.
    pub const fn stem_volume(stem: Stem) -> f32 {
        match stem {
            Stem::Vocals => 0.85,
            Stem::Drums => 0.80,
            Stem::Bass => 0.78,
            Stem::Other => 0.65,
        }
    }

    /// Builds one model channel per stem.
    ///
    /// `first_id` is the channel id of the first stem; ids increase by one per
    /// stem. Mixer tracks are assigned round-robin from `first_track` and wrap
    /// at [`MAX_MIXER_TRACKS`], so a bad `first_track` cannot produce an
    /// out-of-range index.
    pub fn stem_channels(sep: &Separation, first_id: u32, first_track: usize) -> Vec<Channel> {
        let frames = sep.frames();
        Stem::ALL
            .iter()
            .enumerate()
            .map(|(i, stem)| {
                let mut ch = Channel::new(
                    first_id.wrapping_add(i as u32),
                    format!("{} ({})", title(stem.label()), sep.sample_rate),
                    ChannelKind::Sampler(SamplerSettings {
                        path: None,
                        gain: stem_volume(*stem),
                        ..Default::default()
                    }),
                );
                ch.volume = stem_volume(*stem);
                ch.color = stem_color(*stem);
                ch.mixer_track = (first_track + i) % MAX_MIXER_TRACKS;
                // A stem is one long sample: full length, played once.
                if let ChannelKind::Sampler(s) = &mut ch.kind {
                    s.start = 0.0;
                    s.end = if frames == 0 { 0.0 } else { 1.0 };
                }
                ch
            })
            .collect()
    }

    fn title(s: &str) -> String {
        let mut c = s.chars();
        match c.next() {
            Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
            None => String::new(),
        }
    }
}

/// Crate version, for host diagnostics.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// One-line description of the separation method, suitable for a UI tooltip.
///
/// Deliberately blunt: users deserve to know this is not a neural separator.
pub const QUALITY_NOTE: &str =
    "classical DSP separation (HPSS + centre pull + LR4); below neural-network quality; \
     energy-conserving";

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::PI;

    const SR: u32 = 48_000;

    fn energy(x: &[f32]) -> f64 {
        x.iter().map(|v| (*v as f64) * (*v as f64)).sum()
    }

    fn db(ratio: f64) -> f64 {
        20.0 * ratio.max(1e-30).log10()
    }

    /// A realistic-ish mix: bass line, chordal pad, drum hits, centred vocal,
    /// some stereo width.
    fn synthetic_mix(n: usize) -> (Vec<f32>, Vec<f32>) {
        let mut l = vec![0.0f32; n];
        let mut r = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f32 / SR as f32;

            let bass = 0.30 * (2.0 * PI * 82.41 * t).sin();
            let pad_l = 0.10 * (2.0 * PI * 329.63 * t).sin() + 0.06 * (2.0 * PI * 392.0 * t).sin();
            let pad_r =
                0.10 * (2.0 * PI * 329.63 * t + 0.4).sin() + 0.06 * (2.0 * PI * 415.3 * t).sin();
            let voice = 0.22 * (2.0 * PI * 220.0 * t).sin()
                + 0.10 * (2.0 * PI * 440.0 * t).sin()
                + 0.05 * (2.0 * PI * 660.0 * t).sin();
            let kick = if i % (SR as usize / 2) == 0 {
                0.55
            } else {
                0.0
            };
            let hat = if i % (SR as usize / 8) == 0 {
                0.12
            } else {
                0.0
            };

            l[i] = bass + pad_l + voice + kick + hat;
            r[i] = bass + pad_r + voice + kick + hat;
        }
        (l, r)
    }

    #[test]
    fn crate_contract_energy_conservation() {
        let n = (SR as usize) * 2;
        let (l, r) = synthetic_mix(n);
        let sep = separate_stereo(&l, &r, SR, &SeparationOptions::default());

        assert_eq!(sep.frames(), n);
        assert!(sep.is_finite());
        assert_eq!(sep.sample_rate, SR);

        let mid: Vec<f32> = l.iter().zip(&r).map(|(a, b)| (a + b) * 0.5).collect();
        let sum = sep.mixdown();
        let err: f64 = sum
            .iter()
            .zip(&mid)
            .map(|(a, b)| {
                let d = (*a - *b) as f64;
                d * d
            })
            .sum();
        let rel = (err / energy(&mid).max(1e-30)).sqrt();
        assert!(
            db(rel) < -40.0,
            "energy conservation failed: {:.1} dB",
            db(rel)
        );
        println!("[contract] energy conservation: {:.1} dB", db(rel));
    }

    #[test]
    fn crate_contract_all_presets_conserve_energy() {
        let n = 16_384usize;
        let (l, r) = synthetic_mix(n);
        let mid: Vec<f32> = l.iter().zip(&r).map(|(a, b)| (a + b) * 0.5).collect();
        for (name, opts) in [
            ("fast", SeparationOptions::fast()),
            ("normal", SeparationOptions::default()),
        ] {
            let sep = separate_stereo(&l, &r, SR, &opts);
            let err: f64 = sep
                .mixdown()
                .iter()
                .zip(&mid)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum();
            let rel = (err / energy(&mid).max(1e-30)).sqrt();
            assert!(db(rel) < -40.0, "{name}: {:.1} dB", db(rel));
        }
    }

    #[test]
    fn crate_contract_no_stem_is_silent_on_real_content() {
        let n = (SR as usize) * 2;
        let (l, r) = synthetic_mix(n);
        let sep = separate_stereo(&l, &r, SR, &SeparationOptions::default());
        for s in Stem::ALL {
            let e = energy(sep.stem(s));
            assert!(e > 0.0, "{:?} is silent", s);
        }
    }

    #[test]
    fn crate_contract_version_and_note() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
        assert!(QUALITY_NOTE.contains("classical DSP"));
        assert!(QUALITY_NOTE.contains("below neural-network quality"));
        assert!(QUALITY_NOTE.contains("energy-conserving"));
    }

    #[test]
    fn crate_contract_truncated_input_never_panics() {
        let opts = SeparationOptions::fast();
        for len in [0usize, 1, 2, 3, 17, 100, 1_023, 1_024, 4_095] {
            let l: Vec<f32> = (0..len).map(|i| (i as f32 * 0.03).sin()).collect();
            let r: Vec<f32> = (0..len).map(|i| (i as f32 * 0.05).cos()).collect();
            let sep = separate_stereo(&l, &r, SR, &opts);
            assert_eq!(sep.frames(), len);
            assert!(sep.is_finite(), "len {len}");
        }
    }

    #[test]
    fn crate_contract_wav_roundtrip_via_public_api() {
        let dir = std::env::temp_dir().join("fs-stems-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("contract.wav");

        let n = 2_000usize;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        write_stem_wav(&x, SR, &path).unwrap();
        let (back, sr) = read_stem_wav(&path).unwrap();
        assert_eq!(sr, SR);
        assert_eq!(back.len(), n);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn crate_contract_plugins_register() {
        let mut reg = fs_plugin_api::Registry::new();
        assert_eq!(plugin::register_all(&mut reg), 2);
        assert_eq!(reg.len(), 2);
    }

    #[test]
    fn host_channels_are_built_for_every_stem() {
        let n = 4_096usize;
        let (l, r) = synthetic_mix(n);
        let sep = separate_stereo(&l, &r, SR, &SeparationOptions::fast());
        let chans = host::stem_channels(&sep, 10, 2);
        assert_eq!(chans.len(), 4);
        for (i, ch) in chans.iter().enumerate() {
            assert_eq!(ch.id, 10 + i as u32);
            assert_eq!(ch.mixer_track, 2 + i);
            assert!(ch.volume > 0.0 && ch.volume <= 1.0);
            assert_ne!(ch.color, [0, 0, 0]);
            assert!(ch.name.contains("48000"));
        }
        assert_eq!(chans[0].name, "Vocals (48000)");
        assert_eq!(chans[3].name, "Other (48000)");

        // Wrapping mixer index stays in range.
        let chans = host::stem_channels(&sep, 0, fs_model::MAX_MIXER_TRACKS - 1);
        for ch in &chans {
            assert!(ch.mixer_track < fs_model::MAX_MIXER_TRACKS);
        }
    }
}
