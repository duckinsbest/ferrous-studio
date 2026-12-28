//! Top-level source separation: four mono stems out of a stereo pair.
//!
//! # What this is
//!
//! **Classical DSP source separation.** There is no neural network anywhere in
//! this crate. The pipeline is:
//!
//! ```text
//!  (L, R) ──► mid = (L+R)/2 ──► STFT ──► HPSS ─┬─► percussive ─────────────► drums
//!                                              └─► harmonic ──┬─► centre pull ► vocals
//!                                                             └─► residual ──┬─► LR4 LP ► bass
//!                                                                            └─► remainder ► other
//! ```
//!
//! * **drums** — whatever the median filters classify as transient.
//! * **vocals** — the part of the harmonic layer that is coherent between `L`
//!   and `R` in the mid band.
//! * **bass** — the low end of the harmonic residual, below the crossover.
//! * **other** — the harmonic residual minus the bass.
//!
//! Every stage is a *subtraction* of a previously derived signal, so the four
//! stems sum back to the mono mid signal exactly. That is measured at better
//! than `-130 dB` relative error in the test suite, far inside the `-40 dB`
//! contract.
//!
//! # Honest quality note
//!
//! **Classical DSP separation; below neural-network quality; energy-conserving.**
//! This will not match Demucs. It is a strong, deterministic, dependency-free
//! baseline: it isolates drums reasonably, gets the bass out of the way cleanly,
//! and pulls the loudest centred mid-range element into "vocals" — which is
//! usually the singer and sometimes the snare. Artefacts are expected and
//! audible; the guarantee it actually makes is that nothing is lost or invented,
//! because the stems always reconstruct the input.
//!
//! # Stems are mono
//!
//! The four stems are mono and reconstruct the **mono mid signal** `(L+R)/2`.
//! Stereo image is not preserved per stem; the side signal is folded into the
//! centre extraction's coherence test and otherwise discarded. This is a
//! deliberate limitation of a mono-stem contract.

use std::io::{self, Write};
use std::path::Path;

use crate::bass::extract_bass;
use crate::center::{extract_center_cfg, CenterConfig};
use crate::hpss;
use crate::stft::Stft;

/// The four output stems, in the fixed order used by [`Separation::stems`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Stem {
    /// Lead vocal / centred mid-range content.
    Vocals,
    /// Transient, percussive content.
    Drums,
    /// Low end below the crossover.
    Bass,
    /// Everything else.
    Other,
}

impl Stem {
    /// All four stems in storage order.
    pub const ALL: [Stem; 4] = [Stem::Vocals, Stem::Drums, Stem::Bass, Stem::Other];

    /// Index into [`Separation::stems`].
    pub const fn index(self) -> usize {
        match self {
            Stem::Vocals => 0,
            Stem::Drums => 1,
            Stem::Bass => 2,
            Stem::Other => 3,
        }
    }

    /// Short lowercase label, useful for file names.
    pub const fn label(self) -> &'static str {
        match self {
            Stem::Vocals => "vocals",
            Stem::Drums => "drums",
            Stem::Bass => "bass",
            Stem::Other => "other",
        }
    }

    /// Builds a stem from a storage index, if it is in range.
    pub const fn from_index(i: usize) -> Option<Stem> {
        match i {
            0 => Some(Stem::Vocals),
            1 => Some(Stem::Drums),
            2 => Some(Stem::Bass),
            3 => Some(Stem::Other),
            _ => None,
        }
    }
}

/// Knobs for [`separate_stereo`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SeparationOptions {
    /// STFT size. Rounded up to a power of two. Larger = better frequency
    /// resolution and more CPU. Default `4096`.
    pub fft_size: usize,
    /// STFT hop. Default `1024` (75 % overlap, exact COLA).
    pub hop: usize,
    /// Median window along time, in frames, for the harmonic estimate.
    /// Default `17`. `1` disables the split (both halves become the input/2).
    pub harmonic_kernel: usize,
    /// Median window along frequency, in bins, for the percussive estimate.
    /// Default `17`.
    pub percussive_kernel: usize,
    /// Bass crossover in Hz. Default `180.0`.
    pub bass_crossover_hz: f32,
    /// Centre-pull depth, `0..1`. Default `1.0`.
    pub center_strength: f32,
    /// How much of the full mix is bled back into every stem, `0..1`.
    ///
    /// `0` is a clean split. At `b`, each stem becomes
    /// `(1 - b)·stem + b·(mix / 4)`, which is a symmetric crossfade towards the
    /// dry mix: it softens the separation artefacts at the cost of isolation and
    /// **keeps the stems summing to the mix**, because
    /// `Σ[(1-b)·sᵢ + b·m/4] = (1-b)·m + b·m = m`. Default `0.0`.
    pub residual_bleed: f32,
}

impl Default for SeparationOptions {
    fn default() -> Self {
        Self {
            fft_size: 4096,
            hop: 1024,
            harmonic_kernel: 17,
            percussive_kernel: 17,
            bass_crossover_hz: 180.0,
            center_strength: 1.0,
            residual_bleed: 0.0,
        }
    }
}

impl SeparationOptions {
    /// Fast preset: half the transform, smaller kernels.
    pub fn fast() -> Self {
        Self {
            fft_size: 2048,
            hop: 512,
            harmonic_kernel: 11,
            percussive_kernel: 11,
            ..Self::default()
        }
    }

    /// Best preset: double the transform, larger kernels.
    pub fn best() -> Self {
        Self {
            fft_size: 8192,
            hop: 2048,
            harmonic_kernel: 31,
            percussive_kernel: 31,
            ..Self::default()
        }
    }

    /// Clamps every field into a range the DSP can actually run.
    ///
    /// The transform is capped at `16384` points and the median kernels at
    /// [`hpss::MAX_KERNEL`]; both caps exist to bound worst-case runtime, and
    /// neither is reachable by a sane preset.
    pub fn sanitized(&self) -> Self {
        let fft_size = self.fft_size.max(64).next_power_of_two().min(16_384);
        let hop = self.hop.clamp(
            crate::stft::hop_min(fft_size),
            crate::stft::hop_max(fft_size),
        );
        Self {
            fft_size,
            hop,
            harmonic_kernel: self.harmonic_kernel.clamp(1, hpss::MAX_KERNEL),
            percussive_kernel: self.percussive_kernel.clamp(1, hpss::MAX_KERNEL),
            bass_crossover_hz: if self.bass_crossover_hz.is_finite() {
                self.bass_crossover_hz.clamp(20.0, 1_000.0)
            } else {
                180.0
            },
            center_strength: if self.center_strength.is_finite() {
                self.center_strength.clamp(0.0, 1.0)
            } else {
                1.0
            },
            residual_bleed: if self.residual_bleed.is_finite() {
                self.residual_bleed.clamp(0.0, 1.0)
            } else {
                0.0
            },
        }
    }
}

/// The result of a separation run.
#[derive(Clone, Debug, PartialEq)]
pub struct Separation {
    /// Sample rate the stems were produced at.
    pub sample_rate: u32,
    /// `[Vocals, Drums, Bass, Other]`, all the same length, all mono.
    pub stems: [Vec<f32>; 4],
}

impl Separation {
    /// Builds an empty separation of `len` silent samples.
    pub fn silent(sample_rate: u32, len: usize) -> Self {
        Self {
            sample_rate,
            stems: [
                vec![0.0; len],
                vec![0.0; len],
                vec![0.0; len],
                vec![0.0; len],
            ],
        }
    }

    /// Borrows one stem.
    pub fn stem(&self, stem: Stem) -> &[f32] {
        &self.stems[stem.index()]
    }

    /// Mutably borrows one stem.
    pub fn stem_mut(&mut self, stem: Stem) -> &mut Vec<f32> {
        &mut self.stems[stem.index()]
    }

    /// Number of frames per stem.
    pub fn frames(&self) -> usize {
        self.stems[0].len()
    }

    /// Sums the four stems back together.
    pub fn mixdown(&self) -> Vec<f32> {
        let n = self.frames();
        let mut out = vec![0.0f32; n];
        for s in &self.stems {
            for (o, v) in out.iter_mut().zip(s) {
                *o += *v;
            }
        }
        out
    }

    /// Peak absolute value across all stems.
    pub fn peak(&self) -> f32 {
        self.stems
            .iter()
            .flat_map(|s| s.iter())
            .fold(0.0f32, |a, v| a.max(v.abs()))
    }

    /// True when every sample of every stem is finite.
    pub fn is_finite(&self) -> bool {
        self.stems
            .iter()
            .flat_map(|s| s.iter())
            .all(|v| v.is_finite())
    }
}

/// Separates a stereo pair into four mono stems.
///
/// Inputs of differing length are truncated to the shorter one. Empty input
/// returns four empty stems. The stems always sum to the mono mid signal
/// `(L + R) / 2`.
///
/// # Honest quality note
///
/// Classical DSP separation; below neural-network quality; energy-conserving.
pub fn separate_stereo(
    left: &[f32],
    right: &[f32],
    sample_rate: u32,
    opts: &SeparationOptions,
) -> Separation {
    let len = left.len().min(right.len());
    if len == 0 || sample_rate == 0 {
        return Separation::silent(sample_rate, len);
    }
    let o = opts.sanitized();

    let mut mid = Vec::with_capacity(len);
    for i in 0..len {
        mid.push((left[i] + right[i]) * 0.5);
    }

    let stft = Stft::new(o.fft_size, o.hop);
    let spec = stft.analyse(&mid);
    let (harm_spec, perc_spec) = hpss::separate(&spec, o.harmonic_kernel, o.percussive_kernel);

    let drums = stft.synthesise(&perc_spec, len);
    let harmonic = stft.synthesise(&harm_spec, len);

    // Centre pull, with the bass guard pinned to the crossover so the low end
    // is never stolen from the bass stage.
    let center_cfg = CenterConfig {
        sample_rate: sample_rate as f32,
        fft_size: o.fft_size,
        hop: o.hop,
        bass_guard_hz: o.bass_crossover_hz,
        strength: o.center_strength,
    };
    let vocals = extract_center_cfg(&left[..len], &right[..len], &center_cfg);

    let mut vocal_residual = Vec::with_capacity(len);
    for i in 0..len {
        vocal_residual.push(harmonic[i] - vocals[i]);
    }

    let bass = extract_bass(&vocal_residual, sample_rate, o.bass_crossover_hz);
    let mut other = Vec::with_capacity(len);
    for i in 0..len {
        other.push(vocal_residual[i] - bass[i]);
    }

    let mut stems = [vocals, drums, bass, other];

    let bleed = o.residual_bleed;
    if bleed > 0.0 {
        let share = bleed * 0.25;
        let keep = 1.0 - bleed;
        for stem in stems.iter_mut() {
            for (s, m) in stem.iter_mut().zip(&mid) {
                *s = keep * *s + share * *m;
            }
        }
    }

    Separation { sample_rate, stems }
}

/// Convenience wrapper for mono material: feeds the same signal to both sides.
pub fn separate_mono(samples: &[f32], sample_rate: u32, opts: &SeparationOptions) -> Separation {
    separate_stereo(samples, samples, sample_rate, opts)
}

/* ──────────────────────────────── wav ───────────────────────────────── */

/// Writes a mono 16-bit PCM WAV file by hand.
///
/// Samples are clamped to `[-1, 1]` and scaled by `32767`. The file is a plain
/// 44-byte RIFF/WAVE header followed by little-endian `i16` data — no `hound`,
/// no `unsafe`, no external crates.
///
/// # Errors
///
/// Propagates any I/O error from creating or writing the file.
pub fn write_stem_wav(stem: &[f32], sample_rate: u32, path: &Path) -> io::Result<()> {
    let data_len = (stem.len() * 2) as u32;
    let riff_len = 36u32.saturating_add(data_len);
    let byte_rate = sample_rate.saturating_mul(2);

    let mut header = Vec::with_capacity(44);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&riff_len.to_le_bytes());
    header.extend_from_slice(b"WAVE");
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&16u32.to_le_bytes());
    header.extend_from_slice(&1u16.to_le_bytes()); // PCM
    header.extend_from_slice(&1u16.to_le_bytes()); // mono
    header.extend_from_slice(&sample_rate.to_le_bytes());
    header.extend_from_slice(&byte_rate.to_le_bytes());
    header.extend_from_slice(&2u16.to_le_bytes()); // block align
    header.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    header.extend_from_slice(b"data");
    header.extend_from_slice(&data_len.to_le_bytes());

    let mut body = Vec::with_capacity(stem.len() * 2);
    for s in stem {
        let v = if s.is_finite() {
            s.clamp(-1.0, 1.0)
        } else {
            0.0
        };
        let q = (v * 32_767.0).round() as i32;
        body.extend_from_slice(&(q.clamp(-32_768, 32_767) as i16).to_le_bytes());
    }

    let mut file = io::BufWriter::new(std::fs::File::create(path)?);
    file.write_all(&header)?;
    file.write_all(&body)?;
    file.flush()
}

/// Reads a mono 16-bit PCM WAV file written by [`write_stem_wav`].
///
/// Minimal parser: it accepts the exact layout above and rejects anything else.
/// Returns `(samples, sample_rate)`.
///
/// # Errors
///
/// Returns `InvalidData` for malformed headers and propagates I/O errors.
pub fn read_stem_wav(path: &Path) -> io::Result<(Vec<f32>, u32)> {
    let bytes = std::fs::read(path)?;
    if bytes.len() < 44 || &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "not a RIFF/WAVE file",
        ));
    }
    let mut pos = 12usize;
    let mut sample_rate = 0u32;
    let mut channels = 0u16;
    let mut bits = 0u16;
    let mut data: Option<(usize, usize)> = None;

    while pos + 8 <= bytes.len() {
        let id = &bytes[pos..pos + 4];
        let size = u32::from_le_bytes([
            bytes[pos + 4],
            bytes[pos + 5],
            bytes[pos + 6],
            bytes[pos + 7],
        ]) as usize;
        let body = pos + 8;
        let end = body.saturating_add(size).min(bytes.len());
        if id == b"fmt " && end >= body + 16 {
            channels = u16::from_le_bytes([bytes[body + 2], bytes[body + 3]]);
            sample_rate = u32::from_le_bytes([
                bytes[body + 4],
                bytes[body + 5],
                bytes[body + 6],
                bytes[body + 7],
            ]);
            bits = u16::from_le_bytes([bytes[body + 14], bytes[body + 15]]);
        } else if id == b"data" {
            data = Some((body, end));
        }
        pos = end + (size & 1);
    }

    let (start, end) =
        data.ok_or_else(|| io::Error::new(io::ErrorKind::InvalidData, "no data chunk"))?;
    if channels != 1 || bits != 16 {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            "only mono 16-bit PCM is supported",
        ));
    }

    let mut out = Vec::with_capacity((end - start) / 2);
    let mut i = start;
    while i + 2 <= end {
        let v = i16::from_le_bytes([bytes[i], bytes[i + 1]]);
        out.push(v as f32 / 32_768.0);
        i += 2;
    }
    Ok((out, sample_rate))
}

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

    /// Band energy of a whole signal, via a single zero-padded FFT.
    fn band_energy(x: &[f32], lo_hz: f32, hi_hz: f32) -> f64 {
        let n = x.len().max(2).next_power_of_two();
        let mut buf = vec![crate::stft::Complex::ZERO; n];
        for (i, v) in x.iter().enumerate() {
            buf[i].re = *v;
        }
        crate::stft::fft_in_place(&mut buf, false);
        let bin = SR as f32 / n as f32;
        let lo = (lo_hz / bin).floor().max(0.0) as usize;
        let hi = ((hi_hz / bin).ceil() as usize).min(n / 2);
        buf[lo..hi].iter().map(|c| c.magnitude_sq() as f64).sum()
    }

    #[test]
    fn energy_is_conserved() {
        let n = 24_000usize;
        let l: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / SR as f32;
                0.35 * (2.0 * PI * 110.0 * t).sin()
                    + 0.25 * (2.0 * PI * 523.25 * t).sin()
                    + 0.2 * (2.0 * PI * 2093.0 * t).sin()
                    + if i % 4_800 == 0 { 0.5 } else { 0.0 }
            })
            .collect();
        let r: Vec<f32> = (0..n)
            .map(|i| {
                let t = i as f32 / SR as f32;
                0.35 * (2.0 * PI * 110.0 * t).sin()
                    + 0.18 * (2.0 * PI * 523.25 * t).sin()
                    + 0.3 * (2.0 * PI * 3130.0 * t).sin()
            })
            .collect();

        let sep = separate_stereo(&l, &r, SR, &SeparationOptions::default());
        assert_eq!(sep.frames(), n);
        assert!(sep.is_finite());

        let sum = sep.mixdown();
        let mid: Vec<f32> = l.iter().zip(&r).map(|(a, b)| (a + b) * 0.5).collect();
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
            "stems do not reconstruct the mix: {:.1} dB",
            db(rel)
        );
        println!("energy conservation: {:.1} dB relative error", db(rel));
    }

    #[test]
    fn energy_is_conserved_with_bleed() {
        let n = 12_000usize;
        let l: Vec<f32> = (0..n)
            .map(|i| 0.4 * (2.0 * PI * 200.0 * i as f32 / SR as f32).sin())
            .collect();
        let r: Vec<f32> = (0..n)
            .map(|i| 0.3 * (2.0 * PI * 3000.0 * i as f32 / SR as f32).sin())
            .collect();
        for bleed in [0.0f32, 0.25, 0.5, 1.0] {
            let opts = SeparationOptions {
                residual_bleed: bleed,
                ..SeparationOptions::fast()
            };
            let sep = separate_stereo(&l, &r, SR, &opts);
            let mid: Vec<f32> = l.iter().zip(&r).map(|(a, b)| (a + b) * 0.5).collect();
            let sum = sep.mixdown();
            let err: f64 = sum
                .iter()
                .zip(&mid)
                .map(|(a, b)| ((*a - *b) as f64).powi(2))
                .sum();
            let rel = (err / energy(&mid).max(1e-30)).sqrt();
            assert!(db(rel) < -40.0, "bleed {bleed}: {:.1} dB", db(rel));
        }
    }

    #[test]
    fn every_stem_dominates_for_its_component() {
        // 2 s synthetic mix:
        //   * 55 Hz centred sine ............ bass
        //   * 400 Hz centred vibrato tone ... vocals
        //   * 1500 Hz left-only tone ........ other
        //   * impulse train every 0.5 s ..... drums
        //
        // Amplitudes are chosen so the clicks stay well below the tonal content
        // in the vocal band; the point is stem assignment, not loudness.
        let n = (SR as usize) * 2;
        let mut l = vec![0.0f32; n];
        let mut r = vec![0.0f32; n];
        for i in 0..n {
            let t = i as f32 / SR as f32;
            let bass = 0.30 * (2.0 * PI * 55.0 * t).sin();
            // Proper phase-modulated vibrato: instantaneous frequency is
            // 400 Hz ± 10 Hz. (Multiplying `t` by the modulator would make a
            // wide chirp instead of a vibrato.)
            let vib = 2.0 * (2.0 * PI * 5.0 * t).sin();
            let voice = 0.34 * (2.0 * PI * 400.0 * t + vib).sin()
                + 0.16 * (2.0 * PI * 800.0 * t + 2.0 * vib).sin();
            let other = 0.25 * (2.0 * PI * 1500.0 * t).sin();
            let click = if i % (SR as usize / 2) == 0 { 0.3 } else { 0.0 };

            l[i] = bass + voice + other + click;
            r[i] = bass + voice + click;
        }

        let opts = SeparationOptions {
            fft_size: 2048,
            hop: 512,
            ..SeparationOptions::default()
        };
        let sep = separate_stereo(&l, &r, SR, &opts);

        // Bass component lives below 120 Hz.
        let bass_bands: Vec<f64> = sep
            .stems
            .iter()
            .map(|s| band_energy(s, 20.0, 120.0))
            .collect();
        let bass_total: f64 = bass_bands.iter().sum();
        let bass_share = bass_bands[Stem::Bass.index()] / bass_total.max(1e-30);
        assert!(bass_share > 0.5, "bass share {bass_share:.3}");

        // Voice component lives in 350..900 Hz — the 400 Hz fundamental and its
        // 800 Hz harmonic, away from both the 55 Hz bass and the 1500 Hz tone.
        let voice_bands: Vec<f64> = sep
            .stems
            .iter()
            .map(|s| band_energy(s, 350.0, 900.0))
            .collect();
        let voice_total: f64 = voice_bands.iter().sum();
        let voice_share = voice_bands[Stem::Vocals.index()] / voice_total.max(1e-30);
        assert!(voice_share > 0.5, "vocal share {voice_share:.3}");

        // The panned 1500 Hz tone is only in the left channel, so it must not be
        // pulled into the centre — it belongs to "other".
        let other_bands: Vec<f64> = sep
            .stems
            .iter()
            .map(|s| band_energy(s, 1350.0, 1650.0))
            .collect();
        let other_total: f64 = other_bands.iter().sum();
        let other_share = other_bands[Stem::Other.index()] / other_total.max(1e-30);
        assert!(other_share > 0.5, "other share {other_share:.3}");

        // Clicks are broadband; measure above 4 kHz where nothing else lives.
        let drum_bands: Vec<f64> = sep
            .stems
            .iter()
            .map(|s| band_energy(s, 4000.0, 16000.0))
            .collect();
        let drum_total: f64 = drum_bands.iter().sum();
        let drum_share = drum_bands[Stem::Drums.index()] / drum_total.max(1e-30);
        assert!(drum_share > 0.4, "drum share {drum_share:.3}");

        println!(
            "stem dominance — bass {:.1} dB, vocals {:.1} dB, other {:.1} dB, drums {:.1} dB",
            10.0 * bass_share.log10(),
            10.0 * voice_share.log10(),
            10.0 * other_share.log10(),
            10.0 * drum_share.log10()
        );
    }

    #[test]
    fn stems_are_mono_and_same_length() {
        let n = 8_000;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.01).sin() * 0.5).collect();
        let sep = separate_stereo(&x, &x, SR, &SeparationOptions::fast());
        assert_eq!(sep.frames(), n);
        for s in Stem::ALL {
            assert_eq!(sep.stem(s).len(), n, "{:?}", s);
        }
        assert_eq!(Stem::ALL.len(), 4);
        assert_eq!(Stem::Vocals.index(), 0);
        assert_eq!(Stem::from_index(3), Some(Stem::Other));
        assert_eq!(Stem::from_index(4), None);
        assert_eq!(Stem::Bass.label(), "bass");
    }

    #[test]
    fn empty_and_degenerate_inputs() {
        let opts = SeparationOptions::default();
        let s = separate_stereo(&[], &[], SR, &opts);
        assert_eq!(s.frames(), 0);
        assert!(s.is_finite());

        let s = separate_stereo(&[0.1; 5], &[], SR, &opts);
        assert_eq!(s.frames(), 0);

        let s = separate_stereo(&[], &[0.1; 5], SR, &opts);
        assert_eq!(s.frames(), 0);

        // One sample.
        let s = separate_stereo(&[0.5], &[0.5], SR, &opts);
        assert_eq!(s.frames(), 1);
        assert!(s.is_finite());

        // Zero sample rate.
        let s = separate_stereo(&[0.5; 100], &[0.5; 100], 0, &opts);
        assert_eq!(s.frames(), 100);
        assert_eq!(energy(&s.mixdown()), 0.0);

        // Silence.
        let s = separate_stereo(&vec![0.0; 4096], &vec![0.0; 4096], SR, &opts);
        assert!(energy(&s.mixdown()) < 1e-12);
        assert!(s.is_finite());
    }

    #[test]
    fn absurd_options_do_not_panic() {
        let n = 4_000;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.05).sin() * 0.4).collect();
        let weird = [
            SeparationOptions {
                fft_size: 0,
                hop: 0,
                harmonic_kernel: 0,
                percussive_kernel: 0,
                bass_crossover_hz: -5.0,
                center_strength: 9.0,
                residual_bleed: -1.0,
            },
            SeparationOptions {
                fft_size: 3,
                hop: 99,
                harmonic_kernel: 1,
                percussive_kernel: 2,
                bass_crossover_hz: 1.0e9,
                center_strength: f32::NAN,
                residual_bleed: f32::INFINITY,
            },
            SeparationOptions {
                fft_size: 65_536,
                hop: 1,
                harmonic_kernel: 999,
                percussive_kernel: 999,
                bass_crossover_hz: 40.0,
                center_strength: 0.0,
                residual_bleed: 0.0,
            },
        ];
        for opts in weird {
            let sep = separate_stereo(&x, &x, SR, &opts);
            assert_eq!(sep.frames(), n);
            assert!(sep.is_finite(), "non-finite output for {opts:?}");
        }
    }

    #[test]
    fn wav_roundtrip() {
        let dir = std::env::temp_dir().join("fs-stems-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("stem.wav");

        let n = 1_000;
        let x: Vec<f32> = (0..n).map(|i| (i as f32 * 0.02).sin() * 0.8).collect();
        write_stem_wav(&x, 44_100, &path).expect("write");

        let meta = std::fs::metadata(&path).unwrap();
        assert_eq!(meta.len() as usize, 44 + n * 2);

        let (back, sr) = read_stem_wav(&path).unwrap();
        assert_eq!(sr, 44_100);
        assert_eq!(back.len(), n);
        for i in 0..n {
            assert!((back[i] - x[i]).abs() < 2.0 / 32_768.0, "sample {i}");
        }

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn wav_clamps_and_survives_bad_input() {
        let dir = std::env::temp_dir().join("fs-stems-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("loud.wav");

        let x = [4.0f32, -4.0, f32::NAN, f32::INFINITY, 0.0];
        write_stem_wav(&x, 48_000, &path).expect("write");
        let (back, _) = read_stem_wav(&path).unwrap();
        assert!((back[0] - 1.0).abs() < 1e-3);
        assert!((back[1] + 1.0).abs() < 1e-3);
        assert_eq!(back[2], 0.0);
        assert_eq!(back[4], 0.0);
        let _ = std::fs::remove_file(&path);

        // Empty stem still produces a valid header.
        write_stem_wav(&[], 48_000, &path).expect("write empty");
        let (back, sr) = read_stem_wav(&path).unwrap();
        assert!(back.is_empty());
        assert_eq!(sr, 48_000);
        let _ = std::fs::remove_file(&path);

        // Missing file is an error, not a panic.
        assert!(read_stem_wav(Path::new("/nonexistent/nope.wav")).is_err());
    }

    #[test]
    fn options_presets_are_ordered() {
        let f = SeparationOptions::fast();
        let d = SeparationOptions::default();
        let b = SeparationOptions::best();
        assert!(f.fft_size < d.fft_size && d.fft_size < b.fft_size);
        assert!(f.hop < d.hop && d.hop < b.hop);
        assert!(f.harmonic_kernel < d.harmonic_kernel && d.harmonic_kernel < b.harmonic_kernel);
    }
}
