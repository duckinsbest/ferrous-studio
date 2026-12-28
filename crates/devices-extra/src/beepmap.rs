//! `studio.ferrous.beepmap` — image-to-sound additive synthesiser.
//!
//! The image is resampled once into a fixed 256 × 64 brightness grid: columns
//! are time, rows are partials (the bottom row is the fundamental, the top row
//! is partial 64). Each note reads one column of that grid and turns the pixel
//! brightness into the amplitude of 64 sine partials, so a vertical gradient
//! sounds like a static formant and a horizontal gradient sweeps the timbre as
//! the scan head advances.
//!
//! # Triggering
//!
//! * Inherent: [`BeepMapProcessor::note_on`] / [`BeepMapProcessor::note_off`].
//! * Trait-visible fallback: parameter id [`PARAM_TRIGGER`] triggers a note
//!   packed as `note as f32 + velocity as f32 * 0.001`; parameter id
//!   [`PARAM_ALL_OFF`] releases every voice.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{decode_params, encode_params, midi_to_hz, soft_clip, TAU};

/// Additive partials per voice.
pub const PARTIALS: usize = 64;

/// Internal horizontal resolution of the brightness grid.
pub const COLUMNS: usize = 256;

/// Simultaneous voices.
pub const VOICES: usize = 8;

/// Parameter id that fires a note from a host automation lane.
///
/// Encode the note and velocity as `note as f32 + velocity as f32 * 0.001`.
pub const PARAM_TRIGGER: u32 = 100;

/// Parameter id that releases every voice.
pub const PARAM_ALL_OFF: u32 = 101;

const P_SCAN_SPEED: u32 = 0;
const P_PITCH_RANGE: u32 = 1;
const P_THRESHOLD: u32 = 2;
const P_INTERPOLATION: u32 = 3;
const P_VOLUME: u32 = 4;

/// Builds the parameter table.
fn build_params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: P_SCAN_SPEED,
            name: String::from("Scan Speed"),
            unit: String::from("col/s"),
            min: 0.0,
            max: 256.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: P_PITCH_RANGE,
            name: String::from("Pitch Range"),
            unit: String::from("st"),
            min: 1.0,
            max: 48.0,
            default: 12.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo::unit_norm(P_THRESHOLD, "Brightness Threshold", 0.05),
        ParamInfo {
            id: P_INTERPOLATION,
            name: String::from("Interpolation"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo::unit_norm(P_VOLUME, "Volume", 0.8),
        ParamInfo {
            id: PARAM_TRIGGER,
            name: String::from("Trigger"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_ALL_OFF,
            name: String::from("All Notes Off"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE,
            steps: 0,
        },
    ]
}

/// Reads one fractional column of the brightness grid into partial amplitudes.
fn spectrum_at(bright: &[f32], threshold: f32, interpolation: f32, column: f32) -> [f32; PARTIALS] {
    let mut out = [0.0f32; PARTIALS];
    let pos = column.clamp(0.0, 1.0) * (COLUMNS - 1) as f32;
    let c0 = pos.floor() as usize;
    let c1 = (c0 + 1).min(COLUMNS - 1);
    let frac = if interpolation >= 0.5 {
        pos - pos.floor()
    } else {
        0.0
    };
    let thr = if threshold.is_finite() {
        threshold.clamp(0.0, 0.99)
    } else {
        0.0
    };
    for k in 0..PARTIALS {
        let a = bright[c0 * PARTIALS + k];
        let b = bright[c1 * PARTIALS + k];
        let v = a + (b - a) * frac;
        out[k] = ((v - thr) / (1.0 - thr)).max(0.0);
    }
    out
}

/// One additive voice.
#[derive(Clone, Copy, Debug)]
struct Voice {
    note: u8,
    phase: [f32; PARTIALS],
    inc: [f32; PARTIALS],
    amp: [f32; PARTIALS],
    position: f32,
    env: f32,
    env_coeff: f32,
    active: bool,
}

impl Default for Voice {
    fn default() -> Self {
        Self {
            note: 0,
            phase: [0.0; PARTIALS],
            inc: [0.0; PARTIALS],
            amp: [0.0; PARTIALS],
            position: 0.0,
            env: 0.0,
            env_coeff: 0.0,
            active: false,
        }
    }
}

/// One live BeepMap instance.
pub struct BeepMapProcessor {
    bright: Vec<f32>,
    width: usize,
    height: usize,
    voices: [Voice; VOICES],
    next_voice: usize,
    scan_speed: f32,
    pitch_range: f32,
    threshold: f32,
    interpolation: f32,
    volume: f32,
    sample_rate: f32,
}

impl Default for BeepMapProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl BeepMapProcessor {
    /// Builds an instance preloaded with a diagonal gradient so it makes sound
    /// before an image is supplied.
    pub fn new() -> Self {
        let mut this = Self {
            bright: vec![0.0; COLUMNS * PARTIALS],
            width: COLUMNS,
            height: PARTIALS,
            voices: [Voice::default(); VOICES],
            next_voice: 0,
            scan_speed: 0.0,
            pitch_range: 12.0,
            threshold: 0.05,
            interpolation: 1.0,
            volume: 0.8,
            sample_rate: 48_000.0,
        };
        for c in 0..COLUMNS {
            for k in 0..PARTIALS {
                let v = (c as f32 / COLUMNS as f32) * (1.0 - k as f32 / PARTIALS as f32);
                this.bright[c * PARTIALS + k] = v;
            }
        }
        this
    }

    /// Replaces the source image. `rgb` is tightly packed `width * height * 3`
    /// bytes; a mismatched length is treated as a black image.
    pub fn set_image(&mut self, width: usize, height: usize, rgb: &[u8]) {
        self.width = width;
        self.height = height;
        if width == 0 || height == 0 || rgb.len() < width * height * 3 {
            self.bright.fill(0.0);
            return;
        }
        for c in 0..COLUMNS {
            let sx = if COLUMNS > 1 {
                (c * (width - 1)) / (COLUMNS - 1)
            } else {
                0
            };
            for k in 0..PARTIALS {
                let sy = if PARTIALS > 1 {
                    ((PARTIALS - 1 - k) * (height - 1)) / (PARTIALS - 1)
                } else {
                    0
                };
                let idx = (sy * width + sx) * 3;
                let r = rgb[idx] as f32;
                let g = rgb[idx + 1] as f32;
                let b = rgb[idx + 2] as f32;
                let lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0;
                self.bright[c * PARTIALS + k] = lum.clamp(0.0, 1.0);
            }
        }
    }

    /// Source image dimensions as last supplied to [`BeepMapProcessor::set_image`].
    pub fn image_size(&self) -> (usize, usize) {
        (self.width, self.height)
    }

    /// Partial amplitudes for a fractional column, `0.0` to `1.0`.
    ///
    /// This is the exact mapping used to excite a note, exposed so editors can
    /// draw the spectrum the cursor is sitting on.
    pub fn column_spectrum(&self, column: f32) -> [f32; PARTIALS] {
        spectrum_at(&self.bright, self.threshold, self.interpolation, column)
    }

    /// Starts a note. The note selects the starting column and the pitch.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if velocity == 0 {
            return;
        }
        let index = self.next_voice % VOICES;
        self.next_voice = (self.next_voice + 1) % VOICES;

        let transpose = (self.pitch_range.clamp(1.0, 48.0) - 12.0) / 12.0;
        let f0 = (midi_to_hz(note as f32) * transpose.exp2()).clamp(8.0, self.sample_rate * 0.4);
        let column = ((note as f32 - 36.0) / 60.0).clamp(0.0, 1.0);
        let spectrum = self.column_spectrum(column);

        let v = &mut self.voices[index];
        v.note = note;
        v.position = column * (COLUMNS - 1) as f32;
        v.env = velocity as f32 / 127.0;
        v.env_coeff = 1.0;
        v.active = true;
        for k in 0..PARTIALS {
            let freq = (f0 * (k as f32 + 1.0)).min(self.sample_rate * 0.45);
            v.inc[k] = freq / self.sample_rate;
            v.phase[k] = 0.0;
            v.amp[k] = spectrum[k];
        }
    }

    /// Releases the voices holding `note`.
    pub fn note_off(&mut self, note: u8) {
        let coeff = crate::util::decay_coeff(0.2, self.sample_rate);
        for v in self.voices.iter_mut() {
            if v.active && v.note == note {
                v.env_coeff = coeff;
            }
        }
    }

    /// Releases everything.
    pub fn all_notes_off(&mut self) {
        for v in self.voices.iter_mut() {
            *v = Voice::default();
        }
    }
}

/// Decodes a packed trigger value into `(note, velocity)`.
fn decode_trigger(value: f32) -> (u8, u8) {
    let v = if value.is_finite() { value } else { 0.0 };
    let note = v.floor().clamp(0.0, 127.0) as u8;
    let vel = ((v - v.floor()) * 1000.0).round().clamp(0.0, 127.0) as u8;
    (note, vel)
}

impl Processor for BeepMapProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        for v in self.voices.iter_mut() {
            *v = Voice::default();
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = self.sample_rate;
        let speed = if self.scan_speed.is_finite() {
            self.scan_speed.clamp(0.0, 256.0)
        } else {
            0.0
        };
        let gain = if self.volume.is_finite() {
            self.volume.clamp(0.0, 1.0) * 0.12
        } else {
            0.0
        };

        // Refresh partial amplitudes once per block, then advance the scan head.
        let thr = self.threshold;
        let interp = self.interpolation;
        for v in self.voices.iter_mut() {
            if !v.active {
                continue;
            }
            let col = v.position / (COLUMNS - 1) as f32;
            let spectrum = spectrum_at(&self.bright, thr, interp, col);
            for k in 0..PARTIALS {
                v.amp[k] = spectrum[k];
            }
            v.position += speed * frames as f32 / sr;
            if v.position >= (COLUMNS - 1) as f32 {
                v.position -= (COLUMNS - 1) as f32;
            }
        }

        for i in 0..frames {
            let mut out = 0.0f32;
            for v in self.voices.iter_mut() {
                if !v.active {
                    continue;
                }
                let mut s = 0.0f32;
                for k in 0..PARTIALS {
                    if v.amp[k] <= 1.0e-4 {
                        continue;
                    }
                    s += (TAU * v.phase[k]).sin() * v.amp[k];
                    v.phase[k] += v.inc[k];
                    if v.phase[k] >= 1.0 {
                        v.phase[k] -= 1.0;
                    }
                }
                out += s * v.env;
                v.env *= v.env_coeff;
                if v.env < 1.0e-5 {
                    v.active = false;
                    v.env = 0.0;
                }
            }
            let s = soft_clip(out * gain);
            buffer.left[i] = s;
            buffer.right[i] = s;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_SCAN_SPEED => self.scan_speed = value,
            P_PITCH_RANGE => self.pitch_range = value,
            P_THRESHOLD => self.threshold = value,
            P_INTERPOLATION => self.interpolation = value,
            P_VOLUME => self.volume = value,
            PARAM_TRIGGER => {
                let (note, vel) = decode_trigger(value);
                if vel > 0 {
                    self.note_on(note, vel);
                }
            }
            PARAM_ALL_OFF => self.all_notes_off(),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_SCAN_SPEED => self.scan_speed,
            P_PITCH_RANGE => self.pitch_range,
            P_THRESHOLD => self.threshold,
            P_INTERPOLATION => self.interpolation,
            P_VOLUME => self.volume,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.all_notes_off();
    }

    fn tail_seconds(&self) -> f32 {
        1.0
    }

    fn save_state(&self) -> Vec<u8> {
        encode_params(&[
            self.scan_speed,
            self.pitch_range,
            self.threshold,
            self.interpolation,
            self.volume,
        ])
    }

    fn load_state(&mut self, data: &[u8]) {
        let mut flat = [0.0f32; 5];
        if !decode_params(data, &mut flat) {
            return;
        }
        self.scan_speed = flat[0];
        self.pitch_range = flat[1];
        self.threshold = flat[2];
        self.interpolation = flat[3];
        self.volume = flat[4];
    }
}

/// Descriptor for `studio.ferrous.beepmap`.
pub struct BeepMap {
    info: PluginInfo,
}

impl Default for BeepMap {
    fn default() -> Self {
        Self::new()
    }
}

impl BeepMap {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.beepmap"),
                name: String::from("BeepMap"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Synth"),
                description: String::from(
                    "Turns an image into a 64-partial additive tone, one column at a time.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// Builds a concrete instance, exposing the inherent note methods.
    pub fn create_instance(&self) -> BeepMapProcessor {
        BeepMapProcessor::new()
    }
}

impl Plugin for BeepMap {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(self.create_instance())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::render;

    fn prepared() -> BeepMapProcessor {
        let mut p = BeepMapProcessor::new();
        p.prepare(48_000.0, 4096);
        p
    }

    /// Horizontal gradient: brightness rises left to right, identical on every row.
    fn gradient(width: usize, height: usize) -> Vec<u8> {
        let mut rgb = vec![0u8; width * height * 3];
        for y in 0..height {
            for x in 0..width {
                let v = ((x * 255) / width.max(1)) as u8;
                let i = (y * width + x) * 3;
                rgb[i] = v;
                rgb[i + 1] = v;
                rgb[i + 2] = v;
            }
        }
        rgb
    }

    #[test]
    fn descriptor_is_complete() {
        let b = BeepMap::new();
        assert_eq!(b.info().params.len(), 7);
        assert_eq!(b.info().category, "Synth");
    }

    #[test]
    fn image_is_resampled() {
        let mut p = prepared();
        let img = gradient(128, 64);
        p.set_image(128, 64, &img);
        assert_eq!(p.image_size(), (128, 64));
        assert!(p.column_spectrum(0.0).iter().all(|v| *v >= 0.0));
    }

    #[test]
    fn spectrum_changes_with_column() {
        let mut p = prepared();
        let img = gradient(256, 64);
        p.set_image(256, 64, &img);
        let left = p.column_spectrum(0.0);
        let mid = p.column_spectrum(0.5);
        let right = p.column_spectrum(0.99);
        let sum = |s: &[f32; PARTIALS]| s.iter().sum::<f32>();
        assert!(sum(&left) < sum(&mid), "{} vs {}", sum(&left), sum(&mid));
        assert!(sum(&mid) < sum(&right), "{} vs {}", sum(&mid), sum(&right));
    }

    #[test]
    fn vertical_gradient_shifts_spectral_balance() {
        let mut p = prepared();
        // Top rows bright, bottom dark: energy should sit in the high partials.
        let w = 64;
        let h = 64;
        let mut rgb = vec![0u8; w * h * 3];
        for y in 0..h {
            let v = ((h - 1 - y) * 255 / h) as u8;
            for x in 0..w {
                let i = (y * w + x) * 3;
                rgb[i] = v;
                rgb[i + 1] = v;
                rgb[i + 2] = v;
            }
        }
        p.set_image(w, h, &rgb);
        let s = p.column_spectrum(0.5);
        let low: f32 = s[0..8].iter().sum();
        let high: f32 = s[56..64].iter().sum();
        assert!(high > low, "low {low} high {high}");
    }

    #[test]
    fn sounds_after_note_on() {
        let mut p = prepared();
        p.set_image(64, 64, &gradient(64, 64));
        p.note_on(60, 110);
        let (l, r) = render(&mut p, 48_000.0, 24_000, 120.0, 0.0, true);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak > 0.005, "peak {peak}");
    }

    #[test]
    fn silent_when_idle() {
        let mut p = prepared();
        let (l, r) = render(&mut p, 48_000.0, 4_800, 120.0, 0.0, true);
        assert!(l.iter().all(|v| *v == 0.0));
        assert!(r.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn finite_and_bounded() {
        let mut p = prepared();
        p.set_image(32, 32, &gradient(32, 32));
        for n in 50..58 {
            p.note_on(n, 127);
        }
        let (l, r) = render(&mut p, 48_000.0, 48_000, 120.0, 0.0, true);
        for v in l.iter().chain(r.iter()) {
            assert!(v.is_finite());
            assert!(v.abs() <= 4.0);
        }
    }

    #[test]
    fn every_param_extreme_is_finite() {
        let d = BeepMap::new();
        let mut p = prepared();
        p.set_image(64, 64, &gradient(64, 64));
        p.note_on(60, 100);
        for info in d.info().params.iter() {
            for v in [info.min, info.max] {
                p.set_param(info.id, v);
                let (l, r) = render(&mut p, 48_000.0, 512, 120.0, 0.0, true);
                assert!(l.iter().chain(r.iter()).all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn degenerate_image_is_silent_not_panicking() {
        let mut p = prepared();
        p.set_image(0, 0, &[]);
        p.note_on(60, 100);
        let (l, _) = render(&mut p, 48_000.0, 2_048, 120.0, 0.0, true);
        assert!(l.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn trigger_param_plays_a_note() {
        let mut p = prepared();
        p.set_param(PARAM_TRIGGER, 72.64);
        assert!(p.voices.iter().any(|v| v.active));
        p.set_param(PARAM_ALL_OFF, 1.0);
        assert!(p.voices.iter().all(|v| !v.active));
    }
}
