//! Sampler voice: mono buffer playback with linear interpolation, start/end
//! offsets, reverse playback and an amp envelope.

use crate::env::Adsr;
use fs_model::SamplerSettings;

/// A monophonic sampler voice.
///
/// `load` takes ownership of the sample buffer (allocates once, never during
/// playback). Reading is pure indexed access with linear interpolation.
#[derive(Debug, Clone)]
pub struct Sampler {
    sr: f32,
    samples: Vec<f32>,
    amp: Adsr,
    pos: f32,
    rate: f32,
    /// absolute sample indices into `samples`
    start_idx: f32,
    end_idx: f32,
    reverse: bool,
    active: bool,
    gain: f32,
}

impl Sampler {
    /// Creates an empty sampler for the given sample rate.
    pub fn new(sr: f32) -> Self {
        Self {
            sr: if sr > 0.0 { sr } else { 44_100.0 },
            samples: Vec::new(),
            amp: Adsr::new(sr),
            pos: 0.0,
            rate: 1.0,
            start_idx: 0.0,
            end_idx: 0.0,
            reverse: false,
            active: false,
            gain: 1.0,
        }
    }

    /// Sample rate this voice was built for.
    pub fn sample_rate(&self) -> f32 {
        self.sr
    }

    /// Loads a mono sample buffer, replacing any previous one.
    pub fn load(&mut self, samples: Vec<f32>) {
        self.samples = samples;
        self.active = false;
        self.pos = 0.0;
        self.end_idx = self.samples.len() as f32;
    }

    /// Number of samples currently loaded.
    pub fn len(&self) -> usize {
        self.samples.len()
    }

    /// True when no sample is loaded.
    pub fn is_empty(&self) -> bool {
        self.samples.is_empty()
    }

    /// True while the voice still produces sound.
    pub fn is_active(&self) -> bool {
        self.active && self.amp.is_active()
    }

    /// Starts playback at `note` (rate derived from `note` vs `root_note`).
    pub fn note_on(&mut self, note: u8, velocity: u8, settings: &SamplerSettings) {
        let n = self.samples.len();
        if n == 0 {
            self.active = false;
            return;
        }
        let start = settings.start.clamp(0.0, 1.0);
        let end = settings.end.clamp(0.0, 1.0);
        let (lo, hi) = if start <= end {
            (start, end)
        } else {
            (end, start)
        };
        let lo = lo * (n - 1) as f32;
        let hi = hi * (n - 1) as f32;
        self.start_idx = lo;
        self.end_idx = hi;
        self.reverse = settings.reverse;
        self.pos = if settings.reverse { hi } else { lo };

        let semis = note as f32 - settings.root_note as f32;
        self.rate = (semis / 12.0).exp2().clamp(0.0, 16.0);
        self.gain = settings.gain.clamp(0.0, 2.0);

        self.amp.set_env(&settings.amp_env);
        self.amp.trigger(velocity);
        self.active = true;
    }

    /// Releases the note.
    pub fn note_off(&mut self) {
        self.amp.release();
    }

    /// Stops playback immediately.
    pub fn reset(&mut self) {
        self.active = false;
        self.amp.reset();
        self.pos = 0.0;
    }

    /// Produces one sample.
    pub fn tick(&mut self, settings: &SamplerSettings) -> f32 {
        if !self.active || self.samples.is_empty() {
            return 0.0;
        }
        let env = self.amp.tick();
        if !self.amp.is_active() {
            self.active = false;
            return 0.0;
        }
        if settings.reverse != self.reverse {
            // live toggle: flip the read head inside the active window
            self.reverse = settings.reverse;
            self.pos = self.start_idx + self.end_idx - self.pos;
        }
        self.gain = settings.gain.clamp(0.0, 2.0);

        let len = self.samples.len() as f32;
        let step = self.rate;

        // bounds check in the playback direction
        if self.reverse {
            if self.pos <= self.start_idx {
                self.active = false;
                return 0.0;
            }
        } else if self.pos >= self.end_idx {
            self.active = false;
            return 0.0;
        }

        let i0 = self.pos.floor();
        let frac = self.pos - i0;
        let idx0 = i0 as usize;
        if idx0 >= self.samples.len() {
            self.active = false;
            return 0.0;
        }
        let idx1 = (idx0 + 1).min(self.samples.len() - 1);
        let a = self.samples[idx0];
        let b = self.samples[idx1];
        let s = a + (b - a) * frac;

        if self.reverse {
            self.pos -= step;
            if self.pos < 0.0 {
                self.pos = 0.0;
            }
        } else {
            self.pos += step;
            if self.pos > len {
                self.pos = len;
            }
        }

        let out = s * env * self.gain;
        if out.is_finite() {
            out.clamp(-4.0, 4.0)
        } else {
            0.0
        }
    }
}
