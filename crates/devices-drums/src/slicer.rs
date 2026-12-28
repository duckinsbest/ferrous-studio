//! `studio.ferrous.slicer` — transient slicer in the spirit of Slicex.
//!
//! The device analyses a buffer with a short-window RMS envelope, cuts it at
//! rising edges and maps the resulting slices across MIDI notes from a base
//! note. No external crates, no FFT, no allocation during playback.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{decay_coeff, soft_clip};

/// Parameter id of the detection sensitivity.
pub const PARAM_SENSITIVITY: u32 = 0;
/// Parameter id of the base note the first slice maps to.
pub const PARAM_BASE_NOTE: u32 = 1;
/// Parameter id of the output gain.
pub const PARAM_GAIN: u32 = 2;
/// Parameter id of the per-slice amplitude decay.
pub const PARAM_SLICE_DECAY: u32 = 3;
/// Parameter id of the reverse switch.
pub const PARAM_REVERSE: u32 = 4;
/// Parameter id of the time-stretch factor.
pub const PARAM_STRETCH: u32 = 5;

const PARAM_COUNT: usize = 6;
const VOICES: usize = 16;

fn build_params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: PARAM_SENSITIVITY,
            name: String::from("Sensitivity"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_BASE_NOTE,
            name: String::from("Base Note"),
            unit: String::new(),
            min: 0.0,
            max: 127.0,
            default: 36.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 128,
        },
        ParamInfo {
            id: PARAM_GAIN,
            name: String::from("Gain"),
            unit: String::new(),
            min: 0.0,
            max: 1.5,
            default: 0.9,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_SLICE_DECAY,
            name: String::from("Slice Decay"),
            unit: String::from("s"),
            min: 0.01,
            max: 2.0,
            default: 0.3,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
        ParamInfo {
            id: PARAM_REVERSE,
            name: String::from("Reverse"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo {
            id: PARAM_STRETCH,
            name: String::from("Stretch"),
            unit: String::from("x"),
            min: 0.5,
            max: 2.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        },
    ]
}

#[derive(Clone, Copy)]
struct SliceVoice {
    active: bool,
    pos: f64,
    dir: f32,
    env: f32,
    env_coeff: f32,
    rate: f32,
    vel: f32,
    start: usize,
    end: usize,
}

impl SliceVoice {
    fn idle() -> Self {
        Self {
            active: false,
            pos: 0.0,
            dir: 1.0,
            env: 0.0,
            env_coeff: 0.0,
            rate: 1.0,
            vel: 0.0,
            start: 0,
            end: 0,
        }
    }
}

/// Plugin descriptor for the transient slicer.
pub struct Slicer {
    info: PluginInfo,
}

impl Default for Slicer {
    fn default() -> Self {
        Self::new()
    }
}

impl Slicer {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.slicer"),
                name: String::from("Slicer"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Instrument,
                category: String::from("Sampler"),
                description: String::from(
                    "Transient slicer: RMS-envelope onset detection, slices mapped across the keyboard.",
                ),
                params: build_params(),
                inputs: Vec::new(),
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for Slicer {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SlicerProcessor::new())
    }
}

/// Live slicer instance.
pub struct SlicerProcessor {
    sample_rate: f32,
    params: [f32; PARAM_COUNT],
    data: Vec<f32>,
    data_rate: f32,
    slices: Vec<usize>,
    voices: [SliceVoice; VOICES],
}

impl Default for SlicerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SlicerProcessor {
    /// Builds a processor with no sample and no slices.
    pub fn new() -> Self {
        let mut params = [0.0f32; PARAM_COUNT];
        for info in build_params() {
            params[info.id as usize] = info.default;
        }
        Self {
            sample_rate: 48_000.0,
            params,
            data: Vec::new(),
            data_rate: 48_000.0,
            slices: Vec::new(),
            voices: [SliceVoice::idle(); VOICES],
        }
    }

    /// Number of slices found by the last [`SlicerProcessor::analyze`] call.
    pub fn slice_count(&self) -> usize {
        self.slices.len()
    }

    /// Start sample of each slice, in order.
    pub fn slice_points(&self) -> &[usize] {
        &self.slices
    }

    /// True when a buffer has been analysed into at least one slice.
    pub fn is_loaded(&self) -> bool {
        !self.slices.is_empty() && !self.data.is_empty()
    }

    /// Runs transient detection and returns the slice count.
    ///
    /// `sensitivity` is `0..1`; higher values find quieter onsets. The buffer is
    /// copied into the device so playback never touches the caller's memory.
    pub fn analyze(&mut self, data: &[f32], sample_rate: f32, sensitivity: f32) -> usize {
        self.data.clear();
        self.data.extend_from_slice(data);
        self.data_rate = sample_rate.max(1.0);
        self.slices.clear();
        for v in self.voices.iter_mut() {
            *v = SliceVoice::idle();
        }
        let len = self.data.len();
        if len < 4 {
            return 0;
        }

        let sens = sensitivity.clamp(0.0, 1.0);
        let win = ((self.data_rate * 0.0015) as usize).clamp(16, 512);
        let hop = (win / 2).max(8);
        let refractory = (self.data_rate * 0.02) as usize;
        let threshold_scale = 1.15 + (1.0 - sens) * 1.85;

        let mut onsets: Vec<usize> = Vec::new();
        let mut floor = 0.0f32;
        let mut prev_rms = 0.0f32;
        let mut last_onset: isize = -1_000_000;
        let mut pos = 0usize;

        while pos + win <= len {
            let mut sum = 0.0f32;
            for i in 0..win {
                let s = self.data[pos + i];
                sum += s * s;
            }
            let rms = (sum / win as f32).sqrt();

            if rms > floor * threshold_scale + 1.0e-5
                && rms > prev_rms * 1.05
                && (pos as isize - last_onset) > refractory as isize
            {
                let mut peak_at = pos;
                let mut peak = 0.0f32;
                for i in 0..win {
                    let a = self.data[pos + i].abs();
                    if a > peak {
                        peak = a;
                        peak_at = pos + i;
                    }
                }
                if onsets.last().map_or(true, |&last| peak_at > last + 1) {
                    onsets.push(peak_at);
                }
                last_onset = peak_at as isize;
            }

            floor = if rms > floor { rms } else { floor * 0.90 };
            prev_rms = rms;
            pos += hop;
        }

        if onsets.first().map_or(true, |&f| f > 0) {
            onsets.insert(0, 0);
        }
        onsets.retain(|&s| s < len);
        self.slices = onsets;
        self.slices.len()
    }

    /// Plays the slice mapped to `note`, starting at the base note.
    pub fn note_on(&mut self, note: u8, velocity: u8) {
        if !self.is_loaded() {
            return;
        }
        let base = self.params[PARAM_BASE_NOTE as usize].round() as i32;
        let index = note as i32 - base;
        if index < 0 || index as usize >= self.slices.len() {
            return;
        }
        let index = index as usize;
        let start = self.slices[index];
        let end = self
            .slices
            .get(index + 1)
            .copied()
            .unwrap_or(self.data.len());
        if end <= start {
            return;
        }
        let reverse = self.params[PARAM_REVERSE as usize] >= 0.5;
        let stretch = self.params[PARAM_STRETCH as usize].clamp(0.5, 2.0);
        let decay = self.params[PARAM_SLICE_DECAY as usize].max(0.01);

        let slot = self
            .voices
            .iter()
            .position(|v| !v.active)
            .unwrap_or_else(|| {
                let mut best = 0usize;
                let mut best_env = f32::MAX;
                for (i, v) in self.voices.iter().enumerate() {
                    if v.env < best_env {
                        best_env = v.env;
                        best = i;
                    }
                }
                best
            });

        let v = &mut self.voices[slot];
        v.active = true;
        v.start = start;
        v.end = end;
        v.pos = if reverse {
            (end - 1) as f64
        } else {
            start as f64
        };
        v.dir = if reverse { -1.0 } else { 1.0 };
        v.env = 1.0;
        v.env_coeff = decay_coeff(decay, self.sample_rate);
        v.rate = (1.0 / stretch) * (self.data_rate / self.sample_rate.max(1.0));
        v.vel = (velocity.max(1) as f32) / 127.0;
    }

    /// Stops every slice voice.
    pub fn note_off(&mut self, _note: u8) {
        for v in self.voices.iter_mut() {
            v.active = false;
        }
    }

    /// Stops every slice voice.
    pub fn all_off(&mut self) {
        for v in self.voices.iter_mut() {
            v.active = false;
        }
    }
}

impl Processor for SlicerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = sample_rate.max(1000.0);
        for v in self.voices.iter_mut() {
            *v = SliceVoice::idle();
        }
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if self.data.is_empty() {
            buffer.left[..frames].fill(0.0);
            buffer.right[..frames].fill(0.0);
            return;
        }
        let gain = self.params[PARAM_GAIN as usize].clamp(0.0, 1.5);
        let len = self.data.len();
        let data: &[f32] = &self.data;

        for i in 0..frames {
            let mut mix = 0.0f32;
            for v in self.voices.iter_mut() {
                if !v.active {
                    continue;
                }
                if v.pos < v.start as f64 || v.pos >= v.end as f64 {
                    v.active = false;
                    continue;
                }
                let i0 = v.pos.floor() as usize;
                let frac = (v.pos - i0 as f64) as f32;
                let a = data[i0.min(len - 1)];
                let b = data[(i0 + 1).min(len - 1)];
                let s = a + (b - a) * frac;
                mix += s * v.env * v.vel;
                v.env *= v.env_coeff;
                if v.env < 1.0e-4 {
                    v.active = false;
                }
                v.pos += (v.rate * v.dir) as f64;
            }
            let out = soft_clip(mix * gain);
            buffer.left[i] = out;
            buffer.right[i] = out;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (id as usize) < PARAM_COUNT {
            self.params[id as usize] = value;
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (id as usize) < PARAM_COUNT {
            self.params[id as usize]
        } else {
            0.0
        }
    }

    fn reset(&mut self) {
        for v in self.voices.iter_mut() {
            *v = SliceVoice::idle();
        }
    }

    fn tail_seconds(&self) -> f32 {
        2.0
    }

    fn save_state(&self) -> Vec<u8> {
        crate::util::encode_params(b"SLI1", &self.params)
    }

    fn load_state(&mut self, data: &[u8]) {
        let _ = crate::util::decode_params(b"SLI1", &mut self.params, data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::MAX_BLOCK;

    fn ctx() -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames: MAX_BLOCK,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn impulse_train(count: usize, step: usize, len: usize) -> Vec<f32> {
        let mut data = vec![0.0f32; len];
        for k in 0..count {
            let at = k * step;
            if at < len {
                data[at] = 1.0;
            }
        }
        data
    }

    fn render(proc: &mut SlicerProcessor, frames: usize) -> Vec<f32> {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        let c = ctx();
        let mut buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &c);
        l
    }

    #[test]
    fn detects_impulse_train() {
        let data = impulse_train(4, 12_000, 48_000);
        let mut proc = SlicerProcessor::new();
        let n = proc.analyze(&data, 48_000.0, 0.5);
        assert!((n as i32 - 4).abs() <= 1, "expected 4 slices, got {n}");
        assert_eq!(n, proc.slice_count());
        assert_eq!(proc.slice_points()[0], 0);
    }

    #[test]
    fn detects_dense_impulse_train() {
        let data = impulse_train(8, 6_000, 48_000);
        let mut proc = SlicerProcessor::new();
        let n = proc.analyze(&data, 48_000.0, 0.5);
        assert!((n as i32 - 8).abs() <= 1, "expected 8 slices, got {n}");
    }

    #[test]
    fn silence_yields_one_slice() {
        let data = vec![0.0f32; 16_000];
        let mut proc = SlicerProcessor::new();
        let n = proc.analyze(&data, 48_000.0, 0.5);
        assert_eq!(n, 1);
    }

    #[test]
    fn slices_play_audio() {
        let data = impulse_train(4, 12_000, 48_000);
        let mut proc = SlicerProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.analyze(&data, 48_000.0, 0.5);
        proc.note_on(36, 120);
        let out = render(&mut proc, 512);
        assert!(out.iter().any(|v| v.abs() > 1.0e-4), "no audio");
    }

    #[test]
    fn finite_and_bounded_over_a_second() {
        let data = impulse_train(8, 6_000, 48_000);
        let mut proc = SlicerProcessor::new();
        proc.prepare(48_000.0, MAX_BLOCK);
        proc.analyze(&data, 48_000.0, 0.5);
        for block in 0..94 {
            if block % 8 == 0 {
                proc.note_on(36 + (block % 8) as u8, 110);
            }
            let out = render(&mut proc, 512);
            for v in out {
                assert!(v.is_finite());
                assert!(v.abs() <= 4.0);
            }
        }
    }

    #[test]
    fn every_param_at_extremes_is_safe() {
        let data = impulse_train(6, 8_000, 48_000);
        let p = Slicer::new();
        for info in p.info().params.iter() {
            for value in [info.min, info.max] {
                let mut proc = SlicerProcessor::new();
                proc.prepare(48_000.0, MAX_BLOCK);
                proc.analyze(&data, 48_000.0, 0.5);
                proc.set_param(info.id, value);
                proc.note_on(36, 127);
                proc.note_on(40, 127);
                let out = render(&mut proc, 512);
                for v in out {
                    assert!(v.is_finite(), "param {} value {value} -> {v}", info.id);
                }
            }
        }
    }

    #[test]
    fn state_roundtrip() {
        let mut a = SlicerProcessor::new();
        a.set_param(PARAM_BASE_NOTE, 48.0);
        a.set_param(PARAM_STRETCH, 1.75);
        let blob = a.save_state();
        let mut b = SlicerProcessor::new();
        b.load_state(&blob);
        assert!((b.get_param(PARAM_BASE_NOTE) - 48.0).abs() < 1.0e-6);
        assert!((b.get_param(PARAM_STRETCH) - 1.75).abs() < 1.0e-6);
    }
}
