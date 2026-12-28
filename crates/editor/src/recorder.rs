//! `studio.ferrous.recorder` — capture input into a preallocated ring buffer.
//!
//! The processor owns a fixed 60-second mono ring buffer, so recording never
//! allocates on the audio thread. When the armed switch is on and the input
//! crosses the threshold the write head starts moving; once the requested take
//! length is reached it stops and the captured audio is available through
//! [`RecorderProcessor::take`].

use std::sync::Arc;

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

/// Seconds of audio the ring buffer can hold.
pub const RING_SECONDS: f32 = 60.0;

/// Parameter id: arm switch.
pub const P_ARMED: u32 = 0;
/// Parameter id: take length in seconds.
pub const P_LENGTH: u32 = 1;
/// Parameter id: trigger threshold in dBFS.
pub const P_THRESHOLD: u32 = 2;

/// Descriptor for the recorder utility.
pub struct RecorderPlugin {
    info: PluginInfo,
}

impl Default for RecorderPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl RecorderPlugin {
    /// Builds the static metadata.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.recorder"),
                name: String::from("Recorder"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Captures the input into a preallocated 60-second ring buffer.",
                ),
                params: vec![
                    ParamInfo {
                        id: P_ARMED,
                        name: String::from("Armed"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                    ParamInfo {
                        id: P_LENGTH,
                        name: String::from("Length"),
                        unit: String::from("s"),
                        min: 0.1,
                        max: RING_SECONDS,
                        default: RING_SECONDS,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: P_THRESHOLD,
                        name: String::from("Threshold"),
                        unit: String::from("dB"),
                        min: -96.0,
                        max: 0.0,
                        default: -60.0,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for RecorderPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(RecorderProcessor::new())
    }
}

/// Live recorder instance.
pub struct RecorderProcessor {
    armed: bool,
    length_secs: f32,
    threshold_db: f32,
    sample_rate: f32,
    ring: Vec<f32>,
    write_pos: usize,
    written: usize,
    recording: bool,
    level: f32,
}

impl Default for RecorderProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl RecorderProcessor {
    /// Creates an idle recorder with a default 60-second length.
    pub fn new() -> Self {
        Self {
            armed: false,
            length_secs: RING_SECONDS,
            threshold_db: -60.0,
            sample_rate: 48_000.0,
            ring: Vec::new(),
            write_pos: 0,
            written: 0,
            recording: false,
            level: 0.0,
        }
    }

    /// True while the write head is advancing.
    pub fn is_recording(&self) -> bool {
        self.recording
    }

    /// Input peak of the most recent block, `0.0..=1.0` (unclamped above).
    pub fn level(&self) -> f32 {
        self.level
    }

    /// Frames captured in the current take.
    pub fn captured_frames(&self) -> usize {
        self.written
    }

    /// Removes the captured take and returns it as a mono [`EditBuffer`].
    ///
    /// Returns `None` when nothing has been captured.
    pub fn take(&mut self) -> Option<crate::buffer::EditBuffer> {
        if self.written == 0 || self.ring.is_empty() {
            return None;
        }
        let cap = self.ring.len();
        let start = (self.write_pos + cap - (self.written % cap)) % cap;
        let mut data = Vec::with_capacity(self.written);
        for i in 0..self.written {
            data.push(self.ring[(start + i) % cap]);
        }
        self.written = 0;
        self.recording = false;
        Some(crate::buffer::EditBuffer::from_mono(
            &data,
            self.sample_rate.max(1.0) as u32,
        ))
    }

    fn allocate(&mut self) {
        let want = (self.sample_rate.max(1.0) * RING_SECONDS) as usize;
        if self.ring.len() != want {
            self.ring = vec![0.0; want];
            self.write_pos = 0;
            self.written = 0;
            self.recording = false;
        }
    }

    fn take_limit(&self) -> usize {
        let frames = (self.length_secs.max(0.0) * self.sample_rate.max(1.0)) as usize;
        frames.min(self.ring.len())
    }
}

impl Processor for RecorderProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.allocate();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        if self.ring.is_empty() {
            self.level = 0.0;
            return;
        }
        let thr = if self.threshold_db.is_finite() {
            10f32.powf(self.threshold_db / 20.0)
        } else {
            0.0
        };
        let limit = self.take_limit();
        let cap = self.ring.len();
        let mut peak = 0.0f32;

        for i in 0..buffer.frames() {
            let x = 0.5 * (buffer.left[i] + buffer.right[i]);
            let a = x.abs();
            if a > peak {
                peak = a;
            }
            if !self.armed {
                self.recording = false;
                continue;
            }
            if !self.recording && a > thr && limit > 0 {
                self.recording = true;
            }
            if self.recording {
                if self.written >= limit {
                    self.recording = false;
                } else {
                    let v = if x.is_finite() { x } else { 0.0 };
                    self.ring[self.write_pos] = v;
                    self.write_pos += 1;
                    if self.write_pos >= cap {
                        self.write_pos = 0;
                    }
                    self.written += 1;
                    if self.written >= limit {
                        self.recording = false;
                    }
                }
            }
        }
        self.level = peak;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            P_ARMED => {
                self.armed = v >= 0.5;
                if !self.armed {
                    self.recording = false;
                }
            }
            P_LENGTH => self.length_secs = v.clamp(0.1, RING_SECONDS),
            P_THRESHOLD => self.threshold_db = v.clamp(-96.0, 0.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_ARMED => {
                if self.armed {
                    1.0
                } else {
                    0.0
                }
            }
            P_LENGTH => self.length_secs,
            P_THRESHOLD => self.threshold_db,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ring.fill(0.0);
        self.write_pos = 0;
        self.written = 0;
        self.recording = false;
        self.level = 0.0;
    }
}

/// Registers the recorder into `registry`, returning `1` on success.
pub fn register(registry: &mut Registry) -> usize {
    if registry.register(Arc::new(RecorderPlugin::new())) {
        1
    } else {
        0
    }
}
