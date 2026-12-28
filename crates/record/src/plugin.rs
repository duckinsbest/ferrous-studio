//! Host plugins: `studio.ferrous.audio_input` and `studio.ferrous.take_recorder`.
//!
//! Both are [`PluginKind::Utility`] taps: they sit anywhere in a chain, never
//! modify the audio passing through them, and exist to get audio *out* of the
//! engine and into a take.
//!
//! * [`AudioInputPlugin`] — a pass-through that copies its input into a
//!   preallocated buffer. [`AudioInputProcessor::take`] drains it. It exposes a
//!   read-only `Level` parameter so the UI can draw a meter without polling the
//!   processor behind the host's back.
//! * [`TakeRecorderPlugin`] — the same idea with a threshold trigger and a
//!   100 ms pre-roll, so a take starts at the transient instead of 100 ms after
//!   it. [`TakeRecorderProcessor::armed`] arms it,
//!   [`TakeRecorderProcessor::captured`] reports how many frames landed.
//!
//! Neither processor allocates inside [`Processor::process`]: capture buffers
//! are sized in [`Processor::prepare`], which the host calls before audio
//! starts and whenever the sample rate changes.

use std::sync::Arc;

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    Registry, PARAM_AUTOMATABLE, PARAM_READONLY, PARAM_SMOOTH, PARAM_STEPPED,
};

/// Plugin id of the pass-through capture tap.
pub const AUDIO_INPUT_ID: &str = "studio.ferrous.audio_input";

/// Plugin id of the threshold-triggered take recorder.
pub const TAKE_RECORDER_ID: &str = "studio.ferrous.take_recorder";

/// Seconds of audio the pass-through tap holds before it stops accepting input.
pub const AUDIO_INPUT_SECONDS: f32 = 10.0;

/// Seconds of audio the take recorder holds.
pub const TAKE_RECORDER_SECONDS: f32 = 30.0;

/// Pre-roll kept ahead of the trigger, in seconds.
pub const TAKE_PREROLL_SECONDS: f32 = 0.1;

/// Registers both plugins and returns how many were accepted.
///
/// Returns `2` on a fresh registry, less when an id is already taken (the
/// registry rejects duplicates), so the caller can tell a clean install from a
/// re-registration.
pub fn register_all(registry: &mut Registry) -> usize {
    let mut n = 0;
    if registry.register(Arc::new(AudioInputPlugin::new())) {
        n += 1;
    }
    if registry.register(Arc::new(TakeRecorderPlugin::new())) {
        n += 1;
    }
    n
}

/* ─────────────────────────────── audio input ─────────────────────────────── */

/// Parameter ids for [`AudioInputPlugin`].
pub mod input_param {
    /// Read-only input peak, `0..1`.
    pub const LEVEL: u32 = 0;
}

/// Factory for the pass-through capture tap.
pub struct AudioInputPlugin {
    info: PluginInfo,
}

impl Default for AudioInputPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioInputPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from(AUDIO_INPUT_ID),
                name: String::from("Audio Input"),
                vendor: String::from("Ferrous Studio"),
                version: (0, 1, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through capture tap. Copies everything that passes through it \
                     into a buffer that take() drains, and reports the input peak as a \
                     read-only level parameter.",
                ),
                params: vec![ParamInfo {
                    id: input_param::LEVEL,
                    name: String::from("Level"),
                    unit: String::from("%"),
                    min: 0.0,
                    max: 1.0,
                    default: 0.0,
                    flags: PARAM_READONLY,
                    steps: 0,
                }],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// Creates a concrete processor, so callers can reach
    /// [`AudioInputProcessor::take`] without downcasting.
    pub fn create_instance(&self) -> AudioInputProcessor {
        AudioInputProcessor::new()
    }
}

impl Plugin for AudioInputPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(AudioInputProcessor::new())
    }
}

/// Live instance of the capture tap.
pub struct AudioInputProcessor {
    sample_rate: f32,
    capacity: usize,
    buffer: Vec<f32>,
    written: usize,
    level: f32,
}

impl Default for AudioInputProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl AudioInputProcessor {
    /// Builds an instance prepared for 48 kHz.
    pub fn new() -> Self {
        let mut s = Self {
            sample_rate: 48_000.0,
            capacity: 0,
            buffer: Vec::new(),
            written: 0,
            level: 0.0,
        };
        s.prepare(48_000.0, 512);
        s
    }

    /// Drains the capture and returns it as interleaved stereo, or `None` when
    /// nothing has been captured since the last call.
    ///
    /// The buffer is not cleared on drop: `take` hands back exactly the frames
    /// captured so far and resets the write cursor, so the next `take` starts
    /// empty. The allocation is reused, so a steady stream of takes does not
    /// churn memory.
    pub fn take(&mut self) -> Option<Vec<f32>> {
        if self.written == 0 {
            return None;
        }
        let n = self.written * 2;
        let out = self.buffer.get(..n)?.to_vec();
        self.written = 0;
        Some(out)
    }

    /// Frames captured since the last [`AudioInputProcessor::take`].
    pub fn captured_frames(&self) -> usize {
        self.written
    }

    /// Frames the capture buffer can hold at the current sample rate.
    pub fn capacity_frames(&self) -> usize {
        self.capacity
    }

    /// Peak of the last block, `0..1`. Mirrors the read-only `Level` parameter.
    pub fn level(&self) -> f32 {
        self.level
    }
}

impl Processor for AudioInputProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let capacity = (sr * AUDIO_INPUT_SECONDS) as usize;
        if capacity != self.capacity {
            self.capacity = capacity;
            self.buffer = vec![0.0; capacity * 2];
            self.written = 0;
        }
        self.sample_rate = sr;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let mut peak = 0.0f32;
        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            if l.is_finite() {
                let a = l.abs();
                if a > peak {
                    peak = a;
                }
            }
            if r.is_finite() {
                let a = r.abs();
                if a > peak {
                    peak = a;
                }
            }
            if self.written < self.capacity {
                let base = self.written * 2;
                if let Some(pair) = self.buffer.get_mut(base..base + 2) {
                    pair[0] = if l.is_finite() { l } else { 0.0 };
                    pair[1] = if r.is_finite() { r } else { 0.0 };
                }
                self.written += 1;
            }
        }
        self.level = peak.clamp(0.0, 1.0);
    }

    fn set_param(&mut self, _id: u32, _value: f32) {
        // `Level` is read-only: writes are ignored rather than stored, so the
        // meter can never be faked by automation.
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            input_param::LEVEL => self.level,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.written = 0;
        self.level = 0.0;
    }
}

/* ─────────────────────────────── take recorder ───────────────────────────── */

/// Parameter ids for [`TakeRecorderPlugin`].
pub mod take_param {
    /// Trigger threshold as a linear amplitude, `0..1`.
    pub const THRESHOLD: u32 = 0;
    /// `0` = disarmed, `1` = armed.
    pub const ARMED: u32 = 1;
    /// Frames captured, for a read-only progress meter.
    pub const CAPTURED: u32 = 2;
}

/// Factory for the threshold-triggered take recorder.
pub struct TakeRecorderPlugin {
    info: PluginInfo,
}

impl Default for TakeRecorderPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl TakeRecorderPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from(TAKE_RECORDER_ID),
                name: String::from("Take Recorder"),
                vendor: String::from("Ferrous Studio"),
                version: (0, 1, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through tap that records when armed and the input crosses the \
                     threshold, keeping 100 ms of pre-roll so the transient is not lost.",
                ),
                params: vec![
                    ParamInfo {
                        id: take_param::THRESHOLD,
                        name: String::from("Threshold"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.02,
                        flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                        steps: 0,
                    },
                    ParamInfo {
                        id: take_param::ARMED,
                        name: String::from("Armed"),
                        unit: String::new(),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                        steps: 2,
                    },
                    ParamInfo {
                        id: take_param::CAPTURED,
                        name: String::from("Captured"),
                        unit: String::from("fr"),
                        min: 0.0,
                        max: 1.0,
                        default: 0.0,
                        flags: PARAM_READONLY,
                        steps: 0,
                    },
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// Creates a concrete processor, so callers can reach
    /// [`TakeRecorderProcessor::armed`] and
    /// [`TakeRecorderProcessor::captured`] without downcasting.
    pub fn create_instance(&self) -> TakeRecorderProcessor {
        TakeRecorderProcessor::new()
    }
}

impl Plugin for TakeRecorderPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(TakeRecorderProcessor::new())
    }
}

/// Live instance of the take recorder.
pub struct TakeRecorderProcessor {
    sample_rate: f32,
    capacity: usize,
    buffer: Vec<f32>,
    written: usize,
    preroll: Vec<f32>,
    preroll_frames: usize,
    preroll_pos: usize,
    preroll_len: usize,
    armed: bool,
    triggered: bool,
    threshold: f32,
}

impl Default for TakeRecorderProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl TakeRecorderProcessor {
    /// Builds an instance prepared for 48 kHz, disarmed.
    pub fn new() -> Self {
        let mut s = Self {
            sample_rate: 48_000.0,
            capacity: 0,
            buffer: Vec::new(),
            written: 0,
            preroll: Vec::new(),
            preroll_frames: 0,
            preroll_pos: 0,
            preroll_len: 0,
            armed: false,
            triggered: false,
            threshold: 0.02,
        };
        s.prepare(48_000.0, 512);
        s
    }

    /// Arms or disarms the recorder.
    ///
    /// Disarming stops capture immediately and drops the pre-roll, so the next
    /// arming starts from a clean state. Already-captured audio is kept.
    pub fn armed(&mut self, on: bool) {
        if !on {
            self.triggered = false;
            self.preroll_len = 0;
            self.preroll_pos = 0;
        }
        self.armed = on;
    }

    /// True while the recorder is armed.
    pub fn is_armed(&self) -> bool {
        self.armed
    }

    /// Frames captured since the trigger fired.
    pub fn captured(&self) -> usize {
        self.written
    }

    /// The captured audio as interleaved stereo.
    pub fn samples(&self) -> &[f32] {
        let n = self.written.min(self.capacity) * 2;
        self.buffer.get(..n).unwrap_or(&[])
    }

    /// True once the trigger has fired for the current arming.
    pub fn has_triggered(&self) -> bool {
        self.triggered
    }

    /// Trigger threshold as a linear amplitude.
    pub fn threshold(&self) -> f32 {
        self.threshold
    }

    /// Sets the trigger threshold, clamped to `0..1`.
    pub fn set_threshold(&mut self, value: f32) {
        self.threshold = if value.is_finite() {
            value.clamp(0.0, 1.0)
        } else {
            0.02
        };
    }

    /// Drops the captured take and re-arms the trigger without disarming.
    pub fn clear(&mut self) {
        self.written = 0;
        self.triggered = false;
        self.preroll_len = 0;
        self.preroll_pos = 0;
    }

    /// Pushes one frame into the circular pre-roll.
    fn push_preroll(&mut self, l: f32, r: f32) {
        if self.preroll_frames == 0 {
            return;
        }
        let base = self.preroll_pos * 2;
        if let Some(pair) = self.preroll.get_mut(base..base + 2) {
            pair[0] = l;
            pair[1] = r;
        }
        self.preroll_pos = (self.preroll_pos + 1) % self.preroll_frames;
        if self.preroll_len < self.preroll_frames {
            self.preroll_len += 1;
        }
    }

    /// Copies the pre-roll into the take, oldest frame first.
    fn flush_preroll(&mut self) {
        if self.preroll_frames == 0 || self.preroll_len == 0 {
            return;
        }
        let start =
            (self.preroll_pos + self.preroll_frames - self.preroll_len) % self.preroll_frames;
        for k in 0..self.preroll_len {
            let idx = (start + k) % self.preroll_frames;
            let base = idx * 2;
            let l = self.preroll.get(base).copied().unwrap_or(0.0);
            let r = self.preroll.get(base + 1).copied().unwrap_or(0.0);
            self.push_take(l, r);
        }
        self.preroll_len = 0;
        self.preroll_pos = 0;
    }

    /// Appends one frame to the take if there is room.
    fn push_take(&mut self, l: f32, r: f32) {
        if self.written >= self.capacity {
            return;
        }
        let base = self.written * 2;
        if let Some(pair) = self.buffer.get_mut(base..base + 2) {
            pair[0] = l;
            pair[1] = r;
        }
        self.written += 1;
    }
}

impl Processor for TakeRecorderProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let capacity = (sr * TAKE_RECORDER_SECONDS) as usize;
        if capacity != self.capacity {
            self.capacity = capacity;
            self.buffer = vec![0.0; capacity * 2];
            self.written = 0;
        }
        let preroll_frames = ((sr * TAKE_PREROLL_SECONDS) as usize).max(1);
        if preroll_frames != self.preroll_frames {
            self.preroll_frames = preroll_frames;
            self.preroll = vec![0.0; preroll_frames * 2];
            self.preroll_pos = 0;
            self.preroll_len = 0;
        }
        self.sample_rate = sr;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        if !self.armed {
            return;
        }
        let frames = buffer.frames();
        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            let l = if l.is_finite() { l } else { 0.0 };
            let r = if r.is_finite() { r } else { 0.0 };
            if self.triggered {
                self.push_take(l, r);
                if self.written >= self.capacity {
                    // Full: stop looking for input so the take is not a
                    // partial overwrite of itself.
                    self.armed = false;
                    break;
                }
            } else {
                self.push_preroll(l, r);
                if l.abs().max(r.abs()) >= self.threshold {
                    self.triggered = true;
                    self.flush_preroll();
                    self.push_take(l, r);
                }
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            take_param::THRESHOLD => self.set_threshold(value),
            take_param::ARMED => self.armed(value >= 0.5),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            take_param::THRESHOLD => self.threshold,
            take_param::ARMED => {
                if self.armed {
                    1.0
                } else {
                    0.0
                }
            }
            take_param::CAPTURED => self.written as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f32::consts::TAU;

    const SR: f32 = 48_000.0;

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: SR,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn sine(frames: usize, amp: f32) -> Vec<f32> {
        (0..frames)
            .map(|i| amp * (TAU * 220.0 * (i as f32 / SR)).sin())
            .collect()
    }

    #[test]
    fn both_plugins_register() {
        let mut reg = Registry::new();
        assert_eq!(register_all(&mut reg), 2);
        assert_eq!(reg.len(), 2);
        assert!(reg.find(AUDIO_INPUT_ID).is_some());
        assert!(reg.find(TAKE_RECORDER_ID).is_some());
        assert_eq!(reg.in_category("Utility").len(), 2);
        assert_eq!(reg.by_kind(PluginKind::Utility).len(), 2);

        // Re-registration is rejected, not duplicated.
        assert_eq!(register_all(&mut reg), 0);
        assert_eq!(reg.len(), 2);
    }

    #[test]
    fn audio_input_passes_through_and_captures() {
        let plugin = AudioInputPlugin::new();
        assert_eq!(plugin.info().name, "Audio Input");
        assert_eq!(plugin.info().category, "Utility");

        let mut proc = plugin.create_instance();
        proc.prepare(SR, 256);

        let mut l = sine(256, 0.5);
        let mut r = l.clone();
        let l_before = l.clone();
        let c = ctx(256);
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );

        assert!(l.iter().all(|s| s.is_finite()), "NaN in output");
        assert_eq!(l, l_before, "capture tap must not alter the audio");
        assert!(proc.level() > 0.1, "level meter stuck at {}", proc.level());
        assert_eq!(proc.captured_frames(), 256);

        let take = proc.take().expect("captured audio");
        assert_eq!(take.len(), 256 * 2);
        assert!(take.iter().all(|s| s.is_finite()));
        assert!(proc.take().is_none(), "second take must be empty");
    }

    #[test]
    fn audio_input_level_is_read_only() {
        let mut proc = AudioInputProcessor::new();
        proc.set_param(input_param::LEVEL, 0.99);
        assert_eq!(proc.get_param(input_param::LEVEL), 0.0);
    }

    #[test]
    fn audio_input_stops_at_capacity() {
        let mut proc = AudioInputProcessor::new();
        proc.prepare(1_000.0, 64);
        let cap = proc.capacity_frames();
        let mut l = vec![0.1f32; cap + 100];
        let mut r = vec![0.1f32; cap + 100];
        let frames = l.len();
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &ctx(frames),
        );
        assert_eq!(proc.captured_frames(), cap);
        let take = proc.take().expect("take");
        assert_eq!(take.len(), cap * 2);
    }

    #[test]
    fn take_recorder_triggers_on_threshold() {
        let plugin = TakeRecorderPlugin::new();
        assert_eq!(plugin.info().name, "Take Recorder");

        let mut proc = plugin.create_instance();
        proc.prepare(SR, 256);
        proc.set_threshold(0.2);
        assert!(!proc.is_armed());

        // Disarmed: nothing is captured even with a hot signal.
        let mut l = sine(256, 0.9);
        let mut r = l.clone();
        let c = ctx(256);
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert_eq!(proc.captured(), 0);

        proc.armed(true);
        assert!(proc.is_armed());
        for _ in 0..4 {
            let mut l = sine(256, 0.9);
            let mut r = l.clone();
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
        }
        assert!(proc.has_triggered(), "threshold was never crossed");
        assert!(proc.captured() > 0, "nothing captured");
        assert!(proc.samples().iter().all(|s| s.is_finite()));
    }

    #[test]
    fn take_recorder_ignores_quiet_input() {
        let mut proc = TakeRecorderProcessor::new();
        proc.prepare(SR, 128);
        proc.set_threshold(0.5);
        proc.armed(true);
        let c = ctx(128);
        for _ in 0..8 {
            let mut l = vec![0.001f32; 128];
            let mut r = vec![0.001f32; 128];
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
        }
        assert!(!proc.has_triggered());
        assert_eq!(proc.captured(), 0);
    }

    #[test]
    fn take_recorder_keeps_preroll() {
        let mut proc = TakeRecorderProcessor::new();
        proc.prepare(10_000.0, 64);
        proc.set_threshold(0.5);
        proc.armed(true);
        let c = ctx(64);
        // Quiet frames fill the pre-roll (100 ms = 1000 frames at 10 kHz).
        for _ in 0..20 {
            let mut l = vec![0.0f32; 64];
            let mut r = vec![0.0f32; 64];
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
        }
        // One loud frame fires the trigger.
        let mut l = vec![0.0f32; 64];
        let mut r = vec![0.0f32; 64];
        l[0] = 0.9;
        r[0] = 0.9;
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert!(proc.has_triggered());
        assert!(
            proc.captured() > 1,
            "pre-roll was not flushed into the take (captured {})",
            proc.captured()
        );
    }

    #[test]
    fn take_recorder_params_round_trip() {
        let mut proc = TakeRecorderProcessor::new();
        proc.set_param(take_param::THRESHOLD, 0.3);
        assert!((proc.get_param(take_param::THRESHOLD) - 0.3).abs() < 1e-6);
        proc.set_param(take_param::ARMED, 1.0);
        assert!(proc.is_armed());
        assert!((proc.get_param(take_param::ARMED) - 1.0).abs() < 1e-6);
        proc.set_param(take_param::ARMED, 0.0);
        assert!(!proc.is_armed());
        proc.set_param(take_param::THRESHOLD, f32::NAN);
        assert!((proc.threshold() - 0.02).abs() < 1e-6);
    }

    #[test]
    fn both_processors_survive_hostile_input() {
        let mut input = AudioInputProcessor::new();
        input.prepare(SR, 64);
        let mut take = TakeRecorderProcessor::new();
        take.prepare(SR, 64);
        take.armed(true);

        let mut l = vec![f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.5, -1.5];
        l.extend(std::iter::repeat_n(0.0, 59));
        let mut r = l.clone();
        let c = ctx(64);
        input.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert!(input.level().is_finite());
        let captured = input.take().expect("take");
        assert!(captured.iter().all(|s| s.is_finite()));

        let mut l2 = vec![f32::NAN; 64];
        let mut r2 = l2.clone();
        take.process(
            AudioBuffer {
                left: &mut l2,
                right: &mut r2,
            },
            &c,
        );
        assert!(take.samples().iter().all(|s| s.is_finite()));
    }

    #[test]
    fn registry_instantiates_every_plugin() {
        let mut reg = Registry::new();
        register_all(&mut reg);
        for plugin in reg.all() {
            let mut proc = plugin.create();
            proc.prepare(SR, 128);
            let mut l = vec![0.25f32; 128];
            let mut r = vec![-0.25f32; 128];
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &ctx(128),
            );
            assert!(l.iter().chain(r.iter()).all(|s| s.is_finite()));
        }
    }
}
