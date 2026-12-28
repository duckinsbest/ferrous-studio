//! `studio.ferrous.vfx_sequencer` — a multi-page parameter sequencer.
//!
//! Four pages of sixteen steps. Each step carries a value and an on/off flag;
//! the sequencer reads the active page, finds the step under the playhead and
//! publishes that step's value on [`SequencerProcessor::current_value`], where a
//! parameter link can pick it up.
//!
//! # Timing
//!
//! The playhead comes from the transport when it is rolling: `position_beats`
//! is read once per block and the step is derived from it, so the sequencer
//! stays locked to the song even after a loop jump. When the transport is
//! stopped the sequencer free-runs on its own sample counter, which is what
//! makes the pattern visible (and auditionable) before playback starts.
//!
//! Step length is expressed in note values, so the pattern follows `ctx.bpm`
//! without any further configuration:
//!
//! ```text
//! samples_per_step = step_beats * 60 / bpm * sample_rate
//! ```
//!
//! Audio is a bit-exact passthrough.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam,
};

use crate::util::{norm, readonly, stepped, toggle, unit, CONTROL_PERIOD};

/// Steps per page.
pub const STEPS: usize = 16;
/// Pages.
pub const PAGES: usize = 4;
/// Total steps across every page.
///
/// Pinned to the project model's pattern budget: a sequencer that addressed
/// more steps than a pattern can hold could not be saved.
pub const TOTAL_STEPS: usize = fs_model::MAX_STEPS;

const _: () = assert!(PAGES * STEPS == TOTAL_STEPS);
/// Number of link targets a sequence can drive.
pub const TARGETS: usize = 8;

/// Parameter id: active page.
pub const P_PAGE: u32 = 0;
/// Parameter id of the first step value; occupies `1..65`.
pub const P_STEP0: u32 = 1;
/// Parameter id of the first step enable; occupies `65..129`.
pub const P_ENABLE0: u32 = 65;
/// Parameter id: link target index.
pub const P_TARGET: u32 = 129;
/// Parameter id: rate division.
pub const P_RATE: u32 = 130;
/// Parameter id: value smoothing.
pub const P_SMOOTH: u32 = 131;
/// Parameter id: pattern length in steps.
pub const P_LENGTH: u32 = 132;
/// Parameter id: read-only current step index.
pub const P_CURRENT: u32 = 133;

/// Note value of one step, in beats, indexed by [`P_RATE`].
pub const RATES: [(&str, f64); 6] = [
    ("1/1", 4.0),
    ("1/2", 2.0),
    ("1/4", 1.0),
    ("1/8", 0.5),
    ("1/16", 0.25),
    ("1/32", 0.125),
];

/// Builds the parameter table.
pub fn params() -> Vec<ParamInfo> {
    let mut v = Vec::with_capacity(134);
    v.push(stepped(P_PAGE, "Page", 0.0, 3.0, 0.0, 4));
    v.extend((0..TOTAL_STEPS).map(|i| {
        norm(
            P_STEP0 + i as u32,
            &format!("Page {} Step {}", i / STEPS + 1, i % STEPS + 1),
            0.0,
        )
    }));
    v.extend((0..TOTAL_STEPS).map(|i| {
        toggle(
            P_ENABLE0 + i as u32,
            &format!("Page {} Step {} On", i / STEPS + 1, i % STEPS + 1),
            1.0,
        )
    }));
    v.push(stepped(P_TARGET, "Target", 0.0, 7.0, 0.0, 8));
    v.push(stepped(P_RATE, "Rate", 0.0, 5.0, 2.0, 6));
    v.push(norm(P_SMOOTH, "Smooth", 0.0));
    v.push(stepped(P_LENGTH, "Length", 1.0, 16.0, 16.0, 16));
    v.push(readonly(P_CURRENT, "Current Step", "", 0.0, 15.0));
    v
}

/// Descriptor for the sequencer.
pub struct SequencerPlugin {
    info: PluginInfo,
}

impl Default for SequencerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl SequencerPlugin {
    /// Builds the descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.vfx_sequencer"),
                name: String::from("VFX Sequencer"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Four pages of sixteen steps driving one of eight link targets, locked to the transport.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for SequencerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SequencerProcessor::new())
    }
}

/// Live sequencer.
pub struct SequencerProcessor {
    values: [f32; TOTAL_STEPS],
    enabled: [bool; TOTAL_STEPS],
    page: usize,
    target: usize,
    rate: usize,
    length: usize,
    current: usize,
    /// Free-running sample clock, used while the transport is stopped.
    samples: u64,
    /// One-pole smoother for the published value.
    smooth: SmoothedParam,
    smooth_ms: f32,
    phase: usize,
    sample_rate: f32,
}

impl Default for SequencerProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl SequencerProcessor {
    /// Builds an empty pattern: all steps on, all values zero, length 16.
    pub fn new() -> Self {
        Self {
            values: [0.0; TOTAL_STEPS],
            enabled: [true; TOTAL_STEPS],
            page: 0,
            target: 0,
            rate: 2,
            length: STEPS,
            current: 0,
            samples: 0,
            smooth: SmoothedParam::new(0.0, 48_000.0, 0.0),
            smooth_ms: 0.0,
            phase: 0,
            sample_rate: 48_000.0,
        }
    }

    /// Writes one step on the active page. Out-of-range steps are ignored.
    pub fn set_step(&mut self, step: usize, value: f32, on: bool) {
        if step >= STEPS {
            return;
        }
        let i = self.page * STEPS + step;
        if let Some(v) = self.values.get_mut(i) {
            *v = unit(value);
        }
        if let Some(e) = self.enabled.get_mut(i) {
            *e = on;
        }
    }

    /// Reads one step of the active page as `(value, enabled)`.
    pub fn step(&self, step: usize) -> Option<(f32, bool)> {
        if step >= STEPS {
            return None;
        }
        let i = self.page * STEPS + step;
        Some((*self.values.get(i)?, *self.enabled.get(i)?))
    }

    /// Index of the step under the playhead.
    pub fn current_step(&self) -> usize {
        self.current
    }

    /// Value the sequencer is publishing right now, after smoothing.
    pub fn current_value(&self) -> f32 {
        self.smooth.value()
    }

    /// Value of the step under the playhead, before smoothing.
    pub fn raw_value(&self) -> f32 {
        let i = self.page * STEPS + self.current;
        match (self.values.get(i), self.enabled.get(i)) {
            (Some(v), Some(true)) => *v,
            _ => 0.0,
        }
    }

    /// Link target the sequence drives, `0..8`.
    pub fn target(&self) -> usize {
        self.target
    }

    /// Length of one step in beats.
    pub fn step_beats(&self) -> f64 {
        RATES.get(self.rate).map(|r| r.1).unwrap_or(1.0)
    }

    /// Step index for a position in beats, wrapped to the pattern length.
    pub fn step_index_at(&self, beats: f64) -> usize {
        if !beats.is_finite() {
            return 0;
        }
        let spb = self.step_beats();
        if spb <= 0.0 {
            return 0;
        }
        let len = self.length.max(1) as i64;
        let n = (beats / spb).floor();
        if !n.is_finite() || n.abs() > 1e15 {
            return 0;
        }
        (n as i64).rem_euclid(len) as usize
    }

    /// Frames one step lasts at `bpm` and `sample_rate`.
    ///
    /// At 120 bpm, 48 kHz and a 1/4-note rate this is exactly `24000`.
    pub fn samples_per_step(&self, bpm: f32, sample_rate: f32) -> f64 {
        let bpm = if bpm.is_finite() && bpm > 0.0 {
            bpm as f64
        } else {
            120.0
        };
        let sr = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate as f64
        } else {
            48_000.0
        };
        self.step_beats() * 60.0 / bpm * sr
    }

    /// Position in beats derived from the free-running clock.
    fn free_beats(&self, bpm: f32) -> f64 {
        let bpm = if bpm.is_finite() && bpm > 0.0 {
            bpm as f64
        } else {
            120.0
        };
        let sr = if self.sample_rate > 0.0 {
            self.sample_rate as f64
        } else {
            48_000.0
        };
        self.samples as f64 * bpm / 60.0 / sr
    }

    fn rebuild_smoother(&mut self) {
        self.smooth = SmoothedParam::new(self.smooth.value(), self.sample_rate, self.smooth_ms);
    }

    /// Advances the playhead and the value smoother by `frames` audio frames.
    ///
    /// Public so a stopped transport can still scrub the pattern.
    pub fn advance(&mut self, frames: usize, bpm: f32) {
        self.current = self.step_index_at(self.free_beats(bpm));
        self.phase = self.phase.saturating_add(frames);
        while self.phase >= CONTROL_PERIOD {
            self.phase -= CONTROL_PERIOD;
            self.smooth.set_target(self.raw_value());
            self.smooth.next();
        }
        self.samples = self.samples.saturating_add(frames as u64);
    }
}

impl Processor for SequencerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.rebuild_smoother();
        self.phase = 0;
    }

    fn process(&mut self, _buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = ctx.frames.min(1 << 20);
        if ctx.playing && ctx.position_beats.is_finite() && ctx.position_beats >= 0.0 {
            // Transport drives the playhead: sample-accurate and loop-safe.
            self.current = self.step_index_at(ctx.position_beats);
            self.samples = 0;
        } else {
            self.current = self.step_index_at(self.free_beats(ctx.bpm));
        }
        self.phase = self.phase.saturating_add(frames);
        while self.phase >= CONTROL_PERIOD {
            self.phase -= CONTROL_PERIOD;
            self.smooth.set_target(self.raw_value());
            self.smooth.next();
        }
        self.samples = self.samples.saturating_add(frames as u64);
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_PAGE => self.page = (value.round().clamp(0.0, 3.0)) as usize,
            P_STEP0..=64 => {
                let i = (id - P_STEP0) as usize;
                if let Some(v) = self.values.get_mut(i) {
                    *v = unit(value);
                }
            }
            P_ENABLE0..=128 => {
                let i = (id - P_ENABLE0) as usize;
                if let Some(e) = self.enabled.get_mut(i) {
                    *e = value >= 0.5;
                }
            }
            P_TARGET => self.target = (value.round().clamp(0.0, 7.0)) as usize,
            P_RATE => self.rate = (value.round().clamp(0.0, 5.0)) as usize,
            P_SMOOTH => {
                self.smooth_ms = 200.0 * unit(value);
                self.rebuild_smoother();
            }
            P_LENGTH => self.length = (value.round().clamp(1.0, 16.0)) as usize,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_PAGE => self.page as f32,
            P_STEP0..=64 => self
                .values
                .get((id - P_STEP0) as usize)
                .copied()
                .unwrap_or(0.0),
            P_ENABLE0..=128 => match self.enabled.get((id - P_ENABLE0) as usize) {
                Some(true) => 1.0,
                _ => 0.0,
            },
            P_TARGET => self.target as f32,
            P_RATE => self.rate as f32,
            P_SMOOTH => (self.smooth_ms / 200.0).clamp(0.0, 1.0),
            P_LENGTH => self.length as f32,
            P_CURRENT => self.current as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.samples = 0;
        self.phase = 0;
        self.current = 0;
        self.smooth.set_immediate(0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::Registry;

    fn ctx(frames: usize, bpm: f32, beats: f64, playing: bool) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm,
            position_beats: beats,
            playing,
        }
    }

    #[test]
    fn registered() {
        let mut r = Registry::new();
        assert_eq!(crate::register_all(&mut r), 9);
        assert!(r.find("studio.ferrous.vfx_sequencer").is_some());
    }

    #[test]
    fn param_table_complete() {
        let p = SequencerPlugin::new();
        assert_eq!(p.info().params.len(), 134);
        assert!(p.info().param(P_PAGE).unwrap().is_stepped());
        assert!(p.info().param(P_ENABLE0).unwrap().is_stepped());
        assert!(p.info().param(P_CURRENT).unwrap().flags & fs_plugin_api::PARAM_READONLY != 0);
        assert_eq!(p.info().param(P_LENGTH).unwrap().max, 16.0);
        assert_eq!(p.info().param(P_STEP0).unwrap().max, 1.0);
    }

    #[test]
    fn passthrough_is_bit_exact() {
        let mut proc = SequencerPlugin::new().create();
        proc.prepare(48_000.0, 256);
        proc.set_param(P_STEP0, 1.0);
        let mut l: Vec<f32> = (0..256).map(|i| (i as f32 * 0.009).sin()).collect();
        let mut r: Vec<f32> = (0..256).map(|i| (i as f32 * 0.021).cos()).collect();
        let (lb, rb) = (l.clone(), r.clone());
        let c = ctx(256, 120.0, 0.0, true);
        for _ in 0..8 {
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            assert_eq!(l, lb);
            assert_eq!(r, rb);
        }
    }

    #[test]
    fn samples_per_step_is_exact() {
        let mut proc = SequencerProcessor::new();
        proc.prepare(48_000.0, 256);
        proc.set_param(P_RATE, 2.0); // 1/4 note
        assert_eq!(proc.samples_per_step(120.0, 48_000.0), 24_000.0);
        proc.set_param(P_RATE, 4.0); // 1/16 note
        assert_eq!(proc.samples_per_step(120.0, 48_000.0), 6_000.0);
        proc.set_param(P_RATE, 2.0);
        assert_eq!(proc.samples_per_step(60.0, 48_000.0), 48_000.0);
    }

    #[test]
    fn step_advances_at_expected_sample() {
        let mut proc = SequencerProcessor::new();
        proc.prepare(48_000.0, 1000);
        proc.set_param(P_RATE, 2.0); // 24000 samples per step at 120 bpm
        proc.set_param(P_LENGTH, 16.0);
        let c = ctx(1000, 120.0, -1.0, false); // stopped: free-run clock
        let mut l = vec![0.0f32; 1000];
        let mut r = vec![0.0f32; 1000];
        // 24 blocks cover samples 0..24000; the playhead is still on step 1
        // for the block that starts at 23000.
        for _ in 0..24 {
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
        }
        assert_eq!(proc.current_step(), 0, "step 1 lasts until sample 24000");
        // The next block starts at sample 24000 — exactly one step in.
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert_eq!(proc.current_step(), 1, "step 2 starts at sample 24000");
        // The block after that starts at 25000 and is still inside step 2.
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert_eq!(proc.current_step(), 1);
    }

    #[test]
    fn step_index_wraps_at_length() {
        let mut proc = SequencerProcessor::new();
        proc.set_param(P_RATE, 2.0);
        proc.set_param(P_LENGTH, 4.0);
        assert_eq!(proc.step_index_at(0.0), 0);
        assert_eq!(proc.step_index_at(0.99), 0);
        assert_eq!(proc.step_index_at(1.0), 1);
        assert_eq!(proc.step_index_at(3.5), 3);
        assert_eq!(proc.step_index_at(4.0), 0, "wraps to the top");
        assert_eq!(proc.step_index_at(-1.0), 3, "negative beats wrap backwards");
        assert_eq!(proc.step_index_at(f64::NAN), 0);
        assert_eq!(proc.step_index_at(f64::INFINITY), 0);
    }

    #[test]
    fn transport_position_wins() {
        let mut proc = SequencerProcessor::new();
        proc.prepare(48_000.0, 512);
        proc.set_param(P_RATE, 2.0);
        let c = ctx(512, 120.0, 8.0, true);
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        proc.process(
            AudioBuffer {
                left: &mut l,
                right: &mut r,
            },
            &c,
        );
        assert_eq!(proc.current_step(), 8, "8 beats is step 8 at a 1/4 rate");
        assert_eq!(proc.get_param(P_CURRENT), 8.0);
    }

    #[test]
    fn pages_are_independent() {
        let mut proc = SequencerProcessor::new();
        proc.set_param(P_PAGE, 0.0);
        proc.set_step(0, 0.25, true);
        proc.set_param(P_PAGE, 1.0);
        proc.set_step(0, 0.75, true);
        assert_eq!(proc.step(0), Some((0.75, true)));
        proc.set_param(P_PAGE, 0.0);
        assert_eq!(proc.step(0), Some((0.25, true)));
        assert_eq!(proc.step(99), None);
    }

    #[test]
    fn disabled_step_reads_zero() {
        let mut proc = SequencerProcessor::new();
        proc.set_param(P_LENGTH, 4.0);
        proc.set_param(P_RATE, 2.0);
        proc.set_step(2, 1.0, false);
        proc.current = 2;
        assert_eq!(proc.raw_value(), 0.0);
        proc.set_step(2, 1.0, true);
        assert_eq!(proc.raw_value(), 1.0);
    }

    #[test]
    fn target_and_rate_params_round_trip() {
        let mut proc = SequencerProcessor::new();
        proc.set_param(P_TARGET, 7.0);
        proc.set_param(P_RATE, 5.0);
        assert_eq!(proc.target(), 7);
        assert_eq!(proc.step_beats(), 0.125);
        assert_eq!(proc.get_param(P_TARGET), 7.0);
        assert_eq!(proc.get_param(P_RATE), 5.0);
    }

    #[test]
    fn step_params_are_addressable() {
        let mut proc = SequencerProcessor::new();
        // The 64 step parameters are global: page 2, step 3 is index 16 + 2.
        proc.set_param(P_PAGE, 1.0);
        proc.set_param(P_STEP0 + 18, 0.4);
        assert_eq!(proc.step(2), Some((0.4, true)));
        proc.set_param(P_ENABLE0 + 18, 0.0);
        assert_eq!(proc.step(2), Some((0.4, false)));
        assert_eq!(proc.get_param(P_STEP0 + 18), 0.4);
        assert_eq!(proc.get_param(P_ENABLE0 + 18), 0.0);
        // Page 1 step 3 is untouched by that write.
        proc.set_param(P_PAGE, 0.0);
        assert_eq!(proc.step(2), Some((0.0, true)));
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc = SequencerProcessor::new();
        proc.prepare(48_000.0, 512);
        proc.set_param(P_SMOOTH, 1.0);
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        for i in 0..94 {
            let beats = i as f64 * 0.1;
            let c = ctx(512, 120.0, beats, true);
            proc.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &c,
            );
            assert!(proc.current_value().is_finite());
            assert!(proc.raw_value().is_finite());
            assert!((0.0..=1.0).contains(&proc.current_value()));
        }
    }
}
