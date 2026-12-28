//! `studio.ferrous.envelope_controller` — eight-stage envelope as a modulation source.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_LOG, PARAM_SMOOTH,
};

use crate::util::{finite_or_zero, param, readonly, stepped};

/// Parameter id of the first stage level (`P_LEVEL0..P_LEVEL0 + 7`).
pub const P_LEVEL0: u32 = 0;
/// Parameter id of the first stage time in milliseconds.
pub const P_TIME0: u32 = 8;
/// Parameter id: loop start stage index.
pub const P_LOOP_START: u32 = 16;
/// Parameter id: loop end stage index.
pub const P_LOOP_END: u32 = 17;
/// Parameter id: loop enable switch.
pub const P_LOOP_ON: u32 = 18;
/// Parameter id: current envelope value, read-only.
pub const P_VALUE: u32 = 19;

/// Number of envelope stages.
pub const STAGES: usize = 8;

/// Descriptor for the Envelope Controller plugin.
pub struct EnvelopeControllerPlugin {
    info: PluginInfo,
}

impl Default for EnvelopeControllerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl EnvelopeControllerPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let mut params: Vec<ParamInfo> = Vec::with_capacity(20);
        for i in 0..STAGES {
            let default = if i == 0 {
                1.0
            } else if i + 1 == STAGES {
                0.0
            } else {
                0.5
            };
            params.push(param(
                P_LEVEL0 + i as u32,
                &format!("Level {}", i + 1),
                "",
                0.0,
                1.0,
                default,
                PARAM_SMOOTH,
                0,
            ));
        }
        for i in 0..STAGES {
            params.push(param(
                P_TIME0 + i as u32,
                &format!("Time {}", i + 1),
                "ms",
                1.0,
                5000.0,
                200.0,
                PARAM_LOG | PARAM_SMOOTH,
                0,
            ));
        }
        params.push(stepped(P_LOOP_START, "Loop Start", 0.0, 7.0, 0.0, 8));
        params.push(stepped(P_LOOP_END, "Loop End", 0.0, 7.0, 7.0, 8));
        params.push(stepped(P_LOOP_ON, "Loop", 0.0, 1.0, 0.0, 2));
        params.push(readonly(P_VALUE, "Value", "", 0.0, 1.0));

        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.envelope_controller"),
                name: String::from("Envelope Controller"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Eight-stage free-running or note-triggered envelope generating a 0..1 control signal.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for EnvelopeControllerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(EnvelopeControllerProcessor::new(48_000.0))
    }
}

/// Live Envelope Controller instance. Audio is passed through untouched.
pub struct EnvelopeControllerProcessor {
    levels: [f32; STAGES],
    times_ms: [f32; STAGES],
    loop_start: usize,
    loop_end: usize,
    loop_on: bool,
    stage: usize,
    elapsed: usize,
    stage_len: usize,
    from: f32,
    value: f32,
    sample_rate: f32,
}

impl EnvelopeControllerProcessor {
    /// Builds an envelope in its initial stage.
    pub fn new(sample_rate: f32) -> Self {
        let mut p = Self {
            levels: [0.0; STAGES],
            times_ms: [200.0; STAGES],
            loop_start: 0,
            loop_end: STAGES - 1,
            loop_on: false,
            stage: 0,
            elapsed: 0,
            stage_len: 1,
            from: 0.0,
            value: 0.0,
            sample_rate: 48_000.0,
        };
        for i in 0..STAGES {
            p.levels[i] = if i == 0 {
                1.0
            } else if i + 1 == STAGES {
                0.0
            } else {
                0.5
            };
        }
        p.configure(sample_rate);
        p.restart();
        p
    }

    /// Current control value in `0..1`.
    pub fn value(&self) -> f32 {
        self.value
    }

    /// Restarts the envelope from stage zero, as a note-on would.
    pub fn trigger(&mut self) {
        self.restart();
    }

    /// Index of the stage currently being rendered.
    pub fn stage(&self) -> usize {
        self.stage
    }

    fn configure(&mut self, sample_rate: f32) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.stage_len = self.len_for(self.stage);
    }

    fn len_for(&self, stage: usize) -> usize {
        let ms = self.times_ms[stage].clamp(1.0, 5000.0);
        ((ms * 0.001 * self.sample_rate).round() as usize).max(1)
    }

    fn restart(&mut self) {
        self.stage = 0;
        self.elapsed = 0;
        self.from = 0.0;
        self.stage_len = self.len_for(0);
        self.value = 0.0;
    }

    fn advance(&mut self) {
        self.stage += 1;
        if self.stage >= STAGES {
            if self.loop_on {
                self.stage = self.loop_start.min(STAGES - 1);
                self.from = self.levels[self.stage];
            } else {
                self.stage = STAGES - 1;
                self.from = self.levels[STAGES - 1];
                self.value = self.from;
                self.elapsed = self.stage_len;
                return;
            }
        } else if self.loop_on && self.stage > self.loop_end {
            self.stage = self.loop_start.min(STAGES - 1);
            self.from = self.levels[self.stage];
        } else {
            self.from = self.levels[self.stage - 1];
        }
        self.elapsed = 0;
        self.stage_len = self.len_for(self.stage);
    }
}

impl Processor for EnvelopeControllerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.configure(sample_rate);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        // Pass audio through untouched; only the control signal is produced.
        for i in 0..frames {
            buffer.left[i] = finite_or_zero(buffer.left[i]);
            buffer.right[i] = finite_or_zero(buffer.right[i]);

            let t = (self.elapsed as f32 / self.stage_len as f32).clamp(0.0, 1.0);
            let target = self.levels[self.stage];
            self.value = (self.from + (target - self.from) * t).clamp(0.0, 1.0);

            if self.elapsed >= self.stage_len {
                let at_last = self.stage + 1 >= STAGES;
                if at_last && !self.loop_on {
                    self.value = self.levels[STAGES - 1];
                } else {
                    self.advance();
                }
            } else {
                self.elapsed += 1;
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if (P_LEVEL0..P_LEVEL0 + STAGES as u32).contains(&id) {
            let i = (id - P_LEVEL0) as usize;
            self.levels[i] = value.clamp(0.0, 1.0);
        } else if (P_TIME0..P_TIME0 + STAGES as u32).contains(&id) {
            let i = (id - P_TIME0) as usize;
            self.times_ms[i] = value.clamp(1.0, 5000.0);
            if i == self.stage {
                self.stage_len = self.len_for(i);
            }
        } else {
            match id {
                P_LOOP_START => self.loop_start = value.round().clamp(0.0, 7.0) as usize,
                P_LOOP_END => self.loop_end = value.round().clamp(0.0, 7.0) as usize,
                P_LOOP_ON => self.loop_on = value >= 0.5,
                _ => {}
            }
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if (P_LEVEL0..P_LEVEL0 + STAGES as u32).contains(&id) {
            self.levels[(id - P_LEVEL0) as usize]
        } else if (P_TIME0..P_TIME0 + STAGES as u32).contains(&id) {
            self.times_ms[(id - P_TIME0) as usize]
        } else {
            match id {
                P_LOOP_START => self.loop_start as f32,
                P_LOOP_END => self.loop_end as f32,
                P_LOOP_ON => {
                    if self.loop_on {
                        1.0
                    } else {
                        0.0
                    }
                }
                P_VALUE => self.value,
                _ => 0.0,
            }
        }
    }

    fn reset(&mut self) {
        self.restart();
    }

    fn latency_samples(&self) -> usize {
        0
    }
}
