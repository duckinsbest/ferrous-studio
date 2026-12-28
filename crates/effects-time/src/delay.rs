//! `studio.ferrous.delay` — stereo delay with tempo sync, ping-pong and a
//! filtered feedback path.
//!
//! The line is allocated once in [`Processor::prepare`] and is sized for the
//! worst case the parameters can ask for: the full 2000 ms, plus the widest
//! stereo offset, plus modulation headroom. Feedback is hard-limited below
//! unity after the user value is read, so the loop can never run away.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{DelayLine, OnePoleHp, OnePoleLp};

/// Longest delay the parameter set allows, in milliseconds.
pub const MAX_TIME_MS: f32 = 2000.0;

/// Hard ceiling applied to the feedback coefficient. Values above this are
/// clamped so a resonant loop decays instead of diverging.
pub const MAX_FEEDBACK: f32 = 0.95;

/// Tempo divisions in beats, indexed by the stepped `sync` parameter minus one.
const SYNC_BEATS: [f32; 9] = [
    4.0,       // 1/1
    2.0,       // 1/2
    1.0,       // 1/4
    0.5,       // 1/8
    0.25,      // 1/16
    1.0 / 3.0, // 1/8T
    1.0 / 6.0, // 1/16T
    0.75,      // 1/8D
    0.375,     // 1/16D
];

/// Parameter ids. Stable for the life of the plugin.
pub mod ids {
    /// Delay time in milliseconds (free mode).
    pub const TIME: u32 = 0;
    /// Tempo-sync division selector.
    pub const SYNC: u32 = 1;
    /// Feedback amount, `0..1.1` as exposed, clamped internally.
    pub const FEEDBACK: u32 = 2;
    /// Ping-pong cross-feedback switch.
    pub const PINGPONG: u32 = 3;
    /// Right-channel time offset, as a fraction of the delay time.
    pub const STEREO_OFFSET: u32 = 4;
    /// High-cut corner on the feedback path.
    pub const HIGH_CUT: u32 = 5;
    /// Low-cut corner on the feedback path.
    pub const LOW_CUT: u32 = 6;
    /// Modulation LFO rate.
    pub const MOD_RATE: u32 = 7;
    /// Modulation depth.
    pub const MOD_DEPTH: u32 = 8;
    /// Dry/wet.
    pub const MIX: u32 = 9;
}

/// Builds the parameter table.
fn params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: ids::TIME,
            name: String::from("Time"),
            unit: String::from("ms"),
            min: 1.0,
            max: MAX_TIME_MS,
            default: 375.0,
            flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::SYNC,
            name: String::from("Sync"),
            unit: String::new(),
            min: 0.0,
            max: 9.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 10,
        },
        ParamInfo {
            id: ids::FEEDBACK,
            name: String::from("Feedback"),
            unit: String::new(),
            min: 0.0,
            max: 1.1,
            default: 0.35,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::PINGPONG,
            name: String::from("Ping-Pong"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo {
            id: ids::STEREO_OFFSET,
            name: String::from("Stereo Offset"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::HIGH_CUT,
            name: String::from("High Cut"),
            unit: String::from("Hz"),
            min: 200.0,
            max: 20_000.0,
            default: 8_000.0,
            flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::LOW_CUT,
            name: String::from("Low Cut"),
            unit: String::from("Hz"),
            min: 20.0,
            max: 2_000.0,
            default: 40.0,
            flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::MOD_RATE,
            name: String::from("Mod Rate"),
            unit: String::from("Hz"),
            min: 0.05,
            max: 8.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::MOD_DEPTH,
            name: String::from("Mod Depth"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::MIX,
            name: String::from("Mix"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.3,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
    ]
}

/// Descriptor for the delay effect.
pub struct DelayPlugin {
    info: PluginInfo,
}

impl Default for DelayPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl DelayPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.delay"),
                name: String::from("Delay"),
                vendor: String::from("Ferrous Studio"),
                version: (0, 1, 0),
                kind: PluginKind::Effect,
                category: String::from("Delay"),
                description: String::from(
                    "Tempo-synced stereo delay with ping-pong routing, a filtered \
                     feedback path and modulated read position.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for DelayPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(DelayProcessor::new())
    }
}

/// Live delay instance.
pub struct DelayProcessor {
    /// Raw user values, mirroring what the host sent.
    time_ms: f32,
    sync: f32,
    feedback: f32,
    pingpong: bool,
    stereo_offset: f32,
    high_cut: f32,
    low_cut: f32,
    mod_rate: f32,
    mod_depth: f32,
    mix: f32,

    /// Smoothers.
    s_time: SmoothedParam,
    s_feedback: SmoothedParam,
    s_offset: SmoothedParam,
    s_mix: SmoothedParam,
    s_mod_depth: SmoothedParam,

    /// Audio state.
    line_l: DelayLine,
    line_r: DelayLine,
    lp_l: OnePoleLp,
    lp_r: OnePoleLp,
    hp_l: OnePoleHp,
    hp_r: OnePoleHp,

    lfo_phase: f32,
    sample_rate: f32,
    /// False until the first `process` call; parameter changes before that jump
    /// straight to their value instead of ramping.
    started: bool,
    /// Cached delay in samples for `tail_seconds`.
    last_delay_samples: f32,
}

impl DelayProcessor {
    /// Fresh instance with defaults and empty (unallocated) lines.
    pub fn new() -> Self {
        Self {
            time_ms: 375.0,
            sync: 0.0,
            feedback: 0.35,
            pingpong: false,
            stereo_offset: 0.0,
            high_cut: 8_000.0,
            low_cut: 40.0,
            mod_rate: 0.5,
            mod_depth: 0.0,
            mix: 0.3,
            s_time: SmoothedParam::new(375.0, 48_000.0, 30.0),
            s_feedback: SmoothedParam::new(0.35, 48_000.0, 20.0),
            s_offset: SmoothedParam::new(0.0, 48_000.0, 30.0),
            s_mix: SmoothedParam::new(0.3, 48_000.0, 20.0),
            s_mod_depth: SmoothedParam::new(0.0, 48_000.0, 40.0),
            line_l: DelayLine::new(8),
            line_r: DelayLine::new(8),
            lp_l: OnePoleLp::default(),
            lp_r: OnePoleLp::default(),
            hp_l: OnePoleHp::default(),
            hp_r: OnePoleHp::default(),
            lfo_phase: 0.0,
            sample_rate: 48_000.0,
            started: false,
            last_delay_samples: 18_000.0,
        }
    }

    /// Delay in samples implied by the current parameters, before smoothing.
    fn target_delay_samples(&self, bpm: f32, sr: f32) -> f32 {
        let sync = self.sync.round() as usize;
        let ms = if sync == 0 {
            self.time_ms.clamp(1.0, MAX_TIME_MS)
        } else {
            let beats = SYNC_BEATS[(sync - 1).min(SYNC_BEATS.len() - 1)];
            let safe_bpm = if bpm.is_finite() && bpm > 1.0 {
                bpm
            } else {
                120.0
            };
            beats * 60_000.0 / safe_bpm
        };
        (ms * 0.001 * sr).clamp(1.0, MAX_TIME_MS * 0.001 * sr)
    }
}

impl Default for DelayProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for DelayProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        let sr = if sample_rate.is_finite() && sample_rate > 1_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.sample_rate = sr;
        // 2000 ms base + 50 % stereo offset + 8 ms of modulation + guard.
        let cap = (sr * (MAX_TIME_MS * 0.001 * 1.5 + 0.02)) as usize + 8;
        self.line_l = DelayLine::new(cap);
        self.line_r = DelayLine::new(cap);
        self.s_time = SmoothedParam::new(self.target_delay_samples(120.0, sr), sr, 30.0);
        self.s_feedback = SmoothedParam::new(self.feedback.min(MAX_FEEDBACK), sr, 20.0);
        self.s_offset = SmoothedParam::new(self.stereo_offset, sr, 30.0);
        self.s_mix = SmoothedParam::new(self.mix, sr, 20.0);
        self.s_mod_depth = SmoothedParam::new(self.mod_depth, sr, 40.0);
        self.lp_l.set_cutoff(self.high_cut, sr);
        self.lp_r.set_cutoff(self.high_cut, sr);
        self.hp_l.set_cutoff(self.low_cut, sr);
        self.hp_r.set_cutoff(self.low_cut, sr);
        self.lfo_phase = 0.0;
        self.started = false;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let sr = self.sample_rate;
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let bpm = if ctx.bpm.is_finite() && ctx.bpm > 1.0 {
            ctx.bpm
        } else {
            120.0
        };

        self.lp_l.set_cutoff(self.high_cut, sr);
        self.lp_r.set_cutoff(self.high_cut, sr);
        self.hp_l.set_cutoff(self.low_cut, sr);
        self.hp_r.set_cutoff(self.low_cut, sr);

        let sync = self.sync.round() as usize;
        let sync_samples = if sync == 0 {
            0.0
        } else {
            let beats = SYNC_BEATS[(sync - 1).min(SYNC_BEATS.len() - 1)];
            (beats * 60.0 / bpm * sr).clamp(1.0, MAX_TIME_MS * 0.001 * sr)
        };

        let lfo_inc = self.mod_rate.clamp(0.0, 100.0) / sr;
        // 8 ms of sweep at full depth keeps the read head inside the line.
        let max_mod = 0.008 * sr;

        for i in 0..frames {
            let time_s = if sync == 0 {
                self.s_time.next()
            } else {
                let _ = self.s_time.next();
                sync_samples
            };
            let fb = self.s_feedback.next().clamp(0.0, MAX_FEEDBACK);
            let offset = self.s_offset.next().clamp(0.0, 1.0);
            let mix = self.s_mix.next().clamp(0.0, 1.0);
            let depth = self.s_mod_depth.next().clamp(0.0, 1.0);

            self.lfo_phase += lfo_inc;
            if self.lfo_phase >= 1.0 {
                self.lfo_phase -= 1.0;
            }
            let lfo = (core::f32::consts::TAU * self.lfo_phase).sin() * depth * max_mod;

            let d_l = (time_s + lfo).max(1.0);
            let d_r = (time_s * (1.0 + 0.5 * offset) + lfo).max(1.0);
            self.last_delay_samples = d_l;

            let in_l = buffer.left[i];
            let in_r = buffer.right[i];

            let wet_l = self.line_l.read(d_l);
            let wet_r = self.line_r.read(d_r);

            // Filters live on the feedback path only.
            let f_l = self.hp_l.process(self.lp_l.process(wet_l));
            let f_r = self.hp_r.process(self.lp_r.process(wet_r));

            let (feed_l, feed_r) = if self.pingpong {
                (in_l + f_r * fb, in_r + f_l * fb)
            } else {
                (in_l + f_l * fb, in_r + f_r * fb)
            };

            self.line_l.write(feed_l);
            self.line_r.write(feed_r);

            let out_l = in_l * (1.0 - mix) + wet_l * mix;
            let out_r = in_r * (1.0 - mix) + wet_r * mix;
            buffer.left[i] = if out_l.is_finite() { out_l } else { 0.0 };
            buffer.right[i] = if out_r.is_finite() { out_r } else { 0.0 };
        }

        self.started = true;
    }

    fn set_param(&mut self, id: u32, value: f32) {
        let v = if value.is_finite() { value } else { 0.0 };
        match id {
            ids::TIME => {
                self.time_ms = v.clamp(1.0, MAX_TIME_MS);
                let samples = self.target_delay_samples(120.0, self.sample_rate);
                if self.started {
                    self.s_time.set_target(samples);
                } else {
                    self.s_time.set_immediate(samples);
                }
            }
            ids::SYNC => {
                self.sync = v.clamp(0.0, 9.0).round();
            }
            ids::FEEDBACK => {
                self.feedback = v.clamp(0.0, 1.1);
                let target = self.feedback.min(MAX_FEEDBACK);
                if self.started {
                    self.s_feedback.set_target(target);
                } else {
                    self.s_feedback.set_immediate(target);
                }
            }
            ids::PINGPONG => self.pingpong = v >= 0.5,
            ids::STEREO_OFFSET => {
                self.stereo_offset = v.clamp(0.0, 1.0);
                if self.started {
                    self.s_offset.set_target(self.stereo_offset);
                } else {
                    self.s_offset.set_immediate(self.stereo_offset);
                }
            }
            ids::HIGH_CUT => self.high_cut = v.clamp(200.0, 20_000.0),
            ids::LOW_CUT => self.low_cut = v.clamp(20.0, 2_000.0),
            ids::MOD_RATE => self.mod_rate = v.clamp(0.05, 8.0),
            ids::MOD_DEPTH => {
                self.mod_depth = v.clamp(0.0, 1.0);
                if self.started {
                    self.s_mod_depth.set_target(self.mod_depth);
                } else {
                    self.s_mod_depth.set_immediate(self.mod_depth);
                }
            }
            ids::MIX => {
                self.mix = v.clamp(0.0, 1.0);
                if self.started {
                    self.s_mix.set_target(self.mix);
                } else {
                    self.s_mix.set_immediate(self.mix);
                }
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::TIME => self.time_ms,
            ids::SYNC => self.sync,
            ids::FEEDBACK => self.feedback,
            ids::PINGPONG => {
                if self.pingpong {
                    1.0
                } else {
                    0.0
                }
            }
            ids::STEREO_OFFSET => self.stereo_offset,
            ids::HIGH_CUT => self.high_cut,
            ids::LOW_CUT => self.low_cut,
            ids::MOD_RATE => self.mod_rate,
            ids::MOD_DEPTH => self.mod_depth,
            ids::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.line_l.clear();
        self.line_r.clear();
        self.lp_l.reset();
        self.lp_r.reset();
        self.hp_l.reset();
        self.hp_r.reset();
        self.lfo_phase = 0.0;
    }

    fn latency_samples(&self) -> usize {
        0
    }

    /// Time for the loop to fall 60 dB, derived from the feedback coefficient.
    fn tail_seconds(&self) -> f32 {
        let sr = self.sample_rate.max(1.0);
        let t = self.last_delay_samples / sr;
        let fb = self.feedback.min(MAX_FEEDBACK).max(0.0);
        if fb <= 1e-3 {
            return t;
        }
        // -60 dB after n repeats: fb^n = 0.001
        let n = (0.001f32.ln() / fb.ln()).max(1.0);
        (t * n).clamp(t, 60.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(dead_code)]
    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    fn run(proc: &mut dyn Processor, l: &mut [f32], r: &mut [f32], bpm: f32) {
        let frames = l.len();
        let c = ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm,
            position_beats: 0.0,
            playing: true,
        };
        let buf = AudioBuffer { left: l, right: r };
        proc.process(buf, &c);
    }

    #[test]
    fn info_is_well_formed() {
        let p = DelayPlugin::new();
        let info = p.info();
        assert_eq!(info.id, "studio.ferrous.delay");
        assert_eq!(info.category, "Delay");
        assert_eq!(info.params.len(), 10);
        assert!(info.param(ids::TIME).unwrap().flags & PARAM_LOG != 0);
        assert!(info.param(ids::SYNC).unwrap().is_stepped());
        assert!(info.param(ids::SYNC).unwrap().steps == 10);
        assert!(info.param(ids::MIX).unwrap().flags & PARAM_SMOOTH != 0);
    }

    #[test]
    fn impulse_lands_at_100_ms() {
        let p = DelayPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 512);
        proc.set_param(ids::TIME, 100.0);
        proc.set_param(ids::SYNC, 0.0);
        proc.set_param(ids::FEEDBACK, 0.0);
        proc.set_param(ids::MOD_DEPTH, 0.0);
        proc.set_param(ids::STEREO_OFFSET, 0.0);
        proc.set_param(ids::MIX, 1.0);
        proc.set_param(ids::LOW_CUT, 20.0);
        proc.set_param(ids::HIGH_CUT, 20_000.0);

        let mut l = vec![0.0f32; 9_600];
        let mut r = vec![0.0f32; 9_600];
        l[0] = 1.0;
        r[0] = 1.0;
        run(proc.as_mut(), &mut l, &mut r, 120.0);

        let mut peak = 0.0f32;
        let mut at = 0usize;
        for (i, v) in l.iter().enumerate().skip(10) {
            if v.abs() > peak {
                peak = v.abs();
                at = i;
            }
        }
        assert!(peak > 0.5, "delayed impulse too quiet: {peak}");
        let expected = 4_800i64;
        let delta = (at as i64 - expected).abs();
        assert!(delta <= 2, "impulse at {at}, expected {expected}");
    }

    #[test]
    fn max_feedback_stays_finite_for_ten_seconds() {
        let p = DelayPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 256);
        proc.set_param(ids::TIME, 5.0);
        proc.set_param(ids::FEEDBACK, 1.1);
        proc.set_param(ids::MIX, 1.0);
        proc.set_param(ids::HIGH_CUT, 20_000.0);
        proc.set_param(ids::LOW_CUT, 20.0);
        proc.set_param(ids::PINGPONG, 1.0);

        let total = 48_000 * 10;
        let block = 256;
        let mut phase = 0.0f32;
        let mut peak = 0.0f32;
        let mut l = vec![0.0f32; block];
        let mut r = vec![0.0f32; block];
        let mut done = 0;
        while done < total {
            for i in 0..block {
                let s = (core::f32::consts::TAU * 220.0 * (done + i) as f32 / 48_000.0).sin() * 0.8;
                l[i] = s;
                r[i] = s;
            }
            phase += block as f32;
            run(proc.as_mut(), &mut l, &mut r, 120.0);
            for v in l.iter().chain(r.iter()) {
                assert!(v.is_finite(), "non-finite output");
                peak = peak.max(v.abs());
            }
            done += block;
        }
        let _ = phase;
        assert!(peak < 1e4, "feedback diverged, peak {peak}");
        assert!(proc.tail_seconds() > 0.0);
    }

    #[test]
    fn sync_mode_uses_bpm() {
        let p = DelayPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 128);
        proc.set_param(ids::SYNC, 3.0); // 1/4 note
        proc.set_param(ids::MIX, 1.0);
        proc.set_param(ids::FEEDBACK, 0.0);
        proc.set_param(ids::MOD_DEPTH, 0.0);
        // 120 bpm -> 1/4 note = 0.5 s = 24000 samples
        let mut l = vec![0.0f32; 32_000];
        let mut r = vec![0.0f32; 32_000];
        l[0] = 1.0;
        r[0] = 1.0;
        run(proc.as_mut(), &mut l, &mut r, 120.0);
        let mut peak = 0.0f32;
        let mut at = 0usize;
        for (i, v) in l.iter().enumerate().skip(10) {
            if v.abs() > peak {
                peak = v.abs();
                at = i;
            }
        }
        assert!(peak > 0.5);
        assert!((at as i64 - 24_000).abs() <= 2, "at {at}");
    }

    #[test]
    fn all_params_extremes_are_finite() {
        let p = DelayPlugin::new();
        let info = p.info().clone();
        for prm in &info.params {
            for v in [prm.min, prm.max] {
                let mut proc = p.create();
                proc.prepare(48_000.0, 64);
                proc.set_param(prm.id, v);
                let mut l = vec![0.5f32; 64];
                let mut r = vec![0.5f32; 64];
                run(proc.as_mut(), &mut l, &mut r, 140.0);
                assert!(l.iter().chain(r.iter()).all(|x| x.is_finite()));
                assert_eq!(proc.get_param(prm.id), proc.get_param(prm.id));
            }
        }
    }

    #[test]
    fn tail_is_positive_and_bounded() {
        let p = DelayPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 64);
        proc.set_param(ids::FEEDBACK, 0.9);
        proc.set_param(ids::TIME, 200.0);
        let mut l = vec![0.0f32; 64];
        let mut r = vec![0.0f32; 64];
        run(proc.as_mut(), &mut l, &mut r, 120.0);
        let t = proc.tail_seconds();
        assert!(t > 0.0 && t <= 60.0, "tail {t}");
    }

    #[test]
    fn reset_clears_state() {
        let p = DelayPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 64);
        proc.set_param(ids::MIX, 1.0);
        let mut l = vec![1.0f32; 64];
        let mut r = vec![1.0f32; 64];
        run(proc.as_mut(), &mut l, &mut r, 120.0);
        proc.reset();
        let mut l2 = vec![0.0f32; 64];
        let mut r2 = vec![0.0f32; 64];
        run(proc.as_mut(), &mut l2, &mut r2, 120.0);
        assert!(l2.iter().all(|v| v.abs() < 1e-6));
    }
}
