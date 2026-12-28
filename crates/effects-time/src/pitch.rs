//! `studio.ferrous.pitch` — real-time granular pitch shifter.
//!
//! Two read heads run over one delay line, half a grain apart, each windowed
//! with a squared sine. The windows sum to unity, so the crossfade is
//! amplitude-flat and the only artefact left is the grain periodicity. The
//! read position ramps linearly inside the grain, which is what changes the
//! perceived rate — and therefore the pitch.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{DelayLine, OnePoleLp};

/// Shortest grain window in milliseconds.
pub const MIN_WINDOW_MS: f32 = 10.0;
/// Longest grain window in milliseconds.
pub const MAX_WINDOW_MS: f32 = 100.0;

/// Parameter ids.
pub mod ids {
    /// Coarse shift in whole semitones.
    pub const SEMITONES: u32 = 0;
    /// Fine shift in cents.
    pub const CENTS: u32 = 1;
    /// Formant-preservation switch.
    pub const FORMANT: u32 = 2;
    /// Grain window length.
    pub const WINDOW: u32 = 3;
    /// Dry/wet.
    pub const MIX: u32 = 4;
}

/// Builds the parameter table.
fn params() -> Vec<ParamInfo> {
    vec![
        ParamInfo {
            id: ids::SEMITONES,
            name: String::from("Semitones"),
            unit: String::from("st"),
            min: -24.0,
            max: 24.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_STEPPED | PARAM_SMOOTH,
            steps: 49,
        },
        ParamInfo {
            id: ids::CENTS,
            name: String::from("Cents"),
            unit: String::from("ct"),
            min: -100.0,
            max: 100.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_BIPOLAR | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::FORMANT,
            name: String::from("Formant Preserve"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        },
        ParamInfo {
            id: ids::WINDOW,
            name: String::from("Window"),
            unit: String::from("ms"),
            min: MIN_WINDOW_MS,
            max: MAX_WINDOW_MS,
            default: 40.0,
            flags: PARAM_AUTOMATABLE | PARAM_LOG | PARAM_SMOOTH,
            steps: 0,
        },
        ParamInfo {
            id: ids::MIX,
            name: String::from("Mix"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 1.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        },
    ]
}

/// Descriptor for the pitch shifter.
pub struct PitchPlugin {
    info: PluginInfo,
}

impl Default for PitchPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl PitchPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.pitch"),
                name: String::from("Pitch"),
                vendor: String::from("Ferrous Studio"),
                version: (0, 1, 0),
                kind: PluginKind::Effect,
                category: String::from("Time"),
                description: String::from(
                    "Two-head windowed granular pitch shifter, +/-24 semitones, \
                     with an approximate formant-preserving mode.",
                ),
                params: params(),
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for PitchPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(PitchProcessor::new())
    }
}

/// Live pitch-shifter instance.
pub struct PitchProcessor {
    semitones: f32,
    cents: f32,
    formant: bool,
    window_ms: f32,
    mix: f32,

    s_window: SmoothedParam,
    s_mix: SmoothedParam,

    line_l: DelayLine,
    line_r: DelayLine,
    /// Grain phase in `0..1`, shared by both channels so the image is stable.
    phase: f32,
    /// One-pole used by the crude formant tilt.
    tilt_l: OnePoleLp,
    tilt_r: OnePoleLp,

    sample_rate: f32,
    started: bool,
    latency: usize,
}

impl PitchProcessor {
    /// Fresh instance; the line is allocated in `prepare`.
    pub fn new() -> Self {
        Self {
            semitones: 0.0,
            cents: 0.0,
            formant: false,
            window_ms: 40.0,
            mix: 1.0,
            s_window: SmoothedParam::new(40.0, 48_000.0, 30.0),
            s_mix: SmoothedParam::new(1.0, 48_000.0, 20.0),
            line_l: DelayLine::new(8),
            line_r: DelayLine::new(8),
            phase: 0.0,
            tilt_l: OnePoleLp::default(),
            tilt_r: OnePoleLp::default(),
            sample_rate: 48_000.0,
            started: false,
            latency: 0,
        }
    }

    /// Ratio implied by the current tuning, clamped to a sane range.
    fn ratio(&self) -> f32 {
        let st = self.semitones + self.cents / 100.0;
        2.0f32.powf(st / 12.0).clamp(0.25, 4.0)
    }
}

impl Default for PitchProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for PitchProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        let sr = if sample_rate.is_finite() && sample_rate > 1_000.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.sample_rate = sr;
        // Both heads can sit a full grain behind the write head.
        let cap = (sr * MAX_WINDOW_MS * 0.001) as usize * 2 + 8;
        self.line_l = DelayLine::new(cap);
        self.line_r = DelayLine::new(cap);
        self.s_window = SmoothedParam::new(self.window_ms, sr, 30.0);
        self.s_mix = SmoothedParam::new(self.mix, sr, 20.0);
        self.phase = 0.0;
        self.tilt_l.reset();
        self.tilt_r.reset();
        self.latency = ((sr * self.window_ms * 0.001) * 0.5) as usize;
        self.started = false;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let sr = self.sample_rate;
        let ratio = self.ratio();
        let identity = (ratio - 1.0).abs() < 1e-4;

        // The tilt corner tracks the shifted band so the low end keeps its weight.
        let tilt_hz = (1_200.0 / ratio).clamp(200.0, 8_000.0);
        self.tilt_l.set_cutoff(tilt_hz, sr);
        self.tilt_r.set_cutoff(tilt_hz, sr);
        let tilt_gain = if self.formant {
            (ratio).ln() * 0.5
        } else {
            0.0
        };

        for i in 0..frames {
            let win_ms = self.s_window.next().clamp(MIN_WINDOW_MS, MAX_WINDOW_MS);
            let mix = self.s_mix.next().clamp(0.0, 1.0);
            let grain = (win_ms * 0.001 * sr).max(8.0);

            let in_l = buffer.left[i];
            let in_r = buffer.right[i];
            self.line_l.write(in_l);
            self.line_r.write(in_r);

            let (wet_l, wet_r) = if identity {
                (in_l, in_r)
            } else {
                // Grain phase advances so that the read head moves at `ratio`.
                let inc = (1.0 - ratio) / grain;
                self.phase += inc;
                if self.phase >= 1.0 {
                    self.phase -= 1.0;
                } else if self.phase < 0.0 {
                    self.phase += 1.0;
                }

                let p1 = self.phase;
                let p2 = if p1 + 0.5 >= 1.0 { p1 - 0.5 } else { p1 + 0.5 };

                let d1 = p1 * grain + 1.0;
                let d2 = p2 * grain + 1.0;

                let s1 = (core::f32::consts::PI * p1).sin();
                let s2 = (core::f32::consts::PI * p2).sin();
                let w1 = s1 * s1;
                let w2 = s2 * s2;

                let mut l = self.line_l.read(d1) * w1 + self.line_l.read(d2) * w2;
                let mut r = self.line_r.read(d1) * w1 + self.line_r.read(d2) * w2;

                if self.formant {
                    let lo_l = self.tilt_l.process(l);
                    let lo_r = self.tilt_r.process(r);
                    l = lo_l + (l - lo_l) * (1.0 + tilt_gain);
                    r = lo_r + (r - lo_r) * (1.0 + tilt_gain);
                }
                (l, r)
            };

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
            ids::SEMITONES => self.semitones = v.clamp(-24.0, 24.0).round(),
            ids::CENTS => self.cents = v.clamp(-100.0, 100.0),
            ids::FORMANT => self.formant = v >= 0.5,
            ids::WINDOW => {
                self.window_ms = v.clamp(MIN_WINDOW_MS, MAX_WINDOW_MS);
                if self.started {
                    self.s_window.set_target(self.window_ms);
                } else {
                    self.s_window.set_immediate(self.window_ms);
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
            ids::SEMITONES => self.semitones,
            ids::CENTS => self.cents,
            ids::FORMANT => {
                if self.formant {
                    1.0
                } else {
                    0.0
                }
            }
            ids::WINDOW => self.window_ms,
            ids::MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.line_l.clear();
        self.line_r.clear();
        self.phase = 0.0;
        self.tilt_l.reset();
        self.tilt_r.reset();
    }

    fn latency_samples(&self) -> usize {
        self.latency
    }

    fn tail_seconds(&self) -> f32 {
        self.window_ms * 0.001
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(frames: usize) -> ProcessContext {
        ProcessContext {
            sample_rate: 48_000.0,
            frames,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        }
    }

    /// Zero-crossing rate of a slice, expressed in Hz.
    fn zcr_hz(x: &[f32], sr: f32) -> f32 {
        let mut crossings = 0usize;
        for w in x.windows(2) {
            if (w[0] < 0.0) != (w[1] < 0.0) {
                crossings += 1;
            }
        }
        crossings as f32 * sr / (2.0 * x.len() as f32)
    }

    #[test]
    fn info_is_well_formed() {
        let p = PitchPlugin::new();
        let info = p.info();
        assert_eq!(info.id, "studio.ferrous.pitch");
        assert_eq!(info.category, "Time");
        assert_eq!(info.params.len(), 5);
        let st = info.param(ids::SEMITONES).unwrap();
        assert!(st.flags & PARAM_BIPOLAR != 0);
        assert!(st.is_stepped());
        assert_eq!(st.steps, 49);
        assert!(info.param(ids::WINDOW).unwrap().flags & PARAM_LOG != 0);
    }

    #[test]
    fn octave_up_tracks_zero_crossings() {
        let p = PitchPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 256);
        proc.set_param(ids::SEMITONES, 12.0);
        proc.set_param(ids::CENTS, 0.0);
        proc.set_param(ids::FORMANT, 0.0);
        proc.set_param(ids::WINDOW, 40.0);
        proc.set_param(ids::MIX, 1.0);

        let total = 48_000usize;
        let block = 256;
        let mut l = vec![0.0f32; block];
        let mut r = vec![0.0f32; block];
        let mut captured: Vec<f32> = Vec::new();
        let mut n = 0usize;
        while n < total {
            for i in 0..block {
                let t = (n + i) as f32 / 48_000.0;
                let s = (core::f32::consts::TAU * 440.0 * t).sin() * 0.5;
                l[i] = s;
                r[i] = s;
            }
            let c = ctx(block);
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &c);
            if n >= 24_000 {
                captured.extend_from_slice(&l);
            }
            n += block;
        }
        let f = zcr_hz(&captured, 48_000.0);
        let expect = 880.0;
        assert!(
            (f - expect).abs() / expect < 0.15,
            "shifted frequency {f} Hz, expected ~{expect}"
        );
    }

    #[test]
    fn downshift_tracks_zero_crossings() {
        let p = PitchPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 256);
        proc.set_param(ids::SEMITONES, -12.0);
        proc.set_param(ids::MIX, 1.0);

        let total = 48_000usize;
        let block = 256;
        let mut l = vec![0.0f32; block];
        let mut r = vec![0.0f32; block];
        let mut captured: Vec<f32> = Vec::new();
        let mut n = 0usize;
        while n < total {
            for i in 0..block {
                let t = (n + i) as f32 / 48_000.0;
                let s = (core::f32::consts::TAU * 440.0 * t).sin() * 0.5;
                l[i] = s;
                r[i] = s;
            }
            let c = ctx(block);
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &c);
            if n >= 24_000 {
                captured.extend_from_slice(&l);
            }
            n += block;
        }
        let f = zcr_hz(&captured, 48_000.0);
        assert!((f - 220.0).abs() / 220.0 < 0.15, "downshift gave {f} Hz");
    }

    #[test]
    fn no_large_sample_jumps() {
        let p = PitchPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 64);
        proc.set_param(ids::SEMITONES, 7.0);
        proc.set_param(ids::MIX, 1.0);

        let block = 64;
        let mut l = vec![0.0f32; block];
        let mut r = vec![0.0f32; block];
        let mut prev = 0.0f32;
        let mut worst = 0.0f32;
        let mut n = 0usize;
        while n < 48_000 {
            for i in 0..block {
                let t = (n + i) as f32 / 48_000.0;
                let s = (core::f32::consts::TAU * 440.0 * t).sin() * 0.5;
                l[i] = s;
                r[i] = s;
            }
            let c = ctx(block);
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &c);
            for v in &l {
                worst = worst.max((*v - prev).abs());
                prev = *v;
            }
            n += block;
        }
        assert!(worst < 0.5, "discontinuity of {worst}");
    }

    #[test]
    fn all_params_extremes_are_finite() {
        let p = PitchPlugin::new();
        let info = p.info().clone();
        for prm in &info.params {
            for v in [prm.min, prm.max] {
                let mut proc = p.create();
                proc.prepare(48_000.0, 64);
                proc.set_param(prm.id, v);
                let mut l = vec![0.2f32; 64];
                let mut r = vec![0.2f32; 64];
                let c = ctx(64);
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                proc.process(buf, &c);
                assert!(l.iter().chain(r.iter()).all(|x| x.is_finite()));
            }
        }
    }

    #[test]
    fn reports_latency() {
        let p = PitchPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 64);
        assert!(proc.latency_samples() > 0);
    }
}
