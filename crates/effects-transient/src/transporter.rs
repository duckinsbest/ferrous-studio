//! Transporter — automatic relooping and retriggering.
//!
//! The last four seconds of input live in a circular buffer. On every tempo
//! grid cell the plugin captures a slice of that history and replays it —
//! forwards, backwards, at half or double speed — with an optional pitch shift.
//! Every index is wrapped against the buffer length and every rate is clamped,
//! so no combination of settings can leave the audio path.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{param, sane};

/// Stable plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.transporter";

const P_MODE: u32 = 0;
const P_DIVISION: u32 = 1;
const P_REPEATS: u32 = 2;
const P_PITCH: u32 = 3;
const P_FADE: u32 = 4;
const P_MIX: u32 = 5;

/// Playback modes, in parameter order.
pub const MODES: [&str; 6] = ["reloop", "retrigger", "reverse", "halve", "double", "tape"];

/// Beats per slice for each division step (4/4 assumed).
const DIVISION_BEATS: [f32; 6] = [4.0, 2.0, 1.0, 0.5, 0.25, 0.125];

/// Static descriptor for the Transporter.
pub struct TransporterPlugin {
    info: PluginInfo,
}

impl Default for TransporterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl TransporterPlugin {
    /// Builds the plugin descriptor and its parameter table.
    pub fn new() -> Self {
        Self {
            info: PluginInfo {
                id: String::from(PLUGIN_ID),
                name: String::from("Transporter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Time"),
                description: String::from(
                    "Tempo-locked slice replays: reloop, retrigger, reverse, halve, double and tape.",
                ),
                params: vec![
                    param(P_MODE, "Mode", "", 0.0, 5.0, 0.0, PARAM_AUTOMATABLE | PARAM_STEPPED, 6),
                    param(
                        P_DIVISION,
                        "Division",
                        "",
                        0.0,
                        5.0,
                        2.0,
                        PARAM_AUTOMATABLE | PARAM_STEPPED,
                        6,
                    ),
                    param(
                        P_REPEATS,
                        "Repeats",
                        "x",
                        1.0,
                        16.0,
                        1.0,
                        PARAM_AUTOMATABLE | PARAM_STEPPED,
                        16,
                    ),
                    param(
                        P_PITCH,
                        "Pitch",
                        "st",
                        -12.0,
                        12.0,
                        0.0,
                        PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                        0,
                    ),
                    param(P_FADE, "Fade", "ms", 0.0, 200.0, 10.0, PARAM_AUTOMATABLE | PARAM_SMOOTH, 0),
                    param(P_MIX, "Mix", "%", 0.0, 1.0, 1.0, PARAM_AUTOMATABLE | PARAM_SMOOTH, 0),
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for TransporterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(TransporterProcessor::new())
    }
}

/// Live Transporter instance.
pub struct TransporterProcessor {
    mode: f32,
    division: f32,
    repeats: f32,
    pitch: f32,
    fade_ms: f32,
    mix: f32,

    sample_rate: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    cap: usize,
    write: usize,

    last_cell: i64,
    slice_start: usize,
    slice_len: usize,
    elapsed: f32,
    rate: f32,
    tape_pos: f32,
    mix_smooth: SmoothedParam,
}

impl Default for TransporterProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl TransporterProcessor {
    /// Builds a processor with default parameters and an empty buffer.
    pub fn new() -> Self {
        Self {
            mode: 0.0,
            division: 2.0,
            repeats: 1.0,
            pitch: 0.0,
            fade_ms: 10.0,
            mix: 1.0,
            sample_rate: 48_000.0,
            buf_l: Vec::new(),
            buf_r: Vec::new(),
            cap: 0,
            write: 0,
            last_cell: i64::MIN,
            slice_start: 0,
            slice_len: 1,
            elapsed: 0.0,
            rate: 1.0,
            tape_pos: 0.0,
            mix_smooth: SmoothedParam::new(1.0, 48_000.0, 20.0),
        }
    }

    fn current_mode(&self) -> usize {
        (sane(self.mode, 0.0, 5.0).round() as usize).min(MODES.len() - 1)
    }

    fn beats_per_slice(&self) -> f32 {
        let idx = (sane(self.division, 0.0, 5.0).round() as usize).min(DIVISION_BEATS.len() - 1);
        DIVISION_BEATS[idx]
    }

    fn pitch_rate(&self) -> f32 {
        let st = sane(self.pitch, -12.0, 12.0);
        2f32.powf(st / 12.0).clamp(0.125, 8.0)
    }

    fn retrigger(&mut self, slice_len: usize) {
        let mut len = slice_len.clamp(32, self.cap.saturating_sub(2).max(32));
        // Only history that has actually been recorded can be replayed.
        if self.write < len {
            len = self.write.max(32).min(self.cap - 2);
        }
        self.slice_len = len;
        // Before a full slice has been recorded the replay starts at the
        // oldest written sample instead of wrapping into unwritten memory.
        self.slice_start = if self.write >= self.slice_len {
            self.write - self.slice_len
        } else {
            0
        };
        self.elapsed = 0.0;
        let mode = self.current_mode();
        self.rate = match mode {
            3 => 0.5,
            4 => 2.0,
            _ => 1.0,
        } * self.pitch_rate();
        if mode == 5 {
            let delay = (0.25 * self.sample_rate) as usize;
            self.tape_pos = ((self.write + self.cap - delay.min(self.cap - 1)) % self.cap) as f32;
        }
    }

    #[inline]
    fn read(&self, buf: &[f32], pos: usize) -> f32 {
        buf[pos % self.cap]
    }

    #[inline]
    fn read_lerp(&self, buf: &[f32], pos: f32) -> f32 {
        let capf = self.cap as f32;
        let p = pos.rem_euclid(capf);
        let i0 = p as usize % self.cap;
        let frac = p - p.floor();
        let i1 = (i0 + 1) % self.cap;
        buf[i0] * (1.0 - frac) + buf[i1] * frac
    }
}

impl Processor for TransporterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.cap = (4.0 * self.sample_rate) as usize;
        self.buf_l = vec![0.0; self.cap];
        self.buf_r = vec![0.0; self.cap];
        self.write = 0;
        self.last_cell = i64::MIN;
        self.elapsed = 0.0;
        self.slice_start = 0;
        self.slice_len = self.cap.saturating_sub(1).max(1);
        self.tape_pos = 0.0;
        self.mix_smooth = SmoothedParam::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 || self.cap < 4 {
            return;
        }

        let beats = self.beats_per_slice();
        let bpm = if ctx.bpm.is_finite() && ctx.bpm > 1.0 {
            ctx.bpm
        } else {
            120.0
        };
        let repeats = sane(self.repeats, 1.0, 16.0).round() as f32;
        let slice_len = ((beats * repeats * 60.0 / bpm) * self.sample_rate) as usize;
        let slice_len = slice_len.clamp(32, self.cap - 2);

        let cell = if ctx.position_beats >= 0.0 {
            (ctx.position_beats / beats as f64).floor() as i64
        } else {
            -1
        };
        if cell != self.last_cell {
            self.last_cell = cell;
            self.retrigger(slice_len);
        }

        let mode = self.current_mode();
        let sl = self.slice_len as f32;
        // A fade longer than half the slice would silence the whole replay.
        let fade_len = (sane(self.fade_ms, 0.0, 200.0) * 0.001 * self.sample_rate)
            .max(1.0)
            .min((sl * 0.5).max(1.0));

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];
            let in_l = if dry_l.is_finite() { dry_l } else { 0.0 };
            let in_r = if dry_r.is_finite() { dry_r } else { 0.0 };

            self.buf_l[self.write] = in_l;
            self.buf_r[self.write] = in_r;

            let mut env = 1.0f32;

            let (wet_l, wet_r) = if mode == 5 {
                self.tape_pos += self.rate;
                if self.tape_pos >= self.cap as f32 {
                    self.tape_pos -= self.cap as f32;
                }
                let rd = (self.tape_pos as usize) % self.cap;
                let dist = (self.write + self.cap - rd) % self.cap;
                if dist < 32 || dist > self.cap / 2 {
                    let delay = (0.25 * self.sample_rate) as usize;
                    self.tape_pos =
                        ((self.write + self.cap - delay.min(self.cap - 1)) % self.cap) as f32;
                }
                (
                    self.read(&self.buf_l, self.tape_pos as usize),
                    self.read(&self.buf_r, self.tape_pos as usize),
                )
            } else {
                let travelled = self.elapsed * self.rate;
                if travelled >= sl {
                    self.elapsed = 0.0;
                }
                let travelled = self.elapsed * self.rate;
                let pos = if mode == 2 {
                    // Reverse: walk backwards from the end of the slice.
                    self.slice_start as f32 + (sl - travelled)
                } else {
                    self.slice_start as f32 + travelled
                };
                env = (self.elapsed / fade_len)
                    .min((sl - travelled).max(0.0) / fade_len)
                    .clamp(0.0, 1.0);
                self.elapsed += 1.0;
                (
                    self.read_lerp(&self.buf_l, pos),
                    self.read_lerp(&self.buf_r, pos),
                )
            };

            let mix = self.mix_smooth.next().clamp(0.0, 1.0);
            let g = env * mix;
            buffer.left[i] = dry_l * (1.0 - mix) + wet_l * g;
            buffer.right[i] = dry_r * (1.0 - mix) + wet_r * g;

            self.write = (self.write + 1) % self.cap;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_MODE => self.mode = sane(value, 0.0, 5.0).round(),
            P_DIVISION => self.division = sane(value, 0.0, 5.0).round(),
            P_REPEATS => self.repeats = sane(value, 1.0, 16.0).round(),
            P_PITCH => self.pitch = sane(value, -12.0, 12.0),
            P_FADE => self.fade_ms = sane(value, 0.0, 200.0),
            P_MIX => {
                self.mix = sane(value, 0.0, 1.0);
                self.mix_smooth.set_target(self.mix);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_MODE => self.mode,
            P_DIVISION => self.division,
            P_REPEATS => self.repeats,
            P_PITCH => self.pitch,
            P_FADE => self.fade_ms,
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.write = 0;
        self.last_cell = i64::MIN;
        self.elapsed = 0.0;
        self.tape_pos = 0.0;
    }

    fn tail_seconds(&self) -> f32 {
        4.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{all_finite, rms, run_stereo, SR};

    fn tone(frames: usize, freq: f32) -> Vec<f32> {
        (0..frames)
            .map(|i| {
                let t = i as f32 / SR;
                0.5 * (2.0 * std::f32::consts::PI * freq * t).sin()
            })
            .collect()
    }

    #[test]
    fn registers_five_total() {
        let mut r = fs_plugin_api::Registry::new();
        assert_eq!(crate::register_all(&mut r), 5);
        assert!(r.find(PLUGIN_ID).is_some());
    }

    #[test]
    fn every_mode_is_non_silent_and_finite() {
        let input = tone((SR * 1.0) as usize, 220.0);
        for mode in 0..MODES.len() {
            let mut p = TransporterProcessor::new();
            p.prepare(SR, 256);
            p.set_param(P_MODE, mode as f32);
            p.set_param(P_DIVISION, 2.0);
            p.set_param(P_REPEATS, 2.0);
            p.set_param(P_FADE, 5.0);
            p.set_param(P_MIX, 1.0);
            let out = run_stereo(&mut p, &input, 256);
            assert!(all_finite(&out), "non-finite in mode {}", MODES[mode]);
            let tail = &out[out.len().saturating_sub(4000)..];
            assert!(
                rms(tail) > 1e-4,
                "silent in mode {} ({})",
                MODES[mode],
                rms(tail)
            );
        }
    }

    #[test]
    fn extremes_are_finite() {
        let input = tone(48_000, 110.0);
        for &v in &[-12.0f32, 12.0] {
            let mut p = TransporterProcessor::new();
            p.prepare(SR, 256);
            p.set_param(P_MODE, if v > 0.0 { 5.0 } else { 2.0 });
            p.set_param(P_DIVISION, if v > 0.0 { 5.0 } else { 0.0 });
            p.set_param(P_REPEATS, if v > 0.0 { 16.0 } else { 1.0 });
            p.set_param(P_PITCH, v);
            p.set_param(P_FADE, if v > 0.0 { 200.0 } else { 0.0 });
            p.set_param(P_MIX, 1.0);
            let out = run_stereo(&mut p, &input, 512);
            assert!(all_finite(&out), "non-finite at pitch {v}");
        }
    }

    #[test]
    fn grid_retriggers_change_output() {
        let input = tone((SR * 2.0) as usize, 330.0);
        let mut p = TransporterProcessor::new();
        p.prepare(SR, 256);
        p.set_param(P_MODE, 1.0);
        p.set_param(P_DIVISION, 3.0);
        p.set_param(P_REPEATS, 1.0);
        let out = run_stereo(&mut p, &input, 256);
        assert!(all_finite(&out));
        assert!(rms(&out) > 0.01);
    }
}
