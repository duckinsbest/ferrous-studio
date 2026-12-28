//! Small-room early-reflection generator.
//!
//! Twelve taps are placed by a simple image-source model of a rectangular
//! room: six first-order wall reflections plus six corner/edge reflections.
//! Tap delay, level and pan all fall out of the geometry. A short damped
//! diffusion tail fills the gaps between taps.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH,
};

use crate::common::{param, Allpass, Comb, DelayLine, OnePole};

const SPEED_OF_SOUND: f32 = 343.0;
const TAPS: usize = 12;
const TAIL_COMBS: usize = 4;
const TAIL_ALLPASS: usize = 2;

#[derive(Clone, Copy)]
struct Tap {
    delay: f32,
    gain: f32,
    pan_l: f32,
    pan_r: f32,
}

impl Tap {
    const fn silent() -> Self {
        Self {
            delay: 1.0,
            gain: 0.0,
            pan_l: 0.707,
            pan_r: 0.707,
        }
    }
}

/// Descriptor for the room early-reflection generator.
pub struct RoomPlugin {
    info: PluginInfo,
}

impl Default for RoomPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl RoomPlugin {
    /// Builds the descriptor and its parameter table.
    pub fn new() -> Self {
        let params = vec![
            param(
                0,
                "Width",
                "m",
                2.0,
                30.0,
                8.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                1,
                "Depth",
                "m",
                2.0,
                30.0,
                10.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                2,
                "Height",
                "m",
                2.0,
                10.0,
                3.5,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                3,
                "Listener X",
                "",
                0.0,
                1.0,
                0.5,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                4,
                "Listener Y",
                "",
                0.0,
                1.0,
                0.5,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                5,
                "Damping",
                "",
                0.0,
                1.0,
                0.4,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                6,
                "Mix",
                "",
                0.0,
                1.0,
                0.3,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.room"),
                name: String::from("Room"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Reverb"),
                description: String::from(
                    "Geometric 12-tap early reflections with a short diffusion tail.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for RoomPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(RoomProcessor::new())
    }
}

struct RoomProcessor {
    sr: f32,
    prepared: bool,

    width: f32,
    depth: f32,
    height: f32,
    listener_x: f32,
    listener_y: f32,
    damping: f32,
    mix: f32,

    s_width: SmoothedParam,
    s_depth: SmoothedParam,
    s_height: SmoothedParam,
    s_lx: SmoothedParam,
    s_ly: SmoothedParam,
    s_damp: SmoothedParam,
    s_mix: SmoothedParam,

    line: DelayLine,
    tail_combs: [Comb; TAIL_COMBS],
    tail_aps: [Allpass; TAIL_ALLPASS],
    tail_delays: [usize; TAIL_COMBS],
    tail_fb: [f32; TAIL_COMBS],

    lp_l: OnePole,
    lp_r: OnePole,
}

impl RoomProcessor {
    fn new() -> Self {
        Self {
            sr: 48_000.0,
            prepared: false,
            width: 8.0,
            depth: 10.0,
            height: 3.5,
            listener_x: 0.5,
            listener_y: 0.5,
            damping: 0.4,
            mix: 0.3,
            s_width: SmoothedParam::new(8.0, 48_000.0, 20.0),
            s_depth: SmoothedParam::new(10.0, 48_000.0, 20.0),
            s_height: SmoothedParam::new(3.5, 48_000.0, 20.0),
            s_lx: SmoothedParam::new(0.5, 48_000.0, 20.0),
            s_ly: SmoothedParam::new(0.5, 48_000.0, 20.0),
            s_damp: SmoothedParam::new(0.4, 48_000.0, 20.0),
            s_mix: SmoothedParam::new(0.3, 48_000.0, 20.0),
            line: DelayLine::new(),
            tail_combs: std::array::from_fn(|_| Comb::new()),
            tail_aps: std::array::from_fn(|_| Allpass::new()),
            tail_delays: [0; TAIL_COMBS],
            tail_fb: [0.0; TAIL_COMBS],
            lp_l: OnePole::new(),
            lp_r: OnePole::new(),
        }
    }

    fn rebuild_smoothers(&mut self) {
        let sr = self.sr;
        self.s_width = SmoothedParam::new(self.width, sr, 20.0);
        self.s_depth = SmoothedParam::new(self.depth, sr, 20.0);
        self.s_height = SmoothedParam::new(self.height, sr, 20.0);
        self.s_lx = SmoothedParam::new(self.listener_x, sr, 20.0);
        self.s_ly = SmoothedParam::new(self.listener_y, sr, 20.0);
        self.s_damp = SmoothedParam::new(self.damping, sr, 20.0);
        self.s_mix = SmoothedParam::new(self.mix, sr, 20.0);
    }

    fn compute_taps(&self, taps: &mut [Tap; TAPS]) {
        let w = self.s_width.value().clamp(2.0, 30.0);
        let d = self.s_depth.value().clamp(2.0, 30.0);
        let h = self.s_height.value().clamp(2.0, 10.0);
        let sx = w * 0.5;
        let sy = d * 0.5;
        let sz = h * 0.5;
        let lx = self.s_lx.value().clamp(0.0, 1.0) * w;
        let ly = self.s_ly.value().clamp(0.0, 1.0) * d;
        let lz = sz;

        let images: [(f32, f32, f32); TAPS] = [
            (-sx, sy, sz),
            (2.0 * w - sx, sy, sz),
            (sx, -sy, sz),
            (sx, 2.0 * d - sy, sz),
            (sx, sy, -sz),
            (sx, sy, 2.0 * h - sz),
            (-sx, -sy, sz),
            (2.0 * w - sx, -sy, sz),
            (-sx, 2.0 * d - sy, sz),
            (2.0 * w - sx, 2.0 * d - sy, sz),
            (-sx, sy, -sz),
            (2.0 * w - sx, sy, 2.0 * h - sz),
        ];

        for (i, img) in images.iter().enumerate() {
            let dx = img.0 - lx;
            let dy = img.1 - ly;
            let dz = img.2 - lz;
            let dist = (dx * dx + dy * dy + dz * dz).sqrt().max(0.5);
            let delay = dist / SPEED_OF_SOUND * self.sr;
            let gain = 1.0 / (1.0 + dist);
            let horiz = (dx * dx + dy * dy).sqrt().max(1e-3);
            let pan = (dx / horiz).clamp(-1.0, 1.0) * 0.8;
            let ang = (pan + 1.0) * std::f32::consts::FRAC_PI_4;
            taps[i] = Tap {
                delay,
                gain,
                pan_l: ang.cos(),
                pan_r: ang.sin(),
            };
        }
    }
}

impl Processor for RoomProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(8_000.0);
        self.line.allocate((0.25 * self.sr) as usize + 4);
        let delays = [0.017f32, 0.019, 0.023, 0.029];
        for i in 0..TAIL_COMBS {
            let len = (delays[i] * self.sr) as usize + 4;
            self.tail_combs[i].allocate(len);
            self.tail_delays[i] = (delays[i] * self.sr) as usize;
            self.tail_fb[i] = (-6.907_755 * self.tail_delays[i] as f32 / (0.45 * self.sr))
                .exp()
                .clamp(0.0, 0.95);
        }
        for i in 0..TAIL_ALLPASS {
            self.tail_aps[i].allocate(((0.005 + i as f32 * 0.0033) * self.sr) as usize + 4);
            self.tail_aps[i].set_feedback(0.5);
        }
        self.rebuild_smoothers();
        self.prepared = true;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if !self.prepared || frames == 0 {
            return;
        }
        let mut taps = [Tap::silent(); TAPS];
        self.compute_taps(&mut taps);

        let damp = self.s_damp.value().clamp(0.0, 1.0);
        let cutoff = 700.0 + 15_000.0 * (1.0 - damp) * (1.0 - damp);
        self.lp_l.set_cutoff(cutoff, self.sr);
        self.lp_r.set_cutoff(cutoff, self.sr);

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];

            self.line.write((l + r) * 0.5);
            let mut el = 0.0f32;
            let mut er = 0.0f32;
            for t in taps.iter() {
                let v = self.line.read_frac(t.delay) * t.gain;
                el += v * t.pan_l;
                er += v * t.pan_r;
            }
            el *= 0.35;
            er *= 0.35;

            let tin = (el + er) * 0.5;
            let mut tl = 0.0f32;
            for c in 0..TAIL_COMBS {
                tl += self.tail_combs[c].process(tin, self.tail_delays[c], self.tail_fb[c], damp);
            }
            for a in 0..TAIL_ALLPASS {
                tl = self.tail_aps[a].process(tl);
            }

            let mut wl = el + tl * 0.5;
            let mut wr = er + tl * 0.5;
            wl = self.lp_l.lp(wl);
            wr = self.lp_r.lp(wr);

            let mix = self.s_mix.next();

            buffer.left[i] = l * (1.0 - mix) + wl * mix;
            buffer.right[i] = r * (1.0 - mix) + wr * mix;

            self.s_width.next();
            self.s_depth.next();
            self.s_height.next();
            self.s_lx.next();
            self.s_ly.next();
            self.s_damp.next();
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => {
                self.width = value;
                self.s_width.set_target(value);
            }
            1 => {
                self.depth = value;
                self.s_depth.set_target(value);
            }
            2 => {
                self.height = value;
                self.s_height.set_target(value);
            }
            3 => {
                self.listener_x = value;
                self.s_lx.set_target(value);
            }
            4 => {
                self.listener_y = value;
                self.s_ly.set_target(value);
            }
            5 => {
                self.damping = value;
                self.s_damp.set_target(value);
            }
            6 => {
                self.mix = value;
                self.s_mix.set_target(value);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.width,
            1 => self.depth,
            2 => self.height,
            3 => self.listener_x,
            4 => self.listener_y,
            5 => self.damping,
            6 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.line.clear();
        for c in self.tail_combs.iter_mut() {
            c.clear();
        }
        for a in self.tail_aps.iter_mut() {
            a.clear();
        }
        self.lp_l.clear();
        self.lp_r.clear();
        self.rebuild_smoothers();
    }

    fn tail_seconds(&self) -> f32 {
        let w = self.width.clamp(2.0, 30.0);
        let d = self.depth.clamp(2.0, 30.0);
        let h = self.height.clamp(2.0, 10.0);
        let max_dist = (w * w + d * d + h * h).sqrt();
        max_dist / SPEED_OF_SOUND + 0.6
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{param_sweep, render};
    use fs_plugin_api::Registry;

    #[test]
    fn impulse_produces_reflections() {
        let p = RoomPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 256);
        proc.set_param(6, 1.0);
        let total = 4096;
        let mut l = vec![0.0f32; total];
        let mut r = vec![0.0f32; total];
        l[0] = 1.0;
        r[0] = 1.0;
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: total,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &ctx);
        let energy: f32 = l.iter().map(|v| v * v).sum();
        assert!(energy > 1e-6, "no reflections: {energy}");
        assert!(l.iter().all(|v| v.is_finite()));
        assert!(r.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn tail_seconds_positive() {
        let proc = RoomPlugin::new().create();
        assert!(proc.tail_seconds() > 0.0);
    }

    #[test]
    fn no_nan_over_48k() {
        let mut proc = RoomPlugin::new().create();
        proc.prepare(48_000.0, 256);
        for b in 0..188 {
            render(&mut *proc, 256, b);
        }
    }

    #[test]
    fn params_min_max_are_safe() {
        param_sweep(&RoomPlugin::new().info, &|| RoomPlugin::new().create());
    }

    #[test]
    fn registers() {
        let mut reg = Registry::new();
        assert!(reg.register(std::sync::Arc::new(RoomPlugin::new())));
        assert!(reg.find("studio.ferrous.room").is_some());
    }
}
