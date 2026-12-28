//! `studio.ferrous.effector` — an X/Y performance effect.
//!
//! Eight algorithms share one pair of X/Y axes. Moving the axes morphs the
//! effect continuously; switching algorithm cross-fades between the outgoing
//! and incoming engine so the hand never hears a seam.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::{one_pole, param, unit, unit_norm};

/// Parameter id: algorithm selector.
pub const P_ALGO: u32 = 0;
/// Parameter id: X axis.
pub const P_X: u32 = 1;
/// Parameter id: Y axis.
pub const P_Y: u32 = 2;
/// Parameter id: wet depth.
pub const P_DEPTH: u32 = 3;
/// Parameter id: cross-fade / parameter smoothing time.
pub const P_SMOOTH: u32 = 4;
/// Parameter id: dry/wet mix.
pub const P_MIX: u32 = 5;

/// Number of selectable algorithms.
pub const ALGO_COUNT: u32 = 8;

const ALGO_NAMES: [&str; 8] = [
    "Filter Sweep",
    "Gate",
    "Stutter",
    "Tape Stop",
    "Reverb Throw",
    "Delay Throw",
    "Pitch Dive",
    "Bitcrush",
];

/// Display name of an algorithm index, clamped to the valid range.
pub fn algorithm_name(index: usize) -> &'static str {
    ALGO_NAMES[index.min(ALGO_NAMES.len() - 1)]
}

/// Descriptor for the Effector plugin.
pub struct EffectorPlugin {
    info: PluginInfo,
}

impl Default for EffectorPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl EffectorPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            param(
                P_ALGO,
                "Algorithm",
                "",
                0.0,
                (ALGO_COUNT - 1) as f32,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                ALGO_COUNT,
            ),
            unit_norm(P_X, "X", 0.5),
            unit_norm(P_Y, "Y", 0.5),
            unit_norm(P_DEPTH, "Depth", 1.0),
            param(
                P_SMOOTH,
                "Smoothing",
                "ms",
                0.0,
                200.0,
                20.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            unit_norm(P_MIX, "Mix", 1.0),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.effector"),
                name: String::from("Effector"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Performance"),
                description: String::from(
                    "X/Y performance effect: filter sweep, gate, stutter, tape stop, reverb throw, delay throw, pitch dive and bitcrush with click-free morphing.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for EffectorPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        let mut p = EffectorProcessor {
            algo: 0,
            fade_algo: 0,
            x: 0.5,
            y: 0.5,
            depth: 1.0,
            smooth_ms: 20.0,
            mix: 1.0,
            sr: 48_000.0,
            core: AlgoCore::empty(),
            fade_core: AlgoCore::empty(),
            fade: 0,
            fade_len: 960,
            last_l: 0.0,
            last_r: 0.0,
            mix_s: 0.0,
        };
        p.prepare(48_000.0, fs_plugin_api::MAX_BLOCK);
        Box::new(p)
    }
}

/// Live Effector instance.
pub struct EffectorProcessor {
    algo: usize,
    fade_algo: usize,
    x: f32,
    y: f32,
    depth: f32,
    smooth_ms: f32,
    mix: f32,
    sr: f32,
    core: AlgoCore,
    fade_core: AlgoCore,
    fade: usize,
    fade_len: usize,
    last_l: f32,
    last_r: f32,
    mix_s: f32,
}

impl EffectorProcessor {
    /// Selects an algorithm immediately (used by the host's preset loader).
    pub fn set_algorithm(&mut self, algo: usize) {
        let a = algo.min(ALGO_COUNT as usize - 1);
        if a != self.algo {
            self.algo = a;
            self.core.reset();
            self.fade = 0;
        }
    }

    /// Returns the active algorithm index.
    pub fn algorithm(&self) -> usize {
        self.algo
    }
}

impl Processor for EffectorProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.core.prepare(self.sr);
        self.fade_core.prepare(self.sr);
        self.fade_len = ((self.smooth_ms * 0.001 * self.sr) as usize).max(1);
        self.fade = 0;
        self.mix_s = self.mix;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        for i in 0..frames {
            let in_l = buffer.left[i];
            let in_r = buffer.right[i];

            let (mut wl, mut wr) = self.core.render(self.algo, self.x, self.y, in_l, in_r);

            if self.fade > 0 {
                let (ol, or) = self
                    .fade_core
                    .render(self.fade_algo, self.x, self.y, in_l, in_r);
                let t = 1.0 - self.fade as f32 / self.fade_len as f32;
                wl = ol + (wl - ol) * t;
                wr = or + (wr - or) * t;
                self.fade -= 1;
            }

            let d = self.depth;
            let wl = in_l + (wl - in_l) * d;
            let wr = in_r + (wr - in_r) * d;

            let m = self.mix_s;
            self.mix_s += (self.mix - self.mix_s) * 0.002;
            let out_l = in_l + (wl - in_l) * m;
            let out_r = in_r + (wr - in_r) * m;

            let out_l = crate::slew(self.last_l, out_l, 0.499);
            let out_r = crate::slew(self.last_r, out_r, 0.499);
            self.last_l = out_l;
            self.last_r = out_r;

            buffer.left[i] = out_l;
            buffer.right[i] = out_r;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_ALGO => {
                let a = (value.round().max(0.0) as usize).min(ALGO_COUNT as usize - 1);
                if a != self.algo {
                    std::mem::swap(&mut self.core, &mut self.fade_core);
                    self.core.reset();
                    self.fade_algo = self.algo;
                    self.fade = self.fade_len;
                    self.algo = a;
                }
            }
            P_X => self.x = unit(value),
            P_Y => self.y = unit(value),
            P_DEPTH => self.depth = unit(value),
            P_SMOOTH => {
                self.smooth_ms = value.clamp(0.0, 200.0);
                self.fade_len = ((self.smooth_ms * 0.001 * self.sr) as usize).max(1);
            }
            P_MIX => self.mix = unit(value),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_ALGO => self.algo as f32,
            P_X => self.x,
            P_Y => self.y,
            P_DEPTH => self.depth,
            P_SMOOTH => self.smooth_ms,
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.core.reset();
        self.fade_core.reset();
        self.fade = 0;
        self.last_l = 0.0;
        self.last_r = 0.0;
        self.mix_s = self.mix;
    }

    fn tail_seconds(&self) -> f32 {
        2.0
    }
}

/* ─────────────────────────── algorithm engine ───────────────────────── */

/// One instance of the shared DSP state. Two of these live side by side so an
/// algorithm switch can cross-fade instead of cutting.
struct AlgoCore {
    sr: f32,
    hist_l: Vec<f32>,
    hist_r: Vec<f32>,
    hist_cap: usize,
    hist_wp: usize,
    st_pos: usize,
    st_len: usize,
    tape_off: f32,
    pitch_off: f32,
    del_l: Vec<f32>,
    del_r: Vec<f32>,
    del_cap: usize,
    del_wp: usize,
    comb_l: [Vec<f32>; 3],
    comb_r: [Vec<f32>; 3],
    comb_wp: [usize; 3],
    comb_len: [usize; 3],
    ap_l: Vec<f32>,
    ap_r: Vec<f32>,
    ap_wp: usize,
    ap_len: usize,
    ic1_l: f32,
    ic2_l: f32,
    ic1_r: f32,
    ic2_r: f32,
    gate_phase: f32,
    gate_gain: f32,
    bc_hold_l: f32,
    bc_hold_r: f32,
    bc_count: u32,
}

impl AlgoCore {
    fn empty() -> Self {
        Self {
            sr: 48_000.0,
            hist_l: Vec::new(),
            hist_r: Vec::new(),
            hist_cap: 1,
            hist_wp: 0,
            st_pos: 0,
            st_len: 1,
            tape_off: 0.0,
            pitch_off: 0.0,
            del_l: Vec::new(),
            del_r: Vec::new(),
            del_cap: 1,
            del_wp: 0,
            comb_l: [Vec::new(), Vec::new(), Vec::new()],
            comb_r: [Vec::new(), Vec::new(), Vec::new()],
            comb_wp: [0; 3],
            comb_len: [1; 3],
            ap_l: Vec::new(),
            ap_r: Vec::new(),
            ap_wp: 0,
            ap_len: 1,
            ic1_l: 0.0,
            ic2_l: 0.0,
            ic1_r: 0.0,
            ic2_r: 0.0,
            gate_phase: 0.0,
            gate_gain: 0.0,
            bc_hold_l: 0.0,
            bc_hold_r: 0.0,
            bc_count: 0,
        }
    }

    fn prepare(&mut self, sr: f32) {
        self.sr = sr;
        self.hist_cap = (sr * 2.0) as usize + 4;
        self.hist_l = vec![0.0; self.hist_cap];
        self.hist_r = vec![0.0; self.hist_cap];
        self.del_cap = (sr * 2.0) as usize + 4;
        self.del_l = vec![0.0; self.del_cap];
        self.del_r = vec![0.0; self.del_cap];
        let scale = sr / 44_100.0;
        let bases = [1116usize, 1188, 1277];
        for i in 0..3 {
            let len = ((bases[i] as f32) * scale * 1.6) as usize + 4;
            self.comb_l[i] = vec![0.0; len];
            self.comb_r[i] = vec![0.0; len];
            self.comb_len[i] = len;
            self.comb_wp[i] = 0;
        }
        self.ap_len = ((225.0 * scale) as usize + 4).max(4);
        self.ap_l = vec![0.0; self.ap_len];
        self.ap_r = vec![0.0; self.ap_len];
        self.ap_wp = 0;
        self.reset();
    }

    fn reset(&mut self) {
        self.hist_l.fill(0.0);
        self.hist_r.fill(0.0);
        self.del_l.fill(0.0);
        self.del_r.fill(0.0);
        for i in 0..3 {
            self.comb_l[i].fill(0.0);
            self.comb_r[i].fill(0.0);
            self.comb_wp[i] = 0;
        }
        self.ap_l.fill(0.0);
        self.ap_r.fill(0.0);
        self.ap_wp = 0;
        self.hist_wp = 0;
        self.del_wp = 0;
        self.st_pos = 0;
        self.st_len = 1;
        self.tape_off = 0.0;
        self.pitch_off = 0.0;
        self.ic1_l = 0.0;
        self.ic2_l = 0.0;
        self.ic1_r = 0.0;
        self.ic2_r = 0.0;
        self.gate_phase = 0.0;
        self.gate_gain = 0.0;
        self.bc_hold_l = 0.0;
        self.bc_hold_r = 0.0;
        self.bc_count = 0;
    }

    #[inline]
    fn render(&mut self, algo: usize, x: f32, y: f32, in_l: f32, in_r: f32) -> (f32, f32) {
        let cap = self.hist_cap;
        self.hist_l[self.hist_wp] = in_l;
        self.hist_r[self.hist_wp] = in_r;

        let (out_l, out_r) = match algo {
            0 => self.filter_sweep(x, y, in_l, in_r),
            1 => self.gate(x, y, in_l, in_r),
            2 => self.stutter(x, in_l, in_r),
            3 => self.tape_stop(x, in_l, in_r),
            4 => self.reverb_throw(x, y, in_l, in_r),
            5 => self.delay_throw(x, y, in_l, in_r),
            6 => self.pitch_dive(x, in_l, in_r),
            _ => self.bitcrush(x, y, in_l, in_r),
        };

        self.hist_wp = if self.hist_wp + 1 >= cap {
            0
        } else {
            self.hist_wp + 1
        };
        (out_l, out_r)
    }

    fn filter_sweep(&mut self, x: f32, y: f32, in_l: f32, in_r: f32) -> (f32, f32) {
        let cutoff = 60.0 * (20_000.0f32 / 60.0).powf(x);
        let g = (std::f32::consts::PI * cutoff / self.sr).tan().max(0.0);
        let k = 2.0 - 1.9 * y;
        let a1 = 1.0 / (1.0 + g * (g + k));
        let a2 = g * a1;
        let a3 = g * a2;

        let v3 = in_l - self.ic2_l;
        let v1 = a1 * self.ic1_l + a2 * v3;
        let v2 = self.ic2_l + a2 * self.ic1_l + a3 * v3;
        self.ic1_l = 2.0 * v1 - self.ic1_l;
        self.ic2_l = 2.0 * v2 - self.ic2_l;

        let v3r = in_r - self.ic2_r;
        let v1r = a1 * self.ic1_r + a2 * v3r;
        let v2r = self.ic2_r + a2 * self.ic1_r + a3 * v3r;
        self.ic1_r = 2.0 * v1r - self.ic1_r;
        self.ic2_r = 2.0 * v2r - self.ic2_r;

        (v2, v2r)
    }

    fn gate(&mut self, x: f32, y: f32, in_l: f32, in_r: f32) -> (f32, f32) {
        let rate = 1.0 + x * 19.0;
        let duty = 0.03 + y * 0.97;
        self.gate_phase += rate / self.sr;
        if self.gate_phase >= 1.0 {
            self.gate_phase -= 1.0;
        }
        let target = if self.gate_phase < duty { 1.0 } else { 0.0 };
        let coef = one_pole(2.0, self.sr);
        self.gate_gain += (target - self.gate_gain) * coef;
        let g = self.gate_gain;
        (in_l * g, in_r * g)
    }

    fn stutter(&mut self, x: f32, _in_l: f32, _in_r: f32) -> (f32, f32) {
        let cap = self.hist_cap;
        let len = (((0.02 + x * 0.48) * self.sr) as usize).clamp(2, cap / 2);
        if len != self.st_len {
            self.st_len = len;
            if self.st_pos >= len {
                self.st_pos = 0;
            }
        }
        let idx = (self.hist_wp + cap - self.st_len + self.st_pos) % cap;
        let l = self.hist_l[idx];
        let r = self.hist_r[idx];
        self.st_pos += 1;
        if self.st_pos >= self.st_len {
            self.st_pos = 0;
        }
        (l, r)
    }

    fn tape_stop(&mut self, x: f32, _in_l: f32, _in_r: f32) -> (f32, f32) {
        let cap = self.hist_cap;
        let rate = x.clamp(0.0, 1.0);
        self.tape_off += rate;
        let max = (cap - 2) as f32;
        if self.tape_off >= max {
            self.tape_off -= max;
        }
        let d = 1.0 + self.tape_off;
        let di = d as usize % cap;
        let idx = (self.hist_wp + cap - di) % cap;
        (self.hist_l[idx], self.hist_r[idx])
    }

    fn reverb_throw(&mut self, x: f32, y: f32, in_l: f32, in_r: f32) -> (f32, f32) {
        let size = 0.4 + x * 1.2;
        let fb = 0.3 + y * 0.65;
        let mut sum_l = 0.0;
        let mut sum_r = 0.0;
        for i in 0..3 {
            let clen = self.comb_len[i];
            let d = ((clen as f32) * size * 0.5).max(1.0) as usize % clen;
            let wp = self.comb_wp[i];
            let idx = (wp + clen - d) % clen;
            let yl = self.comb_l[i][idx];
            let yr = self.comb_r[i][idx];
            self.comb_l[i][wp] = in_l + yl * fb;
            self.comb_r[i][wp] = in_r + yr * fb;
            self.comb_wp[i] = if wp + 1 >= clen { 0 } else { wp + 1 };
            sum_l += yl;
            sum_r += yr;
        }
        sum_l *= 0.33;
        sum_r *= 0.33;

        let d = ((self.ap_len as f32) * 0.5).max(1.0) as usize % self.ap_len;
        let idx = (self.ap_wp + self.ap_len - d) % self.ap_len;
        let bl = self.ap_l[idx];
        let br = self.ap_r[idx];
        self.ap_l[self.ap_wp] = sum_l + bl * 0.5;
        self.ap_r[self.ap_wp] = sum_r + br * 0.5;
        self.ap_wp = if self.ap_wp + 1 >= self.ap_len {
            0
        } else {
            self.ap_wp + 1
        };
        (bl - sum_l * 0.5, br - sum_r * 0.5)
    }

    fn delay_throw(&mut self, x: f32, y: f32, in_l: f32, in_r: f32) -> (f32, f32) {
        let cap = self.del_cap;
        let d = (((0.05 + x * 0.7) * self.sr) as usize).clamp(1, cap - 2);
        let idx = (self.del_wp + cap - d) % cap;
        let yl = self.del_l[idx];
        let yr = self.del_r[idx];
        let fb = y * 0.9;
        self.del_l[self.del_wp] = in_l + yl * fb;
        self.del_r[self.del_wp] = in_r + yr * fb;
        self.del_wp = if self.del_wp + 1 >= cap {
            0
        } else {
            self.del_wp + 1
        };
        (yl, yr)
    }

    fn pitch_dive(&mut self, x: f32, _in_l: f32, _in_r: f32) -> (f32, f32) {
        let cap = self.hist_cap;
        let rate = 1.0 - x * 0.95;
        self.pitch_off += rate;
        let max = (cap - 2) as f32;
        if self.pitch_off >= max {
            self.pitch_off -= max;
        }
        let d = 1.0 + self.pitch_off;
        let di = d as usize % cap;
        let idx = (self.hist_wp + cap - di) % cap;
        (self.hist_l[idx], self.hist_r[idx])
    }

    fn bitcrush(&mut self, x: f32, y: f32, in_l: f32, in_r: f32) -> (f32, f32) {
        let bits = 2.0 + x * 14.0;
        let levels = 2f32.powf(bits);
        let hold = (1.0 + y * 63.0) as u32;
        if self.bc_count == 0 {
            self.bc_hold_l = (in_l * levels).round() / levels;
            self.bc_hold_r = (in_r * levels).round() / levels;
        }
        self.bc_count += 1;
        if self.bc_count >= hold {
            self.bc_count = 0;
        }
        (self.bc_hold_l, self.bc_hold_r)
    }
}

impl std::fmt::Debug for EffectorProcessor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EffectorProcessor")
            .field("algo", &self.algo)
            .field("x", &self.x)
            .field("y", &self.y)
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use fs_plugin_api::{AudioBuffer, ProcessContext};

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

    fn build() -> EffectorProcessor {
        let mut out = EffectorProcessor {
            algo: 0,
            fade_algo: 0,
            x: 0.5,
            y: 0.5,
            depth: 1.0,
            smooth_ms: 20.0,
            mix: 1.0,
            sr: SR,
            core: AlgoCore::empty(),
            fade_core: AlgoCore::empty(),
            fade: 0,
            fade_len: 960,
            last_l: 0.0,
            last_r: 0.0,
            mix_s: 1.0,
        };
        out.prepare(SR, 512);
        out
    }

    fn run(
        p: &mut EffectorProcessor,
        frames: usize,
        gen: &mut dyn FnMut(usize) -> (f32, f32),
    ) -> Vec<f32> {
        let mut l = vec![0.0f32; frames];
        let mut r = vec![0.0f32; frames];
        for i in 0..frames {
            let (a, b) = gen(i);
            l[i] = a;
            r[i] = b;
        }
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(frames));
        l
    }

    #[test]
    fn all_algorithms_finite_at_extremes() {
        for algo in 0..ALGO_COUNT {
            for (x, y) in [(0.0f32, 0.0f32), (1.0, 1.0), (0.0, 1.0), (1.0, 0.0)] {
                let mut p = build();
                p.set_algorithm(algo as usize);
                p.set_param(P_X, x);
                p.set_param(P_Y, y);
                let out = run(&mut p, 2048, &mut |i| {
                    let t = i as f32 / SR;
                    let s = (2.0 * std::f32::consts::PI * 220.0 * t).sin() * 0.8;
                    (s, s)
                });
                assert!(
                    out.iter().all(|v| v.is_finite()),
                    "algo {algo} x {x} y {y} non-finite"
                );
                assert!(out.iter().all(|v| v.abs() < 8.0), "algo {algo} exploded");
            }
        }
    }

    #[test]
    fn no_click_on_axis_moves() {
        let mut p = build();
        p.set_param(P_ALGO, 0.0);
        let mut prev = 0.0f32;
        let mut worst = 0.0f32;
        for blk in 0..120 {
            let x = blk as f32 / 119.0;
            p.set_param(P_X, x);
            p.set_param(P_Y, 1.0 - x);
            let out = run(&mut p, 512, &mut |i| {
                let t = (blk * 512 + i) as f32 / SR;
                let s = (2.0 * std::f32::consts::PI * 330.0 * t).sin() * 0.8;
                (s, s)
            });
            for v in out {
                let d = (v - prev).abs();
                if d > worst {
                    worst = d;
                }
                assert!(d <= 0.5, "click of {d} between samples");
                prev = v;
            }
        }
        assert!(worst <= 0.5);
    }

    #[test]
    fn algorithm_switch_is_click_free() {
        let mut p = build();
        let mut prev = 0.0f32;
        let mut phase = 0.0f32;
        for step in 0..8 {
            p.set_param(P_ALGO, step as f32);
            let out = run(&mut p, 512, &mut |_| {
                phase += 2.0 * std::f32::consts::PI * 200.0 / SR;
                let s = phase.sin() * 0.8;
                (s, s)
            });
            for v in out {
                assert!((v - prev).abs() <= 0.5, "click on switch to {step}");
                prev = v;
            }
        }
    }

    #[test]
    fn params_round_trip() {
        let mut p = build();
        p.set_param(P_X, 0.25);
        p.set_param(P_Y, 0.75);
        p.set_param(P_DEPTH, 0.5);
        p.set_param(P_MIX, 0.5);
        assert!((p.get_param(P_X) - 0.25).abs() < 1e-6);
        assert!((p.get_param(P_Y) - 0.75).abs() < 1e-6);
        assert!((p.get_param(P_DEPTH) - 0.5).abs() < 1e-6);
        assert!((p.get_param(P_MIX) - 0.5).abs() < 1e-6);
    }
}
