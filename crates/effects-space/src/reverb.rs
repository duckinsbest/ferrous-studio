//! Freeverb-inspired algorithmic reverb with a decorrelated stereo tail.
//!
//! Eight parallel damped comb filters feed four series all-pass stages per
//! channel; the right channel uses a fixed offset so the two sides are
//! decorrelated. A small tapped network supplies early reflections that can be
//! blended against the late tail.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH,
};

use crate::common::{param, Allpass, Comb, DelayLine, OnePole};

const COMB_TUNING: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];
const ALLPASS_TUNING: [usize; 4] = [556, 441, 341, 225];
const SPREAD: usize = 23;
const EARLY_MS: [f32; 6] = [7.0, 11.0, 17.0, 23.0, 31.0, 41.0];
const EARLY_GAIN: [f32; 6] = [-0.65, 0.55, -0.45, 0.4, -0.35, 0.3];
const EARLY_PAN: [f32; 6] = [-0.8, 0.7, -0.5, 0.5, -0.3, 0.3];

/// Descriptor for the algorithmic reverb.
pub struct ReverbPlugin {
    info: PluginInfo,
}

impl Default for ReverbPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl ReverbPlugin {
    /// Builds the descriptor and its parameter table.
    pub fn new() -> Self {
        let params = vec![
            param(
                0,
                "Size",
                "",
                0.0,
                1.0,
                0.6,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                1,
                "Decay",
                "s",
                0.1,
                20.0,
                2.5,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                2,
                "Damping",
                "",
                0.0,
                1.0,
                0.4,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                3,
                "Pre-delay",
                "ms",
                0.0,
                200.0,
                20.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                4,
                "Diffusion",
                "",
                0.0,
                1.0,
                0.7,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                5,
                "Low cut",
                "Hz",
                20.0,
                1000.0,
                60.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                6,
                "High cut",
                "Hz",
                1000.0,
                20000.0,
                12000.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                7,
                "Width",
                "",
                0.0,
                1.5,
                1.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                8,
                "Early/Late",
                "",
                0.0,
                1.0,
                0.5,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                9,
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
                id: String::from("studio.ferrous.reverb"),
                name: String::from("Reverb"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Reverb"),
                description: String::from(
                    "Eight damped combs, four all-passes, pre-delay and early reflections.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for ReverbPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(ReverbProcessor::new())
    }
}

struct ReverbProcessor {
    sr: f32,
    prepared: bool,

    size: f32,
    decay: f32,
    damping: f32,
    predelay_ms: f32,
    diffusion: f32,
    low_cut: f32,
    high_cut: f32,
    width: f32,
    early_late: f32,
    mix: f32,

    s_size: SmoothedParam,
    s_decay: SmoothedParam,
    s_damp: SmoothedParam,
    s_pred: SmoothedParam,
    s_diff: SmoothedParam,
    s_low: SmoothedParam,
    s_high: SmoothedParam,
    s_width: SmoothedParam,
    s_early: SmoothedParam,
    s_mix: SmoothedParam,

    predelay_l: DelayLine,
    predelay_r: DelayLine,
    early: DelayLine,

    combs_l: [Comb; 8],
    combs_r: [Comb; 8],
    apl: [Allpass; 4],
    apr: [Allpass; 4],

    hp_l: OnePole,
    hp_r: OnePole,
    lp_l: OnePole,
    lp_r: OnePole,
}

impl ReverbProcessor {
    fn new() -> Self {
        Self {
            sr: 48_000.0,
            prepared: false,
            size: 0.6,
            decay: 2.5,
            damping: 0.4,
            predelay_ms: 20.0,
            diffusion: 0.7,
            low_cut: 60.0,
            high_cut: 12_000.0,
            width: 1.0,
            early_late: 0.5,
            mix: 0.3,
            s_size: SmoothedParam::new(0.6, 48_000.0, 20.0),
            s_decay: SmoothedParam::new(2.5, 48_000.0, 50.0),
            s_damp: SmoothedParam::new(0.4, 48_000.0, 20.0),
            s_pred: SmoothedParam::new(20.0, 48_000.0, 30.0),
            s_diff: SmoothedParam::new(0.7, 48_000.0, 20.0),
            s_low: SmoothedParam::new(60.0, 48_000.0, 20.0),
            s_high: SmoothedParam::new(12_000.0, 48_000.0, 20.0),
            s_width: SmoothedParam::new(1.0, 48_000.0, 20.0),
            s_early: SmoothedParam::new(0.5, 48_000.0, 20.0),
            s_mix: SmoothedParam::new(0.3, 48_000.0, 20.0),
            predelay_l: DelayLine::new(),
            predelay_r: DelayLine::new(),
            early: DelayLine::new(),
            combs_l: std::array::from_fn(|_| Comb::new()),
            combs_r: std::array::from_fn(|_| Comb::new()),
            apl: std::array::from_fn(|_| Allpass::new()),
            apr: std::array::from_fn(|_| Allpass::new()),
            hp_l: OnePole::new(),
            hp_r: OnePole::new(),
            lp_l: OnePole::new(),
            lp_r: OnePole::new(),
        }
    }

    fn rebuild_smoothers(&mut self) {
        let sr = self.sr;
        self.s_size = SmoothedParam::new(self.size, sr, 20.0);
        self.s_decay = SmoothedParam::new(self.decay, sr, 50.0);
        self.s_damp = SmoothedParam::new(self.damping, sr, 20.0);
        self.s_pred = SmoothedParam::new(self.predelay_ms, sr, 30.0);
        self.s_diff = SmoothedParam::new(self.diffusion, sr, 20.0);
        self.s_low = SmoothedParam::new(self.low_cut, sr, 20.0);
        self.s_high = SmoothedParam::new(self.high_cut, sr, 20.0);
        self.s_width = SmoothedParam::new(self.width, sr, 20.0);
        self.s_early = SmoothedParam::new(self.early_late, sr, 20.0);
        self.s_mix = SmoothedParam::new(self.mix, sr, 20.0);
    }
}

impl Processor for ReverbProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(8_000.0);
        let scale = self.sr / 44_100.0;
        for i in 0..8 {
            let max_len =
                ((COMB_TUNING[i] as f32 * 1.5 + SPREAD as f32) * scale).ceil() as usize + 4;
            self.combs_l[i].allocate(max_len);
            self.combs_r[i].allocate(max_len);
        }
        for i in 0..4 {
            let max_len = ((ALLPASS_TUNING[i] as f32 + SPREAD as f32) * scale).ceil() as usize + 4;
            self.apl[i].allocate(max_len);
            self.apr[i].allocate(max_len);
        }
        self.predelay_l.allocate((0.2 * self.sr) as usize + 4);
        self.predelay_r.allocate((0.2 * self.sr) as usize + 4);
        self.early.allocate((0.08 * self.sr) as usize + 4);
        self.rebuild_smoothers();
        self.prepared = true;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if !self.prepared || frames == 0 {
            return;
        }
        let sr = self.sr;
        let scale = sr / 44_100.0;

        let size = self.s_size.value().clamp(0.0, 1.0);
        let decay = self.s_decay.value().clamp(0.1, 20.0);
        let damp = self.s_damp.value().clamp(0.0, 1.0);
        let diff = self.s_diff.value().clamp(0.0, 1.0);
        let pd_ms = self.s_pred.value().clamp(0.0, 200.0);
        let low = self.s_low.value().clamp(20.0, 1000.0);
        let high = self.s_high.value().clamp(1000.0, 20_000.0);

        let pd = ((pd_ms * 0.001 * sr) as usize).min(self.predelay_l.len().saturating_sub(2));

        self.hp_l.set_cutoff(low, sr);
        self.hp_r.set_cutoff(low, sr);
        let hf = high.min(sr * 0.49);
        self.lp_l.set_cutoff(hf, sr);
        self.lp_r.set_cutoff(hf, sr);

        let ap_g = 0.3 + 0.6 * diff;
        for a in 0..4 {
            self.apl[a].set_feedback(ap_g);
            self.apr[a].set_feedback(ap_g);
        }

        let mut dl = [0usize; 8];
        let mut dr = [0usize; 8];
        let mut fb = [0.0f32; 8];
        let spread = (SPREAD as f32 * scale) as usize;
        for i in 0..8 {
            let d = ((COMB_TUNING[i] as f32 * (0.5 + size) * scale) as usize).max(8);
            dl[i] = d;
            dr[i] = d + spread;
            fb[i] = (-6.907_755 * d as f32 / (decay * sr))
                .exp()
                .clamp(0.0, 0.9995);
        }

        for i in 0..frames {
            self.s_size.next();
            self.s_decay.next();
            self.s_damp.next();
            self.s_diff.next();
            self.s_pred.next();
            self.s_low.next();
            self.s_high.next();
            let width = self.s_width.next();
            let early_late = self.s_early.next().clamp(0.0, 1.0);
            let mix = self.s_mix.next();

            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];

            self.predelay_l.write(dry_l);
            self.predelay_r.write(dry_r);
            let (pl, pr) = if pd > 0 {
                (self.predelay_l.read(pd), self.predelay_r.read(pd))
            } else {
                (dry_l, dry_r)
            };

            self.early.write((pl + pr) * 0.5);
            let mut el = 0.0f32;
            let mut er = 0.0f32;
            for t in 0..6 {
                let v = self.early.read_frac(EARLY_MS[t] * 0.001 * sr) * EARLY_GAIN[t];
                let a = (EARLY_PAN[t] + 1.0) * std::f32::consts::FRAC_PI_4;
                el += v * a.cos();
                er += v * a.sin();
            }

            let xin = (pl + pr) * 0.5 * 0.05;
            let mut wl = 0.0f32;
            let mut wr = 0.0f32;
            for c in 0..8 {
                wl += self.combs_l[c].process(xin, dl[c], fb[c], damp);
                wr += self.combs_r[c].process(xin, dr[c], fb[c], damp);
            }
            for a in 0..4 {
                wl = self.apl[a].process(wl);
                wr = self.apr[a].process(wr);
            }

            wl = wl * early_late + el * (1.0 - early_late) * 0.55;
            wr = wr * early_late + er * (1.0 - early_late) * 0.55;

            wl = self.hp_l.hp(wl);
            wl = self.lp_l.lp(wl);
            wr = self.hp_r.hp(wr);
            wr = self.lp_r.lp(wr);

            let mid = (wl + wr) * 0.5;
            let side = (wl - wr) * 0.5 * width;
            wl = mid + side;
            wr = mid - side;

            buffer.left[i] = dry_l * (1.0 - mix) + wl * mix;
            buffer.right[i] = dry_r * (1.0 - mix) + wr * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => {
                self.size = value;
                self.s_size.set_target(value);
            }
            1 => {
                self.decay = value;
                self.s_decay.set_target(value);
            }
            2 => {
                self.damping = value;
                self.s_damp.set_target(value);
            }
            3 => {
                self.predelay_ms = value;
                self.s_pred.set_target(value);
            }
            4 => {
                self.diffusion = value;
                self.s_diff.set_target(value);
            }
            5 => {
                self.low_cut = value;
                self.s_low.set_target(value);
            }
            6 => {
                self.high_cut = value;
                self.s_high.set_target(value);
            }
            7 => {
                self.width = value;
                self.s_width.set_target(value);
            }
            8 => {
                self.early_late = value;
                self.s_early.set_target(value);
            }
            9 => {
                self.mix = value;
                self.s_mix.set_target(value);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.size,
            1 => self.decay,
            2 => self.damping,
            3 => self.predelay_ms,
            4 => self.diffusion,
            5 => self.low_cut,
            6 => self.high_cut,
            7 => self.width,
            8 => self.early_late,
            9 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.predelay_l.clear();
        self.predelay_r.clear();
        self.early.clear();
        for c in 0..8 {
            self.combs_l[c].clear();
            self.combs_r[c].clear();
        }
        for a in 0..4 {
            self.apl[a].clear();
            self.apr[a].clear();
        }
        self.hp_l.clear();
        self.hp_r.clear();
        self.lp_l.clear();
        self.lp_r.clear();
        self.rebuild_smoothers();
    }

    fn tail_seconds(&self) -> f32 {
        self.predelay_ms.clamp(0.0, 200.0) * 0.001 + self.decay.clamp(0.1, 20.0) + 0.1
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{param_sweep, render};
    use fs_plugin_api::Registry;

    fn impulse_response(seconds: f32) -> Vec<f32> {
        let mut proc = ReverbPlugin::new().create();
        proc.prepare(48_000.0, 256);
        proc.set_param(9, 1.0);
        let total = (seconds * 48_000.0) as usize;
        let mut out = Vec::with_capacity(total);
        let mut l = vec![0.0f32; 256];
        let mut r = vec![0.0f32; 256];
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 256,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let mut first = true;
        let mut done = 0usize;
        while done < total {
            l.fill(0.0);
            r.fill(0.0);
            if first {
                l[0] = 1.0;
                r[0] = 1.0;
                first = false;
            }
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &ctx);
            let take = (total - done).min(256);
            out.extend_from_slice(&l[..take]);
            done += 256;
        }
        out
    }

    fn rms_at(x: &[f32], idx: usize, win: usize) -> f32 {
        let end = (idx + win).min(x.len());
        let mut sum = 0.0f64;
        for &v in &x[idx..end] {
            sum += (v as f64) * (v as f64);
        }
        (sum / (end - idx).max(1) as f64).sqrt() as f32
    }

    #[test]
    fn tail_exists_and_decays() {
        let ir = impulse_response(3.0);
        let a = rms_at(&ir, 4_800, 512);
        let b = rms_at(&ir, 48_000, 512);
        let c = rms_at(&ir, 120_000, 512);
        assert!(a > 1e-7, "no tail at 0.1 s: {a}");
        assert!(a > b, "tail did not decay 0.1->1.0 s: {a} vs {b}");
        assert!(b > c, "tail did not decay 1.0->2.5 s: {b} vs {c}");
    }

    #[test]
    fn tail_seconds_positive() {
        let proc = ReverbPlugin::new().create();
        assert!(proc.tail_seconds() > 0.0);
    }

    #[test]
    fn no_nan_over_48k() {
        let mut proc = ReverbPlugin::new().create();
        proc.prepare(48_000.0, 256);
        for b in 0..188 {
            render(&mut *proc, 256, b);
        }
    }

    #[test]
    fn params_min_max_are_safe() {
        param_sweep(&ReverbPlugin::new().info, &|| ReverbPlugin::new().create());
    }

    #[test]
    fn registers() {
        let mut reg = Registry::new();
        assert!(reg.register(std::sync::Arc::new(ReverbPlugin::new())));
        assert!(reg.find("studio.ferrous.reverb").is_some());
    }
}
