//! Decorrelating widener: Haas delay, all-pass diffusion and frequency-aware
//! side-channel shaping.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH,
};

use crate::common::{param, Allpass, DelayLine, OnePole};

/// Descriptor for the widener.
pub struct WidenerPlugin {
    info: PluginInfo,
}

impl Default for WidenerPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl WidenerPlugin {
    /// Builds the descriptor and its parameter table.
    pub fn new() -> Self {
        let params = vec![
            param(
                0,
                "Amount",
                "",
                0.0,
                1.0,
                0.5,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                1,
                "Haas",
                "ms",
                0.0,
                30.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                2,
                "Low Mono",
                "Hz",
                20.0,
                500.0,
                120.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                3,
                "Mix",
                "",
                0.0,
                1.0,
                0.5,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.widener"),
                name: String::from("Widener"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Spatial"),
                description: String::from(
                    "Haas plus all-pass decorrelation with highs widened more than lows.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for WidenerPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(WidenerProcessor::new())
    }
}

struct WidenerProcessor {
    sr: f32,
    prepared: bool,

    amount: f32,
    haas_ms: f32,
    low_mono: f32,
    mix: f32,

    s_amount: SmoothedParam,
    s_haas: SmoothedParam,
    s_mix: SmoothedParam,

    hp: OnePole,
    lp: OnePole,
    ap1: Allpass,
    ap2: Allpass,
    delay_r: DelayLine,
}

impl WidenerProcessor {
    fn new() -> Self {
        Self {
            sr: 48_000.0,
            prepared: false,
            amount: 0.5,
            haas_ms: 0.0,
            low_mono: 120.0,
            mix: 0.5,
            s_amount: SmoothedParam::new(0.5, 48_000.0, 20.0),
            s_haas: SmoothedParam::new(0.0, 48_000.0, 20.0),
            s_mix: SmoothedParam::new(0.5, 48_000.0, 20.0),
            hp: OnePole::new(),
            lp: OnePole::new(),
            ap1: Allpass::new(),
            ap2: Allpass::new(),
            delay_r: DelayLine::new(),
        }
    }

    fn rebuild_smoothers(&mut self) {
        let sr = self.sr;
        self.s_amount = SmoothedParam::new(self.amount, sr, 20.0);
        self.s_haas = SmoothedParam::new(self.haas_ms, sr, 20.0);
        self.s_mix = SmoothedParam::new(self.mix, sr, 20.0);
    }
}

impl Processor for WidenerProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(8_000.0);
        let scale = self.sr / 44_100.0;
        self.ap1.allocate((0.0053 * self.sr) as usize + 4);
        self.ap2.allocate((0.0017 * self.sr) as usize + 4);
        self.ap1.set_feedback(0.5);
        self.ap2.set_feedback(0.5);
        self.delay_r.allocate((0.03 * self.sr) as usize + 4);
        self.hp.set_cutoff(self.low_mono, self.sr);
        self.lp.set_cutoff(2500.0 * scale.clamp(0.5, 2.0), self.sr);
        self.rebuild_smoothers();
        self.prepared = true;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        if !self.prepared {
            return;
        }
        let frames = buffer.frames();
        self.hp.set_cutoff(self.low_mono, self.sr);

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            let amount = self.s_amount.next();
            let haas = self.s_haas.next() * 0.001 * self.sr;
            let mix = self.s_mix.next();

            let mid = (l + r) * 0.5;
            let side = (l - r) * 0.5;
            let side = self.hp.hp(side);

            let low = self.lp.lp(side);
            let high = side - low;
            let mut shaped = low * amount * 0.35 + high * amount;

            shaped = self.ap1.process(shaped);
            shaped = self.ap2.process(shaped);

            let ol = mid + shaped;
            let mut or = mid - shaped;

            if haas > 0.5 {
                self.delay_r.write(or);
                or = self.delay_r.read_frac(haas);
            }

            buffer.left[i] = l * (1.0 - mix) + ol * mix;
            buffer.right[i] = r * (1.0 - mix) + or * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => {
                self.amount = value;
                self.s_amount.set_target(value);
            }
            1 => {
                self.haas_ms = value;
                self.s_haas.set_target(value);
            }
            2 => {
                self.low_mono = value;
                self.hp.set_cutoff(value.max(20.0), self.sr);
            }
            3 => {
                self.mix = value;
                self.s_mix.set_target(value);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.amount,
            1 => self.haas_ms,
            2 => self.low_mono,
            3 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.hp.clear();
        self.lp.clear();
        self.ap1.clear();
        self.ap2.clear();
        self.delay_r.clear();
        self.rebuild_smoothers();
    }

    fn tail_seconds(&self) -> f32 {
        0.031
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{param_sweep, render};
    use fs_plugin_api::Registry;

    #[test]
    fn decorrelates_but_stays_finite() {
        let p = WidenerPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 256);
        proc.set_param(0, 0.8);
        proc.set_param(1, 15.0);
        let mut l = vec![0.25f32; 512];
        let mut r = vec![0.25f32; 512];
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 512,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &ctx);
        assert!(l.iter().all(|v| v.is_finite()));
        assert!(r.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn no_nan_over_48k() {
        let mut proc = WidenerPlugin::new().create();
        proc.prepare(48_000.0, 256);
        for b in 0..188 {
            render(&mut *proc, 256, b);
        }
    }

    #[test]
    fn params_min_max_are_safe() {
        param_sweep(&WidenerPlugin::new().info, &|| {
            WidenerPlugin::new().create()
        });
    }

    #[test]
    fn registers() {
        let mut reg = Registry::new();
        assert!(reg.register(std::sync::Arc::new(WidenerPlugin::new())));
        assert!(reg.find("studio.ferrous.widener").is_some());
    }
}
