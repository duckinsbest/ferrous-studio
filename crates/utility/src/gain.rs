//! `studio.ferrous.gain` — trim, polarity, stereo link and pan.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH,
};

use crate::util::{db_to_lin, pan_gains, param, stepped};

/// Parameter id: fader gain in decibels.
pub const P_GAIN: u32 = 0;
/// Parameter id: polarity invert switch.
pub const P_INVERT: u32 = 1;
/// Parameter id: stereo link switch.
pub const P_LINK: u32 = 2;
/// Parameter id: constant-power pan.
pub const P_PAN: u32 = 3;

/// Descriptor for the Gain plugin.
pub struct GainPlugin {
    info: PluginInfo,
}

impl Default for GainPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl GainPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            param(
                P_GAIN,
                "Gain",
                "dB",
                -60.0,
                24.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            ),
            stepped(P_INVERT, "Invert", 0.0, 1.0, 0.0, 2),
            stepped(P_LINK, "Link", 0.0, 1.0, 1.0, 2),
            param(
                P_PAN,
                "Pan",
                "",
                -1.0,
                1.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            ),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.gain"),
                name: String::from("Gain"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Smoothed trim from -60 to +24 dB with polarity invert, stereo link and constant-power pan.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for GainPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(GainProcessor {
            gain_db: 0.0,
            invert: false,
            link: true,
            pan: 0.0,
            gain: SmoothedParam::new(1.0, 48_000.0, 15.0),
            pan_s: SmoothedParam::new(0.0, 48_000.0, 15.0),
            sample_rate: 48_000.0,
        })
    }
}

/// Live Gain instance.
///
/// When [`P_LINK`] is off the fader, polarity and pan apply to the left channel
/// only and the right channel passes through untouched, so a single side of a
/// stereo pair can be trimmed in isolation.
pub struct GainProcessor {
    gain_db: f32,
    invert: bool,
    link: bool,
    pan: f32,
    gain: SmoothedParam,
    pan_s: SmoothedParam,
    sample_rate: f32,
}

impl Processor for GainProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.gain = SmoothedParam::new(db_to_lin(self.gain_db), self.sample_rate, 15.0);
        self.pan_s = SmoothedParam::new(self.pan, self.sample_rate, 15.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let sign = if self.invert { -1.0 } else { 1.0 };
        let frames = buffer.frames();
        for i in 0..frames {
            let g = self.gain.next() * sign;
            let (gl, gr) = pan_gains(self.pan_s.next());
            let l = buffer.left[i];
            buffer.left[i] = l * g * gl;
            if self.link {
                let r = buffer.right[i];
                buffer.right[i] = r * g * gr;
            }
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_GAIN => {
                self.gain_db = value.clamp(-60.0, 24.0);
                self.gain.set_target(db_to_lin(self.gain_db));
            }
            P_INVERT => self.invert = value >= 0.5,
            P_LINK => self.link = value >= 0.5,
            P_PAN => {
                self.pan = value.clamp(-1.0, 1.0);
                self.pan_s.set_target(self.pan);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_GAIN => self.gain_db,
            P_INVERT => bool_f32(self.invert),
            P_LINK => bool_f32(self.link),
            P_PAN => self.pan,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.gain.set_immediate(db_to_lin(self.gain_db));
        self.pan_s.set_immediate(self.pan);
    }

    fn latency_samples(&self) -> usize {
        0
    }
}

fn bool_f32(b: bool) -> f32 {
    if b {
        1.0
    } else {
        0.0
    }
}
