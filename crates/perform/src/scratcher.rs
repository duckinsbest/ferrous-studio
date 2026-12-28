//! `studio.ferrous.scratcher` — a turntable scratch on a two-second buffer.
//!
//! The platter position sets the read rate: `+1` plays forward, `0` freezes,
//! `-1` reads backwards. Inertia smooths the rate change, brake drags it to a
//! stop, and the tone control low-passes the scratch output.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_SMOOTH,
};

use crate::{one_pole, param, unit, unit_norm};

/// Parameter id: platter position, `-1..1`.
pub const P_PLATTER: u32 = 0;
/// Parameter id: inertia, how slowly the platter reaches a new rate.
pub const P_INERTIA: u32 = 1;
/// Parameter id: brake, pulls the platter to a stop.
pub const P_BRAKE: u32 = 2;
/// Parameter id: tone, low-pass on the scratch.
pub const P_TONE: u32 = 3;
/// Parameter id: output gain.
pub const P_GAIN: u32 = 4;
/// Parameter id: dry/wet mix.
pub const P_MIX: u32 = 5;

/// Seconds of audio the turntable buffer holds.
pub const BUFFER_SECONDS: f32 = 2.0;

/// Descriptor for the Scratcher plugin.
pub struct ScratcherPlugin {
    info: PluginInfo,
}

impl Default for ScratcherPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl ScratcherPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            param(
                P_PLATTER,
                "Platter",
                "",
                -1.0,
                1.0,
                1.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            ),
            unit_norm(P_INERTIA, "Inertia", 0.3),
            unit_norm(P_BRAKE, "Brake", 0.0),
            unit_norm(P_TONE, "Tone", 1.0),
            param(
                P_GAIN,
                "Gain",
                "dB",
                -24.0,
                12.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            unit_norm(P_MIX, "Mix", 1.0),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.scratcher"),
                name: String::from("Scratcher"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Performance"),
                description: String::from(
                    "Turntable scratch over a two-second buffer with platter position, inertia, brake, tone, gain and mix.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for ScratcherPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        let mut p = ScratcherProcessor::new();
        p.prepare(48_000.0, fs_plugin_api::MAX_BLOCK);
        Box::new(p)
    }
}

/// Live Scratcher instance.
pub struct ScratcherProcessor {
    sr: f32,
    buf_l: Vec<f32>,
    buf_r: Vec<f32>,
    cap: usize,
    wp: usize,
    rp: f32,
    rate: f32,
    platter: f32,
    inertia: f32,
    brake: f32,
    tone: f32,
    gain_db: f32,
    gain: f32,
    gain_s: f32,
    mix: f32,
    lp_l: f32,
    lp_r: f32,
    lp_coef: f32,
    lag: usize,
}

impl ScratcherProcessor {
    fn new() -> Self {
        Self {
            sr: 48_000.0,
            buf_l: Vec::new(),
            buf_r: Vec::new(),
            cap: 1,
            wp: 0,
            rp: 0.0,
            rate: 1.0,
            platter: 1.0,
            inertia: 0.3,
            brake: 0.0,
            tone: 1.0,
            gain_db: 0.0,
            gain: 1.0,
            gain_s: 1.0,
            mix: 1.0,
            lp_l: 0.0,
            lp_r: 0.0,
            lp_coef: 1.0,
            lag: 256,
        }
    }

    /// Sets the platter position directly, `-1..1`.
    ///
    /// This is the API a host's on-screen turntable calls while dragging.
    pub fn set_platter(&mut self, v: f32) {
        self.platter = v.clamp(-1.0, 1.0);
    }

    /// Current smoothed platter rate.
    pub fn rate(&self) -> f32 {
        self.rate
    }

    #[inline]
    fn read(&self, pos: f32) -> (f32, f32) {
        let cap = self.cap;
        let p = if pos >= 0.0 {
            pos % cap as f32
        } else {
            (pos % cap as f32 + cap as f32) % cap as f32
        };
        let i0 = p as usize % cap;
        let i1 = (i0 + 1) % cap;
        let f = p - p.floor();
        let l = self.buf_l[i0] + (self.buf_l[i1] - self.buf_l[i0]) * f;
        let r = self.buf_r[i0] + (self.buf_r[i1] - self.buf_r[i0]) * f;
        (l, r)
    }
}

impl Processor for ScratcherProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.cap = (BUFFER_SECONDS * self.sr) as usize + 4;
        self.buf_l = vec![0.0; self.cap];
        self.buf_r = vec![0.0; self.cap];
        self.lag = ((0.005 * self.sr) as usize).clamp(1, self.cap / 4);
        self.wp = self.lag;
        self.rp = 0.0;
        self.rate = self.platter;
        self.gain = 10f32.powf(self.gain_db / 20.0);
        self.gain_s = self.gain;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
        self.lp_coef = self.tone_coef();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let cap = self.cap;
        let inertia_coef = if self.inertia <= 0.0 {
            1.0
        } else {
            one_pole(5.0 + self.inertia * 400.0, self.sr)
        };
        let brake_coef = one_pole(2.0 + (1.0 - self.brake) * 60.0, self.sr);

        for i in 0..frames {
            let in_l = buffer.left[i];
            let in_r = buffer.right[i];

            self.buf_l[self.wp] = in_l;
            self.buf_r[self.wp] = in_r;

            let target = self.platter * (1.0 - self.brake * 0.999);
            self.rate += (target - self.rate) * inertia_coef;
            if self.brake > 0.0 {
                self.rate += (0.0 - self.rate) * brake_coef * self.brake;
            }

            let (sl, sr) = self.read(self.rp);

            self.lp_l += (sl - self.lp_l) * self.lp_coef;
            self.lp_r += (sr - self.lp_r) * self.lp_coef;

            let g = self.gain_s;
            let wet_l = self.lp_l * g;
            let wet_r = self.lp_r * g;
            let out_l = in_l + (wet_l - in_l) * self.mix;
            let out_r = in_r + (wet_r - in_r) * self.mix;

            buffer.left[i] = out_l;
            buffer.right[i] = out_r;

            self.rp += self.rate;
            if self.rp >= cap as f32 {
                self.rp -= cap as f32;
            } else if self.rp < 0.0 {
                self.rp += cap as f32;
            }

            self.wp = if self.wp + 1 >= cap { 0 } else { self.wp + 1 };
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_PLATTER => self.platter = value.clamp(-1.0, 1.0),
            P_INERTIA => self.inertia = unit(value),
            P_BRAKE => self.brake = unit(value),
            P_TONE => {
                self.tone = unit(value);
                self.lp_coef = self.tone_coef();
            }
            P_GAIN => {
                self.gain_db = value.clamp(-24.0, 12.0);
                self.gain = 10f32.powf(self.gain_db / 20.0);
                self.gain_s = self.gain;
            }
            P_MIX => self.mix = unit(value),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_PLATTER => self.platter,
            P_INERTIA => self.inertia,
            P_BRAKE => self.brake,
            P_TONE => self.tone,
            P_GAIN => self.gain_db,
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.buf_l.fill(0.0);
        self.buf_r.fill(0.0);
        self.wp = self.lag;
        self.rp = 0.0;
        self.rate = self.platter;
        self.lp_l = 0.0;
        self.lp_r = 0.0;
    }

    fn tail_seconds(&self) -> f32 {
        BUFFER_SECONDS
    }
}

impl ScratcherProcessor {
    fn tone_coef(&self) -> f32 {
        let cutoff = 200.0 * (20_000.0f32 / 200.0).powf(self.tone);
        let time_ms = 1000.0 / (2.0 * std::f32::consts::PI * cutoff);
        one_pole(time_ms, self.sr)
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

    fn build() -> ScratcherProcessor {
        let mut p = ScratcherProcessor::new();
        p.prepare(SR, 512);
        p.set_param(P_INERTIA, 0.0);
        p.set_param(P_BRAKE, 0.0);
        p.set_param(P_TONE, 1.0);
        p.set_param(P_MIX, 1.0);
        p.set_param(P_GAIN, 0.0);
        p
    }

    fn feed(p: &mut ScratcherProcessor, n: usize, start: usize) -> Vec<f32> {
        let mut l = vec![0.0f32; n];
        let mut r = vec![0.0f32; n];
        for i in 0..n {
            let v = (start + i) as f32 * 0.0001;
            l[i] = v;
            r[i] = v;
        }
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        p.process(buf, &ctx(n));
        l
    }

    #[test]
    fn forward_platter_plays_audio() {
        let mut p = build();
        p.set_platter(1.0);
        let out = feed(&mut p, 4000, 0);
        let late = &out[2000..];
        assert!(
            late.iter().any(|v| v.abs() > 1e-4),
            "forward should be audible"
        );
        assert!(out[3500] > out[3000], "forward ramp should rise");
    }

    #[test]
    fn zero_platter_freezes() {
        let mut p = build();
        p.set_platter(1.0);
        let _ = feed(&mut p, 2000, 0);
        p.set_platter(0.0);
        let out = feed(&mut p, 400, 2000);
        let first = out[50];
        for v in &out[60..] {
            assert!(
                (v - first).abs() < 1e-4,
                "frozen platter should hold: {v} vs {first}"
            );
        }
    }

    #[test]
    fn reverse_platter_reads_backwards() {
        let mut p = build();
        p.set_platter(1.0);
        let _ = feed(&mut p, 3000, 0);
        p.set_platter(-1.0);
        let out = feed(&mut p, 400, 3000);
        assert!(
            out[300] < out[100],
            "reverse should fall: {} vs {}",
            out[300],
            out[100]
        );
        assert!(out[200] < out[100], "reverse should fall monotonically");
    }

    #[test]
    fn brake_stops_the_platter() {
        let mut p = build();
        p.set_platter(1.0);
        let _ = feed(&mut p, 1000, 0);
        p.set_param(P_BRAKE, 1.0);
        let _ = feed(&mut p, 3000, 1000);
        assert!(
            p.rate().abs() < 0.2,
            "brake should slow the platter: {}",
            p.rate()
        );
    }

    #[test]
    fn params_round_trip() {
        let mut p = build();
        p.set_platter(-0.5);
        assert!((p.get_param(P_PLATTER) + 0.5).abs() < 1e-6);
        p.set_param(P_BRAKE, 0.5);
        assert!((p.get_param(P_BRAKE) - 0.5).abs() < 1e-6);
    }
}
