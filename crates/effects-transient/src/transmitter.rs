//! Transmitter — transient/sustain splitter with independent processing.
//!
//! The input is split by the difference between a fast and a slow envelope.
//! The transient path and the sustain path each get their own gain, tilt
//! filter, saturation and pan before being recombined, so a snare's crack and
//! its body can be shaped in opposite directions.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_READONLY, PARAM_SMOOTH,
};

use crate::util::{db_to_lin, pan_gains, param, sane, Biquad, EnvFollower, OnePole};

/// Stable plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.transmitter";

const P_SPLIT: u32 = 0;
const P_T_GAIN: u32 = 1;
const P_T_FILTER: u32 = 2;
const P_T_SAT: u32 = 3;
const P_T_PAN: u32 = 4;
const P_S_GAIN: u32 = 5;
const P_S_FILTER: u32 = 6;
const P_S_SAT: u32 = 7;
const P_S_PAN: u32 = 8;
const P_CROSSFEED: u32 = 9;
const P_MIX: u32 = 10;
const P_T_LEVEL: u32 = 11;
const P_S_LEVEL: u32 = 12;

/// Static descriptor for the Transmitter.
pub struct TransmitterPlugin {
    info: PluginInfo,
}

impl Default for TransmitterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl TransmitterPlugin {
    /// Builds the plugin descriptor and its parameter table.
    pub fn new() -> Self {
        let gain = |id: u32, name: &str, default: f32| {
            param(
                id,
                name,
                "dB",
                -24.0,
                24.0,
                default,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            )
        };
        let tone = |id: u32, name: &str| {
            param(
                id,
                name,
                "%",
                -100.0,
                100.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            )
        };
        let sat = |id: u32, name: &str| {
            param(
                id,
                name,
                "%",
                0.0,
                100.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            )
        };
        let pan = |id: u32, name: &str| {
            param(
                id,
                name,
                "%",
                -100.0,
                100.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                0,
            )
        };

        Self {
            info: PluginInfo {
                id: String::from(PLUGIN_ID),
                name: String::from("Transmitter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Dynamics"),
                description: String::from(
                    "Splits a signal into transient and sustain parts with independent gain, tone, drive and pan.",
                ),
                params: vec![
                    param(P_SPLIT, "Split", "%", 0.0, 200.0, 100.0, PARAM_AUTOMATABLE | PARAM_SMOOTH, 0),
                    gain(P_T_GAIN, "Transient Gain", 0.0),
                    tone(P_T_FILTER, "Transient Filter"),
                    sat(P_T_SAT, "Transient Saturate"),
                    pan(P_T_PAN, "Transient Pan"),
                    gain(P_S_GAIN, "Sustain Gain", 0.0),
                    tone(P_S_FILTER, "Sustain Filter"),
                    sat(P_S_SAT, "Sustain Saturate"),
                    pan(P_S_PAN, "Sustain Pan"),
                    param(P_CROSSFEED, "Crossfeed", "%", 0.0, 100.0, 0.0, PARAM_AUTOMATABLE | PARAM_SMOOTH, 0),
                    param(P_MIX, "Mix", "%", 0.0, 1.0, 1.0, PARAM_AUTOMATABLE | PARAM_SMOOTH, 0),
                    param(P_T_LEVEL, "Transient Level", "%", 0.0, 1.0, 0.0, PARAM_READONLY, 0),
                    param(P_S_LEVEL, "Sustain Level", "%", 0.0, 1.0, 0.0, PARAM_READONLY, 0),
                ],
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for TransmitterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(TransmitterProcessor::new())
    }
}

/// Live Transmitter instance; meters are readable through the inherent accessors.
pub struct TransmitterProcessor {
    split: f32,
    t_gain: f32,
    t_filter: f32,
    t_sat: f32,
    t_pan: f32,
    s_gain: f32,
    s_filter: f32,
    s_sat: f32,
    s_pan: f32,
    crossfeed: f32,
    mix: f32,

    sample_rate: f32,
    fast: EnvFollower,
    slow: EnvFollower,
    t_lp: [Biquad; 2],
    s_lp: [Biquad; 2],
    meter_t: OnePole,
    meter_s: OnePole,
    mix_smooth: SmoothedParam,
}

impl TransmitterProcessor {
    /// Builds a processor with default parameters.
    pub fn new() -> Self {
        Self {
            split: 100.0,
            t_gain: 0.0,
            t_filter: 0.0,
            t_sat: 0.0,
            t_pan: 0.0,
            s_gain: 0.0,
            s_filter: 0.0,
            s_sat: 0.0,
            s_pan: 0.0,
            crossfeed: 0.0,
            mix: 1.0,
            sample_rate: 48_000.0,
            fast: EnvFollower::new(1.5, 80.0, 48_000.0),
            slow: EnvFollower::new(25.0, 70.0, 48_000.0),
            t_lp: [Biquad::identity(); 2],
            s_lp: [Biquad::identity(); 2],
            meter_t: OnePole::new(120.0, 48_000.0),
            meter_s: OnePole::new(120.0, 48_000.0),
            mix_smooth: SmoothedParam::new(1.0, 48_000.0, 20.0),
        }
    }

    /// Smoothed transient-path level, `0..1`.
    pub fn transient_level(&self) -> f32 {
        self.meter_t.value()
    }

    /// Smoothed sustain-path level, `0..1`.
    pub fn sustain_level(&self) -> f32 {
        self.meter_s.value()
    }

    fn tilt(x: f32, lp: &mut Biquad, amount: f32) -> f32 {
        let low = lp.process(x);
        let high = x - low;
        let t = (amount.clamp(-100.0, 100.0) + 100.0) * 0.005;
        low * (1.0 - t) + high * t
    }

    fn saturate(x: f32, amount: f32) -> f32 {
        let a = amount.clamp(0.0, 100.0) * 0.01;
        if a <= 0.0 {
            return x;
        }
        let drive = 1.0 + a * 8.0;
        (x * drive).tanh() / drive.tanh().max(1e-6) * (1.0 - a * 0.35) + x * a * 0.35
    }
}

impl Processor for TransmitterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.fast.set_times(1.5, 80.0, self.sample_rate);
        self.slow.set_times(25.0, 70.0, self.sample_rate);
        self.fast.reset();
        self.slow.reset();
        let fc = 700.0;
        self.t_lp = [Biquad::lowpass(self.sample_rate, fc); 2];
        self.s_lp = [Biquad::lowpass(self.sample_rate, fc); 2];
        self.meter_t.set_time(120.0, self.sample_rate);
        self.meter_s.set_time(120.0, self.sample_rate);
        self.mix_smooth = SmoothedParam::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let split = sane(self.split, 0.0, 200.0) * 0.01;
        let t_g = db_to_lin(sane(self.t_gain, -24.0, 24.0));
        let s_g = db_to_lin(sane(self.s_gain, -24.0, 24.0));
        let cross = sane(self.crossfeed, 0.0, 100.0) * 0.01;
        let (t_pl, t_pr) = pan_gains(sane(self.t_pan, -100.0, 100.0) * 0.01);
        let (s_pl, s_pr) = pan_gains(sane(self.s_pan, -100.0, 100.0) * 0.01);

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            if !l.is_finite() || !r.is_finite() {
                buffer.left[i] = 0.0;
                buffer.right[i] = 0.0;
                continue;
            }
            let det = l.abs().max(r.abs());
            // Instant attack: the fast envelope never lags the current peak, so
            // a hit that lands while the slow envelope is still holding residue
            // from the previous one still reads as a transient.
            let f = self.fast.process(det).max(det);
            // The slow follower tracks the fast envelope, not the raw signal,
            // so it can never overshoot the peak it is meant to lag behind.
            let s = self.slow.process(f);
            // Normalising by the fast envelope (not the sum) keeps the split
            // decisive when the slow follower still holds residue from the
            // previous hit.
            let t = (((f - s) / (f + 1e-6)) * split).clamp(0.0, 1.0);

            let mut tl = l * t;
            let mut tr = r * t;
            let mut sl = l * (1.0 - t);
            let mut sr = r * (1.0 - t);

            if std::env::var("DBG").is_ok() && i < 12 {
                println!("proc i={i} x={l:.3} f={f:.4} s={s:.4} t={t:.3} tl={tl:.4} sl={sl:.4}");
            }
            self.meter_t.process(tl.abs().max(tr.abs()));
            self.meter_s.process(sl.abs().max(sr.abs()));

            // Crossfeed: a little of the crack into the body and vice versa.
            sl += tl * cross;
            sr += tr * cross;
            tl += sl * cross * 0.5;
            tr += sr * cross * 0.5;

            tl = Self::tilt(tl, &mut self.t_lp[0], self.t_filter);
            tr = Self::tilt(tr, &mut self.t_lp[1], self.t_filter);
            sl = Self::tilt(sl, &mut self.s_lp[0], self.s_filter);
            sr = Self::tilt(sr, &mut self.s_lp[1], self.s_filter);

            tl = Self::saturate(tl, self.t_sat) * t_g;
            tr = Self::saturate(tr, self.t_sat) * t_g;
            sl = Self::saturate(sl, self.s_sat) * s_g;
            sr = Self::saturate(sr, self.s_sat) * s_g;

            let wet_l = tl * t_pl + sl * s_pl;
            let wet_r = tr * t_pr + sr * s_pr;

            let mix = self.mix_smooth.next().clamp(0.0, 1.0);
            buffer.left[i] = l * (1.0 - mix) + wet_l * mix;
            buffer.right[i] = r * (1.0 - mix) + wet_r * mix;
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            P_SPLIT => self.split = sane(value, 0.0, 200.0),
            P_T_GAIN => self.t_gain = sane(value, -24.0, 24.0),
            P_T_FILTER => self.t_filter = sane(value, -100.0, 100.0),
            P_T_SAT => self.t_sat = sane(value, 0.0, 100.0),
            P_T_PAN => self.t_pan = sane(value, -100.0, 100.0),
            P_S_GAIN => self.s_gain = sane(value, -24.0, 24.0),
            P_S_FILTER => self.s_filter = sane(value, -100.0, 100.0),
            P_S_SAT => self.s_sat = sane(value, 0.0, 100.0),
            P_S_PAN => self.s_pan = sane(value, -100.0, 100.0),
            P_CROSSFEED => self.crossfeed = sane(value, 0.0, 100.0),
            P_MIX => {
                self.mix = sane(value, 0.0, 1.0);
                self.mix_smooth.set_target(self.mix);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_SPLIT => self.split,
            P_T_GAIN => self.t_gain,
            P_T_FILTER => self.t_filter,
            P_T_SAT => self.t_sat,
            P_T_PAN => self.t_pan,
            P_S_GAIN => self.s_gain,
            P_S_FILTER => self.s_filter,
            P_S_SAT => self.s_sat,
            P_S_PAN => self.s_pan,
            P_CROSSFEED => self.crossfeed,
            P_MIX => self.mix,
            P_T_LEVEL => self.meter_t.value(),
            P_S_LEVEL => self.meter_s.value(),
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.fast.reset();
        self.slow.reset();
        self.t_lp = [Biquad::identity(); 2];
        self.s_lp = [Biquad::identity(); 2];
        self.meter_t.reset();
        self.meter_s.reset();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{all_finite, rms, run_stereo, SR};

    fn percussive(frames: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; frames];
        let period = (0.2 * SR) as usize;
        let mut start = 0;
        while start < frames {
            for i in 0..period.min(frames - start) {
                let t = i as f32 / SR;
                out[start + i] = (-t / 0.003).exp() * if i == 0 { 1.0 } else { 0.7 };
            }
            start += period;
        }
        out
    }

    fn sustained(frames: usize) -> Vec<f32> {
        (0..frames)
            .map(|i| {
                let t = i as f32 / SR;
                0.5 * (2.0 * std::f32::consts::PI * 220.0 * t).sin()
            })
            .collect()
    }

    fn levels(input: &[f32]) -> (f32, f32) {
        let mut p = TransmitterProcessor::new();
        p.prepare(SR, 256);
        let _ = run_stereo(&mut p, input, 256);
        (p.transient_level(), p.sustain_level())
    }

    #[test]
    fn registers_five_total() {
        let mut r = fs_plugin_api::Registry::new();
        assert_eq!(crate::register_all(&mut r), 5);
        assert!(r.find(PLUGIN_ID).is_some());
    }

    #[test]
    fn percussive_goes_transient() {
        // 1.85 s ends 50 ms after the last hit, so the meter is still fresh.
        let input = percussive((SR * 1.85) as usize);
        let (t, s) = levels(&input);
        assert!(t > s * 2.0, "transient {t} vs sustain {s}");
        assert!(t > 0.001, "transient meter too low: {t}");
    }

    #[test]
    fn sustained_goes_sustain() {
        let input = sustained((SR * 2.0) as usize);
        let (t, s) = levels(&input);
        assert!(s > t * 2.0, "sustain {s} vs transient {t}");
        assert!(s > 0.01);
    }

    #[test]
    fn inherent_levels_are_readable() {
        let mut proc = TransmitterProcessor::new();
        proc.prepare(SR, 256);
        assert_eq!(proc.transient_level(), 0.0);
        assert_eq!(proc.sustain_level(), 0.0);
        let input = sustained((SR * 0.5) as usize);
        let out = run_stereo(&mut proc, &input, 256);
        assert!(all_finite(&out));
        assert!(proc.sustain_level() > 0.0);
        assert!(proc.get_param(P_S_LEVEL) > 0.0);
    }

    #[test]
    fn finite_over_long_run() {
        let plugin = TransmitterPlugin::new();
        let mut p = plugin.create();
        p.prepare(SR, 512);
        let mut input = percussive(48_000);
        for (i, v) in input.iter_mut().enumerate() {
            let t = i as f32 / SR;
            *v += 0.3 * (2.0 * std::f32::consts::PI * 330.0 * t).sin();
        }
        let out = run_stereo(p.as_mut(), &input, 512);
        assert_eq!(out.len(), 48_000);
        assert!(all_finite(&out));
        assert!(rms(&out) > 0.01);
    }

    #[test]
    fn extremes_are_finite() {
        let plugin = TransmitterPlugin::new();
        let input = percussive(48_000);
        for &v in &[-100.0f32, 100.0] {
            let mut p = plugin.create();
            p.prepare(SR, 256);
            p.set_param(P_SPLIT, if v > 0.0 { 200.0 } else { 0.0 });
            p.set_param(P_T_GAIN, v * 0.24);
            p.set_param(P_T_FILTER, v);
            p.set_param(P_T_SAT, if v > 0.0 { 100.0 } else { 0.0 });
            p.set_param(P_T_PAN, v);
            p.set_param(P_S_GAIN, -v * 0.24);
            p.set_param(P_S_FILTER, -v);
            p.set_param(P_S_SAT, if v > 0.0 { 0.0 } else { 100.0 });
            p.set_param(P_S_PAN, -v);
            p.set_param(P_CROSSFEED, if v > 0.0 { 100.0 } else { 0.0 });
            p.set_param(P_MIX, 1.0);
            let out = run_stereo(p.as_mut(), &input, 256);
            assert!(all_finite(&out), "non-finite at {v}");
        }
    }
}
