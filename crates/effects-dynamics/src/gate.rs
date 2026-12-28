//! `studio.ferrous.gate` — noise gate with hold, hysteresis and side-chain
//! high-pass.
//!
//! The detector is a fast peak follower with a short release. A state machine
//! opens when the envelope crosses the threshold, keeps the gate open for
//! `hold` milliseconds after the signal falls back, and only closes once the
//! envelope drops below the threshold minus the hysteresis band. The hysteresis
//! plus the hold timer are what stop a steady tone sitting near the threshold
//! from chattering.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    SmoothedParam, PARAM_AUTOMATABLE, PARAM_LOG, PARAM_READONLY, PARAM_SMOOTH,
};

use crate::util::{
    db_to_lin, flush, lin_to_db, sane, stereo_peak, time_coeff, EnvFollower, OnePoleHp,
};

/// Stable parameter ids.
pub mod ids {
    /// Open threshold in dBFS.
    pub const THRESHOLD: u32 = 0;
    /// Attack time in milliseconds.
    pub const ATTACK: u32 = 1;
    /// Hold time in milliseconds.
    pub const HOLD: u32 = 2;
    /// Release time in milliseconds.
    pub const RELEASE: u32 = 3;
    /// Closed-state attenuation in dB.
    pub const RANGE: u32 = 4;
    /// Side-chain high-pass corner in Hz.
    pub const SC_HPF: u32 = 5;
    /// Hysteresis width in dB.
    pub const HYSTERESIS: u32 = 6;
    /// Read-only attenuation meter in dB.
    pub const ATTENUATION: u32 = 7;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.gate";

/// Builds the static descriptor.
fn info() -> PluginInfo {
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Gate"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("Dynamics"),
        description: String::from(
            "Noise gate with adjustable range, hold and hysteresis, plus a \
             side-chain high-pass so low rumble does not open the gate.",
        ),
        params: vec![
            ParamInfo {
                id: ids::THRESHOLD,
                name: String::from("Threshold"),
                unit: String::from("dB"),
                min: -60.0,
                max: 0.0,
                default: -40.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
            ParamInfo {
                id: ids::ATTACK,
                name: String::from("Attack"),
                unit: String::from("ms"),
                min: 0.05,
                max: 50.0,
                default: 0.5,
                flags: PARAM_AUTOMATABLE | PARAM_LOG,
                steps: 0,
            },
            ParamInfo {
                id: ids::HOLD,
                name: String::from("Hold"),
                unit: String::from("ms"),
                min: 0.0,
                max: 500.0,
                default: 50.0,
                flags: PARAM_AUTOMATABLE,
                steps: 0,
            },
            ParamInfo {
                id: ids::RELEASE,
                name: String::from("Release"),
                unit: String::from("ms"),
                min: 5.0,
                max: 2000.0,
                default: 100.0,
                flags: PARAM_AUTOMATABLE | PARAM_LOG,
                steps: 0,
            },
            ParamInfo {
                id: ids::RANGE,
                name: String::from("Range"),
                unit: String::from("dB"),
                min: 0.0,
                max: 80.0,
                default: 60.0,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            },
            ParamInfo {
                id: ids::SC_HPF,
                name: String::from("Sidechain HPF"),
                unit: String::from("Hz"),
                min: 20.0,
                max: 500.0,
                default: 80.0,
                flags: PARAM_AUTOMATABLE | PARAM_LOG,
                steps: 0,
            },
            ParamInfo {
                id: ids::HYSTERESIS,
                name: String::from("Hysteresis"),
                unit: String::from("dB"),
                min: 0.0,
                max: 24.0,
                default: 3.0,
                flags: PARAM_AUTOMATABLE,
                steps: 0,
            },
            ParamInfo {
                id: ids::ATTENUATION,
                name: String::from("Attenuation"),
                unit: String::from("dB"),
                min: 0.0,
                max: 80.0,
                default: 0.0,
                flags: PARAM_READONLY,
                steps: 0,
            },
        ],
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Registry-facing plugin handle.
pub struct GatePlugin {
    info: PluginInfo,
}

impl GatePlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for GatePlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for GatePlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(GateProcessor::new())
    }
}

/// Live gate instance.
pub struct GateProcessor {
    threshold_db: f32,
    attack_ms: f32,
    hold_ms: f32,
    release_ms: f32,
    range_db: f32,
    sc_hpf_hz: f32,
    hysteresis_db: f32,

    sample_rate: f32,
    sc_hp_l: OnePoleHp,
    sc_hp_r: OnePoleHp,
    env: EnvFollower,

    open: bool,
    hold_counter: usize,
    hold_samples: usize,

    gain: f32,
    attack_coeff: f32,
    release_coeff: f32,

    range_sm: SmoothedParam,
    attenuation_db: f32,
}

impl GateProcessor {
    /// Builds an instance with default parameters.
    pub fn new() -> Self {
        Self {
            threshold_db: -40.0,
            attack_ms: 0.5,
            hold_ms: 50.0,
            release_ms: 100.0,
            range_db: 60.0,
            sc_hpf_hz: 80.0,
            hysteresis_db: 3.0,
            sample_rate: 48_000.0,
            sc_hp_l: OnePoleHp::new(48_000.0, 80.0),
            sc_hp_r: OnePoleHp::new(48_000.0, 80.0),
            env: EnvFollower::new(0.1, 20.0, 48_000.0),
            open: false,
            hold_counter: 0,
            hold_samples: 2_400,
            gain: 0.0,
            attack_coeff: time_coeff(0.5, 48_000.0),
            release_coeff: time_coeff(100.0, 48_000.0),
            range_sm: SmoothedParam::new(db_to_lin(-60.0), 48_000.0, 15.0),
            attenuation_db: 60.0,
        }
    }

    /// Recomputes the hold length in samples.
    fn refresh_hold(&mut self) {
        let ms = sane(self.hold_ms, 0.0, 500.0);
        self.hold_samples = (ms * 0.001 * self.sample_rate).round() as usize;
    }
}

impl Default for GateProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for GateProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.sc_hp_l = OnePoleHp::new(self.sample_rate, self.sc_hpf_hz);
        self.sc_hp_r = OnePoleHp::new(self.sample_rate, self.sc_hpf_hz);
        self.env = EnvFollower::new(0.1, 20.0, self.sample_rate);
        self.attack_coeff = time_coeff(self.attack_ms, self.sample_rate);
        self.release_coeff = time_coeff(self.release_ms, self.sample_rate);
        self.refresh_hold();
        self.open = false;
        self.hold_counter = 0;
        self.gain = 0.0;
        self.range_sm = SmoothedParam::new(db_to_lin(-self.range_db), self.sample_rate, 15.0);
        self.attenuation_db = self.range_db;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 {
            return;
        }
        let open_thr = db_to_lin(self.threshold_db);
        let close_thr = db_to_lin(self.threshold_db - self.hysteresis_db);

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];

            let sl = self.sc_hp_l.tick(l);
            let sr = self.sc_hp_r.tick(r);
            let env = self.env.tick(stereo_peak(sl, sr));

            if env >= open_thr {
                self.open = true;
                self.hold_counter = self.hold_samples;
            } else if self.open {
                if self.hold_counter > 0 {
                    self.hold_counter -= 1;
                } else if env < close_thr {
                    self.open = false;
                }
            }

            let target = if self.open { 1.0 } else { self.range_sm.next() };
            if self.open {
                // Keep the range smoother tracking even while open so the
                // closing ramp starts from the right depth.
                self.range_sm.next();
            }
            let coeff = if target > self.gain {
                self.attack_coeff
            } else {
                self.release_coeff
            };
            self.gain += (target - self.gain) * coeff;
            if self.gain < 1e-9 {
                self.gain = 0.0;
            }

            buffer.left[i] = flush(l * self.gain);
            buffer.right[i] = flush(r * self.gain);
        }

        self.attenuation_db = if self.gain > 1e-9 {
            (-lin_to_db(self.gain)).max(0.0)
        } else {
            self.range_db
        };
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            ids::THRESHOLD => self.threshold_db = sane(value, -60.0, 0.0),
            ids::ATTACK => {
                self.attack_ms = sane(value, 0.05, 50.0);
                self.attack_coeff = time_coeff(self.attack_ms, self.sample_rate);
            }
            ids::HOLD => {
                self.hold_ms = sane(value, 0.0, 500.0);
                self.refresh_hold();
            }
            ids::RELEASE => {
                self.release_ms = sane(value, 5.0, 2000.0);
                self.release_coeff = time_coeff(self.release_ms, self.sample_rate);
            }
            ids::RANGE => {
                self.range_db = sane(value, 0.0, 80.0);
                self.range_sm.set_target(db_to_lin(-self.range_db));
            }
            ids::SC_HPF => {
                self.sc_hpf_hz = sane(value, 20.0, 500.0);
                self.sc_hp_l = OnePoleHp::new(self.sample_rate, self.sc_hpf_hz);
                self.sc_hp_r = OnePoleHp::new(self.sample_rate, self.sc_hpf_hz);
            }
            ids::HYSTERESIS => self.hysteresis_db = sane(value, 0.0, 24.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::THRESHOLD => self.threshold_db,
            ids::ATTACK => self.attack_ms,
            ids::HOLD => self.hold_ms,
            ids::RELEASE => self.release_ms,
            ids::RANGE => self.range_db,
            ids::SC_HPF => self.sc_hpf_hz,
            ids::HYSTERESIS => self.hysteresis_db,
            ids::ATTENUATION => self.attenuation_db,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.sc_hp_l.reset();
        self.sc_hp_r.reset();
        self.env.reset();
        self.open = false;
        self.hold_counter = 0;
        self.gain = 0.0;
        self.attenuation_db = self.range_db;
    }

    fn tail_seconds(&self) -> f32 {
        self.release_ms * 0.001
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{all_finite, ctx, rms, run_mono, sine, SR};
    use fs_plugin_api::{AudioBuffer, PARAM_LOG, PARAM_READONLY};

    fn make() -> Box<dyn Processor> {
        let mut p = GateProcessor::new();
        p.set_param(ids::THRESHOLD, -40.0);
        p.set_param(ids::RANGE, 60.0);
        p.prepare(SR, 256);
        Box::new(p)
    }

    #[test]
    fn param_table_is_complete() {
        let info = info();
        assert_eq!(info.params.len(), 8);
        assert_eq!(info.category, "Dynamics");
        for id in [ids::ATTACK, ids::RELEASE, ids::SC_HPF] {
            let p = info.param(id).unwrap();
            assert_ne!(p.flags & PARAM_LOG, 0, "{} must be log-scaled", p.name);
        }
        let meter = info.param(ids::ATTENUATION).unwrap();
        assert_ne!(meter.flags & PARAM_READONLY, 0, "meter must be read-only");
        let range = info.param(ids::RANGE).unwrap();
        assert_eq!(range.max, 80.0);
    }

    #[test]
    fn closed_on_silence() {
        let mut proc = make();
        let input = vec![0.0f32; 12_000];
        let out = run_mono(&mut proc, &input, 256);
        assert!(all_finite(&out));
        let peak = out.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert!(peak < 1e-6, "silence leaked through the gate: {peak}");
    }

    #[test]
    fn opens_on_a_transient() {
        let mut proc = make();
        let n = 12_000usize;
        let mut input = vec![0.0f32; n];
        let burst = sine(1_000.0, 0.5, 4_800);
        input[2_400..2_400 + 4_800].copy_from_slice(&burst);
        let out = run_mono(&mut proc, &input, 64);
        // Well into the burst the gate must be fully open.
        let window = &out[4_800..7_200];
        let r = rms(window);
        let expected = rms(&input[4_800..7_200]);
        assert!(
            r > expected * 0.8,
            "gate did not open: out {r} in {expected}"
        );
    }

    #[test]
    fn opens_fast() {
        let mut proc = make();
        proc.set_param(ids::ATTACK, 0.05);
        proc.prepare(SR, 256);
        let n = 4_800usize;
        let mut input = vec![0.0f32; n];
        let burst = sine(1_000.0, 0.5, 4_000);
        input[800..800 + 4_000].copy_from_slice(&burst);
        let out = run_mono(&mut proc, &input, 64);
        // Within 2 ms of the burst start the output should already be loud.
        let early = rms(&out[896..992]);
        let in_early = rms(&input[896..992]);
        assert!(
            early > in_early * 0.6,
            "gate opened too slowly: out {early} in {in_early}"
        );
    }

    #[test]
    fn does_not_chatter_on_a_steady_tone() {
        let mut proc = make();
        // Tone sitting right at the threshold — the classic chatter case.
        let input = sine(1_000.0, db_to_lin(-39.0), 96_000);
        let out = run_mono(&mut proc, &input, 256);
        let att = proc.get_param(ids::ATTENUATION);
        assert!(
            att < 3.0,
            "gate chattered on a steady tone, attenuation {att} dB"
        );
        let r = rms(&out[24_000..]);
        assert!(r > 0.0, "gate closed on a steady tone");
    }

    #[test]
    fn closes_after_the_signal_stops() {
        let mut proc = make();
        let n = 48_000usize;
        let mut input = vec![0.0f32; n];
        let burst = sine(1_000.0, 0.5, 9_600);
        input[0..9_600].copy_from_slice(&burst);
        let out = run_mono(&mut proc, &input, 256);
        // Long after the burst the gate must be closed again.
        let tail = &out[40_000..];
        let peak = tail.iter().fold(0.0f32, |a, v| a.max(v.abs()));
        assert!(peak < 1e-3, "gate never closed, tail peak {peak}");
    }

    #[test]
    fn no_nan_over_a_second() {
        let mut proc = make();
        let input = sine(300.0, 0.9, SR as usize);
        let out = run_mono(&mut proc, &input, 512);
        assert!(all_finite(&out), "non-finite sample in gate output");
    }

    #[test]
    fn all_params_at_extremes_are_finite() {
        let info = info();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = GateProcessor::new();
                p.set_param(param.id, v);
                p.prepare(SR, 256);
                let input = sine(440.0, 0.5, 2_048);
                let mut l = input.clone();
                let mut r = input.clone();
                let c = ctx(2_048);
                let buf = AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                };
                p.process(buf, &c);
                assert!(all_finite(&l), "param {} at {v} produced NaN", param.name);
                assert!(all_finite(&r));
            }
        }
    }
}
