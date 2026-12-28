//! Delay Bank: eight independent taps with per-tap filtering and panning.
//!
//! One shared delay line per channel feeds eight taps. Each tap owns a time
//! (milliseconds or a musical ratio of the tempo-synced division), a level, a
//! pan position, a filter shape and a cutoff. The taps are summed into the wet
//! bus and their mean is fed back through a bank-level filter, so the feedback
//! colour is independent of the individual tap colours.
//!
//! The feedback path is soft-clipped and the coefficient is capped at `0.95`, so
//! even a maximal setting decays instead of running away.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::common::{ms_to_samples, pan_gains, sanitize, Biquad, DelayLine, FilterKind, Smooth};

/// Number of independent taps.
pub const TAPS: usize = 8;

/// Longest tap time in milliseconds.
pub const MAX_TAP_MS: f32 = 2_000.0;

/// Highest legal feedback coefficient.
pub const MAX_FEEDBACK: f32 = 0.95;

/// Parameter id of the global feedback control.
pub const P_FEEDBACK: u32 = 40;
/// Parameter id of the dry/wet mix.
pub const P_MIX: u32 = 41;
/// Parameter id of the bank-level filter shape.
pub const P_BANK_TYPE: u32 = 42;
/// Parameter id of the bank-level filter cutoff.
pub const P_BANK_CUTOFF: u32 = 43;
/// Parameter id of the tempo-sync switch.
pub const P_SYNC: u32 = 44;
/// Parameter id of the tempo-sync division.
pub const P_DIVISION: u32 = 45;

/// Number of parameters the plugin exposes.
pub const PARAM_COUNT: usize = 46;

/// Default tap times, spread over the first 1.2 seconds.
const DEFAULT_MS: [f32; TAPS] = [90.0, 180.0, 270.0, 360.0, 500.0, 660.0, 900.0, 1_200.0];

/// Default tap pans, alternating across the field.
const DEFAULT_PAN: [f32; TAPS] = [-0.75, 0.75, -0.45, 0.45, -0.18, 0.18, -0.9, 0.9];

/// Sync divisions expressed in beats (a quarter note is one beat).
const DIVISION_BEATS: [f32; 9] = [4.0, 2.0, 1.0, 0.5, 0.25, 1.0 / 3.0, 1.0 / 6.0, 1.5, 0.75];

/// Metadata and factory for [`DelayBankProcessor`].
pub struct DelayBank {
    info: PluginInfo,
}

impl Default for DelayBank {
    fn default() -> Self {
        Self::new()
    }
}

impl DelayBank {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        let mut params: Vec<ParamInfo> = Vec::with_capacity(PARAM_COUNT);
        for i in 0..TAPS {
            let base = (i as u32) * 5;
            params.push(ParamInfo {
                id: base,
                name: format!("Tap {} Time", i + 1),
                unit: String::from("ms"),
                min: 1.0,
                max: MAX_TAP_MS,
                default: DEFAULT_MS[i],
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 1,
                name: format!("Tap {} Level", i + 1),
                unit: String::from("%"),
                min: 0.0,
                max: 1.0,
                default: if i < 4 { 0.7 } else { 0.5 },
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 2,
                name: format!("Tap {} Pan", i + 1),
                unit: String::new(),
                min: -1.0,
                max: 1.0,
                default: DEFAULT_PAN[i],
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 3,
                name: format!("Tap {} Filter", i + 1),
                unit: String::new(),
                min: 0.0,
                max: (FilterKind::COUNT - 1) as f32,
                default: 0.0,
                flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
                steps: FilterKind::COUNT,
            });
            params.push(ParamInfo {
                id: base + 4,
                name: format!("Tap {} Cutoff", i + 1),
                unit: String::from("Hz"),
                min: 20.0,
                max: 18_000.0,
                default: [
                    4_500.0, 3_200.0, 5_500.0, 2_400.0, 6_000.0, 1_800.0, 7_000.0, 1_200.0,
                ][i],
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                steps: 0,
            });
        }
        params.push(ParamInfo {
            id: P_FEEDBACK,
            name: String::from("Feedback"),
            unit: String::from("%"),
            min: 0.0,
            max: MAX_FEEDBACK,
            default: 0.35,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });
        params.push(ParamInfo {
            id: P_MIX,
            name: String::from("Mix"),
            unit: String::from("%"),
            min: 0.0,
            max: 1.0,
            default: 0.35,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });
        params.push(ParamInfo {
            id: P_BANK_TYPE,
            name: String::from("Bank Filter"),
            unit: String::new(),
            min: 0.0,
            max: (FilterKind::COUNT - 1) as f32,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: FilterKind::COUNT,
        });
        params.push(ParamInfo {
            id: P_BANK_CUTOFF,
            name: String::from("Bank Cutoff"),
            unit: String::from("Hz"),
            min: 20.0,
            max: 18_000.0,
            default: 6_000.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        params.push(ParamInfo {
            id: P_SYNC,
            name: String::from("Tempo Sync"),
            unit: String::new(),
            min: 0.0,
            max: 1.0,
            default: 0.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: 2,
        });
        params.push(ParamInfo {
            id: P_DIVISION,
            name: String::from("Sync Division"),
            unit: String::new(),
            min: 0.0,
            max: (DIVISION_BEATS.len() - 1) as f32,
            default: 2.0,
            flags: PARAM_AUTOMATABLE | PARAM_STEPPED,
            steps: DIVISION_BEATS.len() as u32,
        });

        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.delay_bank"),
                name: String::from("Delay Bank"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Delay"),
                description: String::from(
                    "Eight independent delay taps, each with its own time, level, pan and \
                     filter, plus a filtered global feedback loop.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// The parameter id of tap `tap`'s time control.
    pub fn tap_time_id(tap: usize) -> u32 {
        (tap.min(TAPS - 1) as u32) * 5
    }
}

impl Plugin for DelayBank {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(DelayBankProcessor::new())
    }
}

/// Live delay-bank instance.
pub struct DelayBankProcessor {
    sample_rate: f32,
    lines: [DelayLine; 2],
    tap_time: [f32; TAPS],
    tap_level: [f32; TAPS],
    tap_pan: [f32; TAPS],
    tap_type: [u32; TAPS],
    tap_cutoff: [f32; TAPS],
    tap_filter: [[Biquad; TAPS]; 2],
    feedback: f32,
    mix: f32,
    mix_smooth: Smooth,
    bank_type: u32,
    bank_cutoff: f32,
    bank_filter: [Biquad; 2],
    sync: bool,
    division: u32,
    bpm: f32,
    last_fb: [f32; 2],
}

impl Default for DelayBankProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl DelayBankProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        let mut tap_filter = [[Biquad::new(); TAPS]; 2];
        for ch in 0..2 {
            for t in 0..TAPS {
                tap_filter[ch][t].set(
                    FilterKind::from_index(0),
                    48_000.0,
                    [
                        4_500.0, 3_200.0, 5_500.0, 2_400.0, 6_000.0, 1_800.0, 7_000.0, 1_200.0,
                    ][t],
                    0.707,
                    0.0,
                );
            }
        }
        Self {
            sample_rate: 48_000.0,
            lines: [DelayLine::new(), DelayLine::new()],
            tap_time: DEFAULT_MS,
            tap_level: [0.7, 0.7, 0.7, 0.7, 0.5, 0.5, 0.5, 0.5],
            tap_pan: DEFAULT_PAN,
            tap_type: [0; TAPS],
            tap_cutoff: [
                4_500.0, 3_200.0, 5_500.0, 2_400.0, 6_000.0, 1_800.0, 7_000.0, 1_200.0,
            ],
            tap_filter,
            feedback: 0.35,
            mix: 0.35,
            mix_smooth: Smooth::new(0.35, 48_000.0, 20.0),
            bank_type: 0,
            bank_cutoff: 6_000.0,
            bank_filter: [Biquad::new(), Biquad::new()],
            sync: false,
            division: 2,
            bpm: 120.0,
            last_fb: [0.0; 2],
        }
    }

    /// Number of frames the delay memory holds, for diagnostics.
    pub fn capacity(&self) -> usize {
        self.lines[0].capacity()
    }

    /// Recomputes one tap filter on both channels.
    fn refresh_tap_filter(&mut self, tap: usize) {
        let kind = FilterKind::from_index(self.tap_type[tap]);
        let sr = self.sample_rate;
        let cutoff = self.tap_cutoff[tap];
        for ch in 0..2 {
            self.tap_filter[ch][tap].set(kind, sr, cutoff, 0.707, 0.0);
        }
    }

    /// Recomputes the bank filter on both channels.
    fn refresh_bank_filter(&mut self) {
        let kind = FilterKind::from_index(self.bank_type);
        let sr = self.sample_rate;
        let cutoff = self.bank_cutoff;
        for ch in 0..2 {
            self.bank_filter[ch].set(kind, sr, cutoff, 0.707, 0.0);
        }
    }

    /// Delay time in milliseconds for `tap`, honouring tempo sync.
    fn tap_delay_ms(&self, tap: usize) -> f32 {
        if !self.sync {
            return self.tap_time[tap].clamp(1.0, MAX_TAP_MS);
        }
        let bpm = if self.bpm.is_finite() && self.bpm > 1.0 {
            self.bpm
        } else {
            120.0
        };
        let beats = DIVISION_BEATS[(self.division as usize) % DIVISION_BEATS.len()];
        let base_ms = beats * 60_000.0 / bpm;
        // The tap time knob selects a musical ratio around a 500 ms reference.
        let ratio = (self.tap_time[tap] / 500.0).clamp(0.125, 4.0);
        (base_ms * ratio).clamp(1.0, MAX_TAP_MS)
    }
}

impl Processor for DelayBankProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = crate::common::safe_sr(sample_rate);
        let capacity = ms_to_samples(MAX_TAP_MS, self.sample_rate) as usize + 16;
        for line in self.lines.iter_mut() {
            line.prepare(capacity);
        }
        for t in 0..TAPS {
            self.refresh_tap_filter(t);
        }
        self.refresh_bank_filter();
        for ch in 0..2 {
            self.bank_filter[ch].reset();
        }
        self.last_fb = [0.0; 2];
        self.mix_smooth = Smooth::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 || !self.lines[0].is_ready() {
            return;
        }
        self.bpm = ctx.bpm;
        let fb = self.feedback.clamp(0.0, MAX_FEEDBACK);
        let target_mix = self.mix.clamp(0.0, 1.0);

        let mut delays = [0.0f32; TAPS];
        let mut pans = [(0.0f32, 0.0f32); TAPS];
        for t in 0..TAPS {
            delays[t] = ms_to_samples(self.tap_delay_ms(t), self.sample_rate);
            pans[t] = pan_gains(self.tap_pan[t]);
        }
        // The feedback bus carries the *mean* of the taps so the loop gain
        // can never exceed the feedback coefficient, however many taps are up.
        let norm = 1.0 / TAPS as f32;

        for i in 0..frames {
            let dry = [buffer.left[i], buffer.right[i]];
            let mut wet = [0.0f32; 2];

            for ch in 0..2 {
                let fed = dry[ch] + self.last_fb[ch] * fb;
                self.lines[ch].push(sanitize(fed));
                let mut sum = 0.0f32;
                for t in 0..TAPS {
                    let mut s = self.lines[ch].read(delays[t]);
                    s = self.tap_filter[ch][t].process(s);
                    s *= self.tap_level[t];
                    sum += s;
                    let (pl, pr) = pans[t];
                    if ch == 0 {
                        wet[0] += s * pl;
                    } else {
                        wet[1] += s * pr;
                    }
                }
                self.last_fb[ch] = sanitize(self.bank_filter[ch].process(sum * norm));
            }

            let m = self.mix_smooth.process(target_mix).clamp(0.0, 1.0);
            buffer.left[i] = sanitize(dry[0] * (1.0 - m) + wet[0] * m);
            buffer.right[i] = sanitize(dry[1] * (1.0 - m) + wet[1] * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id < (TAPS as u32) * 5 {
            let tap = (id / 5) as usize;
            match id % 5 {
                0 => self.tap_time[tap] = value.clamp(1.0, MAX_TAP_MS),
                1 => self.tap_level[tap] = value.clamp(0.0, 1.0),
                2 => self.tap_pan[tap] = value.clamp(-1.0, 1.0),
                3 => {
                    self.tap_type[tap] = value.round().max(0.0) as u32;
                    self.refresh_tap_filter(tap);
                }
                _ => {
                    self.tap_cutoff[tap] = value.clamp(20.0, 18_000.0);
                    self.refresh_tap_filter(tap);
                }
            }
            return;
        }
        match id {
            P_FEEDBACK => self.feedback = value.clamp(0.0, MAX_FEEDBACK),
            P_MIX => self.mix = value.clamp(0.0, 1.0),
            P_BANK_TYPE => {
                self.bank_type = value.round().max(0.0) as u32;
                self.refresh_bank_filter();
            }
            P_BANK_CUTOFF => {
                self.bank_cutoff = value.clamp(20.0, 18_000.0);
                self.refresh_bank_filter();
            }
            P_SYNC => self.sync = value >= 0.5,
            P_DIVISION => self.division = value.round().max(0.0) as u32,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if id < (TAPS as u32) * 5 {
            let tap = (id / 5) as usize;
            return match id % 5 {
                0 => self.tap_time[tap],
                1 => self.tap_level[tap],
                2 => self.tap_pan[tap],
                3 => self.tap_type[tap] as f32,
                _ => self.tap_cutoff[tap],
            };
        }
        match id {
            P_FEEDBACK => self.feedback,
            P_MIX => self.mix,
            P_BANK_TYPE => self.bank_type as f32,
            P_BANK_CUTOFF => self.bank_cutoff,
            P_SYNC => {
                if self.sync {
                    1.0
                } else {
                    0.0
                }
            }
            P_DIVISION => self.division as f32,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for line in self.lines.iter_mut() {
            line.clear();
        }
        for ch in 0..2 {
            for t in 0..TAPS {
                self.tap_filter[ch][t].reset();
            }
            self.bank_filter[ch].reset();
        }
        self.last_fb = [0.0; 2];
    }

    fn latency_samples(&self) -> usize {
        0
    }

    fn tail_seconds(&self) -> f32 {
        let longest = (0..TAPS).fold(0.0f32, |a, t| a.max(self.tap_delay_ms(t)));
        let fb = self.feedback.clamp(0.0, MAX_FEEDBACK);
        // Geometric tail length of a loop with gain `fb` running at the longest
        // tap time; bounded so the host never waits forever.
        let repeats = if fb > 1e-4 {
            (0.001f32.ln() / fb.ln()).max(1.0)
        } else {
            1.0
        };
        ((longest * 0.001) * repeats.min(32.0)).clamp(0.05, 120.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::{impulse, peak_in, run_blocks, sine, SR};

    fn prepared() -> DelayBankProcessor {
        let mut p = DelayBankProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = DelayBank::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.delay_bank");
        assert_eq!(info.category, "Delay");
        assert_eq!(info.params.len(), PARAM_COUNT);
        assert_eq!(info.version_string(), "1.0.0");
        let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), PARAM_COUNT);
        // Times are logarithmic, filter shapes are stepped.
        assert!(info.param(0).unwrap().flags & PARAM_LOG != 0);
        let shape = info.param(3).unwrap();
        assert!(shape.flags & PARAM_STEPPED != 0);
        assert_eq!(shape.steps, FilterKind::COUNT);
        assert!(info.param(P_SYNC).unwrap().flags & PARAM_STEPPED != 0);
    }

    #[test]
    fn single_tap_lands_on_its_time() {
        let mut p = prepared();
        for t in 0..TAPS {
            p.set_param(DelayBank::tap_time_id(t), 500.0);
            p.set_param(DelayBank::tap_time_id(t) + 1, 0.0);
        }
        // Only tap 0 active, 10 ms, no filtering, centred.
        p.set_param(0, 10.0);
        p.set_param(1, 1.0);
        p.set_param(2, 0.0);
        p.set_param(3, 0.0);
        p.set_param(4, 18_000.0);
        p.set_param(P_FEEDBACK, 0.0);
        p.set_param(P_MIX, 1.0);
        p.set_param(P_BANK_TYPE, 1.0);

        let mut l = impulse(4_000);
        l[0] = 1.0;
        let r = l.clone();
        let (out, _) = run_blocks(&mut p, &l, &r, 256);
        let expected = (10.0 * 0.001 * SR) as usize;
        let idx = peak_in(&out, expected - 20, expected + 20);
        assert!(
            (idx as i64 - expected as i64).abs() <= 2,
            "peak {idx}, expected {expected}"
        );
    }

    #[test]
    fn maximum_feedback_stays_finite_for_ten_seconds() {
        let mut p = prepared();
        p.set_param(P_FEEDBACK, MAX_FEEDBACK);
        p.set_param(P_MIX, 1.0);
        for t in 0..TAPS {
            p.set_param(DelayBank::tap_time_id(t) + 1, 1.0);
        }
        let frames = (SR * 10.0) as usize;
        let input = sine(SR, 110.0, frames);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak.is_finite(), "peak {peak}");
        assert!(peak < 32.0, "runaway peak {peak}");
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        p.set_param(P_FEEDBACK, 0.9);
        let input = sine(SR, 440.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 512);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "{a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = DelayBank::new().info().clone();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = prepared();
                p.set_param(param.id, v);
                let input = sine(SR, 300.0, 6_000);
                let (l, r) = run_blocks(&mut p, &input, &input, 128);
                for (a, b) in l.iter().zip(r.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "param {} = {v}", param.id);
                }
            }
        }
    }

    #[test]
    fn tempo_sync_produces_musical_times() {
        let mut p = prepared();
        p.set_param(P_SYNC, 1.0);
        p.set_param(P_DIVISION, 2.0); // 1/4 note
        p.set_param(0, 500.0); // ratio 1.0
        assert!(
            (p.tap_delay_ms(0) - 500.0).abs() < 1.0,
            "{}",
            p.tap_delay_ms(0)
        );
        p.bpm = 60.0;
        assert!(
            (p.tap_delay_ms(0) - 1_000.0).abs() < 1.0,
            "{}",
            p.tap_delay_ms(0)
        );
    }

    #[test]
    fn tail_is_positive_and_grows_with_feedback() {
        let mut p = prepared();
        p.set_param(P_FEEDBACK, 0.0);
        let dry_tail = p.tail_seconds();
        p.set_param(P_FEEDBACK, MAX_FEEDBACK);
        let wet_tail = p.tail_seconds();
        assert!(dry_tail > 0.0 && wet_tail > 0.0);
        assert!(wet_tail > dry_tail, "{wet_tail} vs {dry_tail}");
    }

    #[test]
    fn reset_clears_the_tail() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        let input = sine(SR, 220.0, 3_000);
        let _ = run_blocks(&mut p, &input, &input, 128);
        p.reset();
        let silence = vec![0.0f32; 2_000];
        let (l, r) = run_blocks(&mut p, &silence, &silence, 128);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-6, "peak {peak}");
    }

    #[test]
    fn get_param_round_trips() {
        let mut p = prepared();
        p.set_param(P_FEEDBACK, 0.6);
        assert!((p.get_param(P_FEEDBACK) - 0.6).abs() < 1e-6);
        p.set_param(8, 2_500.0);
        assert!((p.get_param(8) - 2_500.0).abs() < 1e-6);
        assert_eq!(p.get_param(9_999), 0.0);
    }
}
