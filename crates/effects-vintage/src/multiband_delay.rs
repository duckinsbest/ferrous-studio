//! Multiband Delay: three LR4 bands, each with its own delay, feedback, level and pan.
//!
//! The input is split by a pair of Linkwitz-Riley 4th-order crossovers into low,
//! mid and high bands. Because LR4 legs sum to an allpass, the three bands add
//! back to the input with no phase hole at the crossover points — only the
//! independent delay times move energy in time.
//!
//! Feedback is taken post-filter and pre-level so the colour of the repeat stays
//! constant as the band level is ridden.
//!
//! The crossover legs have their own group delay, so `prepare` (and any change
//! of crossover frequency) measures each band's impulse peak and trims that many
//! samples off the line: the dialled time is where the event actually lands.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_BIPOLAR, PARAM_LOG, PARAM_SMOOTH,
};

use crate::common::{
    ms_to_samples, pan_gains, safe_sr, sanitize, soft_clip, DelayLine, Lr4, Smooth,
};

/// Number of bands.
pub const BANDS: usize = 3;

/// Longest band delay in milliseconds.
pub const MAX_BAND_MS: f32 = 2_000.0;

/// Highest legal feedback coefficient.
pub const MAX_FEEDBACK: f32 = 0.95;

/// Parameter id of the low/mid crossover.
pub const P_XOVER_LOW: u32 = 12;
/// Parameter id of the mid/high crossover.
pub const P_XOVER_HIGH: u32 = 13;
/// Parameter id of the dry/wet mix.
pub const P_MIX: u32 = 14;

/// Number of parameters the plugin exposes.
pub const PARAM_COUNT: usize = 15;

/// Default band delay times in milliseconds.
const DEFAULT_MS: [f32; BANDS] = [40.0, 90.0, 180.0];

/// Default band feedback.
const DEFAULT_FB: [f32; BANDS] = [0.3, 0.25, 0.2];

/// Default band pans.
const DEFAULT_PAN: [f32; BANDS] = [0.0, -0.35, 0.35];

/// Metadata and factory for [`MultibandDelayProcessor`].
pub struct MultibandDelay {
    info: PluginInfo,
}

impl Default for MultibandDelay {
    fn default() -> Self {
        Self::new()
    }
}

impl MultibandDelay {
    /// Builds the descriptor with the full parameter table.
    pub fn new() -> Self {
        let mut params: Vec<ParamInfo> = Vec::with_capacity(PARAM_COUNT);
        let labels = ["Low", "Mid", "High"];
        for b in 0..BANDS {
            let base = (b as u32) * 4;
            params.push(ParamInfo {
                id: base,
                name: format!("{} Time", labels[b]),
                unit: String::from("ms"),
                min: 1.0,
                max: MAX_BAND_MS,
                default: DEFAULT_MS[b],
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 1,
                name: format!("{} Feedback", labels[b]),
                unit: String::from("%"),
                min: 0.0,
                max: MAX_FEEDBACK,
                default: DEFAULT_FB[b],
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 2,
                name: format!("{} Level", labels[b]),
                unit: String::from("%"),
                min: 0.0,
                max: 1.0,
                default: 0.8,
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
                steps: 0,
            });
            params.push(ParamInfo {
                id: base + 3,
                name: format!("{} Pan", labels[b]),
                unit: String::new(),
                min: -1.0,
                max: 1.0,
                default: DEFAULT_PAN[b],
                flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_BIPOLAR,
                steps: 0,
            });
        }
        params.push(ParamInfo {
            id: P_XOVER_LOW,
            name: String::from("Crossover Low"),
            unit: String::from("Hz"),
            min: 100.0,
            max: 12_000.0,
            default: 400.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        params.push(ParamInfo {
            id: P_XOVER_HIGH,
            name: String::from("Crossover High"),
            unit: String::from("Hz"),
            min: 500.0,
            max: 16_000.0,
            default: 3_000.0,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
            steps: 0,
        });
        params.push(ParamInfo {
            id: P_MIX,
            name: String::from("Mix"),
            unit: String::from("%"),
            min: 0.0,
            max: 1.0,
            default: 0.5,
            flags: PARAM_AUTOMATABLE | PARAM_SMOOTH,
            steps: 0,
        });

        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.multiband_delay"),
                name: String::from("Multiband Delay"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Delay"),
                description: String::from(
                    "Three-way Linkwitz-Riley split feeding independent delay lines, \
                     each with its own time, feedback, level and pan.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }

    /// The parameter id of band `band`'s time control.
    pub fn band_time_id(band: usize) -> u32 {
        (band.min(BANDS - 1) as u32) * 4
    }
}

impl Plugin for MultibandDelay {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(MultibandDelayProcessor::new())
    }
}

/// Live multiband-delay instance.
pub struct MultibandDelayProcessor {
    sample_rate: f32,
    lines: [[DelayLine; BANDS]; 2],
    band_time: [f32; BANDS],
    band_feedback: [f32; BANDS],
    band_level: [f32; BANDS],
    band_pan: [f32; BANDS],
    low_split: [Lr4; 2],
    mid_high: [Lr4; 2],
    mid_low: [Lr4; 2],
    high_split: [Lr4; 2],
    xover_low: f32,
    xover_high: f32,
    mix: f32,
    mix_smooth: Smooth,
    last_fb: [[f32; BANDS]; 2],
    band_comp: [f32; BANDS],
}

impl Default for MultibandDelayProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl MultibandDelayProcessor {
    /// Creates an instance with factory defaults.
    pub fn new() -> Self {
        Self {
            sample_rate: 48_000.0,
            lines: std::array::from_fn(|_| std::array::from_fn(|_| DelayLine::new())),
            band_time: DEFAULT_MS,
            band_feedback: DEFAULT_FB,
            band_level: [0.8; BANDS],
            band_pan: DEFAULT_PAN,
            low_split: [Lr4::new(); 2],
            mid_high: [Lr4::new(); 2],
            mid_low: [Lr4::new(); 2],
            high_split: [Lr4::new(); 2],
            xover_low: 400.0,
            xover_high: 3_000.0,
            mix: 0.5,
            mix_smooth: Smooth::new(0.5, 48_000.0, 20.0),
            last_fb: [[0.0; BANDS]; 2],
            band_comp: [0.0; BANDS],
        }
    }

    /// Recomputes every crossover leg for the current sample rate and corners.
    fn refresh_crossovers(&mut self) {
        let sr = self.sample_rate;
        let low = self.xover_low.clamp(100.0, sr * 0.45);
        let high = self.xover_high.clamp(low * 1.05, sr * 0.45);
        for ch in 0..2 {
            self.low_split[ch].lowpass(sr, low);
            self.mid_high[ch].highpass(sr, low);
            self.mid_low[ch].lowpass(sr, high);
            self.high_split[ch].highpass(sr, high);
        }
    }

    /// Measures how many samples late each crossover band's own impulse peak
    /// lands, so the delay knob can be referenced to the audible event rather
    /// than to the raw line length.
    ///
    /// The split is run on a unit impulse for 128 frames and the filters are
    /// left clean afterwards. No allocation, so it is safe to call from
    /// `set_param` when a crossover moves.
    fn recompute_band_comp(&mut self) {
        for ch in 0..2 {
            self.low_split[ch].reset();
            self.mid_high[ch].reset();
            self.mid_low[ch].reset();
            self.high_split[ch].reset();
        }
        let mut best = [0.0f32; BANDS];
        let mut peaks = [0.0f32; BANDS];
        for i in 0..128usize {
            let x = if i == 0 { 1.0 } else { 0.0 };
            let bands = self.split(0, x);
            for b in 0..BANDS {
                let a = bands[b].abs();
                if a > best[b] {
                    best[b] = a;
                    peaks[b] = i as f32;
                }
            }
        }
        for ch in 0..2 {
            self.low_split[ch].reset();
            self.mid_high[ch].reset();
            self.mid_low[ch].reset();
            self.high_split[ch].reset();
        }
        self.band_comp = peaks;
    }

    /// Splits one sample into the three band signals.
    #[inline]
    fn split(&mut self, ch: usize, x: f32) -> [f32; BANDS] {
        let low = self.low_split[ch].process(x);
        let mid_hp = self.mid_high[ch].process(x);
        let mid = self.mid_low[ch].process(mid_hp);
        let high = self.high_split[ch].process(x);
        [low, mid, high]
    }
}

impl Processor for MultibandDelayProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = safe_sr(sample_rate);
        let capacity = ms_to_samples(MAX_BAND_MS, self.sample_rate) as usize + 16;
        for ch in 0..2 {
            for b in 0..BANDS {
                self.lines[ch][b].prepare(capacity);
            }
        }
        self.refresh_crossovers();
        self.recompute_band_comp();
        self.last_fb = [[0.0; BANDS]; 2];
        self.mix_smooth = Smooth::new(self.mix, self.sample_rate, 20.0);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if frames == 0 || !self.lines[0][0].is_ready() {
            return;
        }
        let mut delays = [0.0f32; BANDS];
        let mut gains = [(0.0f32, 0.0f32); BANDS];
        for b in 0..BANDS {
            delays[b] =
                (ms_to_samples(self.band_time[b].clamp(1.0, MAX_BAND_MS), self.sample_rate)
                    - self.band_comp[b])
                    .max(1.0);
            gains[b] = pan_gains(self.band_pan[b]);
        }
        let fb = [
            self.band_feedback[0].clamp(0.0, MAX_FEEDBACK),
            self.band_feedback[1].clamp(0.0, MAX_FEEDBACK),
            self.band_feedback[2].clamp(0.0, MAX_FEEDBACK),
        ];
        let target_mix = self.mix.clamp(0.0, 1.0);

        for i in 0..frames {
            let dry = [buffer.left[i], buffer.right[i]];
            let mut wet = [0.0f32; 2];

            for ch in 0..2 {
                let bands = self.split(ch, dry[ch]);
                for b in 0..BANDS {
                    let fed = bands[b] + self.last_fb[ch][b] * fb[b];
                    self.lines[ch][b].push(sanitize(fed));
                    // Soft saturation in the loop keeps a maximal feedback
                    // setting bounded without changing small-signal behaviour.
                    let y = soft_clip(self.lines[ch][b].read(delays[b]));
                    self.last_fb[ch][b] = sanitize(y);
                    let s = y * self.band_level[b];
                    let (pl, pr) = gains[b];
                    if ch == 0 {
                        wet[0] += s * pl;
                    } else {
                        wet[1] += s * pr;
                    }
                }
            }

            let m = self.mix_smooth.process(target_mix).clamp(0.0, 1.0);
            buffer.left[i] = sanitize(dry[0] * (1.0 - m) + wet[0] * m);
            buffer.right[i] = sanitize(dry[1] * (1.0 - m) + wet[1] * m);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        if id < (BANDS as u32) * 4 {
            let band = (id / 4) as usize;
            match id % 4 {
                0 => self.band_time[band] = value.clamp(1.0, MAX_BAND_MS),
                1 => self.band_feedback[band] = value.clamp(0.0, MAX_FEEDBACK),
                2 => self.band_level[band] = value.clamp(0.0, 1.0),
                _ => self.band_pan[band] = value.clamp(-1.0, 1.0),
            }
            return;
        }
        match id {
            P_XOVER_LOW => {
                self.xover_low = value.clamp(100.0, 12_000.0);
                self.refresh_crossovers();
                self.recompute_band_comp();
            }
            P_XOVER_HIGH => {
                self.xover_high = value.clamp(500.0, 16_000.0);
                self.refresh_crossovers();
                self.recompute_band_comp();
            }
            P_MIX => self.mix = value.clamp(0.0, 1.0),
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        if id < (BANDS as u32) * 4 {
            let band = (id / 4) as usize;
            return match id % 4 {
                0 => self.band_time[band],
                1 => self.band_feedback[band],
                2 => self.band_level[band],
                _ => self.band_pan[band],
            };
        }
        match id {
            P_XOVER_LOW => self.xover_low,
            P_XOVER_HIGH => self.xover_high,
            P_MIX => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for ch in 0..2 {
            for b in 0..BANDS {
                self.lines[ch][b].clear();
            }
            self.low_split[ch].reset();
            self.mid_high[ch].reset();
            self.mid_low[ch].reset();
            self.high_split[ch].reset();
        }
        self.last_fb = [[0.0; BANDS]; 2];
    }

    fn latency_samples(&self) -> usize {
        0
    }

    fn tail_seconds(&self) -> f32 {
        let longest = (0..BANDS).fold(0.0f32, |a, b| a.max(self.band_time[b]));
        let fb = (0..BANDS).fold(0.0f32, |a, b| a.max(self.band_feedback[b]));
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

    fn prepared() -> MultibandDelayProcessor {
        let mut p = MultibandDelayProcessor::new();
        p.prepare(SR, 512);
        p
    }

    #[test]
    fn descriptor_is_complete() {
        let info = MultibandDelay::new().info().clone();
        assert_eq!(info.id, "studio.ferrous.multiband_delay");
        assert_eq!(info.category, "Delay");
        assert_eq!(info.params.len(), PARAM_COUNT);
        assert!(info.param(0).unwrap().flags & PARAM_LOG != 0);
        assert!(info.param(P_XOVER_LOW).unwrap().flags & PARAM_LOG != 0);
        let mut ids: Vec<u32> = info.params.iter().map(|p| p.id).collect();
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(ids.len(), PARAM_COUNT);
    }

    #[test]
    fn impulse_produces_three_events_at_expected_offsets() {
        let mut p = prepared();
        // Wide, high crossovers keep every band's impulse peak close to its
        // nominal delay, so the three events can be timed directly.
        p.set_param(P_XOVER_LOW, 10_000.0);
        p.set_param(P_XOVER_HIGH, 15_000.0);
        p.set_param(P_MIX, 1.0);
        for b in 0..BANDS {
            p.set_param(b as u32 * 4 + 1, 0.0); // feedback off
            p.set_param(b as u32 * 4 + 2, 1.0); // full level
            p.set_param(b as u32 * 4 + 3, 0.0); // centred
        }
        p.set_param(0, 10.0);
        p.set_param(4, 30.0);
        p.set_param(8, 60.0);

        let mut l = impulse(6_000);
        l[0] = 1.0;
        let r = l.clone();
        let (out, _) = run_blocks(&mut p, &l, &r, 512);

        for (band, ms) in [(0usize, 10.0f32), (1, 30.0), (2, 60.0)] {
            let expected = (ms * 0.001 * SR) as usize;
            let idx = peak_in(&out, expected - 120, expected + 120);
            let err = (idx as i64 - expected as i64).abs();
            assert!(
                err <= 3,
                "band {band}: peak {idx}, expected {expected}, err {err}"
            );
        }
    }

    #[test]
    fn maximum_feedback_stays_finite_for_ten_seconds() {
        let mut p = prepared();
        for b in 0..BANDS {
            p.set_param(b as u32 * 4 + 1, MAX_FEEDBACK);
        }
        p.set_param(P_MIX, 1.0);
        let frames = (SR * 10.0) as usize;
        let input = sine(SR, 220.0, frames);
        let (l, r) = run_blocks(&mut p, &input, &input, 256);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak.is_finite() && peak < 32.0, "peak {peak}");
    }

    #[test]
    fn no_nan_over_48000_samples() {
        let mut p = prepared();
        let input = sine(SR, 700.0, 48_000);
        let (l, r) = run_blocks(&mut p, &input, &input, 512);
        for (a, b) in l.iter().zip(r.iter()) {
            assert!(a.is_finite() && b.is_finite(), "{a} {b}");
        }
    }

    #[test]
    fn all_params_min_and_max_are_safe() {
        let info = MultibandDelay::new().info().clone();
        for param in &info.params {
            for v in [param.min, param.max] {
                let mut p = prepared();
                p.set_param(param.id, v);
                let input = sine(SR, 350.0, 6_000);
                let (l, r) = run_blocks(&mut p, &input, &input, 128);
                for (a, b) in l.iter().zip(r.iter()) {
                    assert!(a.is_finite() && b.is_finite(), "param {} = {v}", param.id);
                }
            }
        }
    }

    #[test]
    fn bands_split_energy_by_frequency() {
        let mut p = prepared();
        p.set_param(P_XOVER_LOW, 500.0);
        p.set_param(P_XOVER_HIGH, 4_000.0);
        p.set_param(P_MIX, 1.0);
        for b in 0..BANDS {
            p.set_param(b as u32 * 4 + 1, 0.0);
            p.set_param(b as u32 * 4 + 3, 0.0);
        }
        // Only the low band audible.
        p.set_param(2, 1.0);
        p.set_param(6, 0.0);
        p.set_param(10, 0.0);
        p.set_param(0, 5.0);

        let low = sine(SR, 100.0, 4_000);
        let high = sine(SR, 9_000.0, 4_000);
        let (low_out, _) = run_blocks(&mut p, &low, &low, 256);
        let (high_out, _) = run_blocks(&mut p, &high, &high, 256);
        let low_rms = crate::testutil::rms(&low_out[2_000..]);
        let high_rms = crate::testutil::rms(&high_out[2_000..]);
        assert!(low_rms > high_rms * 20.0, "low {low_rms} high {high_rms}");
    }

    #[test]
    fn tail_is_positive() {
        let p = prepared();
        assert!(p.tail_seconds() > 0.0);
    }

    #[test]
    fn reset_clears_the_tail() {
        let mut p = prepared();
        p.set_param(P_MIX, 1.0);
        let input = sine(SR, 300.0, 3_000);
        let _ = run_blocks(&mut p, &input, &input, 128);
        p.reset();
        let silence = vec![0.0f32; 2_000];
        let (l, r) = run_blocks(&mut p, &silence, &silence, 128);
        let peak = l.iter().chain(r.iter()).fold(0.0f32, |a, b| a.max(b.abs()));
        assert!(peak < 1e-6, "peak {peak}");
    }
}
