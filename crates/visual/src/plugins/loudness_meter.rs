//! `studio.ferrous.loudness_meter` — pass-through BS.1770 loudness meter.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::loudness::{k_filters, lufs_from_ms, true_peak_estimate, Biquad, Loudness};
use crate::plugins::{finite_or, readonly};

/// Parameter id: integrated loudness in LUFS.
pub const P_INTEGRATED: u32 = 0;
/// Parameter id: momentary (400 ms) loudness in LUFS.
pub const P_MOMENTARY: u32 = 1;
/// Parameter id: short-term (3 s) loudness in LUFS.
pub const P_SHORT_TERM: u32 = 2;
/// Parameter id: true peak in dBTP.
pub const P_TRUE_PEAK: u32 = 3;

const SEGMENTS: usize = 30;
const INTEGRATED_BLOCKS: usize = 36_000;
const TRUE_PEAK_FRAMES: usize = 2048;
const FLOOR: f32 = -120.0;

/// Descriptor for the Loudness Meter plugin.
pub struct LoudnessMeterPlugin {
    info: PluginInfo,
}

impl Default for LoudnessMeterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl LoudnessMeterPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            readonly(P_INTEGRATED, "Integrated", "LUFS", FLOOR, 0.0, FLOOR),
            readonly(P_MOMENTARY, "Momentary", "LUFS", FLOOR, 0.0, FLOOR),
            readonly(P_SHORT_TERM, "Short-Term", "LUFS", FLOOR, 0.0, FLOOR),
            readonly(P_TRUE_PEAK, "True Peak", "dBTP", FLOOR, 12.0, FLOOR),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.loudness_meter"),
                name: String::from("Loudness Meter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through ITU-R BS.1770 loudness meter: integrated, momentary, short-term and true peak.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for LoudnessMeterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(LoudnessProcessor::new())
    }
}

/// Live loudness measurement.
pub struct LoudnessProcessor {
    sample_rate: f32,
    stage1: [Biquad; 2],
    stage2: [Biquad; 2],
    seg_len: usize,
    seg_count: usize,
    seg_acc: f64,
    segs: Vec<f32>,
    seg_pos: usize,
    seg_filled: usize,
    seg_total: usize,
    blocks: Vec<f32>,
    block_pos: usize,
    block_filled: usize,
    tp_hist: Vec<f32>,
    loud: Loudness,
    tp_peak: f32,
}

impl Default for LoudnessProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl LoudnessProcessor {
    /// Builds an unprepared processor.
    pub fn new() -> Self {
        let (a, b) = k_filters(48_000.0);
        Self {
            sample_rate: 48_000.0,
            stage1: [a; 2],
            stage2: [b; 2],
            seg_len: 4800,
            seg_count: 0,
            seg_acc: 0.0,
            segs: Vec::new(),
            seg_pos: 0,
            seg_filled: 0,
            seg_total: 0,
            blocks: Vec::new(),
            block_pos: 0,
            block_filled: 0,
            tp_hist: Vec::new(),
            loud: Loudness::silent(),
            tp_peak: 0.0,
        }
    }

    /// Most recent measurement.
    pub fn loudness(&self) -> &Loudness {
        &self.loud
    }

    fn momentary(&self) -> f32 {
        let n = self.seg_filled.min(4);
        if n == 0 {
            return f32::NEG_INFINITY;
        }
        let mut sum = 0.0f32;
        for i in 0..n {
            let idx = (self.seg_pos + SEGMENTS - 1 - i) % SEGMENTS;
            sum += self.segs[idx];
        }
        lufs_from_ms(sum / n as f32)
    }

    fn short_term(&self) -> f32 {
        let n = self.seg_filled.min(SEGMENTS);
        if n == 0 {
            return f32::NEG_INFINITY;
        }
        let mut sum = 0.0f32;
        for i in 0..n {
            let idx = (self.seg_pos + SEGMENTS - 1 - i) % SEGMENTS;
            sum += self.segs[idx];
        }
        lufs_from_ms(sum / n as f32)
    }

    fn push_block(&mut self) {
        let n = self.seg_filled.min(4);
        if n < 4 {
            return;
        }
        let mut sum = 0.0f32;
        for i in 0..4 {
            let idx = (self.seg_pos + SEGMENTS - 1 - i) % SEGMENTS;
            sum += self.segs[idx];
        }
        let block = lufs_from_ms(sum / 4.0);
        self.blocks[self.block_pos] = block;
        self.block_pos = (self.block_pos + 1) % INTEGRATED_BLOCKS;
        if self.block_filled < INTEGRATED_BLOCKS {
            self.block_filled += 1;
        }
    }

    fn integrated(&self) -> f32 {
        let n = self.block_filled;
        if n == 0 {
            return f32::NEG_INFINITY;
        }
        let start = (self.block_pos + INTEGRATED_BLOCKS - n) % INTEGRATED_BLOCKS;
        let at = |i: usize| self.blocks[(start + i) % INTEGRATED_BLOCKS];

        let mut abs_sum = 0.0f64;
        let mut abs_count = 0usize;
        for i in 0..n {
            let l = at(i);
            if l.is_finite() && l > -70.0 {
                abs_sum += 10f64.powf(l as f64 / 10.0);
                abs_count += 1;
            }
        }
        if abs_count == 0 {
            return f32::NEG_INFINITY;
        }
        let rel_gate = lufs_from_ms((abs_sum / abs_count as f64) as f32) - 10.0;
        let mut gated_sum = 0.0f64;
        let mut gated_count = 0usize;
        for i in 0..n {
            let l = at(i);
            if l.is_finite() && l > -70.0 && l > rel_gate {
                gated_sum += 10f64.powf(l as f64 / 10.0);
                gated_count += 1;
            }
        }
        if gated_count == 0 {
            return lufs_from_ms((abs_sum / abs_count as f64) as f32);
        }
        lufs_from_ms((gated_sum / gated_count as f64) as f32)
    }
}

impl Processor for LoudnessProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sample_rate = if sample_rate.is_finite() && sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        let (a, b) = k_filters(self.sample_rate);
        self.stage1 = [a; 2];
        self.stage2 = [b; 2];
        self.seg_len = ((self.sample_rate * 0.1) as usize).max(1);
        self.seg_count = 0;
        self.seg_acc = 0.0;
        self.segs = vec![0.0f32; SEGMENTS];
        self.seg_pos = 0;
        self.seg_filled = 0;
        self.seg_total = 0;
        self.blocks = vec![0.0f32; INTEGRATED_BLOCKS];
        self.block_pos = 0;
        self.block_filled = 0;
        self.tp_hist = vec![0.0f32; TRUE_PEAK_FRAMES * 2];
        self.loud = Loudness::silent();
        self.tp_peak = 0.0;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if self.segs.is_empty() {
            return;
        }

        for i in 0..frames {
            let l = buffer.left[i];
            let r = buffer.right[i];
            let yl = self.stage2[0].process(self.stage1[0].process(l));
            let yr = self.stage2[1].process(self.stage1[1].process(r));
            let e = yl * yl + yr * yr;
            self.seg_acc += if e.is_finite() { e as f64 } else { 0.0 };
            self.seg_count += 1;

            if self.seg_count >= self.seg_len {
                let mean = (self.seg_acc / self.seg_count as f64) as f32;
                self.segs[self.seg_pos] = if mean.is_finite() { mean } else { 0.0 };
                self.seg_pos = (self.seg_pos + 1) % SEGMENTS;
                if self.seg_filled < SEGMENTS {
                    self.seg_filled += 1;
                }
                self.seg_total += 1;
                self.seg_acc = 0.0;
                self.seg_count = 0;
                if self.seg_total >= 4 {
                    self.push_block();
                }
            }
        }

        // True peak over the trailing window, no allocation.
        let hist_frames = self.tp_hist.len() / 2;
        let keep = frames.min(hist_frames);
        if keep > 0 {
            if frames >= hist_frames {
                for f in 0..hist_frames {
                    self.tp_hist[f * 2] = buffer.left[frames - hist_frames + f];
                    self.tp_hist[f * 2 + 1] = buffer.right[frames - hist_frames + f];
                }
            } else {
                self.tp_hist.copy_within(frames * 2.., 0);
                let base = hist_frames - frames;
                for f in 0..frames {
                    self.tp_hist[(base + f) * 2] = buffer.left[f];
                    self.tp_hist[(base + f) * 2 + 1] = buffer.right[f];
                }
            }
            let tp = true_peak_estimate(&self.tp_hist, 2);
            if tp > self.tp_peak {
                self.tp_peak = tp;
            }
        }

        self.loud.integrated_lufs = self.integrated();
        self.loud.momentary_lufs = self.momentary();
        self.loud.short_term_lufs = self.short_term();
        self.loud.true_peak_db = if self.tp_peak > 0.0 {
            20.0 * self.tp_peak.log10()
        } else {
            f32::NEG_INFINITY
        };
    }

    fn set_param(&mut self, _id: u32, _value: f32) {}

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_INTEGRATED => finite_or(self.loud.integrated_lufs, FLOOR).clamp(FLOOR, 0.0),
            P_MOMENTARY => finite_or(self.loud.momentary_lufs, FLOOR).clamp(FLOOR, 0.0),
            P_SHORT_TERM => finite_or(self.loud.short_term_lufs, FLOOR).clamp(FLOOR, 0.0),
            P_TRUE_PEAK => finite_or(self.loud.true_peak_db, FLOOR).clamp(FLOOR, 12.0),
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for b in &mut self.stage1 {
            b.reset();
        }
        for b in &mut self.stage2 {
            b.reset();
        }
        self.seg_count = 0;
        self.seg_acc = 0.0;
        self.segs.fill(0.0);
        self.seg_pos = 0;
        self.seg_filled = 0;
        self.seg_total = 0;
        self.blocks.fill(0.0);
        self.block_pos = 0;
        self.block_filled = 0;
        self.tp_hist.fill(0.0);
        self.loud = Loudness::silent();
        self.tp_peak = 0.0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meter_reads_minus_twenty() {
        let mut p = LoudnessProcessor::new();
        p.prepare(48_000.0, 512);
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: 512,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let mut l = vec![0.0f32; 512];
        let mut r = vec![0.0f32; 512];
        for b in 0..400 {
            for i in 0..512 {
                let n = b * 512 + i;
                let s = 0.1 * (2.0 * std::f32::consts::PI * 1000.0 * n as f32 / 48_000.0).sin();
                l[i] = s;
                r[i] = s;
            }
            p.process(
                AudioBuffer {
                    left: &mut l,
                    right: &mut r,
                },
                &ctx,
            );
        }
        let lufs = p.loudness().integrated_lufs;
        assert!((lufs + 20.0).abs() < 3.0, "integrated {lufs}");
        assert!(p.get_param(P_INTEGRATED).is_finite());
        assert!(p.get_param(P_MOMENTARY).is_finite());
        assert!(p.get_param(P_SHORT_TERM).is_finite());
        assert!(p.get_param(P_TRUE_PEAK).is_finite());
    }
}
