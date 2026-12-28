//! Uniformly-partitioned convolution reverb with a hand-written radix-2 FFT.
//!
//! The impulse response is split into 256-sample partitions, each transformed
//! once into the frequency domain. Audio is convolved block by block with
//! overlap-save, which keeps the cost flat regardless of IR length and reports
//! a fixed processing latency of one block.

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor, SmoothedParam,
    PARAM_AUTOMATABLE, PARAM_LOG, PARAM_SMOOTH,
};

use crate::common::{param, DelayLine, OnePole};

const BLOCK: usize = 256;
const FFT_N: usize = BLOCK * 2;

/// In-place iterative radix-2 FFT over split real/imaginary slices.
///
/// `re` and `im` must have the same power-of-two length. The inverse transform
/// is scaled by `1/N`.
pub(crate) fn fft(re: &mut [f32], im: &mut [f32], inverse: bool) {
    let n = re.len();
    if n < 2 || im.len() != n || !n.is_power_of_two() {
        return;
    }

    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }

    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    let mut len = 2usize;
    while len <= n {
        let ang = 2.0 * std::f64::consts::PI * sign / len as f64;
        let wr = ang.cos();
        let wi = ang.sin();
        let half = len >> 1;
        let mut start = 0usize;
        while start < n {
            let mut cr = 1.0f64;
            let mut ci = 0.0f64;
            for k in 0..half {
                let ur = re[start + k] as f64;
                let ui = im[start + k] as f64;
                let xr = re[start + k + half] as f64;
                let xi = im[start + k + half] as f64;
                let vr = xr * cr - xi * ci;
                let vi = xr * ci + xi * cr;
                re[start + k] = (ur + vr) as f32;
                im[start + k] = (ui + vi) as f32;
                re[start + k + half] = (ur - vr) as f32;
                im[start + k + half] = (ui - vi) as f32;
                let nr = cr * wr - ci * wi;
                ci = cr * wi + ci * wr;
                cr = nr;
            }
            start += len;
        }
        len <<= 1;
    }

    if inverse {
        let scale = 1.0 / n as f32;
        for v in re.iter_mut() {
            *v *= scale;
        }
        for v in im.iter_mut() {
            *v *= scale;
        }
    }
}

struct ConvChannel {
    prev: Vec<f32>,
    hist_re: Vec<f32>,
    hist_im: Vec<f32>,
    hist_pos: usize,
    out: Vec<f32>,
    out_pos: usize,
}

impl ConvChannel {
    fn new() -> Self {
        Self {
            prev: Vec::new(),
            hist_re: Vec::new(),
            hist_im: Vec::new(),
            hist_pos: 0,
            out: Vec::new(),
            out_pos: BLOCK,
        }
    }

    fn allocate(&mut self, parts: usize) {
        self.prev = vec![0.0; BLOCK];
        self.hist_re = vec![0.0; parts * FFT_N];
        self.hist_im = vec![0.0; parts * FFT_N];
        self.hist_pos = 0;
        self.out = vec![0.0; BLOCK];
        self.out_pos = BLOCK;
    }

    fn clear(&mut self) {
        self.prev.fill(0.0);
        self.hist_re.fill(0.0);
        self.hist_im.fill(0.0);
        self.hist_pos = 0;
        self.out.fill(0.0);
        self.out_pos = BLOCK;
    }
}

/// Descriptor for the convolution reverb.
pub struct ConvolverPlugin {
    info: PluginInfo,
}

impl Default for ConvolverPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl ConvolverPlugin {
    /// Builds the descriptor and its parameter table.
    pub fn new() -> Self {
        let params = vec![
            param(
                0,
                "Pre-delay",
                "ms",
                0.0,
                200.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                1,
                "Low cut",
                "Hz",
                20.0,
                1000.0,
                20.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                2,
                "High cut",
                "Hz",
                1000.0,
                20000.0,
                20000.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                3,
                "Width",
                "",
                0.0,
                1.5,
                1.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                4,
                "Stretch",
                "x",
                0.25,
                4.0,
                1.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH | PARAM_LOG,
                0,
            ),
            param(
                5,
                "Mix",
                "",
                0.0,
                1.0,
                1.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.convolver"),
                name: String::from("Convolver"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Effect,
                category: String::from("Reverb"),
                description: String::from(
                    "Partitioned FFT convolution with pre-delay, tone shaping and stretch.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for ConvolverPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(ConvolverProcessor::new())
    }
}

/// Live convolution engine. Call [`ConvolverProcessor::load_ir`] with an
/// impulse response before rendering.
pub struct ConvolverProcessor {
    sr: f32,
    prepared: bool,

    ir: Vec<f32>,
    ir_sr: f32,
    stretch: f32,
    parts: usize,
    h_re: Vec<f32>,
    h_im: Vec<f32>,

    ch: [ConvChannel; 2],
    block_l: Vec<f32>,
    block_r: Vec<f32>,
    fill: usize,

    scratch_re: Vec<f32>,
    scratch_im: Vec<f32>,
    acc_re: Vec<f32>,
    acc_im: Vec<f32>,

    predelay_l: DelayLine,
    predelay_r: DelayLine,
    dry_l: DelayLine,
    dry_r: DelayLine,

    hp_l: OnePole,
    hp_r: OnePole,
    lp_l: OnePole,
    lp_r: OnePole,

    predelay_ms: f32,
    low_cut: f32,
    high_cut: f32,
    width: f32,
    mix: f32,

    s_pred: SmoothedParam,
    s_low: SmoothedParam,
    s_high: SmoothedParam,
    s_width: SmoothedParam,
    s_mix: SmoothedParam,
}

impl Default for ConvolverProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl ConvolverProcessor {
    /// Empty engine with no impulse response loaded.
    pub fn new() -> Self {
        Self {
            sr: 48_000.0,
            prepared: false,
            ir: Vec::new(),
            ir_sr: 48_000.0,
            stretch: 1.0,
            parts: 0,
            h_re: Vec::new(),
            h_im: Vec::new(),
            ch: [ConvChannel::new(), ConvChannel::new()],
            block_l: Vec::new(),
            block_r: Vec::new(),
            fill: 0,
            scratch_re: Vec::new(),
            scratch_im: Vec::new(),
            acc_re: Vec::new(),
            acc_im: Vec::new(),
            predelay_l: DelayLine::new(),
            predelay_r: DelayLine::new(),
            dry_l: DelayLine::new(),
            dry_r: DelayLine::new(),
            hp_l: OnePole::new(),
            hp_r: OnePole::new(),
            lp_l: OnePole::new(),
            lp_r: OnePole::new(),
            predelay_ms: 0.0,
            low_cut: 20.0,
            high_cut: 20_000.0,
            width: 1.0,
            mix: 1.0,
            s_pred: SmoothedParam::new(0.0, 48_000.0, 30.0),
            s_low: SmoothedParam::new(20.0, 48_000.0, 20.0),
            s_high: SmoothedParam::new(20_000.0, 48_000.0, 20.0),
            s_width: SmoothedParam::new(1.0, 48_000.0, 20.0),
            s_mix: SmoothedParam::new(1.0, 48_000.0, 20.0),
        }
    }

    /// Loads an impulse response. `sample_rate` is the rate the IR was captured
    /// at; it is resampled to the device rate automatically.
    pub fn load_ir(&mut self, data: &[f32], sample_rate: f32) {
        self.ir.clear();
        self.ir.extend_from_slice(data);
        self.ir_sr = if sample_rate > 0.0 {
            sample_rate
        } else {
            self.sr
        };
        self.rebuild_ir();
    }

    fn rebuild_smoothers(&mut self) {
        let sr = self.sr;
        self.s_pred = SmoothedParam::new(self.predelay_ms, sr, 30.0);
        self.s_low = SmoothedParam::new(self.low_cut, sr, 20.0);
        self.s_high = SmoothedParam::new(self.high_cut, sr, 20.0);
        self.s_width = SmoothedParam::new(self.width, sr, 20.0);
        self.s_mix = SmoothedParam::new(self.mix, sr, 20.0);
    }

    fn rebuild_ir(&mut self) {
        self.parts = 0;
        self.h_re.clear();
        self.h_im.clear();
        if self.ir.is_empty() {
            for c in self.ch.iter_mut() {
                c.allocate(0);
            }
            return;
        }

        let factor = if self.ir_sr > 0.0 {
            self.sr / self.ir_sr
        } else {
            1.0
        };
        let scale = (self.stretch * factor).clamp(0.01, 100.0);
        let out_len = ((self.ir.len() as f32) * scale).round().max(1.0) as usize;
        let mut res = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let pos = i as f32 / scale;
            let i0 = pos.floor() as usize;
            let frac = pos - i0 as f32;
            let a = self.ir.get(i0).copied().unwrap_or(0.0);
            let b = self.ir.get(i0 + 1).copied().unwrap_or(0.0);
            res.push(a + (b - a) * frac);
        }

        let parts = (res.len() + BLOCK - 1) / BLOCK;
        self.parts = parts;
        self.h_re = vec![0.0; parts * FFT_N];
        self.h_im = vec![0.0; parts * FFT_N];

        let mut re = vec![0.0f32; FFT_N];
        let mut im = vec![0.0f32; FFT_N];
        for p in 0..parts {
            re.fill(0.0);
            im.fill(0.0);
            let start = p * BLOCK;
            let end = (start + BLOCK).min(res.len());
            re[..end - start].copy_from_slice(&res[start..end]);
            fft(&mut re, &mut im, false);
            self.h_re[p * FFT_N..(p + 1) * FFT_N].copy_from_slice(&re);
            self.h_im[p * FFT_N..(p + 1) * FFT_N].copy_from_slice(&im);
        }

        for c in self.ch.iter_mut() {
            c.allocate(parts);
        }
        self.fill = 0;
    }

    fn compute_block(&mut self) {
        if self.parts == 0 {
            for c in 0..2 {
                self.ch[c].out.fill(0.0);
                self.ch[c].out_pos = 0;
            }
            return;
        }
        for c in 0..2 {
            self.scratch_re[..BLOCK].copy_from_slice(&self.ch[c].prev);
            if c == 0 {
                self.scratch_re[BLOCK..].copy_from_slice(&self.block_l);
            } else {
                self.scratch_re[BLOCK..].copy_from_slice(&self.block_r);
            }
            self.scratch_im.fill(0.0);
            fft(&mut self.scratch_re, &mut self.scratch_im, false);

            let base = self.ch[c].hist_pos * FFT_N;
            self.ch[c].hist_re[base..base + FFT_N].copy_from_slice(&self.scratch_re);
            self.ch[c].hist_im[base..base + FFT_N].copy_from_slice(&self.scratch_im);

            self.acc_re.fill(0.0);
            self.acc_im.fill(0.0);
            let hist_pos = self.ch[c].hist_pos;
            let parts = self.parts;
            for p in 0..parts {
                let hi = ((hist_pos + parts - p) % parts) * FFT_N;
                let hb = p * FFT_N;
                for k in 0..FFT_N {
                    let ar = self.ch[c].hist_re[hi + k];
                    let ai = self.ch[c].hist_im[hi + k];
                    let br = self.h_re[hb + k];
                    let bi = self.h_im[hb + k];
                    self.acc_re[k] += ar * br - ai * bi;
                    self.acc_im[k] += ar * bi + ai * br;
                }
            }
            fft(&mut self.acc_re, &mut self.acc_im, true);
            self.ch[c].out.copy_from_slice(&self.acc_re[BLOCK..]);
            if c == 0 {
                self.ch[c].prev.copy_from_slice(&self.block_l);
            } else {
                self.ch[c].prev.copy_from_slice(&self.block_r);
            }
            self.ch[c].hist_pos = (hist_pos + 1) % parts;
            self.ch[c].out_pos = 0;
        }
    }
}

impl Processor for ConvolverProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.sr = sample_rate.max(8_000.0);
        self.block_l = vec![0.0; BLOCK];
        self.block_r = vec![0.0; BLOCK];
        self.scratch_re = vec![0.0; FFT_N];
        self.scratch_im = vec![0.0; FFT_N];
        self.acc_re = vec![0.0; FFT_N];
        self.acc_im = vec![0.0; FFT_N];
        self.predelay_l.allocate((0.2 * self.sr) as usize + 4);
        self.predelay_r.allocate((0.2 * self.sr) as usize + 4);
        self.dry_l.allocate(BLOCK + 4);
        self.dry_r.allocate(BLOCK + 4);
        self.fill = 0;
        self.rebuild_smoothers();
        self.rebuild_ir();
        self.prepared = true;
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        if !self.prepared || frames == 0 {
            return;
        }
        let sr = self.sr;
        let pd = ((self.s_pred.value().clamp(0.0, 200.0) * 0.001 * sr) as usize)
            .min(self.predelay_l.len().saturating_sub(2));
        let low = self.s_low.value().clamp(20.0, 1000.0);
        let high = self.s_high.value().clamp(1000.0, 20_000.0);
        let hp_on = low > 20.5;
        let lp_on = high < 19_999.0;
        if hp_on {
            self.hp_l.set_cutoff(low, sr);
            self.hp_r.set_cutoff(low, sr);
        }
        if lp_on {
            let hf = high.min(sr * 0.49);
            self.lp_l.set_cutoff(hf, sr);
            self.lp_r.set_cutoff(hf, sr);
        }

        for i in 0..frames {
            let dry_l = buffer.left[i];
            let dry_r = buffer.right[i];

            // Emit the block computed on the previous pass first: this gives
            // the engine a fixed one-block latency.
            let mut wl = if self.ch[0].out_pos < BLOCK {
                let v = self.ch[0].out[self.ch[0].out_pos];
                self.ch[0].out_pos += 1;
                v
            } else {
                0.0
            };
            let mut wr = if self.ch[1].out_pos < BLOCK {
                let v = self.ch[1].out[self.ch[1].out_pos];
                self.ch[1].out_pos += 1;
                v
            } else {
                0.0
            };

            if hp_on {
                wl = self.hp_l.hp(wl);
                wr = self.hp_r.hp(wr);
            }
            if lp_on {
                wl = self.lp_l.lp(wl);
                wr = self.lp_r.lp(wr);
            }

            let w = self.s_width.next();
            if (w - 1.0).abs() > 1e-4 {
                let mid = (wl + wr) * 0.5;
                let side = (wl - wr) * 0.5 * w;
                wl = mid + side;
                wr = mid - side;
            }
            let mix = self.s_mix.next();

            self.dry_l.write(dry_l);
            self.dry_r.write(dry_r);
            let aligned_l = self.dry_l.read(BLOCK);
            let aligned_r = self.dry_r.read(BLOCK);

            self.predelay_l.write(dry_l);
            self.predelay_r.write(dry_r);
            let (il, ir) = if pd > 0 {
                (self.predelay_l.read(pd), self.predelay_r.read(pd))
            } else {
                (dry_l, dry_r)
            };

            self.block_l[self.fill] = il;
            self.block_r[self.fill] = ir;
            self.fill += 1;
            if self.fill >= BLOCK {
                self.fill = 0;
                self.compute_block();
            }

            buffer.left[i] = aligned_l * (1.0 - mix) + wl * mix;
            buffer.right[i] = aligned_r * (1.0 - mix) + wr * mix;

            self.s_pred.next();
            self.s_low.next();
            self.s_high.next();
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            0 => {
                self.predelay_ms = value;
                self.s_pred.set_target(value);
            }
            1 => {
                self.low_cut = value;
                self.s_low.set_target(value);
            }
            2 => {
                self.high_cut = value;
                self.s_high.set_target(value);
            }
            3 => {
                self.width = value;
                self.s_width.set_target(value);
            }
            4 => {
                self.stretch = value;
                self.rebuild_ir();
            }
            5 => {
                self.mix = value;
                self.s_mix.set_target(value);
            }
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            0 => self.predelay_ms,
            1 => self.low_cut,
            2 => self.high_cut,
            3 => self.width,
            4 => self.stretch,
            5 => self.mix,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        for c in self.ch.iter_mut() {
            c.clear();
        }
        self.block_l.fill(0.0);
        self.block_r.fill(0.0);
        self.fill = 0;
        self.predelay_l.clear();
        self.predelay_r.clear();
        self.dry_l.clear();
        self.dry_r.clear();
        self.hp_l.clear();
        self.hp_r.clear();
        self.lp_l.clear();
        self.lp_r.clear();
        self.rebuild_smoothers();
    }

    fn latency_samples(&self) -> usize {
        BLOCK
    }

    fn tail_seconds(&self) -> f32 {
        if self.ir.is_empty() {
            return 0.0;
        }
        let secs = (self.ir.len() as f32 / self.ir_sr.max(1.0)) * self.stretch;
        secs + self.predelay_ms.clamp(0.0, 200.0) * 0.001 + 0.01
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tests::{param_sweep, render};
    use fs_plugin_api::Registry;

    fn naive_dft(re: &[f32], im: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let n = re.len();
        let mut or = vec![0.0f32; n];
        let mut oi = vec![0.0f32; n];
        for k in 0..n {
            let mut sr = 0.0f64;
            let mut si = 0.0f64;
            for t in 0..n {
                let ang = -2.0 * std::f64::consts::PI * (k * t) as f64 / n as f64;
                let (c, s) = (ang.cos(), ang.sin());
                sr += re[t] as f64 * c - im[t] as f64 * s;
                si += re[t] as f64 * s + im[t] as f64 * c;
            }
            or[k] = sr as f32;
            oi[k] = si as f32;
        }
        (or, oi)
    }

    #[test]
    fn fft_matches_naive_dft() {
        let n = 64;
        let mut re = vec![0.0f32; n];
        let mut im = vec![0.0f32; n];
        let mut s = 12345u32;
        for i in 0..n {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            re[i] = ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            im[i] = ((s >> 8) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0;
        }
        let (nr, ni) = naive_dft(&re, &im);
        fft(&mut re, &mut im, false);
        let mut err = 0.0f32;
        for i in 0..n {
            err = err.max((re[i] - nr[i]).abs()).max((im[i] - ni[i]).abs());
        }
        assert!(err < 1e-3, "fft error {err}");
    }

    #[test]
    fn fft_inverse_roundtrip() {
        let n = 128;
        let mut re = vec![0.0f32; n];
        let mut im = vec![0.0f32; n];
        for i in 0..n {
            re[i] = (i as f32 * 0.1).sin();
        }
        let orig = re.clone();
        fft(&mut re, &mut im, false);
        fft(&mut re, &mut im, true);
        for i in 0..n {
            assert!((re[i] - orig[i]).abs() < 1e-5, "roundtrip at {i}");
            assert!(im[i].abs() < 1e-5);
        }
    }

    #[test]
    fn unit_impulse_reproduces_ir() {
        let ir = [1.0f32, 0.5, -0.25, 0.125];
        let mut proc = ConvolverProcessor::new();
        proc.prepare(48_000.0, 256);
        proc.load_ir(&ir, 48_000.0);
        proc.set_param(0, 0.0);
        proc.set_param(1, 20.0);
        proc.set_param(2, 20_000.0);
        proc.set_param(3, 1.0);
        proc.set_param(5, 1.0);

        let lat = proc.latency_samples();
        let total = 1024;
        let mut l = vec![0.0f32; total];
        let mut r = vec![0.0f32; total];
        l[0] = 1.0;
        r[0] = 1.0;
        let ctx = ProcessContext {
            sample_rate: 48_000.0,
            frames: total,
            bpm: 120.0,
            position_beats: 0.0,
            playing: true,
        };
        let buf = AudioBuffer {
            left: &mut l,
            right: &mut r,
        };
        proc.process(buf, &ctx);

        for i in 0..ir.len() {
            let got = l[lat + i];
            assert!(
                (got - ir[i]).abs() < 1e-5,
                "ir[{i}] expected {} got {got}",
                ir[i]
            );
        }
        for i in 0..lat {
            assert!(l[i].abs() < 1e-6, "pre-latency sample {i} = {}", l[i]);
        }
        for i in lat + ir.len()..total {
            assert!(l[i].abs() < 1e-5, "tail sample {i} = {}", l[i]);
        }
    }

    #[test]
    fn partitioned_matches_direct_convolution() {
        let mut ir = vec![0.0f32; 700];
        let mut s = 987_654_321u32;
        for v in ir.iter_mut() {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *v = ((s >> 9) as f32 / (1u32 << 23) as f32 - 0.5) * 0.4;
        }
        ir[0] += 0.8;

        let n = 1024;
        let mut input = vec![0.0f32; n];
        for (i, v) in input.iter_mut().enumerate() {
            *v = (i as f32 * 0.037).sin() * 0.3;
        }

        let mut proc = ConvolverProcessor::new();
        proc.prepare(48_000.0, 512);
        proc.load_ir(&ir, 48_000.0);
        proc.set_param(0, 0.0);
        proc.set_param(1, 20.0);
        proc.set_param(2, 20_000.0);
        proc.set_param(3, 1.0);
        proc.set_param(5, 1.0);

        let lat = proc.latency_samples();
        let total = n + lat;
        let mut out = vec![0.0f32; total + lat + 8];
        let mut offset = 0usize;
        while offset < total {
            let take = (total - offset).min(512);
            let mut l = vec![0.0f32; take];
            let mut r = vec![0.0f32; take];
            for i in 0..take {
                let src = offset + i;
                if src < n {
                    l[i] = input[src];
                    r[i] = input[src];
                }
            }
            let ctx = ProcessContext {
                sample_rate: 48_000.0,
                frames: take,
                bpm: 120.0,
                position_beats: 0.0,
                playing: true,
            };
            let buf = AudioBuffer {
                left: &mut l,
                right: &mut r,
            };
            proc.process(buf, &ctx);
            for i in 0..take {
                out[offset + i] = l[i];
            }
            offset += take;
        }

        for i in 0..n {
            let mut acc = 0.0f64;
            for j in 0..=i.min(ir.len() - 1) {
                acc += input[i - j] as f64 * ir[j] as f64;
            }
            let got = out[lat + i] as f64;
            assert!(
                (got - acc).abs() < 2e-5,
                "sample {i}: expected {acc} got {got}"
            );
        }
    }

    #[test]
    fn no_nan_over_48k() {
        let mut proc = ConvolverProcessor::new();
        proc.prepare(48_000.0, 256);
        let mut ir = vec![0.0f32; 64];
        ir[0] = 0.9;
        ir[10] = 0.3;
        ir[40] = -0.2;
        proc.load_ir(&ir, 48_000.0);
        for b in 0..188 {
            render(&mut proc, 256, b);
        }
    }

    #[test]
    fn params_min_max_are_safe() {
        param_sweep(&ConvolverPlugin::new().info, &|| {
            ConvolverPlugin::new().create()
        });
    }

    #[test]
    fn registers() {
        let mut reg = Registry::new();
        assert!(reg.register(std::sync::Arc::new(ConvolverPlugin::new())));
        assert!(reg.find("studio.ferrous.convolver").is_some());
    }

    #[test]
    fn reports_latency() {
        let proc = ConvolverProcessor::new();
        assert_eq!(proc.latency_samples(), BLOCK);
    }
}
