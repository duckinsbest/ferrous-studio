//! `studio.ferrous.soft_clipper` — dedicated four-shape soft clipper.
//!
//! Unlike a limiter, this plugin has no look-ahead and no envelope: every
//! sample is shaped independently, so transients keep their attack and the
//! waveform simply bends into the knee. Four knee shapes are available, and the
//! ceiling is enforced by a final clamp after the optional oversampled stage,
//! which means the output can never exceed the ceiling — including the
//! reconstruction overshoot of the downsampling filter.
//!
//! ```text
//! in ─► ×drive ─► shape(threshold) ─► [OS] ─► ×ceiling ─► clamp ─► mix ─► out
//! ```

use fs_plugin_api::{
    AudioBuffer, BusInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
    PARAM_AUTOMATABLE, PARAM_SMOOTH, PARAM_STEPPED,
};

use crate::util::{db_to_lin, flush, param, sane, OverSampler};

/// Stable parameter ids.
pub mod ids {
    /// Threshold where the knee starts, in dBFS.
    pub const THRESHOLD: u32 = 0;
    /// Knee shape selector.
    pub const SHAPE: u32 = 1;
    /// Input drive in dB.
    pub const DRIVE: u32 = 2;
    /// Output ceiling in dBFS.
    pub const CEILING: u32 = 3;
    /// Oversampling selector (1×, 2×, 4×).
    pub const OVERSAMPLE: u32 = 4;
    /// Dry/wet mix in percent.
    pub const MIX: u32 = 5;
}

/// Plugin id.
pub const PLUGIN_ID: &str = "studio.ferrous.soft_clipper";

/// Knee shape names, in parameter order.
pub const SHAPES: [&str; 4] = ["tanh", "cubic", "sine", "hard"];

/// Oversampling factors, in parameter order.
pub const OVERSAMPLING: [usize; 3] = [1, 2, 4];

fn info() -> PluginInfo {
    PluginInfo {
        id: String::from(PLUGIN_ID),
        name: String::from("Soft Clipper"),
        vendor: String::from("Ferrous Studio"),
        version: (1, 0, 0),
        kind: PluginKind::Effect,
        category: String::from("Dynamics"),
        description: String::from(
            "Sample-by-sample soft clipper with four knee shapes, input drive, \
             oversampling and a ceiling that is never exceeded.",
        ),
        params: vec![
            param(
                ids::THRESHOLD,
                "Threshold",
                "dBFS",
                -24.0,
                0.0,
                -6.0,
                PARAM_AUTOMATABLE,
                0,
            ),
            param(
                ids::SHAPE,
                "Knee Shape",
                "",
                0.0,
                3.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                4,
            ),
            param(
                ids::DRIVE,
                "Drive",
                "dB",
                0.0,
                24.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::CEILING,
                "Ceiling",
                "dBFS",
                -12.0,
                0.0,
                -0.3,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
            param(
                ids::OVERSAMPLE,
                "Oversampling",
                "×",
                0.0,
                2.0,
                0.0,
                PARAM_AUTOMATABLE | PARAM_STEPPED,
                3,
            ),
            param(
                ids::MIX,
                "Mix",
                "%",
                0.0,
                100.0,
                100.0,
                PARAM_AUTOMATABLE | PARAM_SMOOTH,
                0,
            ),
        ],
        inputs: vec![BusInfo::stereo_main()],
        outputs: vec![BusInfo::stereo_main()],
    }
}

/// Registry-facing plugin handle.
pub struct SoftClipperPlugin {
    info: PluginInfo,
}

impl SoftClipperPlugin {
    /// Builds the plugin descriptor.
    pub fn new() -> Self {
        Self { info: info() }
    }
}

impl Default for SoftClipperPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl Plugin for SoftClipperPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(SoftClipperProcessor::new())
    }
}

/// Live instance.
pub struct SoftClipperProcessor {
    threshold_db: f32,
    shape: usize,
    drive_db: f32,
    ceiling_db: f32,
    os_index: usize,
    mix: f32,
    os_l: OverSampler,
    os_r: OverSampler,
}

impl SoftClipperProcessor {
    /// Builds an instance with the descriptor defaults at 48 kHz.
    pub fn new() -> Self {
        Self {
            threshold_db: -6.0,
            shape: 0,
            drive_db: 0.0,
            ceiling_db: -0.3,
            os_index: 0,
            mix: 1.0,
            os_l: OverSampler::new(1),
            os_r: OverSampler::new(1),
        }
    }

    #[inline]
    fn shape_sample(&self, x: f32, t: f32) -> f32 {
        let u = x / t;
        match self.shape {
            0 => t * u.tanh(),
            1 => {
                let c = u.clamp(-1.0, 1.0);
                t * (1.5 * c - 0.5 * c * c * c)
            }
            2 => {
                let c = u.clamp(-1.0, 1.0);
                t * (std::f32::consts::FRAC_PI_2 * c).sin()
            }
            _ => t * u.clamp(-1.0, 1.0),
        }
    }
}

impl Default for SoftClipperProcessor {
    fn default() -> Self {
        Self::new()
    }
}

impl Processor for SoftClipperProcessor {
    fn prepare(&mut self, _sample_rate: f32, _max_block: usize) {
        self.os_l.set_factor(OVERSAMPLING[self.os_index.min(2)]);
        self.os_r.set_factor(OVERSAMPLING[self.os_index.min(2)]);
        self.os_l.reset();
        self.os_r.reset();
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let n = buffer.frames();
        let t = db_to_lin(self.threshold_db).max(1e-4);
        let drive = db_to_lin(self.drive_db);
        let ceil = db_to_lin(self.ceiling_db).max(1e-4);
        let scale = (ceil / t).min(1.0);
        let mix = self.mix.clamp(0.0, 1.0);
        let mut tl = [0.0f32; 4];
        let mut tr = [0.0f32; 4];

        for i in 0..n {
            let dry_l = flush(buffer.left[i]);
            let dry_r = flush(buffer.right[i]);

            let nl = self.os_l.upsample(dry_l * drive, &mut tl);
            let nr = self.os_r.upsample(dry_r * drive, &mut tr);
            let count = nl.min(nr);

            for j in 0..count {
                tl[j] = self.shape_sample(tl[j], t) * scale;
                tr[j] = self.shape_sample(tr[j], t) * scale;
            }

            let wl = self.os_l.downsample(&tl[..count]);
            let wr = self.os_r.downsample(&tr[..count]);

            let o_l = (dry_l + (wl - dry_l) * mix).clamp(-ceil, ceil);
            let o_r = (dry_r + (wr - dry_r) * mix).clamp(-ceil, ceil);
            buffer.left[i] = flush(o_l);
            buffer.right[i] = flush(o_r);
        }
    }

    fn set_param(&mut self, id: u32, value: f32) {
        match id {
            ids::THRESHOLD => self.threshold_db = sane(value, -24.0, 0.0),
            ids::SHAPE => self.shape = sane(value, 0.0, 3.0) as usize,
            ids::DRIVE => self.drive_db = sane(value, 0.0, 24.0),
            ids::CEILING => self.ceiling_db = sane(value, -12.0, 0.0),
            ids::OVERSAMPLE => {
                let idx = sane(value, 0.0, 2.0) as usize;
                if idx != self.os_index {
                    self.os_index = idx;
                    let factor = OVERSAMPLING[idx.min(2)];
                    self.os_l.set_factor(factor);
                    self.os_r.set_factor(factor);
                }
            }
            ids::MIX => self.mix = sane(value, 0.0, 100.0) * 0.01,
            _ => {}
        }
    }

    fn get_param(&self, id: u32) -> f32 {
        match id {
            ids::THRESHOLD => self.threshold_db,
            ids::SHAPE => self.shape as f32,
            ids::DRIVE => self.drive_db,
            ids::CEILING => self.ceiling_db,
            ids::OVERSAMPLE => self.os_index as f32,
            ids::MIX => self.mix * 100.0,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.os_l.reset();
        self.os_r.reset();
    }

    fn latency_samples(&self) -> usize {
        self.os_l.latency_samples()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testutil::*;
    use crate::util::lin_to_db;

    fn prepared() -> Box<dyn Processor> {
        let p = SoftClipperPlugin::new();
        let mut proc = p.create();
        proc.prepare(48_000.0, 1024);
        proc
    }

    #[test]
    fn never_exceeds_ceiling_for_every_shape_and_factor() {
        for shape in 0..SHAPES.len() {
            for os in 0..3 {
                for ceiling in [-0.3f32, -3.0, -12.0] {
                    let mut proc = prepared();
                    proc.set_param(ids::SHAPE, shape as f32);
                    proc.set_param(ids::OVERSAMPLE, os as f32);
                    proc.set_param(ids::CEILING, ceiling);
                    proc.set_param(ids::DRIVE, 24.0);
                    proc.set_param(ids::THRESHOLD, 0.0);
                    let sq = square(48_000, 48_000.0, 220.0, 1.0);
                    let (ol, or) = run_stereo(proc.as_mut(), &sq, &sq, 512, 48_000.0);
                    let limit = db_to_lin(ceiling);
                    assert!(
                        peak(&ol) <= limit + 1e-6,
                        "shape {shape} os {os} peak {}",
                        peak(&ol)
                    );
                    assert!(peak(&or) <= limit + 1e-6);
                    assert!(all_finite(&ol) && all_finite(&or));
                }
            }
        }
    }

    #[test]
    fn quiet_signal_passes_untouched() {
        let mut proc = prepared();
        proc.set_param(ids::THRESHOLD, -6.0);
        proc.set_param(ids::MIX, 100.0);
        let sig = sine(24_000, 48_000.0, 440.0, 0.1);
        let (out, _) = run_stereo(proc.as_mut(), &sig, &sig, 512, 48_000.0);
        let in_db = lin_to_db(rms(&sig[12_000..]));
        let out_db = lin_to_db(rms(&out[12_000..]));
        assert!((out_db - in_db).abs() < 0.2, "in {in_db} out {out_db}");
    }

    #[test]
    fn latency_reported_with_oversampling() {
        let mut proc = prepared();
        assert_eq!(proc.latency_samples(), 0);
        proc.set_param(ids::OVERSAMPLE, 1.0);
        assert!(proc.latency_samples() > 0);
        proc.set_param(ids::OVERSAMPLE, 2.0);
        assert!(proc.latency_samples() > 0);
    }

    #[test]
    fn no_nan_over_48k_samples() {
        let mut proc = prepared();
        proc.set_param(ids::OVERSAMPLE, 2.0);
        proc.set_param(ids::DRIVE, 24.0);
        let l = noise(48_000, 31);
        let r = noise(48_000, 41);
        let (ol, or) = run_stereo(proc.as_mut(), &l, &r, 256, 48_000.0);
        assert!(all_finite(&ol) && all_finite(&or));
    }

    #[test]
    fn params_at_extremes_are_safe() {
        let plugin = SoftClipperPlugin::new();
        let info = plugin.info().clone();
        let mut proc = prepared();
        sweep_params(proc.as_mut(), &info, 48_000.0);
    }
}
