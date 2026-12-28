//! `studio.ferrous.meter` — pass-through metering with peak hold.

use fs_plugin_api::{
    AudioBuffer, BusInfo, ParamInfo, Plugin, PluginInfo, PluginKind, ProcessContext, Processor,
};

use crate::util::{finite_or_zero, one_pole_coeff, readonly};

/// Parameter id: peak left, linear.
pub const P_PEAK_L: u32 = 0;
/// Parameter id: peak right, linear.
pub const P_PEAK_R: u32 = 1;
/// Parameter id: RMS left, linear.
pub const P_RMS_L: u32 = 2;
/// Parameter id: RMS right, linear.
pub const P_RMS_R: u32 = 3;
/// Parameter id: integrated loudness estimate, LUFS.
pub const P_LUFS: u32 = 4;
/// Parameter id: L/R correlation, `-1..1`.
pub const P_CORR: u32 = 5;
/// Parameter id: mid peak, linear.
pub const P_MID: u32 = 6;
/// Parameter id: side peak, linear.
pub const P_SIDE: u32 = 7;
/// Parameter id: true-peak hold, linear.
pub const P_TRUE_PEAK: u32 = 8;

/// Peak hold decay in dB per second.
const PEAK_DECAY_DB_S: f32 = 12.0;
/// True-peak hold decay in dB per second.
const TRUE_PEAK_DECAY_DB_S: f32 = 1.5;
/// RMS integration time in milliseconds.
const RMS_MS: f32 = 300.0;
/// Correlation integration time in milliseconds.
const CORR_MS: f32 = 250.0;

/// Descriptor for the Meter plugin.
pub struct MeterPlugin {
    info: PluginInfo,
}

impl Default for MeterPlugin {
    fn default() -> Self {
        Self::new()
    }
}

impl MeterPlugin {
    /// Builds the static descriptor.
    pub fn new() -> Self {
        let params: Vec<ParamInfo> = vec![
            readonly(P_PEAK_L, "Peak L", "", 0.0, 8.0),
            readonly(P_PEAK_R, "Peak R", "", 0.0, 8.0),
            readonly(P_RMS_L, "RMS L", "", 0.0, 8.0),
            readonly(P_RMS_R, "RMS R", "", 0.0, 8.0),
            readonly(P_LUFS, "Loudness", "LUFS", -70.0, 0.0),
            readonly(P_CORR, "Correlation", "", -1.0, 1.0),
            readonly(P_MID, "Mid", "", 0.0, 8.0),
            readonly(P_SIDE, "Side", "", 0.0, 8.0),
            readonly(P_TRUE_PEAK, "True Peak", "", 0.0, 8.0),
        ];
        Self {
            info: PluginInfo {
                id: String::from("studio.ferrous.meter"),
                name: String::from("Meter"),
                vendor: String::from("Ferrous Studio"),
                version: (1, 0, 0),
                kind: PluginKind::Utility,
                category: String::from("Utility"),
                description: String::from(
                    "Pass-through peak, RMS, loudness, correlation, mid/side and true-peak metering with decay.",
                ),
                params,
                inputs: vec![BusInfo::stereo_main()],
                outputs: vec![BusInfo::stereo_main()],
            },
        }
    }
}

impl Plugin for MeterPlugin {
    fn info(&self) -> &PluginInfo {
        &self.info
    }

    fn create(&self) -> Box<dyn Processor> {
        Box::new(MeterProcessor::new(48_000.0))
    }
}

/// Live Meter instance. Audio is never modified.
pub struct MeterProcessor {
    peak_l: f32,
    peak_r: f32,
    rms_l: f32,
    rms_r: f32,
    lufs: f32,
    corr: f32,
    mid: f32,
    side: f32,
    true_peak: f32,

    ms_l: f32,
    ms_r: f32,
    ms_mid: f32,
    ms_side: f32,
    ms_sum: f32,
    sum_lr: f32,
    sum_ll: f32,
    sum_rr: f32,

    rms_coeff: f32,
    corr_coeff: f32,
    peak_decay: f32,
    true_decay: f32,
    sample_rate: f32,
}

impl MeterProcessor {
    /// Builds a meter at the given sample rate.
    pub fn new(sample_rate: f32) -> Self {
        let mut m = Self {
            peak_l: 0.0,
            peak_r: 0.0,
            rms_l: 0.0,
            rms_r: 0.0,
            lufs: -70.0,
            corr: 0.0,
            mid: 0.0,
            side: 0.0,
            true_peak: 0.0,
            ms_l: 0.0,
            ms_r: 0.0,
            ms_mid: 0.0,
            ms_side: 0.0,
            ms_sum: 0.0,
            sum_lr: 0.0,
            sum_ll: 0.0,
            sum_rr: 0.0,
            rms_coeff: 0.0,
            corr_coeff: 0.0,
            peak_decay: 0.0,
            true_decay: 0.0,
            sample_rate: 48_000.0,
        };
        m.configure(sample_rate);
        m
    }

    fn configure(&mut self, sample_rate: f32) {
        self.sample_rate = if sample_rate > 0.0 {
            sample_rate
        } else {
            48_000.0
        };
        self.rms_coeff = one_pole_coeff(RMS_MS, self.sample_rate);
        self.corr_coeff = one_pole_coeff(CORR_MS, self.sample_rate);
        self.peak_decay = one_pole_coeff(
            (1000.0 / PEAK_DECAY_DB_S) * 8.685_889 * 0.2,
            self.sample_rate,
        );
        self.true_decay = one_pole_coeff(
            (1000.0 / TRUE_PEAK_DECAY_DB_S) * 8.685_889 * 0.2,
            self.sample_rate,
        );
    }

    /// Current peak hold in linear units for left and right.
    pub fn peak(&self) -> (f32, f32) {
        (self.peak_l, self.peak_r)
    }

    /// Current RMS in linear units for left and right.
    pub fn rms(&self) -> (f32, f32) {
        (self.rms_l, self.rms_r)
    }

    /// Current L/R correlation coefficient.
    pub fn correlation(&self) -> f32 {
        self.corr
    }

    /// Integrated loudness estimate in LUFS (K-weighting omitted).
    pub fn loudness(&self) -> f32 {
        self.lufs
    }

    /// True-peak hold in linear units.
    pub fn true_peak(&self) -> f32 {
        self.true_peak
    }
}

impl Processor for MeterProcessor {
    fn prepare(&mut self, sample_rate: f32, _max_block: usize) {
        self.configure(sample_rate);
    }

    fn process(&mut self, buffer: AudioBuffer<'_>, _ctx: &ProcessContext) {
        let frames = buffer.frames();
        let decay = self.peak_decay;
        let tdecay = self.true_decay;
        for i in 0..frames {
            let l = finite_or_zero(buffer.left[i]);
            let r = finite_or_zero(buffer.right[i]);
            let al = l.abs();
            let ar = r.abs();
            let mid = (l + r) * 0.5;
            let side = (l - r) * 0.5;
            let am = mid.abs();
            let asd = side.abs();

            self.ms_l += (l * l - self.ms_l) * self.rms_coeff;
            self.ms_r += (r * r - self.ms_r) * self.rms_coeff;
            self.ms_mid += (am * am - self.ms_mid) * self.rms_coeff;
            self.ms_side += (asd * asd - self.ms_side) * self.rms_coeff;
            self.ms_sum += ((l * l + r * r) * 0.5 - self.ms_sum) * self.rms_coeff;
            self.sum_lr += (l * r - self.sum_lr) * self.corr_coeff;
            self.sum_ll += (l * l - self.sum_ll) * self.corr_coeff;
            self.sum_rr += (r * r - self.sum_rr) * self.corr_coeff;

            self.peak_l = decay_towards(self.peak_l, al, decay);
            self.peak_r = decay_towards(self.peak_r, ar, decay);
            self.mid = decay_towards(self.mid, am, decay);
            self.side = decay_towards(self.side, asd, decay);
            let tp = (al + ar) * 0.5;
            self.true_peak = decay_towards(self.true_peak, tp, tdecay);
        }

        self.rms_l = self.ms_l.max(0.0).sqrt();
        self.rms_r = self.ms_r.max(0.0).sqrt();
        let denom = (self.sum_ll * self.sum_rr).max(1e-12).sqrt();
        self.corr = (self.sum_lr / denom).clamp(-1.0, 1.0);
        let ms = self.ms_sum.max(1e-12);
        self.lufs = (10.0 * ms.log10() - 0.691).clamp(-70.0, 0.0);
    }

    fn set_param(&mut self, _id: u32, _value: f32) {}

    fn get_param(&self, id: u32) -> f32 {
        match id {
            P_PEAK_L => self.peak_l,
            P_PEAK_R => self.peak_r,
            P_RMS_L => self.rms_l,
            P_RMS_R => self.rms_r,
            P_LUFS => self.lufs,
            P_CORR => self.corr,
            P_MID => self.mid,
            P_SIDE => self.side,
            P_TRUE_PEAK => self.true_peak,
            _ => 0.0,
        }
    }

    fn reset(&mut self) {
        self.ms_l = 0.0;
        self.ms_r = 0.0;
        self.ms_mid = 0.0;
        self.ms_side = 0.0;
        self.ms_sum = 0.0;
        self.sum_lr = 0.0;
        self.sum_ll = 0.0;
        self.sum_rr = 0.0;
        self.peak_l = 0.0;
        self.peak_r = 0.0;
        self.mid = 0.0;
        self.side = 0.0;
        self.true_peak = 0.0;
        self.corr = 0.0;
        self.lufs = -70.0;
        let _ = self.sample_rate;
    }

    fn latency_samples(&self) -> usize {
        0
    }
}

fn decay_towards(current: f32, target: f32, coeff: f32) -> f32 {
    if target >= current {
        target
    } else {
        current + (target - current) * coeff
    }
}
