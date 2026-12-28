//! HTDemucs — the Demucs v4 hybrid time/spectral separator.
//!
//! # What this is
//!
//! HTDemucs runs two encoders over the same audio: a **time** branch that
//! convolves the waveform, and a **spectral** branch that convolves a
//! complex STFT. Both branches are summarised into token sequences, a
//! transformer attends across *and between* them, and two decoders turn the
//! tokens back into a waveform and a complex spectrogram whose inverse STFT is
//! added to the time branch. A final 1x1 convolution splits the result into
//! four stereo stems.
//!
//! # Topology implemented here
//!
//! ```text
//! audio [1, 2, T]
//!   |
//!   +-- time branch -------------------------------------------------+
//!   |   encoder: 5 x (Conv1d k8 s4 p2 -> ResidualBlock -> LayerScale) |
//!   |   channels 48, 96, 192, 384, 768                                |
//!   |                                                                 |
//!   +-- spectral branch --------------------------------------------+-+
//!       STFT(4096, 1024) -> [2ch x (re, im)] = 4 channels
//!       encoder: 4 x (Conv2d k4 s2 p1 -> ResidualBlock2d) on [4, F, T]
//!       channels 48, 96, 192, 384
//!                                                                   |
//!   transformer: 5 x CrossTransformerEncoderLayer, 8 heads, dim 512 -+
//!       per layer: time self-attn, time<-spectral cross-attn, FFN,
//!                   spectral self-attn, spectral<-time cross-attn, FFN
//!                   (all pre-norm)
//!   |
//!   +-- time decoder: 5 x (ConvTranspose1d k8 s4 p2 + skip + ResBlock)
//!   +-- spectral decoder: 4 x (ConvTranspose2d k4 s2 p1 + ResBlock2d)
//!       -> iSTFT -> [2, T]
//!   |
//!   final 1x1 conv -> [4 stems, 2 channels, T]
//! ```
//!
//! The encoder uses `k = 8, s = 4, p = 2`, so a length divisible by 4 becomes
//! exactly `len / 4` and the mirrored `ConvTranspose1d` restores it exactly.
//! The input is zero-padded up to a multiple of `4^depth` (1024 samples at the
//! defaults) so every level divides cleanly, then the output is cropped back to
//! the requested length. The spectral branch halves both axes with `ceil`
//! rounding (the input is padded to even extents first) and the decoder crops
//! back to `(n_fft / 2 + 1, frames)` after upsampling.
//!
//! # Weight naming map
//!
//! Every block takes `&Weights` and a name prefix, and the names are the
//! official `htdemucs` state-dict keys. [`expected_weight_names`] is the single
//! source of truth: it returns every key with its exact shape, and both
//! [`HtDemucs::validate_shapes`] and [`synthetic_weights`] are derived from it.
//!
//! | prefix | contents |
//! |---|---|
//! | `encoder.{i}.0.{weight,bias}` | downsampling `Conv1d(8, stride 4, pad 2)`, weight `[C_out, C_in, 8]` |
//! | `encoder.{i}.1.conv1/conv2.{weight,bias}` | residual block convs, `[C, C, 3]`, pad 1 |
//! | `encoder.{i}.1.norm1/norm2.{weight,bias}` | group norm, `[C]` |
//! | `encoder.{i}.1.scale` | LayerScale gain, `[C]` |
//! | `decoder.{i}.0.{weight,bias}` | upsampling `ConvTranspose1d(8, stride 4, pad 2)`, weight `[C_in, C_out, 8]` |
//! | `decoder.{i}.1.*` | residual block, same layout as the encoder's |
//! | `spectral_encoder.{i}.0.*` | `Conv2d(4, stride 2, pad 1)`, weight `[C_out, C_in, 4, 4]` |
//! | `spectral_encoder.{i}.1.*` | residual block, weight `[C, C, 3, 3]` |
//! | `spectral_decoder.{i}.0.*` | `ConvTranspose2d(4, stride 2, pad 1)`, weight `[C_in, C_out, 4, 4]` |
//! | `spectral_decoder.{i}.1.*` | residual block |
//! | `t_proj`, `s_proj` | 1x1 convs into transformer width `[D, C, 1]` / `[D, C, 1, 1]` |
//! | `channel_attn.{l}.t_norm{1,2,3}` | pre-norms around self-attn, cross-attn, FFN |
//! | `channel_attn.{l}.t_self_attn.in_proj_weight` | fused `[3D, D]` q/k/v projection |
//! | `channel_attn.{l}.t_self_attn.{in_proj_bias,out_proj.*}` | biases and output projection |
//! | `channel_attn.{l}.t_cross_attn.*` | same layout, keys/values from the spectral branch |
//! | `channel_attn.{l}.t_linear{1,2}.*` | FFN `[ffn, D]` then `[D, ffn]` |
//! | `channel_attn.{l}.s_*` | spectral-side mirror of the above |
//! | `t_out`, `s_out` | linear projections back to branch widths |
//! | `final.{weight,bias}` | `Conv1d(1)` to `sources * audio_channels`, weight `[8, C, 1]` |
//! | `spec_out.{weight,bias}` | `Conv1d(1)` from the iSTFT waveform to `8`, weight `[8, 2, 1]` |
//!
//! The fused `in_proj_weight` layout (`[Wq; Wk; Wv]` stacked on the output
//! axis) is PyTorch's `nn.MultiheadAttention` layout, so the checkpoint maps
//! without any reordering.

use fs_tensor::Tensor;

use crate::kernels::{
    add_into, conv1d, conv2d, conv_transpose1d, conv_transpose2d, gelu, group_norm, layer_norm,
    linear, multi_head_attention, scale_channels, Rng, A,
};
use crate::safetensors::Weights;
use crate::stft::{istft, stft, stft_frames};

/// Version string reported by [`crate::model_version`] and by the pipeline.
pub const MODEL_VERSION: &str = "htdemucs/demucs-v4";

/// Shape and topology parameters of an HTDemucs model.
///
/// The defaults reproduce the released `htdemucs` checkpoint: 48 base channels
/// doubling five times in the time branch, a 4096/1024 STFT, and a 5-layer
/// 8-head transformer of width 512.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct HtDemucsConfig {
    /// Input/output channels of the audio (stereo).
    pub audio_channels: usize,
    /// Base channel count of the time branch.
    pub channels: usize,
    /// Channel multiplier per time-branch level.
    pub growth: usize,
    /// Number of time-branch levels.
    pub depth: usize,
    /// Number of spectral-branch levels.
    pub spec_depth: usize,
    /// FFT size; must be a power of two.
    pub n_fft: usize,
    /// STFT hop.
    pub hop: usize,
    /// Group norm groups.
    pub groups: usize,
    /// Transformer layers.
    pub transformer_layers: usize,
    /// Transformer attention heads.
    pub transformer_heads: usize,
    /// Transformer model width.
    pub transformer_dim: usize,
    /// Transformer feed-forward width.
    pub ffn_dim: usize,
    /// Number of output stems.
    pub sources: usize,
}

impl Default for HtDemucsConfig {
    fn default() -> Self {
        HtDemucsConfig {
            audio_channels: 2,
            channels: 48,
            growth: 2,
            depth: 5,
            spec_depth: 4,
            n_fft: 4096,
            hop: 1024,
            groups: 4,
            transformer_layers: 5,
            transformer_heads: 8,
            transformer_dim: 512,
            ffn_dim: 2048,
            sources: 4,
        }
    }
}

impl HtDemucsConfig {
    /// Channel count of each time-branch level: `[48, 96, 192, 384, 768]`.
    pub fn time_channels(&self) -> Vec<usize> {
        (0..self.depth)
            .map(|i| self.channels * self.growth.pow(i as u32))
            .collect()
    }

    /// Channel count of each spectral-branch level: `[48, 96, 192, 384]`.
    pub fn spec_channels(&self) -> Vec<usize> {
        (0..self.spec_depth)
            .map(|i| self.channels * self.growth.pow(i as u32))
            .collect()
    }

    /// Number of frequency bins the STFT produces.
    pub fn n_bins(&self) -> usize {
        self.n_fft / 2 + 1
    }

    /// Number of samples the time branch needs to divide evenly through every level.
    ///
    /// Every encoder level strides by 4 (`k = 8, s = 4`), so the product is
    /// `4^depth`, independent of the channel `growth` factor.
    pub fn time_block(&self) -> usize {
        4usize.pow(self.depth as u32)
    }

    /// Padding quantum that keeps both branches exact: `lcm(4^depth, hop)`.
    pub fn align(&self) -> usize {
        lcm(self.time_block(), self.hop.max(1))
    }

    fn check(&self) -> Result<(), ModelError> {
        if self.audio_channels == 0 || self.sources == 0 {
            return Err(ModelError::BadConfig(
                "audio_channels and sources must be > 0",
            ));
        }
        if !self.n_fft.is_power_of_two() || self.n_fft < 8 {
            return Err(ModelError::BadConfig("n_fft must be a power of two >= 8"));
        }
        if self.hop == 0 || self.hop > self.n_fft {
            return Err(ModelError::BadConfig("hop must be in 1..=n_fft"));
        }
        if self.depth == 0 || self.spec_depth == 0 {
            return Err(ModelError::BadConfig("depth and spec_depth must be > 0"));
        }
        if self.transformer_dim % self.transformer_heads != 0 {
            return Err(ModelError::BadConfig(
                "transformer_dim must be divisible by transformer_heads",
            ));
        }
        if self.groups == 0 || self.channels % self.groups != 0 {
            return Err(ModelError::BadConfig(
                "channels must be divisible by groups",
            ));
        }
        Ok(())
    }
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

fn lcm(a: usize, b: usize) -> usize {
    if a == 0 || b == 0 {
        return 0;
    }
    a / gcd(a, b) * b
}

/// Everything that can stop a forward pass or a separation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelError {
    /// A weight the graph needs is not in the checkpoint.
    MissingWeight(String),
    /// A weight is present but its shape does not match the graph.
    WeightShape {
        /// Key in the checkpoint.
        name: String,
        /// Shape the graph requires.
        expected: Vec<usize>,
        /// Shape the checkpoint holds.
        got: Vec<usize>,
    },
    /// The configuration itself is impossible.
    BadConfig(&'static str),
    /// The input tensor is not `[1, 2, T]` (or `[2, T]`) with a usable length.
    BadInput(String),
    /// The chunked pipeline was given inconsistent channel lengths.
    Pipeline(String),
}

impl std::fmt::Display for ModelError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelError::MissingWeight(n) => write!(f, "missing weight {n:?}"),
            ModelError::WeightShape {
                name,
                expected,
                got,
            } => write!(
                f,
                "weight {name:?} has shape {got:?}, expected {expected:?}"
            ),
            ModelError::BadConfig(m) => write!(f, "bad config: {m}"),
            ModelError::BadInput(m) => write!(f, "bad input: {m}"),
            ModelError::Pipeline(m) => write!(f, "pipeline: {m}"),
        }
    }
}

impl std::error::Error for ModelError {}

/// Fetch a weight as a private dense array, mapping "missing" to a typed error.
fn wt(w: &Weights, name: &str) -> Result<A, ModelError> {
    w.require(name)
        .map(A::from_tensor)
        .map_err(|_| ModelError::MissingWeight(name.to_string()))
}

/// `[C, N] -> [N, C]`.
fn transpose2(x: &A) -> A {
    let c = x.s[0];
    let n = x.s[1];
    let mut d = vec![0.0f32; c * n];
    for ci in 0..c {
        for i in 0..n {
            d[i * c + ci] = x.d[ci * n + i];
        }
    }
    A::new(d, vec![n, c])
}

/// `[C, F, T] -> [F * T, C]` token sequence.
fn cft_to_tokens(x: &A) -> A {
    let c = x.s[0];
    let f = x.s[1];
    let t = x.s[2];
    let mut d = vec![0.0f32; c * f * t];
    for ci in 0..c {
        for fi in 0..f {
            for ti in 0..t {
                d[(fi * t + ti) * c + ci] = x.d[(ci * f + fi) * t + ti];
            }
        }
    }
    A::new(d, vec![f * t, c])
}

/// `[F * T, C] -> [C, F, T]`, inverse of [`cft_to_tokens`].
fn tokens_to_cft(x: &A, c: usize, f: usize, t: usize) -> A {
    let mut d = vec![0.0f32; c * f * t];
    for ci in 0..c {
        for fi in 0..f {
            for ti in 0..t {
                d[(ci * f + fi) * t + ti] = x.d[(fi * t + ti) * c + ci];
            }
        }
    }
    A::new(d, vec![c, f, t])
}

/// Zero-pad `[C, H, W]` on the bottom/right to `(h2, w2)`.
fn pad2d(x: &A, h2: usize, w2: usize) -> A {
    let c = x.s[0];
    let h = x.s[1];
    let w = x.s[2];
    if h == h2 && w == w2 {
        return x.clone();
    }
    let mut d = vec![0.0f32; c * h2 * w2];
    for ci in 0..c {
        for hi in 0..h {
            let src = (ci * h + hi) * w;
            let dst = (ci * h2 + hi) * w2;
            d[dst..dst + w].copy_from_slice(&x.d[src..src + w]);
        }
    }
    A::new(d, vec![c, h2, w2])
}

/// Crop `[C, H, W]` to `(h2, w2)`.
fn crop2d(x: &A, h2: usize, w2: usize) -> A {
    let c = x.s[0];
    let h = x.s[1];
    let w = x.s[2];
    let h2 = h2.min(h);
    let w2 = w2.min(w);
    let mut d = vec![0.0f32; c * h2 * w2];
    for ci in 0..c {
        for hi in 0..h2 {
            let src = (ci * h + hi) * w;
            let dst = (ci * h2 + hi) * w2;
            d[dst..dst + w2].copy_from_slice(&x.d[src..src + w2]);
        }
    }
    A::new(d, vec![c, h2, w2])
}

/// Crop the time axis of `[C, T]` to `t2`.
fn crop_time(x: &A, t2: usize) -> A {
    let c = x.s[0];
    let t = x.s[1];
    let t2 = t2.min(t);
    let mut d = vec![0.0f32; c * t2];
    for ci in 0..c {
        d[ci * t2..ci * t2 + t2].copy_from_slice(&x.d[ci * t..ci * t + t2]);
    }
    A::new(d, vec![c, t2])
}

/// Build the weight-name → shape map for `cfg`.
///
/// This is the authoritative description of the checkpoint layout; the
/// forward pass asks for exactly these keys and [`synthetic_weights`] fills
/// exactly these shapes.
pub fn expected_weight_names(cfg: &HtDemucsConfig) -> Vec<(String, Vec<usize>)> {
    let mut out: Vec<(String, Vec<usize>)> = Vec::new();
    let mut push = |name: String, shape: Vec<usize>| out.push((name, shape));

    let tc = cfg.time_channels();
    let d = cfg.transformer_dim;
    let ffn = cfg.ffn_dim;
    let ac = cfg.audio_channels;

    // ---- time encoder -----------------------------------------------------
    for i in 0..cfg.depth {
        let cin = if i == 0 { ac } else { tc[i - 1] };
        let c = tc[i];
        let p = format!("encoder.{i}");
        push(format!("{p}.0.weight"), vec![c, cin, 8]);
        push(format!("{p}.0.bias"), vec![c]);
        push(format!("{p}.1.conv1.weight"), vec![c, c, 3]);
        push(format!("{p}.1.conv1.bias"), vec![c]);
        push(format!("{p}.1.norm1.weight"), vec![c]);
        push(format!("{p}.1.norm1.bias"), vec![c]);
        push(format!("{p}.1.conv2.weight"), vec![c, c, 3]);
        push(format!("{p}.1.conv2.bias"), vec![c]);
        push(format!("{p}.1.norm2.weight"), vec![c]);
        push(format!("{p}.1.norm2.bias"), vec![c]);
        push(format!("{p}.1.scale"), vec![c]);
    }

    // ---- time decoder -----------------------------------------------------
    for i in 0..cfg.depth {
        let cin = tc[cfg.depth - 1 - i];
        let cout = if i + 1 < cfg.depth {
            tc[cfg.depth - 2 - i]
        } else {
            tc[0]
        };
        let p = format!("decoder.{i}");
        push(format!("{p}.0.weight"), vec![cin, cout, 8]);
        push(format!("{p}.0.bias"), vec![cout]);
        push(format!("{p}.1.conv1.weight"), vec![cout, cout, 3]);
        push(format!("{p}.1.conv1.bias"), vec![cout]);
        push(format!("{p}.1.norm1.weight"), vec![cout]);
        push(format!("{p}.1.norm1.bias"), vec![cout]);
        push(format!("{p}.1.conv2.weight"), vec![cout, cout, 3]);
        push(format!("{p}.1.conv2.bias"), vec![cout]);
        push(format!("{p}.1.norm2.weight"), vec![cout]);
        push(format!("{p}.1.norm2.bias"), vec![cout]);
        push(format!("{p}.1.scale"), vec![cout]);
    }

    // ---- spectral encoder / decoder --------------------------------------
    let sc = cfg.spec_channels();
    for i in 0..cfg.spec_depth {
        let cin = if i == 0 { ac * 2 } else { sc[i - 1] };
        let c = sc[i];
        let p = format!("spectral_encoder.{i}");
        push(format!("{p}.0.weight"), vec![c, cin, 4, 4]);
        push(format!("{p}.0.bias"), vec![c]);
        push(format!("{p}.1.conv1.weight"), vec![c, c, 3, 3]);
        push(format!("{p}.1.conv1.bias"), vec![c]);
        push(format!("{p}.1.norm1.weight"), vec![c]);
        push(format!("{p}.1.norm1.bias"), vec![c]);
        push(format!("{p}.1.conv2.weight"), vec![c, c, 3, 3]);
        push(format!("{p}.1.conv2.bias"), vec![c]);
        push(format!("{p}.1.norm2.weight"), vec![c]);
        push(format!("{p}.1.norm2.bias"), vec![c]);
        push(format!("{p}.1.scale"), vec![c]);
    }
    for i in 0..cfg.spec_depth {
        let cin = sc[cfg.spec_depth - 1 - i];
        let cout = if i + 1 < cfg.spec_depth {
            sc[cfg.spec_depth - 2 - i]
        } else {
            ac * 2
        };
        let p = format!("spectral_decoder.{i}");
        push(format!("{p}.0.weight"), vec![cin, cout, 4, 4]);
        push(format!("{p}.0.bias"), vec![cout]);
        push(format!("{p}.1.conv1.weight"), vec![cout, cout, 3, 3]);
        push(format!("{p}.1.conv1.bias"), vec![cout]);
        push(format!("{p}.1.norm1.weight"), vec![cout]);
        push(format!("{p}.1.norm1.bias"), vec![cout]);
        push(format!("{p}.1.conv2.weight"), vec![cout, cout, 3, 3]);
        push(format!("{p}.1.conv2.bias"), vec![cout]);
        push(format!("{p}.1.norm2.weight"), vec![cout]);
        push(format!("{p}.1.norm2.bias"), vec![cout]);
        push(format!("{p}.1.scale"), vec![cout]);
    }

    // ---- branch projections ----------------------------------------------
    push("t_proj.weight".into(), vec![d, tc[cfg.depth - 1], 1]);
    push("t_proj.bias".into(), vec![d]);
    push(
        "s_proj.weight".into(),
        vec![d, sc[cfg.spec_depth - 1], 1, 1],
    );
    push("s_proj.bias".into(), vec![d]);

    // ---- cross-domain transformer ----------------------------------------
    for l in 0..cfg.transformer_layers {
        let p = format!("channel_attn.{l}");
        for side in ["t", "s"] {
            for n in 1..=3 {
                push(format!("{p}.{side}_norm{n}.weight"), vec![d]);
                push(format!("{p}.{side}_norm{n}.bias"), vec![d]);
            }
            for attn in ["self_attn", "cross_attn"] {
                push(format!("{p}.{side}_{attn}.in_proj_weight"), vec![3 * d, d]);
                push(format!("{p}.{side}_{attn}.in_proj_bias"), vec![3 * d]);
                push(format!("{p}.{side}_{attn}.out_proj.weight"), vec![d, d]);
                push(format!("{p}.{side}_{attn}.out_proj.bias"), vec![d]);
            }
            push(format!("{p}.{side}_linear1.weight"), vec![ffn, d]);
            push(format!("{p}.{side}_linear1.bias"), vec![ffn]);
            push(format!("{p}.{side}_linear2.weight"), vec![d, ffn]);
            push(format!("{p}.{side}_linear2.bias"), vec![d]);
        }
    }

    // ---- heads ------------------------------------------------------------
    push("t_out.weight".into(), vec![tc[cfg.depth - 1], d]);
    push("t_out.bias".into(), vec![tc[cfg.depth - 1]]);
    push("s_out.weight".into(), vec![sc[cfg.spec_depth - 1], d]);
    push("s_out.bias".into(), vec![sc[cfg.spec_depth - 1]]);
    push("final.weight".into(), vec![cfg.sources * ac, tc[0], 1]);
    push("final.bias".into(), vec![cfg.sources * ac]);
    push("spec_out.weight".into(), vec![cfg.sources * ac, ac, 1]);
    push("spec_out.bias".into(), vec![cfg.sources * ac]);

    out
}

/// Build a checkpoint whose tensors have the right shapes and harmless values.
///
/// This exists so CI can exercise the whole graph — every convolution, every
/// attention head, both decoders — without shipping 300 MB of weights. The
/// values are deterministic (fixed xorshift seed), small, and shaped so that
/// activations stay bounded: conv and projection weights are uniform in
/// `[-0.05, 0.05]`, norm gains are `1`, biases are `0`, LayerScale gains are
/// `0.1`.
///
/// A model built from these weights is **not** a separator. It proves shapes,
/// connectivity and finiteness, nothing about audio quality.
pub fn synthetic_weights(cfg: &HtDemucsConfig) -> Weights {
    let mut rng = Rng::new(0x5eed_1234_abcd_0001);
    let mut items = Vec::new();
    for (name, shape) in expected_weight_names(cfg) {
        let n: usize = shape.iter().copied().product();
        let data: Vec<f32> = if name.ends_with(".scale") {
            vec![0.1; n]
        } else if name.ends_with(".weight") && shape.len() == 1 {
            vec![1.0; n]
        } else if name.ends_with(".bias") || name.ends_with("in_proj_bias") {
            vec![0.0; n]
        } else {
            (0..n).map(|_| rng.uniform(0.05)).collect()
        };
        items.push((name, Tensor { data, shape }));
    }
    Weights::from_tensors(items)
}

/// The HTDemucs graph.
///
/// The struct itself is stateless — it holds only the configuration, and the
/// weights are passed to [`HtDemucs::forward`] so one instance can drive many
/// checkpoints (and so nothing is hidden in a global).
#[derive(Clone, Debug, Default)]
pub struct HtDemucs {
    cfg: HtDemucsConfig,
}

impl HtDemucs {
    /// Build a model from `cfg`.
    pub fn new(cfg: HtDemucsConfig) -> Result<Self, ModelError> {
        cfg.check()?;
        Ok(HtDemucs { cfg })
    }

    /// The configuration in use.
    pub fn config(&self) -> &HtDemucsConfig {
        &self.cfg
    }

    /// Check that `weights` contains every key the graph needs, with the right shape.
    ///
    /// Run this once after loading a checkpoint: it turns a mid-forward
    /// "missing weight" into a single up-front diagnostic listing every
    /// mismatch.
    pub fn validate_shapes(&self, weights: &Weights) -> Result<(), ModelError> {
        for (name, shape) in expected_weight_names(&self.cfg) {
            let t = weights
                .get(&name)
                .ok_or_else(|| ModelError::MissingWeight(name.clone()))?;
            if t.shape != shape {
                return Err(ModelError::WeightShape {
                    name,
                    expected: shape,
                    got: t.shape.clone(),
                });
            }
        }
        Ok(())
    }

    /// Run the model.
    ///
    /// `x` is `[1, 2, T]` (a `[2, T]` input is treated as a batch of one) and
    /// the result is `[1, sources, 2, T]` — the four stems, channel-interleaved
    /// per source, cropped back to the input length.
    ///
    /// Any positive `T` is accepted. Inputs shorter than the model's alignment
    /// (`4^depth` samples, 1024 at the defaults) are zero-padded up to it and
    /// the result is cropped back, so a very short buffer comes back mostly
    /// silent — that is the padding, not a bug. Use the
    /// [`crate::pipeline`] for anything shorter than one segment.
    pub fn forward(&self, x: &Tensor, weights: &Weights) -> Result<Tensor, ModelError> {
        let (b, ch, t) = match x.shape.len() {
            3 => (x.shape[0], x.shape[1], x.shape[2]),
            2 => (1, x.shape[0], x.shape[1]),
            n => {
                return Err(ModelError::BadInput(format!(
                    "expected rank 2 or 3, got {n}"
                )))
            }
        };
        if b == 0 {
            return Err(ModelError::BadInput("empty batch".into()));
        }
        if ch != self.cfg.audio_channels {
            return Err(ModelError::BadInput(format!(
                "expected {} channels, got {ch}",
                self.cfg.audio_channels
            )));
        }
        let need = x
            .data
            .len()
            .checked_div(b * ch)
            .ok_or_else(|| ModelError::BadInput("zero-sized input".into()))?;
        if need != t {
            return Err(ModelError::BadInput(format!(
                "data length {} does not match shape {:?}",
                x.data.len(),
                x.shape
            )));
        }
        if t == 0 {
            return Err(ModelError::BadInput("zero-length input".into()));
        }

        let ac = self.cfg.audio_channels;
        let per_batch = ch * t;
        let mut out = A::zeros(&[b, self.cfg.sources, ac, t]);
        for bi in 0..b {
            let sl = &x.data[bi * per_batch..(bi + 1) * per_batch];
            let mono = A::new(sl.to_vec(), vec![ac, t]);
            let y = self.forward_one(&mono, weights)?;
            let base = bi * self.cfg.sources * ac * t;
            out.d[base..base + self.cfg.sources * ac * t].copy_from_slice(&y.d);
        }
        Ok(out.to_tensor())
    }

    /// One residual block: `x + scale * norm2(conv2(gelu(norm1(conv1(x)))))`.
    fn residual_1d(&self, x: &A, prefix: &str, w: &Weights) -> Result<A, ModelError> {
        let c = x.s[0];
        let c1w = wt(w, &format!("{prefix}.conv1.weight"))?;
        let c1b = wt(w, &format!("{prefix}.conv1.bias"))?;
        let n1g = wt(w, &format!("{prefix}.norm1.weight"))?;
        let n1b = wt(w, &format!("{prefix}.norm1.bias"))?;
        let c2w = wt(w, &format!("{prefix}.conv2.weight"))?;
        let c2b = wt(w, &format!("{prefix}.conv2.bias"))?;
        let n2g = wt(w, &format!("{prefix}.norm2.weight"))?;
        let n2b = wt(w, &format!("{prefix}.norm2.bias"))?;
        let scale = wt(w, &format!("{prefix}.scale"))?;

        let y = conv1d(x, &c1w, Some(&c1b), 1, 1);
        let y = group_norm(&y, &n1g, &n1b, self.cfg.groups, 1e-5);
        let y = gelu(&y);
        let y = conv1d(&y, &c2w, Some(&c2b), 1, 1);
        let mut y = group_norm(&y, &n2g, &n2b, self.cfg.groups, 1e-5);
        debug_assert_eq!(y.s[0], c);
        scale_channels(&mut y, &scale.d);

        let mut out = x.clone();
        add_into(&mut out.d, &y.d);
        Ok(out)
    }

    /// The 2-D twin of [`HtDemucs::residual_1d`].
    fn residual_2d(&self, x: &A, prefix: &str, w: &Weights) -> Result<A, ModelError> {
        let c1w = wt(w, &format!("{prefix}.conv1.weight"))?;
        let c1b = wt(w, &format!("{prefix}.conv1.bias"))?;
        let n1g = wt(w, &format!("{prefix}.norm1.weight"))?;
        let n1b = wt(w, &format!("{prefix}.norm1.bias"))?;
        let c2w = wt(w, &format!("{prefix}.conv2.weight"))?;
        let c2b = wt(w, &format!("{prefix}.conv2.bias"))?;
        let n2g = wt(w, &format!("{prefix}.norm2.weight"))?;
        let n2b = wt(w, &format!("{prefix}.norm2.bias"))?;
        let scale = wt(w, &format!("{prefix}.scale"))?;

        let y = conv2d(x, &c1w, Some(&c1b), (1, 1), (1, 1));
        let y = group_norm(&y, &n1g, &n1b, self.cfg.groups, 1e-5);
        let y = gelu(&y);
        let y = conv2d(&y, &c2w, Some(&c2b), (1, 1), (1, 1));
        let mut y = group_norm(&y, &n2g, &n2b, self.cfg.groups, 1e-5);
        scale_channels(&mut y, &scale.d);

        let mut out = x.clone();
        add_into(&mut out.d, &y.d);
        Ok(out)
    }

    /// Forward for a single `[2, T]` item. Returns `[sources, 2, T]`.
    fn forward_one(&self, x: &A, w: &Weights) -> Result<A, ModelError> {
        let cfg = &self.cfg;
        let ac = cfg.audio_channels;
        let t = x.s[1];
        let align = cfg.align();
        let t_pad = if t % align == 0 {
            t
        } else {
            (t / align + 1) * align
        };

        // Zero-pad so every downsample divides exactly and the STFT sees a
        // whole number of hops.
        let mut padded = A::zeros(&[ac, t_pad]);
        for c in 0..ac {
            padded.d[c * t_pad..c * t_pad + t].copy_from_slice(&x.d[c * t..c * t + t]);
        }

        // ---------------- time encoder ----------------
        let tc = cfg.time_channels();
        let mut h = padded.clone();
        let mut skips: Vec<A> = Vec::with_capacity(cfg.depth);
        for i in 0..cfg.depth {
            let p = format!("encoder.{i}");
            let cw = wt(w, &format!("{p}.0.weight"))?;
            let cb = wt(w, &format!("{p}.0.bias"))?;
            h = conv1d(&h, &cw, Some(&cb), 4, 2);
            if h.s[1] == 0 {
                return Err(ModelError::BadInput("time branch collapsed".into()));
            }
            h = self.residual_1d(&h, &format!("{p}.1"), w)?;
            skips.push(h.clone());
        }
        debug_assert_eq!(h.s[0], tc[cfg.depth - 1]);

        // ---------------- spectral encoder ----------------
        let nbins = cfg.n_bins();
        let frames = stft_frames(t_pad, cfg.hop);
        let mut spec = A::zeros(&[ac * 2, nbins, frames]);
        for c in 0..ac {
            let (re, im) = stft(&padded.d[c * t_pad..c * t_pad + t_pad], cfg.n_fft, cfg.hop);
            spec.d[(2 * c) * nbins * frames..(2 * c) * nbins * frames + nbins * frames]
                .copy_from_slice(&re);
            spec.d[(2 * c + 1) * nbins * frames..(2 * c + 1) * nbins * frames + nbins * frames]
                .copy_from_slice(&im);
        }

        let sc = cfg.spec_channels();
        let mut s = spec;
        for i in 0..cfg.spec_depth {
            let (h0, w0) = (s.s[1], s.s[2]);
            // Pad to even extents so the k=4/s=2/p=1 conv yields exactly ceil(n/2).
            let h1 = h0 + (h0 & 1);
            let w1 = w0 + (w0 & 1);
            if h1 != h0 || w1 != w0 {
                s = pad2d(&s, h1, w1);
            }
            let p = format!("spectral_encoder.{i}");
            let cw = wt(w, &format!("{p}.0.weight"))?;
            let cb = wt(w, &format!("{p}.0.bias"))?;
            s = conv2d(&s, &cw, Some(&cb), (2, 2), (1, 1));
            s = self.residual_2d(&s, &format!("{p}.1"), w)?;
        }
        debug_assert_eq!(s.s[0], sc[cfg.spec_depth - 1]);
        let (f4, t4) = (s.s[1], s.s[2]);

        // ---------------- tokens ----------------
        let dim = cfg.transformer_dim;
        let tpw = wt(w, "t_proj.weight")?;
        let tpb = wt(w, "t_proj.bias")?;
        let nt = h.s[1];
        let tproj = conv1d(&h, &tpw, Some(&tpb), 1, 0);
        let mut tt = transpose2(&tproj);
        debug_assert_eq!(tt.s, vec![nt, dim]);

        let spw = wt(w, "s_proj.weight")?;
        let spb = wt(w, "s_proj.bias")?;
        let sp = conv2d(&s, &spw, Some(&spb), (1, 1), (0, 0));
        let mut ss = cft_to_tokens(&sp);
        let ns = ss.s[0];
        debug_assert_eq!(ss.s, vec![ns, dim]);

        // ---------------- cross-domain transformer ----------------
        let heads = cfg.transformer_heads;
        for l in 0..cfg.transformer_layers {
            let p = format!("channel_attn.{l}");

            // time self-attention
            let g = wt(w, &format!("{p}.t_norm1.weight"))?;
            let b = wt(w, &format!("{p}.t_norm1.bias"))?;
            let xn = layer_norm(&tt, &g, &b, 1e-5);
            let a = multi_head_attention(
                &xn,
                &xn,
                &wt(w, &format!("{p}.t_self_attn.in_proj_weight"))?,
                &wt(w, &format!("{p}.t_self_attn.in_proj_bias"))?,
                &wt(w, &format!("{p}.t_self_attn.out_proj.weight"))?,
                &wt(w, &format!("{p}.t_self_attn.out_proj.bias"))?,
                heads,
            );
            add_into(&mut tt.d, &a.d);

            // time <- spectral
            let g = wt(w, &format!("{p}.t_norm2.weight"))?;
            let b = wt(w, &format!("{p}.t_norm2.bias"))?;
            let xn = layer_norm(&tt, &g, &b, 1e-5);
            let a = multi_head_attention(
                &xn,
                &ss,
                &wt(w, &format!("{p}.t_cross_attn.in_proj_weight"))?,
                &wt(w, &format!("{p}.t_cross_attn.in_proj_bias"))?,
                &wt(w, &format!("{p}.t_cross_attn.out_proj.weight"))?,
                &wt(w, &format!("{p}.t_cross_attn.out_proj.bias"))?,
                heads,
            );
            add_into(&mut tt.d, &a.d);

            // time FFN
            let g = wt(w, &format!("{p}.t_norm3.weight"))?;
            let b = wt(w, &format!("{p}.t_norm3.bias"))?;
            let xn = layer_norm(&tt, &g, &b, 1e-5);
            let f = linear(
                &xn,
                &wt(w, &format!("{p}.t_linear1.weight"))?,
                &wt(w, &format!("{p}.t_linear1.bias"))?,
            );
            let f = gelu(&f);
            let f = linear(
                &f,
                &wt(w, &format!("{p}.t_linear2.weight"))?,
                &wt(w, &format!("{p}.t_linear2.bias"))?,
            );
            add_into(&mut tt.d, &f.d);

            // spectral self-attention
            let g = wt(w, &format!("{p}.s_norm1.weight"))?;
            let b = wt(w, &format!("{p}.s_norm1.bias"))?;
            let xn = layer_norm(&ss, &g, &b, 1e-5);
            let a = multi_head_attention(
                &xn,
                &xn,
                &wt(w, &format!("{p}.s_self_attn.in_proj_weight"))?,
                &wt(w, &format!("{p}.s_self_attn.in_proj_bias"))?,
                &wt(w, &format!("{p}.s_self_attn.out_proj.weight"))?,
                &wt(w, &format!("{p}.s_self_attn.out_proj.bias"))?,
                heads,
            );
            add_into(&mut ss.d, &a.d);

            // spectral <- time
            let g = wt(w, &format!("{p}.s_norm2.weight"))?;
            let b = wt(w, &format!("{p}.s_norm2.bias"))?;
            let xn = layer_norm(&ss, &g, &b, 1e-5);
            let a = multi_head_attention(
                &xn,
                &tt,
                &wt(w, &format!("{p}.s_cross_attn.in_proj_weight"))?,
                &wt(w, &format!("{p}.s_cross_attn.in_proj_bias"))?,
                &wt(w, &format!("{p}.s_cross_attn.out_proj.weight"))?,
                &wt(w, &format!("{p}.s_cross_attn.out_proj.bias"))?,
                heads,
            );
            add_into(&mut ss.d, &a.d);

            // spectral FFN
            let g = wt(w, &format!("{p}.s_norm3.weight"))?;
            let b = wt(w, &format!("{p}.s_norm3.bias"))?;
            let xn = layer_norm(&ss, &g, &b, 1e-5);
            let f = linear(
                &xn,
                &wt(w, &format!("{p}.s_linear1.weight"))?,
                &wt(w, &format!("{p}.s_linear1.bias"))?,
            );
            let f = gelu(&f);
            let f = linear(
                &f,
                &wt(w, &format!("{p}.s_linear2.weight"))?,
                &wt(w, &format!("{p}.s_linear2.bias"))?,
            );
            add_into(&mut ss.d, &f.d);
        }

        // ---------------- back to branch space ----------------
        let tt = linear(&tt, &wt(w, "t_out.weight")?, &wt(w, "t_out.bias")?);
        let th = transpose2(&tt);
        debug_assert_eq!(th.s, vec![tc[cfg.depth - 1], nt]);

        let ss = linear(&ss, &wt(w, "s_out.weight")?, &wt(w, "s_out.bias")?);
        let mut s = tokens_to_cft(&ss, sc[cfg.spec_depth - 1], f4, t4);

        // ---------------- spectral decoder ----------------
        for i in 0..cfg.spec_depth {
            let p = format!("spectral_decoder.{i}");
            let cw = wt(w, &format!("{p}.0.weight"))?;
            let cb = wt(w, &format!("{p}.0.bias"))?;
            s = conv_transpose2d(&s, &cw, Some(&cb), (2, 2), (1, 1), (0, 0));
            s = self.residual_2d(&s, &format!("{p}.1"), w)?;
        }
        let s = crop2d(&s, nbins, frames);

        // ---------------- spectral branch waveform ----------------
        let mut spec_wave = A::zeros(&[ac, t_pad]);
        for c in 0..ac {
            let base = (2 * c) * nbins * frames;
            let re: Vec<f32> = s.d[base..base + nbins * frames].to_vec();
            let base_i = (2 * c + 1) * nbins * frames;
            let im: Vec<f32> = s.d[base_i..base_i + nbins * frames].to_vec();
            let y = istft(&re, &im, cfg.n_fft, cfg.hop, t_pad);
            spec_wave.d[c * t_pad..c * t_pad + t_pad].copy_from_slice(&y);
        }
        let spec_out = conv1d(
            &spec_wave,
            &wt(w, "spec_out.weight")?,
            Some(&wt(w, "spec_out.bias")?),
            1,
            0,
        );

        // ---------------- time decoder ----------------
        let mut x = th;
        for d in 0..cfg.depth {
            let p = format!("decoder.{d}");
            let cw = wt(w, &format!("{p}.0.weight"))?;
            let cb = wt(w, &format!("{p}.0.bias"))?;
            x = conv_transpose1d(&x, &cw, Some(&cb), 4, 2, 0);
            if d + 1 < cfg.depth {
                let si = cfg.depth - 2 - d;
                if x.d.len() == skips[si].d.len() {
                    add_into(&mut x.d, &skips[si].d);
                } else {
                    return Err(ModelError::Pipeline(format!(
                        "skip {si} has {} elements, decoder level {d} has {}",
                        skips[si].d.len(),
                        x.d.len()
                    )));
                }
            }
            x = self.residual_1d(&x, &format!("{p}.1"), w)?;
        }
        debug_assert_eq!(x.s, vec![tc[0], t_pad]);
        let mut out = conv1d(
            &x,
            &wt(w, "final.weight")?,
            Some(&wt(w, "final.bias")?),
            1,
            0,
        );

        // ---------------- fuse branches ----------------
        add_into(&mut out.d, &spec_out.d);
        let out = crop_time(&out, t);
        Ok(out.reshaped(&[cfg.sources, ac, t]))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn model() -> HtDemucs {
        HtDemucs::new(HtDemucsConfig::default()).expect("default config")
    }

    /// Same topology, tiny widths: exercises every code path in milliseconds so
    /// the edge-case tests do not pay for the real channel counts. The one test
    /// that must use the released topology (`forward_produces_finite_stems...`)
    /// builds `HtDemucsConfig::default()` directly.
    fn small_config() -> HtDemucsConfig {
        HtDemucsConfig {
            channels: 8,
            growth: 2,
            depth: 5,
            spec_depth: 4,
            n_fft: 512,
            hop: 128,
            groups: 2,
            transformer_layers: 2,
            transformer_heads: 2,
            transformer_dim: 32,
            ffn_dim: 64,
            ..HtDemucsConfig::default()
        }
    }

    #[test]
    fn default_config_matches_released_topology() {
        let c = HtDemucsConfig::default();
        assert_eq!(c.time_channels(), vec![48, 96, 192, 384, 768]);
        assert_eq!(c.spec_channels(), vec![48, 96, 192, 384]);
        assert_eq!(c.n_bins(), 2049);
        assert_eq!(c.time_block(), 1024);
        assert_eq!(c.align(), 1024);
        assert_eq!(c.transformer_dim, 512);
        assert_eq!(c.transformer_heads, 8);
        assert_eq!(c.transformer_layers, 5);
        assert_eq!(c.n_fft, 4096);
        assert_eq!(c.hop, 1024);
    }

    #[test]
    fn weight_name_map_is_complete_and_consistent() {
        let c = HtDemucsConfig::default();
        let names = expected_weight_names(&c);
        assert!(!names.is_empty());

        // No duplicates.
        let mut sorted: Vec<&str> = names.iter().map(|(n, _)| n.as_str()).collect();
        sorted.sort_unstable();
        let mut dedup = sorted.clone();
        dedup.dedup();
        assert_eq!(sorted.len(), dedup.len(), "duplicate weight names");

        // Every shape's element count is its product, and nothing is empty.
        for (n, s) in &names {
            assert!(!s.is_empty(), "{n} has no shape");
            assert!(s.iter().all(|d| *d > 0), "{n} has a zero dimension");
        }

        // Spot-check the official-style names the spec calls out.
        let find = |k: &str| names.iter().find(|(n, _)| n == k).map(|(_, s)| s.clone());
        assert_eq!(find("encoder.0.0.weight"), Some(vec![48, 2, 8]));
        assert_eq!(find("encoder.0.0.bias"), Some(vec![48]));
        assert_eq!(find("encoder.4.0.weight"), Some(vec![768, 384, 8]));
        assert_eq!(find("decoder.0.0.weight"), Some(vec![768, 384, 8]));
        assert_eq!(find("decoder.4.0.weight"), Some(vec![48, 48, 8]));
        assert_eq!(find("spectral_encoder.0.0.weight"), Some(vec![48, 4, 4, 4]));
        assert_eq!(
            find("channel_attn.0.t_self_attn.in_proj_weight"),
            Some(vec![1536, 512])
        );
        assert_eq!(
            find("channel_attn.4.s_cross_attn.out_proj.weight"),
            Some(vec![512, 512])
        );
        assert_eq!(find("final.weight"), Some(vec![8, 48, 1]));
        assert_eq!(find("spec_out.weight"), Some(vec![8, 2, 1]));
    }

    #[test]
    fn synthetic_weights_validate() {
        let m = model();
        let w = synthetic_weights(&HtDemucsConfig::default());
        m.validate_shapes(&w)
            .expect("synthetic weights must match the graph");
        // Every tensor is finite.
        for name in w.names() {
            assert!(
                !w.get(name).unwrap().data.iter().any(|v| !v.is_finite()),
                "{name} holds non-finite values"
            );
        }
    }

    #[test]
    fn forward_produces_finite_stems_of_the_right_shape() {
        let m = model();
        let w = synthetic_weights(&HtDemucsConfig::default());

        // 1024 = 4^5 is the shortest input the five stride-4 levels accept.
        let t = 1024usize;
        let mut rng = Rng::new(99);
        let data: Vec<f32> = (0..2 * t).map(|_| rng.uniform(0.5)).collect();
        let x = Tensor {
            data,
            shape: vec![1, 2, t],
        };

        let y = m.forward(&x, &w).expect("forward");
        assert_eq!(y.shape, vec![1, 4, 2, t]);
        assert_eq!(y.data.len(), 4 * 2 * t);
        assert!(
            y.data.iter().all(|v| v.is_finite()),
            "forward produced non-finite values"
        );
        // A random-weight model is not silent; something must move.
        let energy: f32 = y.data.iter().map(|v| v * v).sum();
        assert!(energy > 0.0, "forward produced all zeros");
    }

    #[test]
    fn forward_accepts_unbatched_input() {
        let cfg = small_config();
        let m = HtDemucs::new(cfg.clone()).unwrap();
        let w = synthetic_weights(&cfg);
        let t = 1024usize;
        let x = Tensor {
            data: vec![0.1; 2 * t],
            shape: vec![2, t],
        };
        let y = m.forward(&x, &w).expect("forward");
        assert_eq!(y.shape, vec![1, 4, 2, t]);
    }

    #[test]
    fn forward_length_is_preserved_for_unaligned_input() {
        let cfg = small_config();
        let m = HtDemucs::new(cfg.clone()).unwrap();
        let w = synthetic_weights(&cfg);
        // Not a multiple of the alignment: the model pads internally and crops back.
        let t = 1500usize;
        let x = Tensor {
            data: vec![0.01; 2 * t],
            shape: vec![1, 2, t],
        };
        let y = m.forward(&x, &w).expect("forward");
        assert_eq!(y.shape, vec![1, 4, 2, t]);
        assert!(y.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn forward_rejects_wrong_input() {
        let m = model();
        let w = synthetic_weights(&HtDemucsConfig::default());
        assert!(matches!(
            m.forward(
                &Tensor {
                    data: vec![0.0; 2 * 2048],
                    shape: vec![1, 1, 2 * 2048]
                },
                &w
            )
            .unwrap_err(),
            ModelError::BadInput(_)
        ));
        // Data length that disagrees with the shape.
        assert!(matches!(
            m.forward(
                &Tensor {
                    data: vec![0.0; 9],
                    shape: vec![1, 2, 5]
                },
                &w
            )
            .unwrap_err(),
            ModelError::BadInput(_)
        ));
        // Empty input.
        assert!(matches!(
            m.forward(
                &Tensor {
                    data: Vec::new(),
                    shape: vec![1, 2, 0]
                },
                &w
            )
            .unwrap_err(),
            ModelError::BadInput(_)
        ));
        assert!(matches!(
            m.forward(
                &Tensor {
                    data: vec![0.0; 4],
                    shape: vec![4]
                },
                &w
            )
            .unwrap_err(),
            ModelError::BadInput(_)
        ));
    }

    #[test]
    fn missing_weight_is_an_error_not_a_panic() {
        let cfg = small_config();
        let m = HtDemucs::new(cfg.clone()).unwrap();
        let w0 = synthetic_weights(&cfg);
        let w = Weights::from_tensors(
            w0.names()
                .into_iter()
                .filter(|n| *n != "channel_attn.1.t_self_attn.in_proj_weight")
                .map(|n| (n.to_string(), w0.get(n).unwrap().clone()))
                .collect::<Vec<_>>(),
        );
        let err = m
            .forward(
                &Tensor {
                    data: vec![0.0; 2 * 1024],
                    shape: vec![1, 2, 1024],
                },
                &w,
            )
            .unwrap_err();
        assert_eq!(
            err,
            ModelError::MissingWeight("channel_attn.1.t_self_attn.in_proj_weight".into())
        );
        assert!(m.validate_shapes(&w).is_err());
    }

    #[test]
    fn wrong_shaped_weight_is_reported() {
        let m = model();
        let mut w = synthetic_weights(&HtDemucsConfig::default());
        w.insert(
            "final.weight",
            Tensor {
                data: vec![0.0; 8 * 48 * 2],
                shape: vec![8, 48, 2],
            },
        );
        match m.validate_shapes(&w).unwrap_err() {
            ModelError::WeightShape {
                name,
                expected,
                got,
            } => {
                assert_eq!(name, "final.weight");
                assert_eq!(expected, vec![8, 48, 1]);
                assert_eq!(got, vec![8, 48, 2]);
            }
            other => panic!("expected WeightShape, got {other:?}"),
        }
    }

    #[test]
    fn bad_config_is_rejected() {
        let mut c = HtDemucsConfig::default();
        c.transformer_dim = 500; // not divisible by 8 heads
        assert!(HtDemucs::new(c).is_err());

        let mut c = HtDemucsConfig::default();
        c.n_fft = 4000; // not a power of two
        assert!(HtDemucs::new(c).is_err());

        let mut c = HtDemucsConfig::default();
        c.hop = 0;
        assert!(HtDemucs::new(c).is_err());

        let mut c = HtDemucsConfig::default();
        c.groups = 5; // 48 is not divisible by 5
        assert!(HtDemucs::new(c).is_err());

        let mut c = HtDemucsConfig::default();
        c.sources = 0;
        assert!(HtDemucs::new(c).is_err());
    }

    #[test]
    fn reshape_helpers_round_trip() {
        let c = 3;
        let f = 5;
        let t = 7;
        let mut rng = Rng::new(5);
        let x = A::new(
            (0..c * f * t).map(|_| rng.uniform(1.0)).collect(),
            vec![c, f, t],
        );
        let tokens = cft_to_tokens(&x);
        assert_eq!(tokens.s, vec![f * t, c]);
        let back = tokens_to_cft(&tokens, c, f, t);
        assert_eq!(back.s, vec![c, f, t]);
        assert_eq!(back.d, x.d);

        let tr = transpose2(&A::new(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![2, 3]));
        assert_eq!(tr.s, vec![3, 2]);
        assert_eq!(tr.d, vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    }

    #[test]
    fn pad_and_crop_helpers() {
        let x = A::new(vec![1.0, 2.0, 3.0, 4.0], vec![1, 2, 2]);
        let p = pad2d(&x, 3, 4);
        assert_eq!(p.s, vec![1, 3, 4]);
        assert_eq!(p.d[0], 1.0);
        assert_eq!(p.d[1], 2.0);
        assert_eq!(p.d[2], 0.0);
        let c = crop2d(&p, 2, 2);
        assert_eq!(c.d, x.d);

        let y = A::new(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let z = crop_time(&y, 1);
        assert_eq!(z.s, vec![2, 1]);
        assert_eq!(z.d, vec![1.0, 3.0]);
    }

    #[test]
    fn lcm_helper() {
        assert_eq!(lcm(1024, 1024), 1024);
        assert_eq!(lcm(4, 6), 12);
        assert_eq!(lcm(0, 5), 0);
        assert_eq!(gcd(12, 18), 6);
    }
}
