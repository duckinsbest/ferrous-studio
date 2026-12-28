//! Dense numeric kernels used by the model.
//!
//! `fs-tensor` owns the `Tensor` container (a flat row-major `Vec<f32>` plus a
//! shape). The layers below are implemented here in terms of a private
//! [`A`] view so the model's numerics do not depend on the state of the
//! `fs-tensor` primitive layer while that crate is still settling, and so each
//! kernel has a single, auditable loop nest.
//!
//! Every kernel is plain scalar Rust: no SIMD intrinsics, no `unsafe`, no
//! threads. Correctness and determinism matter more than throughput here — the
//! hot path for real use is the chunked pipeline, not a single 7.8 s segment.

use fs_tensor::Tensor;

/// A private dense array: flat row-major data plus its shape.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct A {
    /// Flat storage, row-major.
    pub d: Vec<f32>,
    /// Extents, outermost first.
    pub s: Vec<usize>,
}

impl A {
    /// Wrap a buffer and shape. No validation: callers are internal.
    pub fn new(d: Vec<f32>, s: Vec<usize>) -> Self {
        A { d, s }
    }

    /// Zero-filled array of `s`.
    pub fn zeros(s: &[usize]) -> Self {
        let n = s.iter().copied().product::<usize>();
        A {
            d: vec![0.0; n],
            s: s.to_vec(),
        }
    }

    /// Borrow the data of a tensor.
    pub fn from_tensor(t: &Tensor) -> Self {
        A {
            d: t.data.clone(),
            s: t.shape.clone(),
        }
    }

    /// Copy into a tensor.
    pub fn to_tensor(&self) -> Tensor {
        Tensor {
            data: self.d.clone(),
            shape: self.s.clone(),
        }
    }

    /// Reshape without copying (element count must match).
    pub fn reshaped(&self, s: &[usize]) -> A {
        debug_assert_eq!(
            self.d.len(),
            s.iter().copied().product::<usize>(),
            "reshape element count"
        );
        A {
            d: self.d.clone(),
            s: s.to_vec(),
        }
    }
}

/// Elementwise add of two equal-length buffers.
pub(crate) fn add_into(dst: &mut [f32], src: &[f32]) {
    debug_assert_eq!(dst.len(), src.len());
    for (d, s) in dst.iter_mut().zip(src.iter()) {
        *d += *s;
    }
}

/// Multiply `x` by a per-channel gain of length `channels`.
pub(crate) fn scale_channels(x: &mut A, gain: &[f32]) {
    let ch = x.s[0];
    debug_assert_eq!(gain.len(), ch);
    let spatial: usize = x.s[1..].iter().copied().product();
    for c in 0..ch {
        let g = gain[c];
        for i in 0..spatial {
            x.d[c * spatial + i] *= g;
        }
    }
}

/// Reference 1-D convolution over the last axis of a `[C_in, L]` array.
///
/// Weight layout is PyTorch's `[C_out, C_in, K]`; `bias` is `[C_out]`. This is
/// the straight-line version every shape is checked against; the production
/// path is [`conv1d`], which lowers to `fs-tensor`'s im2col matmul.
#[allow(dead_code)] // the reference the shared kernel is checked against
pub(crate) fn conv1d_scalar(x: &A, w: &A, bias: Option<&A>, stride: usize, pad: usize) -> A {
    let cin = x.s[0];
    let lin = x.s[1];
    let cout = w.s[0];
    let k = w.s[2];
    debug_assert_eq!(w.s[1], cin, "conv1d: input channels");

    let padded = lin + 2 * pad;
    let lout = if padded >= k {
        (padded - k) / stride + 1
    } else {
        0
    };
    let mut out = A::zeros(&[cout, lout]);
    if lout == 0 {
        return out;
    }

    for co in 0..cout {
        let base_out = co * lout;
        for j in 0..lout {
            let mut acc = bias.map(|b| b.d[co]).unwrap_or(0.0);
            let start = j * stride;
            for ci in 0..cin {
                let xrow = ci * lin;
                let wrow = (co * cin + ci) * k;
                for kk in 0..k {
                    let src = start + kk;
                    if src < pad {
                        continue;
                    }
                    let src = src - pad;
                    if src >= lin {
                        continue;
                    }
                    acc += x.d[xrow + src] * w.d[wrow + kk];
                }
            }
            out.d[base_out + j] = acc;
        }
    }
    out
}

/// Reference transposed 1-D convolution. See [`conv_transpose1d`].
///
/// Weight layout is PyTorch's `[C_in, C_out, K]`; output length is
/// `(L - 1) * stride + K - 2 * pad + out_pad`.
#[allow(dead_code)]
pub(crate) fn conv_transpose1d_scalar(
    x: &A,
    w: &A,
    bias: Option<&A>,
    stride: usize,
    pad: usize,
    out_pad: usize,
) -> A {
    let cin = x.s[0];
    let lin = x.s[1];
    let cout = w.s[1];
    let k = w.s[2];
    debug_assert_eq!(w.s[0], cin, "conv_transpose1d: input channels");

    let base = lin.saturating_sub(1) * stride + k + out_pad;
    let lout = base.saturating_sub(2 * pad);
    let mut out = A::zeros(&[cout, lout]);
    if lout == 0 {
        return out;
    }

    for ci in 0..cin {
        for i in 0..lin {
            let xv = x.d[ci * lin + i];
            if xv == 0.0 {
                continue;
            }
            let wrow = ci * cout * k;
            let dst0 = i * stride;
            for co in 0..cout {
                let orow = co * lout;
                for kk in 0..k {
                    let pos = dst0 + kk;
                    if pos < pad {
                        continue;
                    }
                    let pos = pos - pad;
                    if pos >= lout {
                        continue;
                    }
                    out.d[orow + pos] += xv * w.d[wrow + co * k + kk];
                }
            }
        }
    }

    if let Some(b) = bias {
        for co in 0..cout {
            let v = b.d[co];
            for j in 0..lout {
                out.d[co * lout + j] += v;
            }
        }
    }
    out
}

/// Reference 2-D convolution. See [`conv2d`].
///
/// Weight layout is `[C_out, C_in, KH, KW]`; `bias` is `[C_out]`. Padding is
/// symmetric in both spatial axes.
#[allow(dead_code)]
pub(crate) fn conv2d_scalar(
    x: &A,
    w: &A,
    bias: Option<&A>,
    stride: (usize, usize),
    pad: (usize, usize),
) -> A {
    let cin = x.s[0];
    let h = x.s[1];
    let wid = x.s[2];
    let cout = w.s[0];
    let kh = w.s[2];
    let kw = w.s[3];
    debug_assert_eq!(w.s[1], cin, "conv2d: input channels");

    let ph = h + 2 * pad.0;
    let pw = wid + 2 * pad.1;
    let ho = if ph >= kh {
        (ph - kh) / stride.0 + 1
    } else {
        0
    };
    let wo = if pw >= kw {
        (pw - kw) / stride.1 + 1
    } else {
        0
    };
    let mut out = A::zeros(&[cout, ho, wo]);
    if ho == 0 || wo == 0 {
        return out;
    }

    for co in 0..cout {
        let obase = co * ho * wo;
        for oh in 0..ho {
            for ow in 0..wo {
                let mut acc = bias.map(|b| b.d[co]).unwrap_or(0.0);
                let h0 = oh * stride.0;
                let w0 = ow * stride.1;
                for ci in 0..cin {
                    let xbase = ci * h * wid;
                    let wbase = (co * cin + ci) * kh * kw;
                    for i in 0..kh {
                        let sh = h0 + i;
                        if sh < pad.0 {
                            continue;
                        }
                        let sh = sh - pad.0;
                        if sh >= h {
                            continue;
                        }
                        for j in 0..kw {
                            let sw = w0 + j;
                            if sw < pad.1 {
                                continue;
                            }
                            let sw = sw - pad.1;
                            if sw >= wid {
                                continue;
                            }
                            acc += x.d[xbase + sh * wid + sw] * w.d[wbase + i * kw + j];
                        }
                    }
                }
                out.d[obase + oh * wo + ow] = acc;
            }
        }
    }
    out
}

/// Reference transposed 2-D convolution. See [`conv_transpose2d`].
///
/// Weight layout is `[C_in, C_out, KH, KW]` (PyTorch's `ConvTranspose2d`).
#[allow(dead_code)]
pub(crate) fn conv_transpose2d_scalar(
    x: &A,
    w: &A,
    bias: Option<&A>,
    stride: (usize, usize),
    pad: (usize, usize),
    out_pad: (usize, usize),
) -> A {
    let cin = x.s[0];
    let h = x.s[1];
    let wid = x.s[2];
    let cout = w.s[1];
    let kh = w.s[2];
    let kw = w.s[3];
    debug_assert_eq!(w.s[0], cin, "conv_transpose2d: input channels");

    let ho = h.saturating_sub(1) * stride.0 + kh + out_pad.0;
    let wo = wid.saturating_sub(1) * stride.1 + kw + out_pad.1;
    let ho = ho.saturating_sub(2 * pad.0);
    let wo = wo.saturating_sub(2 * pad.1);
    let mut out = A::zeros(&[cout, ho, wo]);
    if ho == 0 || wo == 0 {
        return out;
    }

    for ci in 0..cin {
        for ih in 0..h {
            for iw in 0..wid {
                let xv = x.d[(ci * h + ih) * wid + iw];
                if xv == 0.0 {
                    continue;
                }
                let wbase = ci * cout * kh * kw;
                for co in 0..cout {
                    let obase = co * ho * wo;
                    for i in 0..kh {
                        let dh = ih * stride.0 + i;
                        if dh < pad.0 {
                            continue;
                        }
                        let dh = dh - pad.0;
                        if dh >= ho {
                            continue;
                        }
                        for j in 0..kw {
                            let dw = iw * stride.1 + j;
                            if dw < pad.1 {
                                continue;
                            }
                            let dw = dw - pad.1;
                            if dw >= wo {
                                continue;
                            }
                            out.d[obase + dh * wo + dw] += xv * w.d[wbase + (co * kh + i) * kw + j];
                        }
                    }
                }
            }
        }
    }

    if let Some(b) = bias {
        for co in 0..cout {
            let v = b.d[co];
            for i in 0..ho * wo {
                out.d[co * ho * wo + i] += v;
            }
        }
    }
    out
}

/// Wrap `[C, ...]` as a batch-of-one tensor of the given rank.
fn batched(x: &A) -> Tensor {
    let mut shape = vec![1usize];
    shape.extend_from_slice(&x.s);
    Tensor {
        data: x.d.clone(),
        shape,
    }
}

/// Drop the leading batch axis of 1 from a tensor.
fn unbatched(t: Tensor) -> A {
    let mut s = t.shape;
    if s.first() == Some(&1) {
        s.remove(0);
    }
    A::new(t.data, s)
}

/// 1-D convolution over the last axis of a `[C_in, L]` array.
///
/// Weight layout is PyTorch's `[C_out, C_in, K]`; `bias` is `[C_out]`.
/// Delegates to [`fs_tensor::conv1d`] (im2col + blocked matmul) and agrees with
/// `conv1d_scalar` to float rounding.
pub(crate) fn conv1d(x: &A, w: &A, bias: Option<&A>, stride: usize, pad: usize) -> A {
    let padded = x.s[1] + 2 * pad;
    let k = w.s[2];
    if padded < k || stride == 0 {
        return A::zeros(&[w.s[0], 0]);
    }
    let bt = bias.map(A::to_tensor);
    unbatched(fs_tensor::conv1d(
        &batched(x),
        &w.to_tensor(),
        bt.as_ref(),
        stride,
        pad,
    ))
}

/// Transposed 1-D convolution over the last axis of a `[C_in, L]` array.
///
/// Weight layout is PyTorch's `[C_in, C_out, K]`; output length is
/// `(L - 1) * stride + K - 2 * pad + out_pad`. Expressed as a `[1, C, 1, L]`
/// transposed 2-D convolution so it reuses the shared kernel.
pub(crate) fn conv_transpose1d(
    x: &A,
    w: &A,
    bias: Option<&A>,
    stride: usize,
    pad: usize,
    out_pad: usize,
) -> A {
    let (cin, lin) = (x.s[0], x.s[1]);
    let (cout, k) = (w.s[1], w.s[2]);
    if lin == 0 || stride == 0 {
        return A::zeros(&[cout, 0]);
    }
    let lout = (lin - 1) * stride + k + out_pad;
    if lout <= 2 * pad {
        return A::zeros(&[cout, 0]);
    }
    let lout = lout - 2 * pad;

    let xt = Tensor {
        data: x.d.clone(),
        shape: vec![1, cin, 1, lin],
    };
    let wt = Tensor {
        data: w.d.clone(),
        shape: vec![cin, cout, 1, k],
    };
    let bt = bias.map(A::to_tensor);
    let y = fs_tensor::conv_transpose2d(&xt, &wt, bt.as_ref(), (1, stride), (0, pad), (0, out_pad));
    A::new(y.data, vec![cout, lout])
}

/// 2-D convolution over `[C_in, H, W]`.
///
/// Weight layout is `[C_out, C_in, KH, KW]`; `bias` is `[C_out]`. Padding is
/// symmetric in both spatial axes. Delegates to [`fs_tensor::conv2d`].
pub(crate) fn conv2d(
    x: &A,
    w: &A,
    bias: Option<&A>,
    stride: (usize, usize),
    pad: (usize, usize),
) -> A {
    let ph = x.s[1] + 2 * pad.0;
    let pw = x.s[2] + 2 * pad.1;
    if ph < w.s[2] || pw < w.s[3] || stride.0 == 0 || stride.1 == 0 {
        return A::zeros(&[w.s[0], 0, 0]);
    }
    let bt = bias.map(A::to_tensor);
    unbatched(fs_tensor::conv2d(
        &batched(x),
        &w.to_tensor(),
        bt.as_ref(),
        stride,
        pad,
        (1, 1),
    ))
}

/// Transposed 2-D convolution over `[C_in, H, W]`.
///
/// Weight layout is `[C_in, C_out, KH, KW]` (PyTorch's `ConvTranspose2d`).
/// Delegates to [`fs_tensor::conv_transpose2d`].
pub(crate) fn conv_transpose2d(
    x: &A,
    w: &A,
    bias: Option<&A>,
    stride: (usize, usize),
    pad: (usize, usize),
    out_pad: (usize, usize),
) -> A {
    let (cin, h, wid) = (x.s[0], x.s[1], x.s[2]);
    let cout = w.s[1];
    if h == 0 || wid == 0 || stride.0 == 0 || stride.1 == 0 {
        return A::zeros(&[cout, 0, 0]);
    }
    let ho = (h - 1) * stride.0 + w.s[2] + out_pad.0;
    let wo = (wid - 1) * stride.1 + w.s[3] + out_pad.1;
    if ho <= 2 * pad.0 || wo <= 2 * pad.1 {
        return A::zeros(&[cout, 0, 0]);
    }
    let ho = ho - 2 * pad.0;
    let wo = wo - 2 * pad.1;

    let xt = Tensor {
        data: x.d.clone(),
        shape: vec![1, cin, h, wid],
    };
    let y = fs_tensor::conv_transpose2d(
        &xt,
        &w.to_tensor(),
        bias.map(A::to_tensor).as_ref(),
        stride,
        pad,
        out_pad,
    );
    A::new(y.data, vec![cout, ho, wo])
}

/// Group normalisation over `[C, ...spatial]`.
///
/// Statistics are taken over each group's channels *and* all spatial positions,
/// which is what `nn.GroupNorm` does for a `[N, C, *]` input at `N = 1`.
pub(crate) fn group_norm(x: &A, gamma: &A, beta: &A, groups: usize, eps: f32) -> A {
    let c = x.s[0];
    debug_assert_eq!(
        c % groups,
        0,
        "group_norm: channels not divisible by groups"
    );
    let spatial: usize = x.s[1..].iter().copied().product();
    let cg = c / groups;
    let mut out = A::zeros(&x.s);

    for g in 0..groups {
        let c0 = g * cg;
        let n = cg * spatial;
        let mut mean = 0.0f64;
        for ci in c0..c0 + cg {
            for i in 0..spatial {
                mean += x.d[ci * spatial + i] as f64;
            }
        }
        mean /= n as f64;
        let mut var = 0.0f64;
        for ci in c0..c0 + cg {
            for i in 0..spatial {
                let d = x.d[ci * spatial + i] as f64 - mean;
                var += d * d;
            }
        }
        var /= n as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();

        for ci in c0..c0 + cg {
            let scale = gamma.d[ci] as f64 * inv;
            let shift = beta.d[ci] as f64 - mean * scale;
            for i in 0..spatial {
                out.d[ci * spatial + i] = (x.d[ci * spatial + i] as f64 * scale + shift) as f32;
            }
        }
    }
    out
}

/// Layer normalisation over the last axis of a `[N, D]` array.
pub(crate) fn layer_norm(x: &A, gamma: &A, beta: &A, eps: f32) -> A {
    let rows = if x.s.len() > 1 {
        x.d.len() / x.s[x.s.len() - 1]
    } else {
        1
    };
    let d = x.s[x.s.len() - 1];
    let mut out = A::zeros(&x.s);
    for r in 0..rows {
        let off = r * d;
        let mut mean = 0.0f64;
        for i in 0..d {
            mean += x.d[off + i] as f64;
        }
        mean /= d as f64;
        let mut var = 0.0f64;
        for i in 0..d {
            let t = x.d[off + i] as f64 - mean;
            var += t * t;
        }
        var /= d as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();
        for i in 0..d {
            out.d[off + i] = (((x.d[off + i] as f64 - mean) * inv) as f32) * gamma.d[i] + beta.d[i];
        }
    }
    out
}

/// Matrix product `[M, K] x [K, N] -> [M, N]`.
///
/// [`linear`] inlines the same loop with the bias folded in; this version is
/// kept as the reference the fused form is checked against.
#[allow(dead_code)]
pub(crate) fn matmul(a: &A, b: &A) -> A {
    let m = a.s[0];
    let k = a.s[1];
    let n = b.s[1];
    debug_assert_eq!(b.s[0], k, "matmul inner dims");
    let mut out = A::zeros(&[m, n]);
    for i in 0..m {
        let arow = i * k;
        let orow = i * n;
        for kk in 0..k {
            let v = a.d[arow + kk];
            if v == 0.0 {
                continue;
            }
            let brow = kk * n;
            for j in 0..n {
                out.d[orow + j] += v * b.d[brow + j];
            }
        }
    }
    out
}

/// `x @ w^T + b` for a `[N, in]` input and `[out, in]` weight.
///
/// Transposes the weight once and hands the multiply to
/// [`fs_tensor::matmul`], which dispatches to the blocked AVX2/FMA kernel. The
/// transpose is `out * in` writes against `rows * out * in` flops, so it is
/// noise for every shape this model uses.
pub(crate) fn linear(x: &A, w: &A, bias: &A) -> A {
    let in_dim = x.s[x.s.len() - 1];
    let rows = if in_dim == 0 { 0 } else { x.d.len() / in_dim };
    let out_dim = w.s[0];
    debug_assert_eq!(w.s[1], in_dim, "linear input dim");
    if rows == 0 || out_dim == 0 {
        return A::zeros(&[rows, out_dim]);
    }

    let mut wt = vec![0.0f32; in_dim * out_dim];
    for o in 0..out_dim {
        let src = o * in_dim;
        for i in 0..in_dim {
            wt[i * out_dim + o] = w.d[src + i];
        }
    }
    let a = Tensor {
        data: x.d.clone(),
        shape: vec![rows, in_dim],
    };
    let b = Tensor {
        data: wt,
        shape: vec![in_dim, out_dim],
    };
    let y = fs_tensor::matmul(&a, &b);

    let mut out = A::new(y.data, vec![rows, out_dim]);
    for r in 0..rows {
        let base = r * out_dim;
        for o in 0..out_dim {
            out.d[base + o] += bias.d[o];
        }
    }
    out
}

/// Numerically stable softmax over the last axis of a `[N, D]` array.
pub(crate) fn softmax_rows(x: &A) -> A {
    let d = x.s[x.s.len() - 1];
    let rows = if d == 0 { 0 } else { x.d.len() / d };
    let mut out = A::zeros(&x.s);
    for r in 0..rows {
        let off = r * d;
        let mut max = f32::NEG_INFINITY;
        for i in 0..d {
            if x.d[off + i] > max {
                max = x.d[off + i];
            }
        }
        let mut sum = 0.0f32;
        for i in 0..d {
            let e = (x.d[off + i] - max).exp();
            out.d[off + i] = e;
            sum += e;
        }
        let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
        for i in 0..d {
            out.d[off + i] *= inv;
        }
    }
    out
}

/// Gaussian error function, Abramowitz & Stegun 7.1.26 (|error| < 1.5e-7).
pub(crate) fn erf(x: f32) -> f32 {
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let p = 0.327_591_1f32;
    let a1 = 0.254_829_6f32;
    let a2 = -0.284_496_7f32;
    let a3 = 1.421_413_7f32;
    let a4 = -1.453_152_0f32;
    let a5 = 1.061_405_4f32;
    let t = 1.0 / (1.0 + p * x);
    let poly = ((((a5 * t + a4) * t + a3) * t + a2) * t + a1) * t;
    sign * (1.0 - poly * (-x * x).exp())
}

/// Exact GELU: `x * 0.5 * (1 + erf(x / sqrt(2)))`.
pub(crate) fn gelu(x: &A) -> A {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    A::new(
        x.d.iter()
            .map(|v| v * 0.5 * (1.0 + erf(v * inv_sqrt2)))
            .collect(),
        x.s.clone(),
    )
}

/// SiLU / swish: `x * sigmoid(x)`.
///
/// Unused by the released checkpoint (which uses GELU) but kept so a config
/// can switch activations without another kernel.
#[allow(dead_code)]
pub(crate) fn silu(x: &A) -> A {
    A::new(
        x.d.iter().map(|v| v / (1.0 + (-v).exp())).collect(),
        x.s.clone(),
    )
}

/// ReLU.
///
/// Same rationale as [`silu`]: available for variants, unused by HTDemucs.
#[allow(dead_code)]
pub(crate) fn relu(x: &A) -> A {
    A::new(x.d.iter().map(|v| v.max(0.0)).collect(), x.s.clone())
}

/// Multi-head attention with a fused `[3D, D]` input projection.
///
/// Mirrors `nn.MultiheadAttention` with `batch_first = False` once the batch
/// axis is removed: the projection weight holds `Wq`, `Wk`, `Wv` stacked, the
/// query comes from `q` and the keys/values from `kv`, and heads split the
/// `D` model axis into `D / heads` contiguous slices.
pub(crate) fn multi_head_attention(
    q: &A,
    kv: &A,
    in_proj_w: &A,
    in_proj_b: &A,
    out_proj_w: &A,
    out_proj_b: &A,
    heads: usize,
) -> A {
    let nq = q.s[0];
    let nkv = kv.s[0];
    let d = q.s[1];
    debug_assert_eq!(d % heads, 0, "attention: dim not divisible by heads");
    let hd = d / heads;

    // Split the fused projection into per-role [D, D] views.
    let wq = A::new(in_proj_w.d[0..d * d].to_vec(), vec![d, d]);
    let wk = A::new(in_proj_w.d[d * d..2 * d * d].to_vec(), vec![d, d]);
    let wv = A::new(in_proj_w.d[2 * d * d..3 * d * d].to_vec(), vec![d, d]);
    let bq = A::new(in_proj_b.d[0..d].to_vec(), vec![1, d]);
    let bk = A::new(in_proj_b.d[d..2 * d].to_vec(), vec![1, d]);
    let bv = A::new(in_proj_b.d[2 * d..3 * d].to_vec(), vec![1, d]);

    let qp = linear(q, &wq, &bq);
    let kp = linear(kv, &wk, &bk);
    let vp = linear(kv, &wv, &bv);

    let scale = 1.0 / (hd as f32).sqrt();
    let mut ctx = A::zeros(&[nq, d]);

    let mut scores = A::zeros(&[nq, nkv]);
    for h in 0..heads {
        let off = h * hd;
        for i in 0..nq {
            for j in 0..nkv {
                let mut acc = 0.0f32;
                for t in 0..hd {
                    acc += qp.d[i * d + off + t] * kp.d[j * d + off + t];
                }
                scores.d[i * nkv + j] = acc * scale;
            }
        }
        let probs = softmax_rows(&scores);
        for i in 0..nq {
            for t in 0..hd {
                let mut acc = 0.0f32;
                for j in 0..nkv {
                    acc += probs.d[i * nkv + j] * vp.d[j * d + off + t];
                }
                ctx.d[i * d + off + t] = acc;
            }
        }
    }

    linear(&ctx, out_proj_w, out_proj_b)
}

/// Deterministic xorshift64* generator for weight initialisation in tests.
pub(crate) struct Rng(u64);

impl Rng {
    /// Seed the generator. Any non-zero seed is fine.
    pub fn new(seed: u64) -> Self {
        Rng(seed | 1)
    }

    /// Next raw 64-bit value.
    pub fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    /// Uniform in `[-scale, scale)`.
    pub fn uniform(&mut self, scale: f32) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / (1u32 << 24) as f32;
        (u * 2.0 - 1.0) * scale
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn t(data: Vec<f32>, shape: Vec<usize>) -> A {
        A::new(data, shape)
    }

    #[test]
    fn conv1d_matches_hand_computation() {
        // 1 input channel, length 4, kernel 3, stride 1, no padding.
        let x = t(vec![1.0, 2.0, 3.0, 4.0], vec![1, 4]);
        let w = t(vec![1.0, 0.0, -1.0], vec![1, 1, 3]);
        let y = conv1d(&x, &w, None, 1, 0);
        assert_eq!(y.s, vec![1, 2]);
        // out[0] = 1*1 + 2*0 + 3*(-1) = -2 ; out[1] = 2*1 + 3*0 + 4*(-1) = -2
        assert_eq!(y.d, vec![-2.0, -2.0]);
    }

    #[test]
    fn conv1d_stride_and_pad() {
        let x = t(vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], vec![1, 8]);
        let w = t(vec![1.0; 8], vec![1, 1, 8]);
        let y = conv1d(&x, &w, None, 4, 2);
        // out_len = (8 + 4 - 8)/4 + 1 = 2
        assert_eq!(y.s, vec![1, 2]);
        // window 0 covers [-2..6): samples 0..6 -> sum 1+..+6 = 21
        assert_eq!(y.d[0], 21.0);
        // window 1 covers [2..10): samples 2..8 -> 3+..+8 = 33
        assert_eq!(y.d[1], 33.0);
    }

    #[test]
    fn conv1d_bias_is_added() {
        let x = t(vec![0.0; 4], vec![1, 4]);
        let w = t(vec![1.0], vec![1, 1, 1]);
        let b = t(vec![2.5], vec![1]);
        let y = conv1d(&x, &w, Some(&b), 1, 0);
        assert!(y.d.iter().all(|v| (*v - 2.5).abs() < 1e-6));
    }

    #[test]
    fn conv_transpose1d_inverts_shape() {
        let x = t(vec![1.0, 2.0], vec![1, 2]);
        let w = t(vec![1.0; 8], vec![1, 1, 8]);
        let y = conv_transpose1d(&x, &w, None, 4, 2, 0);
        // (2-1)*4 + 8 - 4 = 8
        assert_eq!(y.s, vec![1, 8]);
        assert_eq!(y.d[0], 1.0);
        assert_eq!(y.d[4], 1.0 + 2.0);
    }

    #[test]
    fn conv1d_conv_transpose_roundtrip_lengths() {
        let mut rng = Rng::new(7);
        let lin = 64;
        let cin = 3;
        let cout = 5;
        let k = 8;
        let stride = 4;
        let pad = 2;
        let x = t(
            (0..cin * lin).map(|_| rng.uniform(1.0)).collect(),
            vec![cin, lin],
        );
        let w = t(
            (0..cout * cin * k).map(|_| rng.uniform(0.5)).collect(),
            vec![cout, cin, k],
        );
        let y = conv1d(&x, &w, None, stride, pad);
        assert_eq!(y.s, vec![cout, lin / stride]);

        // Transposed-conv weight is [C_in_of_input, C_out, K].
        let wt = t(
            (0..cout * cin * k).map(|_| rng.uniform(0.5)).collect(),
            vec![cout, cin, k],
        );
        let z = conv_transpose1d(&y, &wt, None, stride, pad, 0);
        assert_eq!(z.s, vec![cin, lin]);
    }

    #[test]
    fn conv2d_matches_hand_computation() {
        // 1x3x3 identity-ish kernel: sum of the 2x2 top-left window.
        let x = t(
            vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
            vec![1, 3, 3],
        );
        let w = t(vec![1.0, 1.0, 1.0, 1.0], vec![1, 1, 2, 2]);
        let y = conv2d(&x, &w, None, (1, 1), (0, 0));
        assert_eq!(y.s, vec![1, 2, 2]);
        assert_eq!(
            y.d,
            vec![
                1.0 + 2.0 + 4.0 + 5.0,
                2.0 + 3.0 + 5.0 + 6.0,
                4.0 + 5.0 + 7.0 + 8.0,
                5.0 + 6.0 + 8.0 + 9.0
            ]
        );
    }

    #[test]
    fn conv2d_halves_each_axis() {
        let mut rng = Rng::new(11);
        let x = t(
            (0..2 * 7 * 5).map(|_| rng.uniform(1.0)).collect(),
            vec![2, 7, 5],
        );
        let w = t(
            (0..3 * 2 * 4 * 4).map(|_| rng.uniform(0.2)).collect(),
            vec![3, 2, 4, 4],
        );
        let y = conv2d(&x, &w, None, (2, 2), (1, 1));
        assert_eq!(y.s, vec![3, 3, 2]);
    }

    #[test]
    fn conv_transpose2d_shape() {
        let x = t(vec![1.0; 3 * 2 * 2], vec![3, 2, 2]);
        let w = t(vec![1.0; 3 * 4 * 4 * 4], vec![3, 4, 4, 4]);
        let y = conv_transpose2d(&x, &w, None, (2, 2), (1, 1), (0, 0));
        // (2-1)*2 + 4 - 2 = 4
        assert_eq!(y.s, vec![4, 4, 4]);
    }

    #[test]
    fn group_norm_normalises_each_group() {
        let x = t((0..8).map(|v| v as f32).collect(), vec![2, 4]);
        let g = t(vec![1.0, 1.0], vec![2]);
        let b = t(vec![0.0, 0.0], vec![2]);
        let y = group_norm(&x, &g, &b, 2, 1e-5);
        // Each channel is its own group here: mean 1.5 and 5.5, var 1.25.
        let expect0 = [
            (0.0f32 - 1.5) / 1.25f32.sqrt(),
            (1.0 - 1.5) / 1.25f32.sqrt(),
        ];
        for (i, e) in expect0.iter().enumerate() {
            assert!((y.d[i] - e).abs() < 1e-5, "i={i}");
        }
        // Group statistics overall have zero mean.
        let s: f32 = y.d[..4].iter().sum();
        assert!(s.abs() < 1e-5);
    }

    #[test]
    fn layer_norm_zero_mean_unit_var() {
        let x = t(vec![1.0, 2.0, 3.0, 10.0, 20.0, 30.0], vec![2, 3]);
        let g = t(vec![1.0; 3], vec![3]);
        let b = t(vec![0.0; 3], vec![3]);
        let y = layer_norm(&x, &g, &b, 1e-5);
        let mean: f32 = y.d[..3].iter().sum::<f32>() / 3.0;
        assert!(mean.abs() < 1e-5);
        let var: f32 = y.d[..3]
            .iter()
            .map(|v| (v - mean) * (v - mean))
            .sum::<f32>()
            / 3.0;
        assert!((var - 1.0).abs() < 1e-3);
    }

    #[test]
    fn matmul_and_linear() {
        let a = t(vec![1.0, 2.0, 3.0, 4.0], vec![2, 2]);
        let b = t(vec![5.0, 6.0, 7.0, 8.0], vec![2, 2]);
        let c = matmul(&a, &b);
        assert_eq!(c.d, vec![19.0, 22.0, 43.0, 50.0]);

        let w = t(vec![1.0, 0.0, 0.0, 1.0], vec![2, 2]);
        let bias = t(vec![1.0, -1.0], vec![2]);
        let l = linear(&a, &w, &bias);
        assert_eq!(l.d, vec![2.0, 1.0, 4.0, 3.0]);
    }

    #[test]
    fn softmax_rows_are_distributions() {
        let x = t(vec![1.0, 2.0, 3.0, 0.0, 0.0, 0.0], vec![2, 3]);
        let y = softmax_rows(&x);
        for r in 0..2 {
            let s: f32 = y.d[r * 3..r * 3 + 3].iter().sum();
            assert!((s - 1.0).abs() < 1e-6);
        }
        assert!(y.d[2] > y.d[1] && y.d[1] > y.d[0]);
    }

    #[test]
    fn softmax_is_stable_for_large_inputs() {
        let x = t(vec![10_000.0, 10_001.0], vec![1, 2]);
        let y = softmax_rows(&x);
        assert!(y.d.iter().all(|v| v.is_finite()));
        assert!((y.d[0] + y.d[1] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn activations() {
        assert!((gelu(&t(vec![0.0], vec![1])).d[0]).abs() < 1e-6);
        // gelu(1) = 0.8413447...
        assert!((gelu(&t(vec![1.0], vec![1])).d[0] - 0.841_344_7).abs() < 1e-5);
        // gelu(-1) = -0.1586553...
        assert!((gelu(&t(vec![-1.0], vec![1])).d[0] + 0.158_655_3).abs() < 1e-5);
        assert!((silu(&t(vec![0.0], vec![1])).d[0]).abs() < 1e-6);
        assert!((silu(&t(vec![1.0], vec![1])).d[0] - 0.731_058_6).abs() < 1e-5);
        assert_eq!(relu(&t(vec![-1.0, 2.0], vec![2])).d, vec![0.0, 2.0]);
    }

    #[test]
    fn attention_output_is_a_convex_combination() {
        let d = 4;
        let heads = 2;
        let n = 3;
        let mut rng = Rng::new(3);
        let q = t((0..n * d).map(|_| rng.uniform(1.0)).collect(), vec![n, d]);
        let ipw = t(
            (0..3 * d * d).map(|_| rng.uniform(0.5)).collect(),
            vec![3 * d, d],
        );
        let ipb = t(vec![0.0; 3 * d], vec![3 * d]);
        let opw = t((0..d * d).map(|_| rng.uniform(0.5)).collect(), vec![d, d]);
        let opb = t(vec![0.0; d], vec![d]);
        let out = multi_head_attention(&q, &q, &ipw, &ipb, &opw, &opb, heads);
        assert_eq!(out.s, vec![n, d]);
        assert!(out.d.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn attention_attends_to_the_matching_key() {
        // One head, identity projections: the query equal to a key must put
        // almost all of its weight on that key's value.
        let d = 2;
        let mut ipw = vec![0.0f32; 3 * d * d];
        for i in 0..d {
            ipw[i * d + i] = 1.0; // Wq
            ipw[(d + i) * d + i] = 1.0; // Wk
            ipw[(2 * d + i) * d + i] = 1.0; // Wv
        }
        let ipw = t(ipw, vec![3 * d, d]);
        let ipb = t(vec![0.0; 3 * d], vec![3 * d]);
        let opw = t(vec![1.0, 0.0, 0.0, 1.0], vec![d, d]);
        let opb = t(vec![0.0; d], vec![d]);
        let q = t(vec![4.0, 0.0], vec![1, 2]);
        let kv = t(vec![1.0, 0.0, 0.0, 1.0, -1.0, 0.0], vec![3, 2]);
        let out = multi_head_attention(&q, &kv, &ipw, &ipb, &opw, &opb, 1);
        // Scores are [4, 0, -4]/sqrt(2) = [2.83, 0, -2.83], so softmax puts
        // ~93% on key 0 and the output lands near its value [1, 0].
        assert!(out.d[0] > 0.85, "got {:?}", out.d);
        assert!(out.d[1].abs() < 0.15, "got {:?}", out.d);
    }

    /// The production path is `fs-tensor`'s im2col matmul; the `*_scalar`
    /// functions are the straight-line reference. They must agree.
    #[test]
    fn shared_kernels_match_the_reference() {
        let mut rng = Rng::new(2024);
        let close = |a: &A, b: &A, what: &str| {
            assert_eq!(a.s, b.s, "{what}: shapes");
            for (i, (p, q)) in a.d.iter().zip(b.d.iter()).enumerate() {
                let tol = 1e-3 * (1.0 + p.abs().max(q.abs()));
                assert!((p - q).abs() <= tol, "{what}: element {i}: {p} vs {q}");
            }
        };

        // conv1d: [3, 37] x [5, 3, 8], stride 4, pad 2
        let (cin, lin, cout, k) = (3usize, 37usize, 5usize, 8usize);
        let x = A::new(
            (0..cin * lin).map(|_| rng.uniform(1.0)).collect(),
            vec![cin, lin],
        );
        let w = A::new(
            (0..cout * cin * k).map(|_| rng.uniform(0.5)).collect(),
            vec![cout, cin, k],
        );
        let b = A::new((0..cout).map(|_| rng.uniform(0.5)).collect(), vec![cout]);
        close(
            &conv1d(&x, &w, Some(&b), 4, 2),
            &conv1d_scalar(&x, &w, Some(&b), 4, 2),
            "conv1d",
        );

        // conv2d: [4, 13, 9] x [6, 4, 4, 4], stride 2, pad 1
        let (cin, h, wd, cout) = (4usize, 13usize, 9usize, 6usize);
        let x2 = A::new(
            (0..cin * h * wd).map(|_| rng.uniform(1.0)).collect(),
            vec![cin, h, wd],
        );
        let w2 = A::new(
            (0..cout * cin * 16).map(|_| rng.uniform(0.3)).collect(),
            vec![cout, cin, 4, 4],
        );
        let b2 = A::new((0..cout).map(|_| rng.uniform(0.3)).collect(), vec![cout]);
        close(
            &conv2d(&x2, &w2, Some(&b2), (2, 2), (1, 1)),
            &conv2d_scalar(&x2, &w2, Some(&b2), (2, 2), (1, 1)),
            "conv2d",
        );

        // conv_transpose1d: [5, 10] x [5, 3, 8], stride 4, pad 2
        let y = A::new((0..5 * 10).map(|_| rng.uniform(1.0)).collect(), vec![5, 10]);
        let wt = A::new(
            (0..5 * 3 * 8).map(|_| rng.uniform(0.3)).collect(),
            vec![5, 3, 8],
        );
        close(
            &conv_transpose1d(&y, &wt, None, 4, 2, 0),
            &conv_transpose1d_scalar(&y, &wt, None, 4, 2, 0),
            "conv_transpose1d",
        );

        // conv_transpose2d: [3, 4, 5] x [3, 2, 4, 4], stride 2, pad 1
        let y2 = A::new(
            (0..3 * 4 * 5).map(|_| rng.uniform(1.0)).collect(),
            vec![3, 4, 5],
        );
        let wt2 = A::new(
            (0..3 * 2 * 16).map(|_| rng.uniform(0.3)).collect(),
            vec![3, 2, 4, 4],
        );
        let bt2 = A::new((0..2).map(|_| rng.uniform(0.3)).collect(), vec![2]);
        close(
            &conv_transpose2d(&y2, &wt2, Some(&bt2), (2, 2), (1, 1), (0, 0)),
            &conv_transpose2d_scalar(&y2, &wt2, Some(&bt2), (2, 2), (1, 1), (0, 0)),
            "conv_transpose2d",
        );
    }

    #[test]
    fn degenerate_conv_shapes_return_empty() {
        // Kernel wider than the padded input: no output, no panic.
        let x = A::new(vec![1.0, 2.0], vec![1, 2]);
        let w = A::new(vec![1.0; 8], vec![1, 1, 8]);
        let y = conv1d(&x, &w, None, 4, 2);
        assert_eq!(y.s, vec![1, 0]);
        assert!(y.d.is_empty());
        let y = conv_transpose1d(&A::zeros(&[1, 0]), &A::zeros(&[1, 1, 8]), None, 4, 2, 0);
        assert_eq!(y.s, vec![1, 0]);
    }

    #[test]
    fn scale_channels_applies_per_channel_gain() {
        let mut x = t(vec![1.0, 1.0, 2.0, 2.0], vec![2, 2]);
        scale_channels(&mut x, &[2.0, 0.5]);
        assert_eq!(x.d, vec![2.0, 2.0, 1.0, 1.0]);
    }
}
