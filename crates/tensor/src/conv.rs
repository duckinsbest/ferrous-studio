//! Convolution primitives: `conv2d`, `conv_transpose2d`, `conv1d`.
//!
//! Layouts follow PyTorch: input `[N, C, H, W]`, weight `[O, I, KH, KW]`,
//! output `[N, O, OH, OW]`, all row-major.
//!
//! `conv2d` has two strategies. A `1x1` kernel with unit stride and no padding
//! is just a channel-mixing matrix applied per pixel, so it runs as a direct
//! accumulate over channels. Everything else is lowered to a single
//! matrix multiply via `im2col`, which is built per batch element to keep the
//! temporary buffer bounded.

use crate::error::TensorError;
use crate::matmul::matmul_2d;
use crate::parallel::{effective_threads, parallel_units};
use crate::tensor::Tensor;

/// 2-D cross-correlation (what every deep-learning framework calls "conv").
///
/// # Panics
/// If shapes are inconsistent or the output would be empty. See
/// [`try_conv2d`].
pub fn conv2d(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    pad: (usize, usize),
    dilation: (usize, usize),
) -> Tensor {
    try_conv2d(x, w, bias, stride, pad, dilation).unwrap_or_else(|e| panic!("conv2d: {e}"))
}

/// Fallible [`conv2d`].
pub fn try_conv2d(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    pad: (usize, usize),
    dilation: (usize, usize),
) -> Result<Tensor, TensorError> {
    if x.rank() != 4 {
        return Err(TensorError::RankMismatch {
            op: "conv2d",
            expected: 4,
            got: x.rank(),
        });
    }
    if w.rank() != 4 {
        return Err(TensorError::RankMismatch {
            op: "conv2d",
            expected: 4,
            got: w.rank(),
        });
    }
    let (n, c, h, wd) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
    let (o, ci, kh, kw) = (w.dim(0), w.dim(1), w.dim(2), w.dim(3));
    if c != ci {
        return Err(TensorError::ShapeMismatch {
            op: "conv2d",
            expected: vec![o, c, kh, kw],
            got: w.shape.clone(),
        });
    }
    if stride.0 == 0 || stride.1 == 0 || dilation.0 == 0 || dilation.1 == 0 {
        return Err(TensorError::geometry(
            "conv2d",
            "stride and dilation must be non-zero",
        ));
    }
    if let Some(b) = bias {
        if b.len() != o {
            return Err(TensorError::ShapeMismatch {
                op: "conv2d",
                expected: vec![o],
                got: b.shape.clone(),
            });
        }
    }

    let (oh, ow) = out_hw(h, wd, kh, kw, stride, pad, dilation)
        .ok_or_else(|| TensorError::geometry("conv2d", "kernel does not fit the padded input"))?;

    let mut out = Tensor::zeros(&[n, o, oh, ow]);
    if out.is_empty() || o == 0 || c == 0 {
        apply_bias(&mut out, bias, o, oh * ow);
        return Ok(out);
    }

    let is_pointwise =
        kh == 1 && kw == 1 && stride == (1, 1) && pad == (0, 0) && dilation == (1, 1);

    if is_pointwise {
        conv2d_pointwise(x, w, &mut out, n, c, o, h * wd);
    } else {
        conv2d_im2col(
            x, w, &mut out, n, c, h, wd, o, kh, kw, oh, ow, stride, pad, dilation,
        );
    }

    apply_bias(&mut out, bias, o, oh * ow);
    debug_assert!(
        !out.has_nonfinite(),
        "conv2d produced non-finite output from finite input"
    );
    Ok(out)
}

/// Output spatial extents, or `None` when the kernel cannot fit.
fn out_hw(
    h: usize,
    w: usize,
    kh: usize,
    kw: usize,
    stride: (usize, usize),
    pad: (usize, usize),
    dilation: (usize, usize),
) -> Option<(usize, usize)> {
    let eff_h = dilation
        .0
        .checked_mul(kh.saturating_sub(1))?
        .checked_add(1)?;
    let eff_w = dilation
        .1
        .checked_mul(kw.saturating_sub(1))?
        .checked_add(1)?;
    let hnum = h.checked_add(2 * pad.0)?;
    let wnum = w.checked_add(2 * pad.1)?;
    if hnum < eff_h || wnum < eff_w {
        return None;
    }
    Some(((hnum - eff_h) / stride.0 + 1, (wnum - eff_w) / stride.1 + 1))
}

/// `1x1`, stride 1, pad 0: a per-pixel channel mixing matrix.
fn conv2d_pointwise(
    x: &Tensor,
    w: &Tensor,
    out: &mut Tensor,
    n: usize,
    c: usize,
    o: usize,
    pixels: usize,
) {
    let flops = 2 * (n * o * pixels * c) as u64;
    let threads = effective_threads(flops, n * o);
    parallel_units(&mut out.data, pixels, threads, |plane, dst| {
        let ni = plane / o;
        let oi = plane % o;
        let src_base = (ni * c) * pixels;
        dst.fill(0.0);
        for ci in 0..c {
            let coeff = w.data[oi * c + ci];
            let src = &x.data[src_base + ci * pixels..src_base + ci * pixels + pixels];
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d += coeff * s;
            }
        }
    });
}

/// General path: build the `im2col` matrix per batch item, then one GEMM.
#[allow(clippy::too_many_arguments)]
fn conv2d_im2col(
    x: &Tensor,
    w: &Tensor,
    out: &mut Tensor,
    n: usize,
    c: usize,
    h: usize,
    wd: usize,
    o: usize,
    kh: usize,
    kw: usize,
    oh: usize,
    ow: usize,
    stride: (usize, usize),
    pad: (usize, usize),
    dilation: (usize, usize),
) {
    let kdim = c * kh * kw;
    let pixels = oh * ow;

    // Weight in `[kdim, o]` layout so the GEMM reads it contiguously.
    let mut w_t = vec![0.0f32; kdim * o];
    for oi in 0..o {
        for ci in 0..c {
            for yi in 0..kh {
                for xi in 0..kw {
                    let k_idx = (ci * kh + yi) * kw + xi;
                    w_t[k_idx * o + oi] = w.data[((oi * c + ci) * kh + yi) * kw + xi];
                }
            }
        }
    }

    let mut col = vec![0.0f32; pixels * kdim];
    let mut out_flat = vec![0.0f32; pixels * o];

    for ni in 0..n {
        // im2col
        col.fill(0.0);
        let x_base = ni * c * h * wd;
        for ci in 0..c {
            for yi in 0..oh {
                let ih0 = yi as isize * stride.0 as isize - pad.0 as isize;
                for xi in 0..ow {
                    let iw0 = xi as isize * stride.1 as isize - pad.1 as isize;
                    let row = (yi * ow + xi) * kdim + ci * kh * kw;
                    for ky in 0..kh {
                        let ih = ih0 + (ky * dilation.0) as isize;
                        if ih < 0 || ih >= h as isize {
                            continue;
                        }
                        let src_row = x_base + (ci * h + ih as usize) * wd;
                        for kx in 0..kw {
                            let iw = iw0 + (kx * dilation.1) as isize;
                            if iw < 0 || iw >= wd as isize {
                                continue;
                            }
                            col[row + ky * kw + kx] = x.data[src_row + iw as usize];
                        }
                    }
                }
            }
        }

        // GEMM: [pixels, kdim] x [kdim, o]
        out_flat.fill(0.0);
        matmul_2d(&col, &w_t, &mut out_flat, pixels, kdim, o);

        // Scatter [pixels, o] into [o, oh, ow].
        for oi in 0..o {
            for p in 0..pixels {
                out.data[(ni * o + oi) * pixels + p] = out_flat[p * o + oi];
            }
        }
    }
}

/// Add a per-channel bias in place. `spatial` is the element count after the channel axis.
fn apply_bias(out: &mut Tensor, bias: Option<&Tensor>, channels: usize, spatial: usize) {
    let Some(b) = bias else { return };
    if spatial == 0 || channels == 0 {
        return;
    }
    let per_batch = channels * spatial;
    for (i, chunk) in out.data.chunks_mut(per_batch).enumerate() {
        let _ = i;
        for (ci, plane) in chunk.chunks_mut(spatial).enumerate() {
            let bv = b.data[ci];
            for v in plane.iter_mut() {
                *v += bv;
            }
        }
    }
}

/// Transposed 2-D convolution: the adjoint of [`conv2d`] with `dilation == 1`.
///
/// Input `[N, Cin, Hin, Win]`, weight `[Cin, Cout, KH, KW]`,
/// output `[N, Cout, Hout, Wout]` with
/// `Hout = (Hin - 1) * stride - 2 * pad + KH + out_pad`.
///
/// # Panics
/// If shapes are inconsistent. See [`try_conv_transpose2d`].
pub fn conv_transpose2d(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    pad: (usize, usize),
    out_pad: (usize, usize),
) -> Tensor {
    try_conv_transpose2d(x, w, bias, stride, pad, out_pad)
        .unwrap_or_else(|e| panic!("conv_transpose2d: {e}"))
}

/// Fallible [`conv_transpose2d`].
pub fn try_conv_transpose2d(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    pad: (usize, usize),
    out_pad: (usize, usize),
) -> Result<Tensor, TensorError> {
    if x.rank() != 4 {
        return Err(TensorError::RankMismatch {
            op: "conv_transpose2d",
            expected: 4,
            got: x.rank(),
        });
    }
    if w.rank() != 4 {
        return Err(TensorError::RankMismatch {
            op: "conv_transpose2d",
            expected: 4,
            got: w.rank(),
        });
    }
    let (n, cin, hin, win) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
    let (wcin, cout, kh, kw) = (w.dim(0), w.dim(1), w.dim(2), w.dim(3));
    if cin != wcin {
        return Err(TensorError::ShapeMismatch {
            op: "conv_transpose2d",
            expected: vec![cin, cout, kh, kw],
            got: w.shape.clone(),
        });
    }
    if stride.0 == 0 || stride.1 == 0 {
        return Err(TensorError::geometry(
            "conv_transpose2d",
            "stride must be non-zero",
        ));
    }
    if let Some(b) = bias {
        if b.len() != cout {
            return Err(TensorError::ShapeMismatch {
                op: "conv_transpose2d",
                expected: vec![cout],
                got: b.shape.clone(),
            });
        }
    }

    let base_h = hin
        .checked_sub(1)
        .and_then(|v| v.checked_mul(stride.0))
        .ok_or_else(|| TensorError::geometry("conv_transpose2d", "output height overflows"))?;
    let base_w = win
        .checked_sub(1)
        .and_then(|v| v.checked_mul(stride.1))
        .ok_or_else(|| TensorError::geometry("conv_transpose2d", "output width overflows"))?;
    let hnum = base_h
        .checked_add(kh)
        .and_then(|v| v.checked_add(out_pad.0))
        .ok_or_else(|| TensorError::geometry("conv_transpose2d", "output height overflows"))?;
    let wnum = base_w
        .checked_add(kw)
        .and_then(|v| v.checked_add(out_pad.1))
        .ok_or_else(|| TensorError::geometry("conv_transpose2d", "output width overflows"))?;
    if hnum < 2 * pad.0 || wnum < 2 * pad.1 {
        return Err(TensorError::geometry(
            "conv_transpose2d",
            "padding removes the whole output",
        ));
    }
    let hout = hnum - 2 * pad.0;
    let wout = wnum - 2 * pad.1;

    let mut out = Tensor::zeros(&[n, cout, hout, wout]);
    if out.is_empty() || cin == 0 || cout == 0 {
        return Ok(out);
    }

    // Accumulate into `[N, Hout, Wout, Cout]` so the innermost loop walks the
    // channel axis contiguously; transpose once at the end.
    let mut acc = vec![0.0f32; n * hout * wout * cout];

    // Weight in `[(cin, kh, kw), cout]` layout.
    let mut w_t = vec![0.0f32; cin * kh * kw * cout];
    for ci in 0..cin {
        for yi in 0..kh {
            for xi in 0..kw {
                let k_idx = (ci * kh + yi) * kw + xi;
                for co in 0..cout {
                    w_t[k_idx * cout + co] = w.data[((ci * cout + co) * kh + yi) * kw + xi];
                }
            }
        }
    }

    let flops = 2 * (n * cin * hin * win * cout * kh * kw) as u64;
    let threads = effective_threads(flops, n);
    let plane = hout * wout * cout;

    // Each task owns one batch element, so the accumulator slices are disjoint.
    parallel_units(&mut acc, plane, threads, |ni, acc_n| {
        for ci in 0..cin {
            for yi in 0..hin {
                for xi in 0..win {
                    let xv = x.data[((ni * cin + ci) * hin + yi) * win + xi];
                    if xv == 0.0 {
                        continue;
                    }
                    for ky in 0..kh {
                        let oh = yi as isize * stride.0 as isize - pad.0 as isize + ky as isize;
                        if oh < 0 || oh >= hout as isize {
                            continue;
                        }
                        for kx in 0..kw {
                            let ow = xi as isize * stride.1 as isize - pad.1 as isize + kx as isize;
                            if ow < 0 || ow >= wout as isize {
                                continue;
                            }
                            let dst = ((oh as usize) * wout + ow as usize) * cout;
                            let src = ((ci * kh + ky) * kw + kx) * cout;
                            let dst_slice = &mut acc_n[dst..dst + cout];
                            let w_slice = &w_t[src..src + cout];
                            for (d, &wv) in dst_slice.iter_mut().zip(w_slice.iter()) {
                                *d += xv * wv;
                            }
                        }
                    }
                }
            }
        }
    });

    // [N, Hout, Wout, Cout] -> [N, Cout, Hout, Wout]
    let spatial = hout * wout;
    for ni in 0..n {
        for p in 0..spatial {
            let src = (ni * spatial + p) * cout;
            for co in 0..cout {
                out.data[(ni * cout + co) * spatial + p] = acc[src + co];
            }
        }
    }

    apply_bias(&mut out, bias, cout, spatial);
    debug_assert!(
        !out.has_nonfinite(),
        "conv_transpose2d produced non-finite output from finite input"
    );
    Ok(out)
}

/// 1-D cross-correlation over `[N, C, L]` with weight `[O, C, K]`.
///
/// # Panics
/// If shapes are inconsistent. See [`try_conv1d`].
pub fn conv1d(x: &Tensor, w: &Tensor, bias: Option<&Tensor>, stride: usize, pad: usize) -> Tensor {
    try_conv1d(x, w, bias, stride, pad).unwrap_or_else(|e| panic!("conv1d: {e}"))
}

/// Fallible [`conv1d`].
pub fn try_conv1d(
    x: &Tensor,
    w: &Tensor,
    bias: Option<&Tensor>,
    stride: usize,
    pad: usize,
) -> Result<Tensor, TensorError> {
    if x.rank() != 3 {
        return Err(TensorError::RankMismatch {
            op: "conv1d",
            expected: 3,
            got: x.rank(),
        });
    }
    if w.rank() != 3 {
        return Err(TensorError::RankMismatch {
            op: "conv1d",
            expected: 3,
            got: w.rank(),
        });
    }
    let (n, c, len) = (x.dim(0), x.dim(1), x.dim(2));
    let (o, ci, k) = (w.dim(0), w.dim(1), w.dim(2));
    if c != ci {
        return Err(TensorError::ShapeMismatch {
            op: "conv1d",
            expected: vec![o, c, k],
            got: w.shape.clone(),
        });
    }
    if stride == 0 {
        return Err(TensorError::geometry("conv1d", "stride must be non-zero"));
    }
    if let Some(b) = bias {
        if b.len() != o {
            return Err(TensorError::ShapeMismatch {
                op: "conv1d",
                expected: vec![o],
                got: b.shape.clone(),
            });
        }
    }
    let padded = len
        .checked_add(2 * pad)
        .ok_or_else(|| TensorError::geometry("conv1d", "padded length overflows"))?;
    if padded < k {
        return Err(TensorError::geometry(
            "conv1d",
            "kernel is longer than the padded input",
        ));
    }
    let lout = (padded - k) / stride + 1;

    let mut out = Tensor::zeros(&[n, o, lout]);
    if out.is_empty() || c == 0 || o == 0 {
        apply_bias(&mut out, bias, o, lout);
        return Ok(out);
    }

    let flops = 2 * (n * o * lout * c * k) as u64;
    let threads = effective_threads(flops, n * o);
    parallel_units(&mut out.data, lout, threads, |plane, dst| {
        let ni = plane / o;
        let oi = plane % o;
        dst.fill(0.0);
        for ci in 0..c {
            let x_row = &x.data[(ni * c + ci) * len..(ni * c + ci) * len + len];
            let w_row = &w.data[(oi * c + ci) * k..(oi * c + ci) * k + k];
            for (li, d) in dst.iter_mut().enumerate() {
                let base = li * stride;
                let mut acc = 0.0f32;
                for ki in 0..k {
                    let idx = base + ki;
                    if idx < pad || idx >= pad + len {
                        continue;
                    }
                    acc += x_row[idx - pad] * w_row[ki];
                }
                *d += acc;
            }
        }
    });

    apply_bias(&mut out, bias, o, lout);
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let bits = (*seed >> 33) as u32;
        (bits as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn random_tensor(shape: &[usize], seed: &mut u64) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| rng(seed)).collect();
        Tensor::from_slice(&data, shape)
    }

    /// Straightforward direct convolution used as ground truth.
    fn naive_conv2d(
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: (usize, usize),
        pad: (usize, usize),
    ) -> Tensor {
        let (n, c, h, wd) = (x.dim(0), x.dim(1), x.dim(2), x.dim(3));
        let (o, _, kh, kw) = (w.dim(0), w.dim(1), w.dim(2), w.dim(3));
        let oh = (h + 2 * pad.0 - kh) / stride.0 + 1;
        let ow = (wd + 2 * pad.1 - kw) / stride.1 + 1;
        let mut out = Tensor::zeros(&[n, o, oh, ow]);
        for ni in 0..n {
            for oi in 0..o {
                for yi in 0..oh {
                    for xi in 0..ow {
                        let mut acc = 0.0f64;
                        for ci in 0..c {
                            for ky in 0..kh {
                                for kx in 0..kw {
                                    let ih = yi * stride.0 + ky;
                                    let iw = xi * stride.1 + kx;
                                    if ih < pad.0 || iw < pad.1 {
                                        continue;
                                    }
                                    let ih = ih - pad.0;
                                    let iw = iw - pad.1;
                                    if ih >= h || iw >= wd {
                                        continue;
                                    }
                                    acc += x.index(&[ni, ci, ih, iw]) as f64
                                        * w.index(&[oi, ci, ky, kx]) as f64;
                                }
                            }
                        }
                        if let Some(b) = bias {
                            acc += b.index(&[oi]) as f64;
                        }
                        out.set(&[ni, oi, yi, xi], acc as f32);
                    }
                }
            }
        }
        out
    }

    fn assert_close(a: &Tensor, b: &Tensor, tol: f32, what: &str) {
        assert_eq!(a.shape, b.shape, "{what}: shape");
        for (i, (x, y)) in a.data.iter().zip(b.data.iter()).enumerate() {
            let d = (x - y).abs();
            let scale = 1.0f32.max(x.abs()).max(y.abs());
            assert!(d <= tol * scale, "{what}: element {i}: {x} vs {y}");
        }
    }

    #[test]
    fn conv2d_3x3_stride1_pad1_matches_naive() {
        let mut seed = 0xC0FFEEu64;
        let x = random_tensor(&[2, 3, 8, 8], &mut seed);
        let w = random_tensor(&[4, 3, 3, 3], &mut seed);
        let b = random_tensor(&[4], &mut seed);
        let got = conv2d(&x, &w, Some(&b), (1, 1), (1, 1), (1, 1));
        let want = naive_conv2d(&x, &w, Some(&b), (1, 1), (1, 1));
        assert_eq!(got.shape, vec![2, 4, 8, 8]);
        assert_close(&got, &want, 1e-5, "conv2d 3x3 s1 p1");
    }

    #[test]
    fn conv2d_5x5_stride2_pad2_matches_naive() {
        let mut seed = 0xFEEDFACEu64;
        let x = random_tensor(&[2, 2, 9, 9], &mut seed);
        let w = random_tensor(&[3, 2, 5, 5], &mut seed);
        let got = conv2d(&x, &w, None, (2, 2), (2, 2), (1, 1));
        let want = naive_conv2d(&x, &w, None, (2, 2), (2, 2));
        // (9 + 4 - 5)/2 + 1 = 5
        assert_eq!(got.shape, vec![2, 3, 5, 5]);
        assert_close(&got, &want, 1e-5, "conv2d 5x5 s2 p2");
    }

    #[test]
    fn conv2d_pointwise_path_matches_naive() {
        let mut seed = 0x1234_5678u64;
        let x = random_tensor(&[2, 5, 6, 4], &mut seed);
        let w = random_tensor(&[3, 5, 1, 1], &mut seed);
        let b = random_tensor(&[3], &mut seed);
        let got = conv2d(&x, &w, Some(&b), (1, 1), (0, 0), (1, 1));
        let want = naive_conv2d(&x, &w, Some(&b), (1, 1), (0, 0));
        assert_eq!(got.shape, vec![2, 3, 6, 4]);
        assert_close(&got, &want, 1e-5, "conv2d 1x1");
    }

    #[test]
    fn conv2d_dilated_matches_naive() {
        let mut seed = 0xAAAAu64;
        let x = random_tensor(&[1, 2, 9, 9], &mut seed);
        let w = random_tensor(&[2, 2, 3, 3], &mut seed);
        let got = conv2d(&x, &w, None, (1, 1), (2, 2), (2, 2));
        // eff kernel = 5, so output = 9
        assert_eq!(got.shape, vec![1, 2, 9, 9]);
        // reference with explicit dilation
        let mut want = Tensor::zeros(&[1, 2, 9, 9]);
        for ni in 0..1 {
            for oi in 0..2 {
                for yi in 0..9 {
                    for xi in 0..9 {
                        let mut acc = 0.0f32;
                        for ci in 0..2 {
                            for ky in 0..3 {
                                for kx in 0..3 {
                                    let ih = yi as isize - 2 + 2 * ky as isize;
                                    let iw = xi as isize - 2 + 2 * kx as isize;
                                    if ih < 0 || iw < 0 || ih >= 9 || iw >= 9 {
                                        continue;
                                    }
                                    acc += x.index(&[ni, ci, ih as usize, iw as usize])
                                        * w.index(&[oi, ci, ky, kx]);
                                }
                            }
                        }
                        want.set(&[ni, oi, yi, xi], acc);
                    }
                }
            }
        }
        assert_close(&got, &want, 1e-5, "conv2d dilated");
    }

    #[test]
    fn conv2d_rejects_bad_geometry() {
        let x = Tensor::zeros(&[1, 2, 4, 4]);
        let w = Tensor::zeros(&[3, 2, 7, 7]);
        assert!(try_conv2d(&x, &w, None, (1, 1), (0, 0), (1, 1)).is_err());
        let w2 = Tensor::zeros(&[3, 5, 3, 3]);
        assert!(try_conv2d(&x, &w2, None, (1, 1), (1, 1), (1, 1)).is_err());
        let bad_bias = Tensor::zeros(&[2]);
        let w3 = Tensor::zeros(&[3, 2, 3, 3]);
        assert!(try_conv2d(&x, &w3, Some(&bad_bias), (1, 1), (1, 1), (1, 1)).is_err());
        assert!(try_conv2d(&Tensor::zeros(&[2, 2]), &w3, None, (1, 1), (1, 1), (1, 1)).is_err());
        assert!(try_conv2d(&x, &w3, None, (0, 1), (1, 1), (1, 1)).is_err());
    }

    /// `<conv2d(x), y> == <x, conv_transpose2d(y)>` for random `x`, `y`.
    #[test]
    fn conv_transpose2d_is_adjoint_of_conv2d() {
        let mut seed = 0xBEEF_CAFEu64;

        // (H, W, C, O, K, stride, pad) -- out_pad is derived so the transpose
        // lands exactly back on the original spatial extent.
        let cases: [(usize, usize, usize, usize, usize, usize, usize); 3] = [
            (8, 8, 3, 4, 3, 1, 1),
            (9, 9, 2, 3, 5, 2, 2),
            (7, 6, 3, 2, 3, 2, 1),
        ];

        for (h, wd, c, o, k, s, p) in cases {
            let x = random_tensor(&[1, c, h, wd], &mut seed);
            let wgt = random_tensor(&[o, c, k, k], &mut seed);
            let (oh, ow) = out_hw(h, wd, k, k, (s, s), (p, p), (1, 1)).unwrap();
            let y = random_tensor(&[1, o, oh, ow], &mut seed);

            // out_pad that makes the transpose output match the forward input.
            let op_h = h as isize - ((oh as isize - 1) * s as isize - 2 * p as isize + k as isize);
            let op_w = wd as isize - ((ow as isize - 1) * s as isize - 2 * p as isize + k as isize);
            assert!(op_h >= 0 && op_w >= 0, "case does not invert cleanly");
            let out_pad = (op_h as usize, op_w as usize);

            let cx = conv2d(&x, &wgt, None, (s, s), (p, p), (1, 1));
            assert_eq!(cx.shape, y.shape, "case {h}x{wd} k{k} s{s} p{p}");

            let cty = conv_transpose2d(&y, &wgt, None, (s, s), (p, p), out_pad);
            assert_eq!(
                cty.shape, x.shape,
                "adjoint shape mismatch for k{k} s{s} p{p} out_pad {out_pad:?}"
            );

            let lhs: f64 = cx
                .data
                .iter()
                .zip(y.data.iter())
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            let rhs: f64 = cty
                .data
                .iter()
                .zip(x.data.iter())
                .map(|(&a, &b)| a as f64 * b as f64)
                .sum();
            assert!(
                (lhs - rhs).abs() < 1e-4,
                "<Cx,y> = {lhs}, <x,C^T y> = {rhs} (k{k} s{s} p{p} out_pad {out_pad:?})"
            );
        }
    }

    #[test]
    fn conv_transpose2d_known_identity_weights() {
        // A single 1x1 kernel of weight 1 with stride 2 scatters each input
        // element to a strided position with zeros between.
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[1, 1, 2, 2]);
        let w = Tensor::from_slice(&[1.0], &[1, 1, 1, 1]);
        let y = conv_transpose2d(&x, &w, None, (2, 2), (0, 0), (0, 0));
        assert_eq!(y.shape, vec![1, 1, 3, 3]);
        assert_eq!(y.data, vec![1.0, 0.0, 2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 4.0]);
    }

    #[test]
    fn conv_transpose2d_rejects_bad_shapes() {
        let x = Tensor::zeros(&[1, 2, 4, 4]);
        let w = Tensor::zeros(&[3, 2, 3, 3]);
        assert!(try_conv_transpose2d(&x, &w, None, (1, 1), (1, 1), (0, 0)).is_err());
        let bad_bias = Tensor::zeros(&[1]);
        let w2 = Tensor::zeros(&[2, 3, 3, 3]);
        assert!(try_conv_transpose2d(&x, &w2, Some(&bad_bias), (1, 1), (1, 1), (0, 0)).is_err());
    }

    #[test]
    fn conv1d_matches_naive() {
        let mut seed = 0x0F0F_0F0Fu64;
        let x = random_tensor(&[2, 3, 10], &mut seed);
        let w = random_tensor(&[4, 3, 3], &mut seed);
        let b = random_tensor(&[4], &mut seed);
        let got = conv1d(&x, &w, Some(&b), 1, 1);
        assert_eq!(got.shape, vec![2, 4, 10]);

        let mut want = Tensor::zeros(&[2, 4, 10]);
        for ni in 0..2 {
            for oi in 0..4 {
                for li in 0..10 {
                    let mut acc = b.index(&[oi]);
                    for ci in 0..3 {
                        for ki in 0..3 {
                            let idx = li as isize + ki as isize - 1;
                            if idx < 0 || idx >= 10 {
                                continue;
                            }
                            acc += x.index(&[ni, ci, idx as usize]) * w.index(&[oi, ci, ki]);
                        }
                    }
                    want.set(&[ni, oi, li], acc);
                }
            }
        }
        assert_close(&got, &want, 1e-5, "conv1d");
    }

    #[test]
    fn conv1d_stride_and_padding() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0], &[1, 1, 5]);
        let w = Tensor::from_slice(&[1.0, 0.0, -1.0], &[1, 1, 3]);
        let y = conv1d(&x, &w, None, 2, 1);
        // padded [0,1,2,3,4,5,0]; windows at 0,2,4 -> (0-2)=-2, (2-4)=-2, (4-0)=4
        assert_eq!(y.shape, vec![1, 1, 3]);
        assert_eq!(y.data, vec![-2.0, -2.0, 4.0]);
    }

    #[test]
    fn conv1d_rejects_bad_shapes() {
        let x = Tensor::zeros(&[1, 2, 4]);
        let w = Tensor::zeros(&[3, 2, 9]);
        assert!(try_conv1d(&x, &w, None, 1, 0).is_err());
        let w2 = Tensor::zeros(&[3, 5, 2]);
        assert!(try_conv1d(&x, &w2, None, 1, 0).is_err());
        assert!(try_conv1d(&x, &w2, None, 0, 0).is_err());
        assert!(try_conv1d(&Tensor::zeros(&[1, 2]), &w2, None, 1, 0).is_err());
    }
}
