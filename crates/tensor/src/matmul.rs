//! Matrix multiplication: 2-D and batched, cache blocked, with an AVX2/FMA
//! fast path selected at runtime.
//!
//! The inner kernel uses the `i-k-j` loop order so the innermost loop is a
//! contiguous axpy over the output row and the `b` row: both are unit stride,
//! which lets LLVM auto-vectorise the portable version and lets the hand
//! written AVX2 version use unaligned loads directly on the slices.

use crate::error::TensorError;
use crate::parallel::effective_threads;
use crate::tensor::Tensor;

/// Row-panel height for the blocked kernel, in rows.
const ROW_PANEL: usize = 64;
/// Depth of the `k` panel, in elements. Sized so a `b` panel of
/// `K_PANEL * N` floats fits comfortably in L2 for typical `n`.
const K_PANEL: usize = 256;

/// Multiply two tensors whose last two dimensions are `[m, k]` and `[k, n]`.
///
/// Leading dimensions are broadcast against each other with NumPy rules, so
/// `[4, 3, 5] @ [5, 2]` yields `[4, 3, 2]`.
///
/// # Panics
/// If the operands are not matrix-shaped or their contraction dimensions
/// disagree. Use [`try_matmul`] for a `Result`.
pub fn matmul(a: &Tensor, b: &Tensor) -> Tensor {
    try_matmul(a, b).unwrap_or_else(|e| panic!("matmul: {e}"))
}

/// Fallible [`matmul`].
pub fn try_matmul(a: &Tensor, b: &Tensor) -> Result<Tensor, TensorError> {
    if a.rank() < 2 {
        return Err(TensorError::RankMismatch {
            op: "matmul",
            expected: 2,
            got: a.rank(),
        });
    }
    if b.rank() < 2 {
        return Err(TensorError::RankMismatch {
            op: "matmul",
            expected: 2,
            got: b.rank(),
        });
    }

    let ar = a.rank();
    let br = b.rank();
    let m = a.shape[ar - 2];
    let k = a.shape[ar - 1];
    let k2 = b.shape[br - 2];
    let n = b.shape[br - 1];

    if k != k2 {
        return Err(TensorError::ShapeMismatch {
            op: "matmul",
            expected: vec![k, k],
            got: vec![k2, n],
        });
    }

    let a_batch = &a.shape[..ar - 2];
    let b_batch = &b.shape[..br - 2];
    let batch = crate::tensor::broadcast_shape("matmul", a_batch, b_batch)?;

    let batch_n: usize = batch.iter().product();
    let mut out_shape = batch.clone();
    out_shape.push(m);
    out_shape.push(n);

    let mut out = Tensor::zeros(&out_shape);
    if m == 0 || n == 0 || k == 0 || batch_n == 0 {
        return Ok(out);
    }

    debug_assert!(
        !a.has_nonfinite() && !b.has_nonfinite(),
        "matmul received non-finite input"
    );

    // Precompute per-batch operand bases so the hot loop is pointer arithmetic.
    let a_stride = m * k;
    let b_stride = k * n;
    let out_stride = m * n;

    let mut batch_idx = vec![0usize; batch.len()];
    for bi in 0..batch_n {
        decompose(bi, &batch, &mut batch_idx);
        let a_off = batch_base(a_batch, &batch_idx) * a_stride;
        let b_off = batch_base(b_batch, &batch_idx) * b_stride;
        let o_off = bi * out_stride;
        matmul_2d(
            &a.data[a_off..a_off + a_stride],
            &b.data[b_off..b_off + b_stride],
            &mut out.data[o_off..o_off + out_stride],
            m,
            k,
            n,
        );
    }

    Ok(out)
}

/// Decompose a flat index into `idx` against `shape`.
fn decompose(mut flat: usize, shape: &[usize], idx: &mut [usize]) {
    for d in (0..shape.len()).rev() {
        let extent = shape[d];
        idx[d] = if extent == 0 { 0 } else { flat % extent };
        flat /= extent.max(1);
    }
}

/// Flat offset contributed by the batch coordinates, honouring broadcast axes.
fn batch_base(batch_shape: &[usize], batch_idx: &[usize]) -> usize {
    if batch_shape.is_empty() {
        return 0;
    }
    let lead = batch_idx.len() - batch_shape.len();
    let mut flat = 0usize;
    let mut stride = 1usize;
    for i in (0..batch_shape.len()).rev() {
        let extent = batch_shape[i];
        let v = if extent == 1 { 0 } else { batch_idx[lead + i] };
        flat += v * stride;
        stride *= extent;
    }
    flat
}

/// Multiply a single `[m, k] x [k, n]` pair into a pre-zeroed `out`.
///
/// Dispatches to AVX2/FMA when the CPU supports it, otherwise to the portable
/// blocked kernel. Splits rows across threads when the work justifies it.
pub(crate) fn matmul_2d(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    debug_assert_eq!(a.len(), m * k);
    debug_assert_eq!(b.len(), k * n);
    debug_assert_eq!(out.len(), m * n);

    let flops = 2 * (m as u64) * (k as u64) * (n as u64);
    let threads = effective_threads(flops, m);

    if threads <= 1 {
        kernel_dispatch(a, b, out, m, k, n);
        return;
    }

    let rows_per_chunk = m.div_ceil(threads);
    // Split the output by rows; each chunk owns its rows of `a` and `out`.
    let out_chunks: Vec<&mut [f32]> = out.chunks_mut(rows_per_chunk * n).collect();
    std::thread::scope(|scope| {
        for (ci, chunk) in out_chunks.into_iter().enumerate() {
            let i0 = ci * rows_per_chunk;
            let rows = chunk.len() / n;
            let a_chunk = &a[i0 * k..(i0 + rows) * k];
            scope.spawn(move || kernel_dispatch(a_chunk, b, chunk, rows, k, n));
        }
    });
}

/// Pick the widest kernel the CPU can run and invoke it.
fn kernel_dispatch(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
        {
            // SAFETY: the feature checks above guarantee `avx2` and `fma` are
            // present, which is exactly the contract of the target-feature
            // function. All indexing inside is bounded by the slice lengths
            // that were just debug-asserted.
            unsafe { kernel_avx2(a, b, out, m, k, n) };
            return;
        }
    }
    kernel_portable(a, b, out, m, k, n);
}

/// Portable blocked kernel: `i-k-j` order, unit-stride inner loop.
///
/// Accumulates into `out`, which the caller has already zeroed.
pub(crate) fn kernel_portable(
    a: &[f32],
    b: &[f32],
    out: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
) {
    for k0 in (0..k).step_by(K_PANEL) {
        let k1 = (k0 + K_PANEL).min(k);
        for i0 in (0..m).step_by(ROW_PANEL) {
            let i1 = (i0 + ROW_PANEL).min(m);
            for i in i0..i1 {
                let a_row = &a[i * k + k0..i * k + k1];
                let o_row = &mut out[i * n..i * n + n];
                for (kk, &av) in a_row.iter().enumerate() {
                    let b_row = &b[(k0 + kk) * n..(k0 + kk) * n + n];
                    for j in 0..n {
                        o_row[j] += av * b_row[j];
                    }
                }
            }
        }
    }
}

/// AVX2 + FMA kernel, eight `f32` lanes per step.
///
/// # Safety
/// The caller must have verified `avx2` and `fma` support at runtime, and
/// `a.len() == m * k`, `b.len() == k * n`, `out.len() == m * n`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn kernel_avx2(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    use std::arch::x86_64::*;

    for i in 0..m {
        let a_row = &a[i * k..i * k + k];
        let o_row = &mut out[i * n..i * n + n];
        for (kk, &av) in a_row.iter().enumerate() {
            let b_row = &b[kk * n..kk * n + n];
            let avx = _mm256_set1_ps(av);
            let mut j = 0usize;
            while j + 8 <= n {
                // SAFETY: `j + 8 <= n` keeps both accesses inside their slices.
                let bv = _mm256_loadu_ps(b_row.as_ptr().add(j));
                let ov = _mm256_loadu_ps(o_row.as_ptr().add(j));
                let rv = _mm256_fmadd_ps(avx, bv, ov);
                _mm256_storeu_ps(o_row.as_mut_ptr().add(j), rv);
                j += 8;
            }
            while j < n {
                o_row[j] += av * b_row[j];
                j += 1;
            }
        }
    }
}

/// True when the AVX2/FMA path will be taken on this CPU.
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parallel::set_num_threads;

    /// Deterministic pseudo-random data: no external crates, reproducible.
    fn rng(seed: &mut u64) -> f32 {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let bits = (*seed >> 33) as u32;
        (bits as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    fn random_tensor(shape: &[usize], seed: &mut u64) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| rng(seed)).collect();
        Tensor::from_slice(&data, shape)
    }

    fn naive_matmul(a: &Tensor, b: &Tensor) -> Tensor {
        let m = a.dim(0);
        let k = a.dim(1);
        let n = b.dim(1);
        let mut out = Tensor::zeros(&[m, n]);
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += a.index(&[i, kk]) as f64 * b.index(&[kk, j]) as f64;
                }
                out.set(&[i, j], acc as f32);
            }
        }
        out
    }

    fn assert_close(a: &Tensor, b: &Tensor, tol: f32, what: &str) {
        assert_eq!(a.shape, b.shape, "{what}: shape");
        for (i, (x, y)) in a.data.iter().zip(b.data.iter()).enumerate() {
            let d = (x - y).abs();
            let scale = 1.0f32.max(x.abs()).max(y.abs());
            assert!(
                d <= tol * scale,
                "{what}: element {i} differs: {x} vs {y} (delta {d})"
            );
        }
    }

    #[test]
    fn matmul_matches_naive_reference() {
        let mut seed = 0xDEAD_BEEF_1234_5678u64;
        let cases: [(usize, usize, usize); 3] = [
            (1, 1, 1),
            (16, 16, 16),
            (7, 13, 5), // non-square, primes, exercises the 8-lane tail
        ];
        for (m, k, n) in cases {
            let a = random_tensor(&[m, k], &mut seed);
            let b = random_tensor(&[k, n], &mut seed);
            let got = matmul(&a, &b);
            let want = naive_matmul(&a, &b);
            assert_eq!(got.shape, vec![m, n]);
            assert_close(&got, &want, 1e-5, &format!("matmul {m}x{k}x{n}"));
        }
    }

    #[test]
    fn matmul_larger_matches_naive() {
        let mut seed = 0x0BAD_F00D_0BAD_F00Du64;
        let (m, k, n) = (33, 29, 17);
        let a = random_tensor(&[m, k], &mut seed);
        let b = random_tensor(&[k, n], &mut seed);
        assert_close(
            &matmul(&a, &b),
            &naive_matmul(&a, &b),
            1e-4,
            "matmul 33x29x17",
        );
    }

    #[test]
    fn batched_matmul_broadcasts_batch_dims() {
        let mut seed = 7u64;
        // [2, 3, 4] @ [4, 5] -> [2, 3, 5]
        let a = random_tensor(&[2, 3, 4], &mut seed);
        let b = random_tensor(&[4, 5], &mut seed);
        let got = matmul(&a, &b);
        assert_eq!(got.shape, vec![2, 3, 5]);
        for bi in 0..2 {
            let a_i = a.slice(&[(bi, bi + 1)]).reshape(&[3, 4]);
            let want = naive_matmul(&a_i, &b);
            for i in 0..3 {
                for j in 0..5 {
                    let d = (got.index(&[bi, i, j]) - want.index(&[i, j])).abs();
                    assert!(d < 1e-5, "batch {bi} ({i},{j}) delta {d}");
                }
            }
        }

        // [4, 1, 3, 2] @ [3, 3, 2, 6] -> [4, 3, 3, 6]
        let x = random_tensor(&[4, 1, 3, 2], &mut seed);
        let y = random_tensor(&[3, 3, 2, 6], &mut seed);
        let z = matmul(&x, &y);
        assert_eq!(z.shape, vec![4, 3, 3, 6]);
    }

    #[test]
    fn matmul_rejects_bad_shapes() {
        let a = Tensor::zeros(&[3, 4]);
        let b = Tensor::zeros(&[5, 6]);
        assert!(try_matmul(&a, &b).is_err());
        assert!(try_matmul(&Tensor::zeros(&[3]), &b).is_err());
        assert!(try_matmul(&a, &Tensor::zeros(&[4])).is_err());
    }

    #[test]
    fn kernels_agree_with_each_other() {
        let mut seed = 99u64;
        for (m, k, n) in [(1, 1, 1), (3, 5, 7), (8, 8, 8), (17, 9, 33)] {
            let a = random_tensor(&[m, k], &mut seed);
            let b = random_tensor(&[k, n], &mut seed);
            let mut out_p = vec![0.0f32; m * n];
            let mut out_v = vec![0.0f32; m * n];
            kernel_portable(&a.data, &b.data, &mut out_p, m, k, n);
            kernel_dispatch(&a.data, &b.data, &mut out_v, m, k, n);
            for (x, y) in out_p.iter().zip(out_v.iter()) {
                assert!((x - y).abs() < 1e-5, "portable vs dispatched: {x} vs {y}");
            }
        }
    }

    #[test]
    fn multithreaded_matches_singlethreaded() {
        let mut seed = 4242u64;
        let a = random_tensor(&[128, 96], &mut seed);
        let b = random_tensor(&[96, 64], &mut seed);

        set_num_threads(1);
        let single = matmul(&a, &b);
        set_num_threads(4);
        let multi = matmul(&a, &b);
        set_num_threads(1);

        assert_close(&multi, &single, 1e-5, "threaded matmul");
    }

    #[test]
    fn avx2_path_is_not_slower_than_portable() {
        let mut seed = 0x5EEDu64;
        let (m, k, n) = (512, 512, 512);
        let a = random_tensor(&[m, k], &mut seed);
        let b = random_tensor(&[k, n], &mut seed);

        let mut out = vec![0.0f32; m * n];

        let mut time = |use_simd: bool| -> f64 {
            let mut best = f64::MAX;
            for _ in 0..3 {
                out.fill(0.0);
                let t0 = std::time::Instant::now();
                if use_simd {
                    kernel_dispatch(&a.data, &b.data, &mut out, m, k, n);
                } else {
                    kernel_portable(&a.data, &b.data, &mut out, m, k, n);
                }
                let dt = t0.elapsed().as_secs_f64();
                best = best.min(dt);
            }
            best
        };

        // Warm caches, then measure.
        let _ = time(false);
        let portable = time(false);

        if !has_avx2_fma() {
            assert!(portable > 0.0, "portable kernel produced no timing");
            return;
        }

        let simd = time(true);
        assert!(simd > 0.0, "avx2 kernel produced no timing");
        // Generous bound: this must not flake on a noisy shared VM, but a real
        // regression (portable winning) is still caught.
        assert!(
            simd <= portable * 1.25,
            "avx2 kernel slower than portable: {:.3} ms vs {:.3} ms",
            simd * 1e3,
            portable * 1e3
        );
    }

    #[test]
    fn perf_smoke_512_cubed_completes() {
        let mut seed = 1234u64;
        let a = random_tensor(&[512, 512], &mut seed);
        let b = random_tensor(&[512, 512], &mut seed);
        let t0 = std::time::Instant::now();
        let out = matmul(&a, &b);
        let dt = t0.elapsed();
        assert_eq!(out.shape, vec![512, 512]);
        assert!(!out.has_nonfinite(), "512^3 matmul produced non-finite output");
        // Loose sanity bound: even a debug build of the portable kernel is far
        // under this. Guards against accidental O(n^4) behaviour.
        assert!(
            dt.as_secs_f64() < 60.0,
            "512^3 matmul took {dt:?}, which suggests an algorithmic regression"
        );
    }
}
