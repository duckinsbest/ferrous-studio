//! Normalisation layers: group norm (the Demucs workhorse) and layer norm.

use crate::error::TensorError;
use crate::tensor::Tensor;

/// Group normalisation over `[N, C, ...]` with no affine parameters.
///
/// Channels are split into `groups` contiguous blocks; each `(batch, group)`
/// pair is normalised over every channel in the block *and* every spatial
/// element, using the biased variance.
///
/// # Panics
/// If `groups` is zero or does not divide the channel count. See
/// [`try_group_norm`].
pub fn group_norm(x: &Tensor, groups: usize, eps: f32) -> Tensor {
    try_group_norm(x, groups, eps).unwrap_or_else(|e| panic!("group_norm: {e}"))
}

/// Fallible [`group_norm`].
pub fn try_group_norm(x: &Tensor, groups: usize, eps: f32) -> Result<Tensor, TensorError> {
    if x.rank() < 2 {
        return Err(TensorError::RankMismatch {
            op: "group_norm",
            expected: 2,
            got: x.rank(),
        });
    }
    if groups == 0 {
        return Err(TensorError::geometry(
            "group_norm",
            "groups must be non-zero",
        ));
    }
    let n = x.dim(0);
    let c = x.dim(1);
    if c % groups != 0 {
        return Err(TensorError::geometry(
            "group_norm",
            "channels must be divisible by groups",
        ));
    }
    if !(eps >= 0.0) {
        return Err(TensorError::geometry(
            "group_norm",
            "eps must be non-negative",
        ));
    }

    let spatial: usize = x.shape[2..].iter().product();
    let per_group = c / groups;
    let group_len = per_group * spatial;

    let mut out = x.clone();
    if group_len == 0 || n == 0 {
        return Ok(out);
    }

    for ni in 0..n {
        let base = ni * c * spatial;
        for gi in 0..groups {
            let start = base + gi * group_len;
            let slice = &x.data[start..start + group_len];

            let mean = slice.iter().map(|&v| v as f64).sum::<f64>() / group_len as f64;
            let var = slice
                .iter()
                .map(|&v| {
                    let d = v as f64 - mean;
                    d * d
                })
                .sum::<f64>()
                / group_len as f64;
            let inv = 1.0 / (var + eps as f64).sqrt();

            let dst = &mut out.data[start..start + group_len];
            for (d, &v) in dst.iter_mut().zip(slice.iter()) {
                *d = ((v as f64 - mean) * inv) as f32;
            }
        }
    }

    debug_assert!(
        !out.has_nonfinite(),
        "group_norm produced non-finite output from finite input"
    );
    Ok(out)
}

/// Layer normalisation over the trailing `normalized_shape` dimensions.
///
/// Every leading index forms an independent row; each row is normalised to zero
/// mean and unit biased variance over the trailing elements. No affine
/// parameters are applied.
///
/// # Panics
/// If the trailing extents do not match `normalized_shape`. See
/// [`try_layer_norm`].
pub fn layer_norm(x: &Tensor, normalized_shape: &[usize], eps: f32) -> Tensor {
    try_layer_norm(x, normalized_shape, eps).unwrap_or_else(|e| panic!("layer_norm: {e}"))
}

/// Fallible [`layer_norm`].
pub fn try_layer_norm(
    x: &Tensor,
    normalized_shape: &[usize],
    eps: f32,
) -> Result<Tensor, TensorError> {
    if normalized_shape.is_empty() {
        return Err(TensorError::geometry(
            "layer_norm",
            "normalized_shape must be non-empty",
        ));
    }
    if normalized_shape.len() > x.rank() {
        return Err(TensorError::RankMismatch {
            op: "layer_norm",
            expected: x.rank(),
            got: normalized_shape.len(),
        });
    }
    let lead = x.rank() - normalized_shape.len();
    if x.shape[lead..] != *normalized_shape {
        return Err(TensorError::ShapeMismatch {
            op: "layer_norm",
            expected: normalized_shape.to_vec(),
            got: x.shape[lead..].to_vec(),
        });
    }
    if !(eps >= 0.0) {
        return Err(TensorError::geometry(
            "layer_norm",
            "eps must be non-negative",
        ));
    }

    let row_len: usize = normalized_shape.iter().product();
    let mut out = x.clone();
    if row_len == 0 || out.data.is_empty() {
        return Ok(out);
    }
    let rows = out.data.len() / row_len;

    for r in 0..rows {
        let start = r * row_len;
        let slice = &x.data[start..start + row_len];
        let mean = slice.iter().map(|&v| v as f64).sum::<f64>() / row_len as f64;
        let var = slice
            .iter()
            .map(|&v| {
                let d = v as f64 - mean;
                d * d
            })
            .sum::<f64>()
            / row_len as f64;
        let inv = 1.0 / (var + eps as f64).sqrt();

        let dst = &mut out.data[start..start + row_len];
        for (d, &v) in dst.iter_mut().zip(slice.iter()) {
            *d = ((v as f64 - mean) * inv) as f32;
        }
    }

    debug_assert!(
        !out.has_nonfinite(),
        "layer_norm produced non-finite output from finite input"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_slice(&data, shape)
    }

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol * 1.0f32.max(a.abs()).max(b.abs())
    }

    /// Reference implementation: independent of the production code path.
    fn reference_norm(values: &[f32], eps: f32) -> Vec<f32> {
        let n = values.len() as f32;
        let mean = values.iter().sum::<f32>() / n;
        let var = values.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
        let inv = 1.0 / (var + eps).sqrt();
        values.iter().map(|v| (v - mean) * inv).collect()
    }

    #[test]
    fn group_norm_matches_hand_computation_on_2x3x4() {
        // 2 samples, 3 channels, 4 spatial. groups = 3 -> one channel per group.
        let x = ramp(&[2, 3, 4]);
        let eps = 1e-5;
        let got = group_norm(&x, 3, eps);
        assert_eq!(got.shape, vec![2, 3, 4]);

        // Channel 0 of sample 0 holds [0,1,2,3]: mean 1.5, biased var 1.25.
        let mean = 1.5f32;
        let var = 1.25f32;
        let inv = 1.0 / (var + eps).sqrt();
        for j in 0..4 {
            let want = (j as f32 - mean) * inv;
            assert!(
                close(got.index(&[0, 0, j]), want, 1e-6),
                "got {} want {want}",
                got.index(&[0, 0, j])
            );
        }
        // Every group is normalised: mean ~ 0, biased var ~ 1.
        for ni in 0..2 {
            for ci in 0..3 {
                let vals: Vec<f32> = (0..4).map(|j| got.index(&[ni, ci, j])).collect();
                let m = vals.iter().sum::<f32>() / 4.0;
                assert!(m.abs() < 1e-5, "group mean {m}");
                let v = vals.iter().map(|d| d * d).sum::<f32>() / 4.0;
                assert!((v - var / (var + eps)).abs() < 1e-5, "group var {v}");
            }
        }

        // Full cross-check against the reference for every group.
        for ni in 0..2 {
            for ci in 0..3 {
                let vals: Vec<f32> = (0..4).map(|j| x.index(&[ni, ci, j])).collect();
                let want = reference_norm(&vals, eps);
                for j in 0..4 {
                    assert!(
                        close(got.index(&[ni, ci, j]), want[j], 1e-6),
                        "mismatch at [{ni},{ci},{j}]"
                    );
                }
            }
        }
    }

    #[test]
    fn group_norm_single_group_spans_all_channels() {
        let x = ramp(&[2, 3, 4]);
        let eps = 1e-5;
        let got = group_norm(&x, 1, eps);
        for ni in 0..2 {
            let mut vals = Vec::new();
            for ci in 0..3 {
                for j in 0..4 {
                    vals.push(x.index(&[ni, ci, j]));
                }
            }
            let want = reference_norm(&vals, eps);
            let mut k = 0;
            for ci in 0..3 {
                for j in 0..4 {
                    assert!(close(got.index(&[ni, ci, j]), want[k], 1e-6));
                    k += 1;
                }
            }
        }
    }

    #[test]
    fn group_norm_rejects_bad_groups() {
        let x = ramp(&[2, 3, 4]);
        assert!(try_group_norm(&x, 2, 1e-5).is_err()); // 3 % 2 != 0
        assert!(try_group_norm(&x, 0, 1e-5).is_err());
        assert!(try_group_norm(&Tensor::zeros(&[4]), 1, 1e-5).is_err());
        assert!(try_group_norm(&x, 3, -1.0).is_err());
    }

    #[test]
    fn layer_norm_matches_hand_computation_on_2x3x4() {
        let x = ramp(&[2, 3, 4]);
        let eps = 1e-5;
        let got = layer_norm(&x, &[4], eps);
        assert_eq!(got.shape, vec![2, 3, 4]);

        // Row [0,1,2,3]: mean 1.5, biased var 1.25.
        let inv = 1.0 / (1.25f32 + eps).sqrt();
        for j in 0..4 {
            let want = (j as f32 - 1.5) * inv;
            assert!(close(got.index(&[0, 0, j]), want, 1e-6));
        }
        // Row [8,9,10,11]: mean 9.5, same var.
        for j in 0..4 {
            let want = (8.0 + j as f32 - 9.5) * inv;
            assert!(close(got.index(&[1, 0, j]), want, 1e-6));
        }

        // Cross-check every row against the reference.
        for ni in 0..2 {
            for ci in 0..3 {
                let vals: Vec<f32> = (0..4).map(|j| x.index(&[ni, ci, j])).collect();
                let want = reference_norm(&vals, eps);
                for j in 0..4 {
                    assert!(close(got.index(&[ni, ci, j]), want[j], 1e-6));
                }
            }
        }
    }

    #[test]
    fn layer_norm_multi_dim_normalized_shape() {
        let x = ramp(&[2, 2, 3]);
        let got = layer_norm(&x, &[2, 3], 1e-5);
        assert_eq!(got.shape, vec![2, 2, 3]);
        // Each sample of 6 elements is one row.
        for ni in 0..2 {
            let vals: Vec<f32> = (0..6).map(|k| x.data[ni * 6 + k]).collect();
            let want = reference_norm(&vals, 1e-5);
            for k in 0..6 {
                assert!(close(got.data[ni * 6 + k], want[k], 1e-6));
            }
        }
    }

    #[test]
    fn layer_norm_rejects_bad_shapes() {
        let x = ramp(&[2, 3, 4]);
        assert!(try_layer_norm(&x, &[5], 1e-5).is_err());
        assert!(try_layer_norm(&x, &[], 1e-5).is_err());
        assert!(try_layer_norm(&x, &[2, 3, 4, 5], 1e-5).is_err());
        assert!(try_layer_norm(&x, &[3, 4], 1e-5).is_ok());
    }

    #[test]
    fn norms_handle_constant_input_without_nan() {
        let x = Tensor::full(&[2, 4, 3], 5.0);
        let g = group_norm(&x, 2, 1e-5);
        assert!(!g.has_nonfinite());
        for v in g.data {
            assert!(v.abs() < 1e-5, "constant input should normalise to zero");
        }
        let l = layer_norm(&x, &[3], 1e-5);
        assert!(!l.has_nonfinite());
        for v in l.data {
            assert!(v.abs() < 1e-5);
        }
    }
}
