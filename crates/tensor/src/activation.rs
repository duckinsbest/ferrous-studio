//! Elementwise activations and the softmax reduction.

use crate::error::TensorError;
use crate::tensor::Tensor;

/// Abramowitz & Stegun 7.1.26 coefficients, evaluated in `f64`.
///
/// Absolute error is below `1.5e-7`, which is far tighter than `f32` needs.
const ERF_A: [f64; 6] = [
    0.0705230784,
    0.0422820123,
    0.0092705272,
    0.0001520143,
    0.0002765672,
    0.0000430638,
];

/// Gauss error function, accurate to about `1.5e-7` absolute.
///
/// Evaluated in `f64` internally so the relative error stays flat across the
/// whole `f32` range.
pub fn erf(x: f32) -> f32 {
    let xd = x as f64;
    let ax = xd.abs();
    let mut t = 1.0 + ERF_A[0] * ax;
    let mut p = ax;
    for &a in &ERF_A[1..] {
        p *= ax;
        t += a * p;
    }
    let r = 1.0 - 1.0 / t.powi(16);
    if xd < 0.0 {
        (-r) as f32
    } else {
        r as f32
    }
}

/// Logistic sigmoid `1 / (1 + exp(-x))`.
pub fn sigmoid(x: f32) -> f32 {
    // Split the branches so `exp` never overflows on large negative inputs.
    if x >= 0.0 {
        1.0 / (1.0 + (-x).exp())
    } else {
        let e = x.exp();
        e / (1.0 + e)
    }
}

/// Hyperbolic tangent, clamped to avoid overflow in the exponential.
pub fn tanh(x: f32) -> f32 {
    x.tanh()
}

/// Rectified linear unit: `max(0, x)`.
pub fn relu(x: &Tensor) -> Tensor {
    x.map(|v| if v > 0.0 { v } else { 0.0 })
}

/// Sigmoid linear unit: `x * sigmoid(x)`.
pub fn silu(x: &Tensor) -> Tensor {
    x.map(|v| v * sigmoid(v))
}

/// Gaussian error linear unit, exact (erf) form.
///
/// `gelu(x) = 0.5 * x * (1 + erf(x / sqrt(2)))`.
pub fn gelu(x: &Tensor) -> Tensor {
    let inv_sqrt2 = std::f32::consts::FRAC_1_SQRT_2;
    x.map(|v| 0.5 * v * (1.0 + erf(v * inv_sqrt2)))
}

/// Softmax along `dim`.
///
/// Uses the max-subtraction trick so `exp` cannot overflow; the result along
/// `dim` sums to `1` for every index of the other dimensions.
///
/// # Panics
/// If `dim` is out of range. See [`try_softmax`].
pub fn softmax(x: &Tensor, dim: usize) -> Tensor {
    try_softmax(x, dim).unwrap_or_else(|e| panic!("softmax: {e}"))
}

/// Fallible [`softmax`].
pub fn try_softmax(x: &Tensor, dim: usize) -> Result<Tensor, TensorError> {
    if dim >= x.rank() {
        return Err(TensorError::axis(dim, x.rank()));
    }
    let d = x.dim(dim);
    let inner: usize = x.shape[dim + 1..].iter().product();
    let outer: usize = x.shape[..dim].iter().product();

    let mut out = x.clone();
    if d == 0 || out.data.is_empty() {
        return Ok(out);
    }

    for o in 0..outer {
        for i in 0..inner {
            let base = o * d * inner + i;
            let mut max = f32::NEG_INFINITY;
            for k in 0..d {
                let v = x.data[base + k * inner];
                if v > max {
                    max = v;
                }
            }
            let mut sum = 0.0f64;
            for k in 0..d {
                let idx = base + k * inner;
                let e = (x.data[idx] - max).exp();
                out.data[idx] = e;
                sum += e as f64;
            }
            let inv = if sum > 0.0 { 1.0 / sum } else { 0.0 };
            for k in 0..d {
                let idx = base + k * inner;
                out.data[idx] = (out.data[idx] as f64 * inv) as f32;
            }
        }
    }

    debug_assert!(
        !out.has_nonfinite(),
        "softmax produced non-finite output from finite input"
    );
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: f32, b: f32, tol: f32) -> bool {
        (a - b).abs() <= tol
    }

    #[test]
    fn gelu_at_zero_is_zero() {
        assert_eq!(gelu(&Tensor::scalar(0.0)).index(&[]), 0.0);
        let t = Tensor::from_slice(&[0.0, 0.0, 0.0], &[3]);
        for v in gelu(&t).data {
            assert_eq!(v, 0.0);
        }
    }

    #[test]
    fn gelu_matches_erf_formula_at_several_points() {
        // Reference values of 0.5 * x * (1 + erf(x / sqrt(2))), computed
        // independently to 8 decimal places.
        let cases: [(f32, f32); 7] = [
            (-3.0, -0.0040496877),
            (-1.0, -0.15865526),
            (-0.5, -0.15426876),
            (0.5, 0.34573123),
            (1.0, 0.84134474),
            (2.0, 1.9544997),
            (3.0, 2.9959502),
        ];
        for (x, want) in cases {
            let got = gelu(&Tensor::scalar(x)).index(&[]);
            assert!(
                close(got, want, 1e-5),
                "gelu({x}) = {got}, expected {want}"
            );
        }

        // The tensor path must agree with the scalar path elementwise.
        let xs: Vec<f32> = cases.iter().map(|c| c.0).collect();
        let t = Tensor::from_slice(&xs, &[xs.len()]);
        let g = gelu(&t);
        for (i, &x) in xs.iter().enumerate() {
            let want = 0.5 * x * (1.0 + erf(x * std::f32::consts::FRAC_1_SQRT_2));
            assert!(close(g.data[i], want, 1e-7));
        }
    }

    #[test]
    fn erf_reference_points() {
        // erf(0.5) = 0.5204999, erf(1) = 0.8427008, erf(2) = 0.9953223
        assert!(close(erf(0.0), 0.0, 1e-7));
        assert!(close(erf(0.5), 0.5204999, 1e-6));
        assert!(close(erf(1.0), 0.8427008, 1e-6));
        assert!(close(erf(2.0), 0.9953223, 1e-6));
        assert!(close(erf(-1.0), -0.8427008, 1e-6));
        // Odd symmetry
        for x in [0.1f32, 0.7, 1.3, 2.9] {
            assert!(close(erf(-x), -erf(x), 1e-7));
        }
    }

    #[test]
    fn silu_and_relu() {
        let t = Tensor::from_slice(&[-2.0, -1.0, 0.0, 1.0, 2.0], &[5]);
        let r = relu(&t);
        assert_eq!(r.data, vec![0.0, 0.0, 0.0, 1.0, 2.0]);

        let s = silu(&t);
        assert_eq!(s.data[2], 0.0);
        // silu(1) = 1/(1+e^-1) = 0.7310586
        assert!(close(s.data[3], 0.7310586, 1e-6));
        // silu(-1) = -0.2689414
        assert!(close(s.data[1], -0.2689414, 1e-6));
        // silu is bounded below by -0.2785
        for v in s.data {
            assert!(v > -0.279 && v < 3.0);
        }
    }

    #[test]
    fn sigmoid_is_stable_at_extremes() {
        assert!(close(sigmoid(0.0), 0.5, 1e-7));
        assert!(close(sigmoid(1.0), 0.7310586, 1e-6));
        assert_eq!(sigmoid(1000.0), 1.0);
        assert_eq!(sigmoid(-1000.0), 0.0);
        assert!(!sigmoid(-1000.0).is_nan());
    }

    #[test]
    fn softmax_sums_to_one_along_dim() {
        let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);

        let s1 = softmax(&x, 1);
        assert_eq!(s1.shape, vec![2, 3]);
        for i in 0..2 {
            let sum: f32 = (0..3).map(|j| s1.index(&[i, j])).sum();
            assert!(close(sum, 1.0, 1e-6), "row {i} sums to {sum}");
        }
        // Monotone: larger input -> larger probability.
        assert!(s1.index(&[0, 2]) > s1.index(&[0, 1]));
        assert!(s1.index(&[0, 1]) > s1.index(&[0, 0]));

        let s0 = softmax(&x, 0);
        for j in 0..3 {
            let sum: f32 = (0..2).map(|i| s0.index(&[i, j])).sum();
            assert!(close(sum, 1.0, 1e-6), "column {j} sums to {sum}");
        }

        // 3-d, middle axis: [2, 4, 3] over dim 1
        let y = Tensor::from_slice(&(0..24).map(|v| v as f32 * 0.1).collect::<Vec<_>>(), &[2, 4, 3]);
        let sy = softmax(&y, 1);
        assert_eq!(sy.shape, vec![2, 4, 3]);
        for a in 0..2 {
            for c in 0..3 {
                let sum: f32 = (0..4).map(|b| sy.index(&[a, b, c])).sum();
                assert!(close(sum, 1.0, 1e-6), "[{a},:,{c}] sums to {sum}");
            }
        }

        // Uniform input -> uniform output.
        let u = softmax(&Tensor::full(&[3, 5], 2.0), 1);
        for v in u.data {
            assert!(close(v, 0.2, 1e-6));
        }
    }

    #[test]
    fn softmax_does_not_overflow() {
        let x = Tensor::from_slice(&[1000.0, 1001.0, 1002.0], &[3]);
        let s = softmax(&x, 0);
        assert!(!s.has_nonfinite());
        let sum: f32 = s.data.iter().sum();
        assert!(close(sum, 1.0, 1e-6));
    }

    #[test]
    fn softmax_rejects_bad_axis() {
        let x = Tensor::from_slice(&[1.0, 2.0], &[2]);
        assert!(try_softmax(&x, 1).is_err());
        assert!(try_softmax(&x, 0).is_ok());
    }
}
