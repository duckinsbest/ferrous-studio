//! Core N-dimensional array type and the shape algebra it needs.
//!
//! Storage is a single flat `Vec<f32>` in row-major (C) order. Every shape
//! transformation is expressed as a change of strides or a gather, so nothing
//! here allocates more than the destination buffer.

use crate::error::TensorError;

/// N-dimensional, row-major tensor of `f32`.
///
/// `data.len()` is always exactly `shape.iter().product()`. The fields are
/// public because the crate is a leaf utility: callers frequently want to move
/// a buffer in or out without a copy.
#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    /// Flattened element storage, row-major, outermost dimension first.
    pub data: Vec<f32>,
    /// Extents of each dimension, outermost first.
    pub shape: Vec<usize>,
}

/// Row-major strides for `shape`, in elements.
///
/// A zero-sized dimension yields strides that are still arithmetically
/// consistent; the element count is simply zero.
pub(crate) fn compute_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1usize; shape.len()];
    let mut acc = 1usize;
    for i in (0..shape.len()).rev() {
        strides[i] = acc;
        acc = acc.saturating_mul(shape[i]);
    }
    strides
}

/// Number of elements implied by `shape`, or an error on overflow.
pub(crate) fn numel(shape: &[usize]) -> Result<usize, TensorError> {
    let mut n = 1usize;
    for &d in shape {
        n = n
            .checked_mul(d)
            .ok_or_else(|| TensorError::geometry("shape", "element count overflows usize"))?;
    }
    Ok(n)
}

/// Flatten a multi-index against `strides`.
///
/// # Panics
/// If `idx.len() != strides.len()`. Callers validate rank before calling.
pub(crate) fn flatten(idx: &[usize], strides: &[usize]) -> usize {
    debug_assert_eq!(idx.len(), strides.len());
    let mut off = 0usize;
    for (i, &v) in idx.iter().enumerate() {
        off += v * strides[i];
    }
    off
}

/// Broadcast two shape slices against each other using NumPy rules.
///
/// Dimensions are aligned from the right; a pair is compatible when the extents
/// are equal or one of them is `1`.
pub(crate) fn broadcast_shape(
    op: &'static str,
    a: &[usize],
    b: &[usize],
) -> Result<Vec<usize>, TensorError> {
    let rank = a.len().max(b.len());
    let mut out = vec![1usize; rank];
    for k in 0..rank {
        let da = if k < rank - a.len() {
            1
        } else {
            a[k - (rank - a.len())]
        };
        let db = if k < rank - b.len() {
            1
        } else {
            b[k - (rank - b.len())]
        };
        out[k] = if da == db {
            da
        } else if da == 1 {
            db
        } else if db == 1 {
            da
        } else {
            return Err(TensorError::ShapeMismatch {
                op,
                expected: a.to_vec(),
                got: b.to_vec(),
            });
        };
    }
    Ok(out)
}

impl Tensor {
    /// Allocate a zero-filled tensor of `shape`.
    ///
    /// # Panics
    /// If the element count overflows `usize`.
    pub fn zeros(shape: &[usize]) -> Self {
        let n = numel(shape).unwrap_or_else(|e| panic!("Tensor::zeros: {e}"));
        Tensor {
            data: vec![0.0; n],
            shape: shape.to_vec(),
        }
    }

    /// Fill a tensor with `v`.
    pub fn full(shape: &[usize], v: f32) -> Self {
        let mut t = Self::zeros(shape);
        t.data.fill(v);
        t
    }

    /// Build a tensor from a flat buffer.
    ///
    /// # Panics
    /// If `data.len()` differs from the element count of `shape`.
    pub fn from_slice(data: &[f32], shape: &[usize]) -> Self {
        Self::try_from_slice(data, shape).unwrap_or_else(|e| panic!("Tensor::from_slice: {e}"))
    }

    /// Fallible [`Tensor::from_slice`].
    pub fn try_from_slice(data: &[f32], shape: &[usize]) -> Result<Self, TensorError> {
        let n = numel(shape)?;
        if n != data.len() {
            return Err(TensorError::ElementCountMismatch {
                expected: n,
                got: data.len(),
            });
        }
        Ok(Tensor {
            data: data.to_vec(),
            shape: shape.to_vec(),
        })
    }

    /// A rank-0 tensor holding `v`.
    pub fn scalar(v: f32) -> Self {
        Tensor {
            data: vec![v],
            shape: Vec::new(),
        }
    }

    /// Number of elements.
    pub fn len(&self) -> usize {
        self.data.len()
    }

    /// True when the tensor holds no elements (any extent is zero, or rank is 0 with no data).
    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Number of dimensions. A scalar has rank `0`.
    pub fn rank(&self) -> usize {
        self.shape.len()
    }

    /// Extent of dimension `i`.
    ///
    /// # Panics
    /// If `i >= self.rank()`.
    pub fn dim(&self, i: usize) -> usize {
        self.shape[i]
    }

    /// Row-major strides, in elements.
    pub fn strides(&self) -> Vec<usize> {
        compute_strides(&self.shape)
    }

    /// Read the element at `idx`.
    ///
    /// # Panics
    /// If `idx` has the wrong rank or any component is out of range.
    pub fn index(&self, idx: &[usize]) -> f32 {
        self.data[self.offset_checked(idx)]
    }

    /// Write the element at `idx`.
    ///
    /// # Panics
    /// If `idx` has the wrong rank or any component is out of range.
    pub fn set(&mut self, idx: &[usize], v: f32) {
        let off = self.offset_checked(idx);
        self.data[off] = v;
    }

    /// Flat offset for `idx`, with full bounds checking.
    ///
    /// # Panics
    /// If `idx` has the wrong rank or any component is out of range.
    pub fn offset_checked(&self, idx: &[usize]) -> usize {
        assert_eq!(
            idx.len(),
            self.shape.len(),
            "index rank {} != tensor rank {}",
            idx.len(),
            self.shape.len()
        );
        let strides = compute_strides(&self.shape);
        let mut off = 0usize;
        for (d, &v) in idx.iter().enumerate() {
            assert!(
                v < self.shape[d],
                "index {v} out of range for dim {d} of extent {}",
                self.shape[d]
            );
            off += v * strides[d];
        }
        off
    }

    /// Reinterpret the same buffer under a new shape.
    ///
    /// # Panics
    /// If the element counts differ.
    pub fn reshape(&self, shape: &[usize]) -> Self {
        self.try_reshape(shape)
            .unwrap_or_else(|e| panic!("Tensor::reshape: {e}"))
    }

    /// Fallible [`Tensor::reshape`]. Validates the element count.
    pub fn try_reshape(&self, shape: &[usize]) -> Result<Self, TensorError> {
        let n = numel(shape)?;
        if n != self.data.len() {
            return Err(TensorError::ElementCountMismatch {
                expected: n,
                got: self.data.len(),
            });
        }
        Ok(Tensor {
            data: self.data.clone(),
            shape: shape.to_vec(),
        })
    }

    /// General N-d transpose: output dimension `i` is input dimension `order[i]`.
    ///
    /// # Panics
    /// If `order` is not a permutation of `0..rank`.
    pub fn permute(&self, order: &[usize]) -> Self {
        self.try_permute(order)
            .unwrap_or_else(|e| panic!("Tensor::permute: {e}"))
    }

    /// Fallible [`Tensor::permute`].
    pub fn try_permute(&self, order: &[usize]) -> Result<Self, TensorError> {
        let r = self.rank();
        if order.len() != r {
            return Err(TensorError::RankMismatch {
                op: "permute",
                expected: r,
                got: order.len(),
            });
        }
        let mut seen = vec![false; r];
        for &o in order {
            if o >= r || seen[o] {
                return Err(TensorError::geometry(
                    "permute",
                    "order is not a permutation of 0..rank",
                ));
            }
            seen[o] = true;
        }

        let out_shape: Vec<usize> = order.iter().map(|&o| self.shape[o]).collect();
        let src_strides = compute_strides(&self.shape);
        let out_strides = compute_strides(&out_shape);
        let n = self.data.len();
        let mut data = vec![0.0f32; n];

        if n == 0 {
            return Ok(Tensor {
                data,
                shape: out_shape,
            });
        }

        let mut idx = vec![0usize; r];
        for (flat, slot) in data.iter_mut().enumerate() {
            // decompose the output flat index
            let mut rem = flat;
            for d in 0..r {
                idx[d] = rem / out_strides[d];
                rem %= out_strides[d];
            }
            // scatter into the source index space
            let mut src = 0usize;
            for d in 0..r {
                src += idx[d] * src_strides[order[d]];
            }
            *slot = self.data[src];
        }

        Ok(Tensor {
            data,
            shape: out_shape,
        })
    }

    /// Materialise this tensor at a larger shape using NumPy broadcasting.
    ///
    /// Dimensions align from the right. Extents of `1` are repeated.
    ///
    /// # Panics
    /// If `shape` is incompatible.
    pub fn broadcast_to(&self, shape: &[usize]) -> Self {
        self.try_broadcast_to(shape)
            .unwrap_or_else(|e| panic!("Tensor::broadcast_to: {e}"))
    }

    /// Fallible [`Tensor::broadcast_to`].
    pub fn try_broadcast_to(&self, shape: &[usize]) -> Result<Self, TensorError> {
        if shape.len() < self.rank() {
            return Err(TensorError::ShapeMismatch {
                op: "broadcast_to",
                expected: shape.to_vec(),
                got: self.shape.clone(),
            });
        }
        let lead = shape.len() - self.rank();
        for i in 0..self.rank() {
            let want = shape[lead + i];
            let have = self.shape[i];
            if have != want && have != 1 {
                return Err(TensorError::ShapeMismatch {
                    op: "broadcast_to",
                    expected: shape.to_vec(),
                    got: self.shape.clone(),
                });
            }
        }

        let out_n = numel(shape)?;
        if out_n == 0 {
            return Ok(Tensor {
                data: Vec::new(),
                shape: shape.to_vec(),
            });
        }

        // Strides of the source, right-aligned against the target, zeroed where broadcast.
        let src_strides = compute_strides(&self.shape);
        let mut eff_strides = vec![0usize; shape.len()];
        for i in 0..self.rank() {
            let d = self.shape[i];
            eff_strides[lead + i] = if d == 1 { 0 } else { src_strides[i] };
        }
        let out_strides = compute_strides(shape);
        let rank = shape.len();

        let mut data = vec![0.0f32; out_n];
        let mut idx = vec![0usize; rank];
        for (flat, slot) in data.iter_mut().enumerate() {
            let mut rem = flat;
            for d in 0..rank {
                idx[d] = rem / out_strides[d];
                rem %= out_strides[d];
            }
            *slot = self.data[flatten(&idx, &eff_strides)];
        }

        Ok(Tensor {
            data,
            shape: shape.to_vec(),
        })
    }

    /// Half-open slice `[start, end)` per dimension.
    ///
    /// Fewer ranges than the rank is allowed: the remaining dimensions are
    /// taken whole. `ranges[i].0 <= ranges[i].1 <= shape[i]` is enforced.
    ///
    /// # Panics
    /// If a range is malformed or there are more ranges than dimensions.
    pub fn slice(&self, ranges: &[(usize, usize)]) -> Self {
        self.try_slice(ranges)
            .unwrap_or_else(|e| panic!("Tensor::slice: {e}"))
    }

    /// Fallible [`Tensor::slice`].
    pub fn try_slice(&self, ranges: &[(usize, usize)]) -> Result<Self, TensorError> {
        let r = self.rank();
        if ranges.len() > r {
            return Err(TensorError::RankMismatch {
                op: "slice",
                expected: r,
                got: ranges.len(),
            });
        }
        let mut starts = vec![0usize; r];
        let mut out_shape = self.shape.clone();
        for (d, &(lo, hi)) in ranges.iter().enumerate() {
            if lo > hi || hi > self.shape[d] {
                return Err(TensorError::geometry(
                    "slice",
                    "range out of bounds or reversed",
                ));
            }
            starts[d] = lo;
            out_shape[d] = hi - lo;
        }

        let out_n = numel(&out_shape)?;
        let src_strides = compute_strides(&self.shape);
        let out_strides = compute_strides(&out_shape);
        let mut data = vec![0.0f32; out_n];
        if out_n > 0 {
            let mut idx = vec![0usize; r];
            for (flat, slot) in data.iter_mut().enumerate() {
                let mut rem = flat;
                for d in 0..r {
                    idx[d] = rem / out_strides[d];
                    rem %= out_strides[d];
                }
                let mut src = 0usize;
                for d in 0..r {
                    src += (starts[d] + idx[d]) * src_strides[d];
                }
                *slot = self.data[src];
            }
        }
        Ok(Tensor {
            data,
            shape: out_shape,
        })
    }

    /// Concatenate along `dim`. All other extents must match.
    ///
    /// # Panics
    /// If shapes are incompatible or `dim` is out of range.
    pub fn concat(a: &Self, b: &Self, dim: usize) -> Self {
        Self::try_concat(a, b, dim).unwrap_or_else(|e| panic!("Tensor::concat: {e}"))
    }

    /// Fallible [`Tensor::concat`].
    pub fn try_concat(a: &Self, b: &Self, dim: usize) -> Result<Self, TensorError> {
        if a.rank() != b.rank() {
            return Err(TensorError::RankMismatch {
                op: "concat",
                expected: a.rank(),
                got: b.rank(),
            });
        }
        let r = a.rank();
        if dim >= r {
            return Err(TensorError::axis(dim, r));
        }
        for d in 0..r {
            if d != dim && a.shape[d] != b.shape[d] {
                return Err(TensorError::ShapeMismatch {
                    op: "concat",
                    expected: a.shape.clone(),
                    got: b.shape.clone(),
                });
            }
        }

        let mut out_shape = a.shape.clone();
        out_shape[dim] = a.shape[dim] + b.shape[dim];
        let out_n = numel(&out_shape)?;
        let inner: usize = out_shape[dim + 1..].iter().product();
        let outer: usize = out_shape[..dim].iter().product();
        let a_dim = a.shape[dim];
        let b_dim = b.shape[dim];

        let mut data = Vec::with_capacity(out_n);
        for o in 0..outer {
            let a_base = o * a_dim * inner;
            data.extend_from_slice(&a.data[a_base..a_base + a_dim * inner]);
            let b_base = o * b_dim * inner;
            data.extend_from_slice(&b.data[b_base..b_base + b_dim * inner]);
        }

        Ok(Tensor {
            data,
            shape: out_shape,
        })
    }

    /// Elementwise addition with NumPy broadcasting.
    ///
    /// # Panics
    /// If the shapes are not broadcast compatible.
    pub fn add(&self, other: &Self) -> Self {
        self.try_add(other)
            .unwrap_or_else(|e| panic!("Tensor::add: {e}"))
    }

    /// Fallible [`Tensor::add`].
    pub fn try_add(&self, other: &Self) -> Result<Self, TensorError> {
        self.zip_with("add", other, |a, b| a + b)
    }

    /// Elementwise product with NumPy broadcasting.
    ///
    /// # Panics
    /// If the shapes are not broadcast compatible.
    pub fn mul(&self, other: &Self) -> Self {
        self.try_mul(other)
            .unwrap_or_else(|e| panic!("Tensor::mul: {e}"))
    }

    /// Fallible [`Tensor::mul`].
    pub fn try_mul(&self, other: &Self) -> Result<Self, TensorError> {
        self.zip_with("mul", other, |a, b| a * b)
    }

    /// Elementwise binary op under broadcasting, without materialising operands.
    fn zip_with(
        &self,
        op: &'static str,
        other: &Self,
        f: impl Fn(f32, f32) -> f32,
    ) -> Result<Self, TensorError> {
        let out_shape = broadcast_shape(op, &self.shape, &other.shape)?;
        let out_n = numel(&out_shape)?;

        let sa = aligned_strides(&self.shape, &out_shape);
        let sb = aligned_strides(&other.shape, &out_shape);
        let out_strides = compute_strides(&out_shape);
        let rank = out_shape.len();

        let mut data = vec![0.0f32; out_n];
        if out_n > 0 {
            let mut idx = vec![0usize; rank];
            for (flat, slot) in data.iter_mut().enumerate() {
                let mut rem = flat;
                for d in 0..rank {
                    idx[d] = rem / out_strides[d];
                    rem %= out_strides[d];
                }
                *slot = f(
                    self.data[flatten(&idx, &sa)],
                    other.data[flatten(&idx, &sb)],
                );
            }
        }
        Ok(Tensor {
            data,
            shape: out_shape,
        })
    }

    /// Multiply every element by `s`.
    pub fn scale(&self, s: f32) -> Self {
        Tensor {
            data: self.data.iter().map(|&v| v * s).collect(),
            shape: self.shape.clone(),
        }
    }

    /// Apply `f` to every element.
    pub fn map(&self, f: impl Fn(f32) -> f32) -> Self {
        Tensor {
            data: self.data.iter().map(|&v| f(v)).collect(),
            shape: self.shape.clone(),
        }
    }

    /// Apply `f` to every element in place.
    pub fn map_inplace(&mut self, f: impl Fn(f32) -> f32) {
        for v in self.data.iter_mut() {
            *v = f(*v);
        }
    }

    /// Sum of all elements, accumulated in `f64` to keep long reductions stable.
    pub fn sum(&self) -> f32 {
        self.data.iter().map(|&v| v as f64).sum::<f64>() as f32
    }

    /// True if any element is NaN or infinite.
    pub fn has_nonfinite(&self) -> bool {
        self.data.iter().any(|v| !v.is_finite())
    }
}

/// Strides of `shape` right-aligned into `target`, zeroed on broadcast axes.
fn aligned_strides(shape: &[usize], target: &[usize]) -> Vec<usize> {
    let own = compute_strides(shape);
    let lead = target.len() - shape.len();
    let mut out = vec![0usize; target.len()];
    for i in 0..shape.len() {
        out[lead + i] = if shape[i] == 1 { 0 } else { own[i] };
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ramp(shape: &[usize]) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|i| i as f32).collect();
        Tensor::from_slice(&data, shape)
    }

    #[test]
    fn constructors_and_accessors() {
        let t = Tensor::zeros(&[2, 3]);
        assert_eq!(t.len(), 6);
        assert_eq!(t.rank(), 2);
        assert_eq!(t.dim(1), 3);
        assert_eq!(t.index(&[0, 0]), 0.0);

        let s = Tensor::scalar(4.5);
        assert_eq!(s.rank(), 0);
        assert_eq!(s.len(), 1);
        assert_eq!(s.index(&[]), 4.5);

        let mut m = ramp(&[2, 3]);
        m.set(&[1, 2], 99.0);
        assert_eq!(m.index(&[1, 2]), 99.0);
        // row-major: [1,2] is element 5
        assert_eq!(m.data[5], 99.0);

        assert_eq!(Tensor::full(&[2, 2], -1.0).data, vec![-1.0; 4]);
    }

    #[test]
    fn errors_are_results_not_panics() {
        assert!(Tensor::try_from_slice(&[1.0, 2.0], &[3]).is_err());
        assert!(matches!(
            Tensor::try_from_slice(&[1.0, 2.0], &[1, 1]).unwrap_err(),
            TensorError::ElementCountMismatch {
                expected: 1,
                got: 2
            }
        ));

        let t = ramp(&[2, 3]);
        assert!(t.try_reshape(&[7]).is_err());
        assert!(t.try_reshape(&[3, 2]).is_ok());
        assert!(t.try_permute(&[0]).is_err());
        assert!(t.try_permute(&[1, 1]).is_err());
        assert!(t.try_permute(&[0, 1]).is_ok());
        assert!(t.try_broadcast_to(&[2]).is_err());
        assert!(t.try_slice(&[(0, 1), (2, 1)]).is_err());
        assert!(t.try_slice(&[(0, 1), (0, 4)]).is_err());
        assert!(Tensor::try_concat(&t, &t, 2).is_err());
        assert!(Tensor::try_concat(&t, &ramp(&[3, 2]), 0).is_err());
        assert!(t.try_add(&ramp(&[5, 5])).is_err());
        assert!(t.try_mul(&ramp(&[4])).is_err());
        assert!(Tensor::try_from_slice(&[0.0; 4], &[usize::MAX, 4]).is_err());
    }

    #[test]
    fn reshape_preserves_values() {
        let t = ramp(&[2, 3]);
        let r = t.reshape(&[3, 2]);
        assert_eq!(r.shape, vec![3, 2]);
        assert_eq!(r.data, t.data);
        let r3 = t.reshape(&[6]);
        assert_eq!(r3.shape, vec![6]);
        assert_eq!(r3.index(&[5]), 5.0);
    }

    #[test]
    fn permute_transposes() {
        let t = ramp(&[2, 3]);
        let p = t.permute(&[1, 0]);
        assert_eq!(p.shape, vec![3, 2]);
        assert_eq!(p.index(&[0, 0]), 0.0);
        assert_eq!(p.index(&[1, 0]), 1.0);
        assert_eq!(p.index(&[2, 1]), 5.0);

        // 3-d, cycle
        let t3 = ramp(&[2, 3, 4]);
        let p3 = t3.permute(&[2, 0, 1]);
        assert_eq!(p3.shape, vec![4, 2, 3]);
        for i in 0..2 {
            for j in 0..3 {
                for k in 0..4 {
                    assert_eq!(p3.index(&[k, i, j]), t3.index(&[i, j, k]));
                }
            }
        }
        // identity permutation is a copy
        let id = t3.permute(&[0, 1, 2]);
        assert_eq!(id.data, t3.data);
    }

    #[test]
    fn broadcast_materialises() {
        let col = Tensor::from_slice(&[1.0, 2.0, 3.0], &[3, 1]);
        let b = col.broadcast_to(&[3, 4]);
        assert_eq!(b.shape, vec![3, 4]);
        for i in 0..3 {
            for j in 0..4 {
                assert_eq!(b.index(&[i, j]), col.index(&[i, 0]));
            }
        }
        // rank promotion
        let v = Tensor::from_slice(&[7.0, 8.0], &[2]);
        let bb = v.broadcast_to(&[3, 2]);
        assert_eq!(bb.shape, vec![3, 2]);
        assert_eq!(bb.index(&[2, 1]), 8.0);
    }

    #[test]
    fn broadcasting_add_and_mul() {
        let a = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[2, 3]);
        let row = Tensor::from_slice(&[10.0, 20.0, 30.0], &[3]);
        let sum = a.add(&row);
        assert_eq!(sum.shape, vec![2, 3]);
        assert_eq!(sum.data, vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);

        let col = Tensor::from_slice(&[2.0, 3.0], &[2, 1]);
        let prod = a.mul(&col);
        assert_eq!(prod.shape, vec![2, 3]);
        assert_eq!(prod.data, vec![2.0, 4.0, 6.0, 12.0, 15.0, 18.0]);
    }

    #[test]
    fn slice_is_half_open() {
        let t = ramp(&[4, 5]);
        let s = t.slice(&[(1, 3), (2, 5)]);
        assert_eq!(s.shape, vec![2, 3]);
        assert_eq!(s.index(&[0, 0]), t.index(&[1, 2]));
        assert_eq!(s.index(&[1, 2]), t.index(&[2, 4]));

        // partial range list leaves trailing dims whole
        let p = t.slice(&[(3, 4)]);
        assert_eq!(p.shape, vec![1, 5]);
        assert_eq!(p.index(&[0, 4]), 19.0);

        let empty = t.slice(&[(2, 2)]);
        assert_eq!(empty.shape, vec![0, 5]);
        assert!(empty.is_empty());
    }

    #[test]
    fn concat_joins_along_axis() {
        let a = ramp(&[2, 2]);
        let b = Tensor::from_slice(&[10.0, 11.0, 12.0, 13.0], &[2, 2]);
        let c0 = Tensor::concat(&a, &b, 0);
        assert_eq!(c0.shape, vec![4, 2]);
        assert_eq!(c0.data, vec![0.0, 1.0, 2.0, 3.0, 10.0, 11.0, 12.0, 13.0]);

        let c1 = Tensor::concat(&a, &b, 1);
        assert_eq!(c1.shape, vec![2, 4]);
        assert_eq!(c1.data, vec![0.0, 1.0, 10.0, 11.0, 2.0, 3.0, 12.0, 13.0]);

        // 3-d along the middle axis
        let x = ramp(&[2, 1, 3]);
        let y = ramp(&[2, 2, 3]);
        let c = Tensor::concat(&x, &y, 1);
        assert_eq!(c.shape, vec![2, 3, 3]);
    }

    #[test]
    fn map_scale_sum() {
        let t = ramp(&[2, 2]);
        assert_eq!(t.scale(2.0).data, vec![0.0, 2.0, 4.0, 6.0]);
        assert_eq!(t.map(|v| v + 1.0).data, vec![1.0, 2.0, 3.0, 4.0]);
        assert_eq!(t.sum(), 6.0);
        assert!(!t.has_nonfinite());
        assert!(Tensor::scalar(f32::NAN).has_nonfinite());
    }

    #[test]
    fn zero_sized_dims_are_handled() {
        let z = Tensor::zeros(&[0, 3]);
        assert_eq!(z.len(), 0);
        assert!(z.is_empty());
        assert_eq!(z.rank(), 2);
        let p = z.permute(&[1, 0]);
        assert_eq!(p.shape, vec![3, 0]);
        let b = z.broadcast_to(&[4, 0, 3]);
        assert_eq!(b.shape, vec![4, 0, 3]);
    }
}
