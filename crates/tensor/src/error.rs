//! Error type shared by every fallible tensor operation.
//!
//! The crate exposes two layers for anything that can be handed malformed
//! input by a caller: a `try_*` function returning [`Result`], and a panicking
//! convenience wrapper with the same name minus the prefix. Shape arithmetic
//! that can be proven valid ahead of time is done once, up front, so the inner
//! loops never re-validate.

use std::fmt;

/// Everything that can go wrong while building or combining tensors.
///
/// Variants carry enough context to point at the offending operand without the
/// caller having to re-derive shapes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TensorError {
    /// Two shapes could not be reconciled for the requested operation.
    ShapeMismatch {
        /// Operation that rejected the input, e.g. `"matmul"`.
        op: &'static str,
        /// The shape the operation required.
        expected: Vec<usize>,
        /// The shape it actually received.
        got: Vec<usize>,
    },
    /// A flat buffer did not hold exactly the number of elements implied by a shape.
    ElementCountMismatch {
        /// Element count implied by the target shape.
        expected: usize,
        /// Number of elements actually supplied.
        got: usize,
    },
    /// A dimension index was out of range for the tensor's rank.
    BadAxis {
        /// The axis that was requested.
        axis: usize,
        /// The rank of the tensor it was applied to.
        rank: usize,
    },
    /// An index vector was applied to a tensor of a different rank.
    RankMismatch {
        /// Operation that rejected the input.
        op: &'static str,
        /// Rank that was required.
        expected: usize,
        /// Rank that was supplied.
        got: usize,
    },
    /// A geometry parameter produced an empty or otherwise impossible output.
    InvalidGeometry {
        /// Operation that rejected the input.
        op: &'static str,
        /// Human-readable reason, kept as a static string to stay allocation free.
        detail: &'static str,
    },
    /// A required operand held no elements.
    EmptyTensor {
        /// Operation that rejected the input.
        op: &'static str,
    },
}

impl fmt::Display for TensorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            TensorError::ShapeMismatch { op, expected, got } => write!(
                f,
                "{op}: shape mismatch, expected {expected:?}, got {got:?}"
            ),
            TensorError::ElementCountMismatch { expected, got } => write!(
                f,
                "element count mismatch: shape implies {expected} elements, buffer holds {got}"
            ),
            TensorError::BadAxis { axis, rank } => {
                write!(f, "axis {axis} out of range for rank {rank}")
            }
            TensorError::RankMismatch { op, expected, got } => {
                write!(f, "{op}: expected rank {expected}, got {got}")
            }
            TensorError::InvalidGeometry { op, detail } => write!(f, "{op}: {detail}"),
            TensorError::EmptyTensor { op } => write!(f, "{op}: operand holds no elements"),
        }
    }
}

impl std::error::Error for TensorError {}

impl TensorError {
    /// Convenience constructor for a geometry rejection.
    pub(crate) fn geometry(op: &'static str, detail: &'static str) -> Self {
        TensorError::InvalidGeometry { op, detail }
    }

    /// Convenience constructor for an axis rejection.
    pub(crate) fn axis(axis: usize, rank: usize) -> Self {
        TensorError::BadAxis { axis, rank }
    }
}
