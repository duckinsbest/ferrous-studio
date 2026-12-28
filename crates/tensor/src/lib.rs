//! `fs-tensor` — a small, fast, dependency-free N-dimensional tensor library.
//!
//! It carries exactly the primitives a Demucs-style (HTDemucs) separation
//! network needs: blocked matrix multiplication with a runtime-dispatched
//! AVX2/FMA path, `im2col` convolution, transposed convolution, group norm,
//! layer norm, softmax, GELU/SiLU/ReLU and a single LSTM step.
//!
//! # Design
//!
//! * **Row-major, flat storage.** [`Tensor`] is `Vec<f32>` plus a shape; every
//!   view-like operation is an explicit gather, so there is one obvious memory
//!   layout to reason about.
//! * **No panics on user input.** Anything that can reject a shape has a
//!   `try_*` sibling returning [`Result<_, TensorError>`]. The unprefixed
//!   functions are thin wrappers that panic with the same message.
//! * **One `unsafe` surface.** The only `unsafe` in the crate is the body of
//!   the `#[target_feature(enable = "avx2,fma")]` kernel plus the single
//!   feature-gated call that reaches it, each with a `// SAFETY:` note.
//! * **Threads only when they pay.** [`set_num_threads`] is a ceiling; kernels
//!   below a FLOP threshold stay inline.
//!
//! # Example
//!
//! ```
//! use fs_tensor::{matmul, softmax, Tensor};
//!
//! let x = Tensor::from_slice(&[1.0, 2.0, 3.0, 4.0], &[2, 2]);
//! let w = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0], &[2, 2]);
//! let y = matmul(&x, &w);
//! assert_eq!(y.data, vec![1.0, 2.0, 3.0, 4.0]);
//!
//! let p = softmax(&y, 1);
//! let row: f32 = (0..2).map(|j| p.index(&[0, j])).sum();
//! assert!((row - 1.0).abs() < 1e-6);
//! ```

#![deny(missing_docs)]
#![deny(missing_debug_implementations)]
#![warn(rust_2018_idioms)]

pub mod activation;
pub mod conv;
pub mod error;
pub mod matmul;
pub mod norm;
pub mod parallel;
pub mod rnn;
pub mod tensor;

pub use activation::{erf, gelu, relu, sigmoid, silu, softmax, tanh};
pub use conv::{conv1d, conv2d, conv_transpose2d, try_conv1d, try_conv2d, try_conv_transpose2d};
pub use error::TensorError;
pub use matmul::{has_avx2_fma, matmul, try_matmul};
pub use norm::{group_norm, layer_norm, try_group_norm, try_layer_norm};
pub use parallel::{num_threads, set_num_threads};
pub use rnn::{lstm_cell, try_lstm_cell};
pub use tensor::Tensor;

#[cfg(test)]
mod integration_tests {
    use super::*;

    fn rng(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 33) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
    }

    /// A miniature encoder block: conv -> group norm -> GELU -> conv.
    #[test]
    fn mini_demucs_encoder_block_runs_end_to_end() {
        let mut seed = 0x00C0_FFEEu64;
        let mut rand = |shape: &[usize]| {
            let n: usize = shape.iter().product();
            let data: Vec<f32> = (0..n).map(|_| rng(&mut seed)).collect();
            Tensor::from_slice(&data, shape)
        };

        let x = rand(&[2, 4, 16, 16]);
        let w1 = rand(&[8, 4, 3, 3]);
        let b1 = rand(&[8]);
        let w2 = rand(&[4, 8, 3, 3]);
        let b2 = rand(&[4]);

        let h = conv2d(&x, &w1, Some(&b1), (1, 1), (1, 1), (1, 1));
        assert_eq!(h.shape, vec![2, 8, 16, 16]);
        let h = group_norm(&h, 4, 1e-5);
        let h = gelu(&h);
        let out = conv2d(&h, &w2, Some(&b2), (1, 1), (1, 1), (1, 1));

        assert_eq!(out.shape, vec![2, 4, 16, 16]);
        assert!(!out.has_nonfinite(), "block produced non-finite values");
        assert!(out.data.iter().any(|v| v.abs() > 1e-6));
    }

    /// Attention-shaped path: q@k^T, softmax, then @v with head splitting.
    #[test]
    fn attention_shaped_path() {
        let mut seed = 0x1234_ABCDu64;
        let heads = 2;
        let seq = 6;
        let dim = 4;
        let data: Vec<f32> = (0..heads * seq * dim).map(|_| rng(&mut seed)).collect();
        let qkv = Tensor::from_slice(&data, &[heads, seq, dim]);

        let scores = matmul(&qkv, &qkv.permute(&[0, 2, 1]));
        assert_eq!(scores.shape, vec![heads, seq, seq]);
        let probs = softmax(&scores, 2);
        for h in 0..heads {
            for i in 0..seq {
                let s: f32 = (0..seq).map(|j| probs.index(&[h, i, j])).sum();
                assert!((s - 1.0).abs() < 1e-5, "head {h} row {i} sums to {s}");
            }
        }
        let out = matmul(&probs, &qkv);
        assert_eq!(out.shape, vec![heads, seq, dim]);
        assert!(!out.has_nonfinite());
    }

    /// LSTM over a short sequence, threading `h` and `c` through time.
    #[test]
    fn lstm_unrolls_over_time() {
        let mut seed = 0xF00Du64;
        let hidden = 4;
        let input = 3;
        let steps = 5;

        let w_ih_data: Vec<f32> = (0..4 * hidden * input)
            .map(|_| rng(&mut seed) * 0.3)
            .collect();
        let w_hh_data: Vec<f32> = (0..4 * hidden * hidden)
            .map(|_| rng(&mut seed) * 0.3)
            .collect();
        let b_data: Vec<f32> = (0..4 * hidden).map(|_| rng(&mut seed) * 0.1).collect();
        let w_ih = Tensor::from_slice(&w_ih_data, &[4 * hidden, input]);
        let w_hh = Tensor::from_slice(&w_hh_data, &[4 * hidden, hidden]);
        let bias = Tensor::from_slice(&b_data, &[4 * hidden]);

        let mut h = Tensor::zeros(&[1, hidden]);
        let mut c = Tensor::zeros(&[1, hidden]);

        for t in 0..steps {
            let xd: Vec<f32> = (0..input).map(|_| rng(&mut seed)).collect();
            let x = Tensor::from_slice(&xd, &[1, input]);
            let out = lstm_cell(&x, &mut h, &mut c, &w_ih, &w_hh, Some(&bias), hidden);
            assert_eq!(out.shape, vec![1, hidden]);
            assert!(!out.has_nonfinite(), "step {t} produced non-finite h");
            assert!(!c.has_nonfinite(), "step {t} produced non-finite c");
            for v in out.data.iter() {
                assert!(v.abs() <= 1.0, "tanh-bounded hidden state, got {v}");
            }
        }
    }

    /// Every fallible entry point returns `Err` instead of panicking.
    #[test]
    fn public_errors_are_catchable() {
        let bad = Tensor::zeros(&[2, 3]);
        assert!(try_matmul(&bad, &Tensor::zeros(&[4, 5])).is_err());
        assert!(try_conv2d(&bad, &bad, None, (1, 1), (0, 0), (1, 1)).is_err());
        assert!(try_conv_transpose2d(&bad, &bad, None, (1, 1), (0, 0), (0, 0)).is_err());
        assert!(try_conv1d(&bad, &bad, None, 1, 0).is_err());
        assert!(try_group_norm(&bad, 0, 1e-5).is_err());
        assert!(try_layer_norm(&bad, &[7], 1e-5).is_err());
        assert!(activation::try_softmax(&bad, 5).is_err());
        assert!(bad.try_reshape(&[7]).is_err());
        assert!(bad.try_permute(&[0, 0]).is_err());
        assert!(bad.try_broadcast_to(&[9, 9]).is_err());
        assert!(bad.try_slice(&[(0, 3)]).is_err());
        assert!(Tensor::try_concat(&bad, &bad, 5).is_err());

        // Every error renders to a non-empty message.
        let e = try_matmul(&bad, &Tensor::zeros(&[4, 5])).unwrap_err();
        assert!(!format!("{e}").is_empty());
    }

    /// Threading must not change the answer.
    #[test]
    fn threaded_pipeline_matches_single_threaded() {
        let mut seed = 0x7777u64;
        let n = 64;
        let data: Vec<f32> = (0..n * n).map(|_| rng(&mut seed)).collect();
        let a = Tensor::from_slice(&data, &[n, n]);
        let b = a.permute(&[1, 0]);

        set_num_threads(1);
        let single = matmul(&a, &b);
        set_num_threads(2);
        let multi = matmul(&a, &b);
        set_num_threads(1);

        assert_eq!(single.shape, multi.shape);
        for (x, y) in single.data.iter().zip(multi.data.iter()) {
            assert!((x - y).abs() < 1e-4, "{x} vs {y}");
        }
    }
}
