//! Recurrent primitives.

use crate::activation::{sigmoid, tanh};
use crate::error::TensorError;
use crate::tensor::Tensor;

/// One LSTM step, in place on the recurrent state.
///
/// Gate order matches PyTorch: `[input, forget, cell, output]`, each a block of
/// `hidden` rows inside the weight matrices.
///
/// * `x` — `[B, in]`
/// * `h`, `c` — `[B, hidden]`, updated in place
/// * `w_ih` — `[4 * hidden, in]`
/// * `w_hh` — `[4 * hidden, hidden]`
/// * `b` — `[4 * hidden]`, optional
///
/// Returns the new hidden state (also written into `h`).
///
/// # Panics
/// If any shape is inconsistent. See [`try_lstm_cell`].
pub fn lstm_cell(
    x: &Tensor,
    h: &mut Tensor,
    c: &mut Tensor,
    w_ih: &Tensor,
    w_hh: &Tensor,
    b: Option<&Tensor>,
    hidden: usize,
) -> Tensor {
    try_lstm_cell(x, h, c, w_ih, w_hh, b, hidden)
        .unwrap_or_else(|e| panic!("lstm_cell: {e}"))
}

/// Fallible [`lstm_cell`].
pub fn try_lstm_cell(
    x: &Tensor,
    h: &mut Tensor,
    c: &mut Tensor,
    w_ih: &Tensor,
    w_hh: &Tensor,
    b: Option<&Tensor>,
    hidden: usize,
) -> Result<Tensor, TensorError> {
    if x.rank() != 2 {
        return Err(TensorError::RankMismatch {
            op: "lstm_cell",
            expected: 2,
            got: x.rank(),
        });
    }
    for (name, t) in [("h", &*h), ("c", &*c), ("w_ih", w_ih), ("w_hh", w_hh)] {
        if t.rank() != 2 {
            let _ = name;
            return Err(TensorError::RankMismatch {
                op: "lstm_cell",
                expected: 2,
                got: t.rank(),
            });
        }
    }

    let batch = x.dim(0);
    let input = x.dim(1);
    let gates = 4 * hidden;

    if h.dim(0) != batch || h.dim(1) != hidden {
        return Err(TensorError::ShapeMismatch {
            op: "lstm_cell",
            expected: vec![batch, hidden],
            got: h.shape.clone(),
        });
    }
    if c.shape != h.shape {
        return Err(TensorError::ShapeMismatch {
            op: "lstm_cell",
            expected: h.shape.clone(),
            got: c.shape.clone(),
        });
    }
    if w_ih.dim(0) != gates || w_ih.dim(1) != input {
        return Err(TensorError::ShapeMismatch {
            op: "lstm_cell",
            expected: vec![gates, input],
            got: w_ih.shape.clone(),
        });
    }
    if w_hh.dim(0) != gates || w_hh.dim(1) != hidden {
        return Err(TensorError::ShapeMismatch {
            op: "lstm_cell",
            expected: vec![gates, hidden],
            got: w_hh.shape.clone(),
        });
    }
    if let Some(bias) = b {
        if bias.len() != gates {
            return Err(TensorError::ShapeMismatch {
                op: "lstm_cell",
                expected: vec![gates],
                got: bias.shape.clone(),
            });
        }
    }

    let mut new_h = Tensor::zeros(&[batch, hidden]);
    if batch == 0 || hidden == 0 {
        return Ok(new_h);
    }

    // Snapshot the old hidden state: the gates must see `h` before it is overwritten.
    let h_old = h.data.clone();
    let mut gate = vec![0.0f32; gates];

    for bi in 0..batch {
        for g in gate.iter_mut() {
            *g = 0.0;
        }
        for gi in 0..gates {
            let w_row = &w_ih.data[gi * input..gi * input + input];
            let x_row = &x.data[bi * input..bi * input + input];
            let mut acc = 0.0f32;
            for (wv, xv) in w_row.iter().zip(x_row.iter()) {
                acc += wv * xv;
            }
            let wh_row = &w_hh.data[gi * hidden..gi * hidden + hidden];
            let h_row = &h_old[bi * hidden..bi * hidden + hidden];
            for (wv, hv) in wh_row.iter().zip(h_row.iter()) {
                acc += wv * hv;
            }
            if let Some(bias) = b {
                acc += bias.data[gi];
            }
            gate[gi] = acc;
        }

        for j in 0..hidden {
            let i_g = sigmoid(gate[j]);
            let f_g = sigmoid(gate[hidden + j]);
            let c_g = tanh(gate[2 * hidden + j]);
            let o_g = sigmoid(gate[3 * hidden + j]);

            let c_old = c.data[bi * hidden + j];
            let c_new = f_g * c_old + i_g * c_g;
            c.data[bi * hidden + j] = c_new;
            let h_new = o_g * tanh(c_new);
            new_h.data[bi * hidden + j] = h_new;
        }
    }

    h.data.copy_from_slice(&new_h.data);

    debug_assert!(
        !new_h.has_nonfinite() && !c.has_nonfinite(),
        "lstm_cell produced non-finite state"
    );
    Ok(new_h)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lstm_cell_matches_hand_computed_step() {
        // hidden = 2, input = 1, batch = 1.
        // w_hh is zero so the recurrence drops out and every gate is a pure
        // function of x, which makes the arithmetic checkable by hand.
        let hidden = 2usize;
        let x = Tensor::from_slice(&[2.0], &[1, 1]);
        let mut h = Tensor::from_slice(&[0.0, 0.0], &[1, 2]);
        let mut c = Tensor::from_slice(&[1.0, -1.0], &[1, 2]);

        // rows: i0, i1, f0, f1, g0, g1, o0, o1
        let w_ih = Tensor::from_slice(&[1.0, 0.0, 0.0, 1.0, 1.0, -1.0, 0.0, 2.0], &[8, 1]);
        let w_hh = Tensor::zeros(&[8, 2]);
        let bias = Tensor::zeros(&[8]);

        let out = lstm_cell(&x, &mut h, &mut c, &w_ih, &w_hh, Some(&bias), hidden);
        assert_eq!(out.shape, vec![1, 2]);

        // Hand-expanded gates. pre-activations are w_ih[:,0] * 2.
        let i0 = sigmoid(2.0);
        let i1 = sigmoid(0.0);
        let f0 = sigmoid(0.0);
        let f1 = sigmoid(2.0);
        let g0 = tanh(2.0);
        let g1 = tanh(-2.0);
        let o0 = sigmoid(0.0);
        let o1 = sigmoid(4.0);

        // cell state
        let c0 = f0 * 1.0 + i0 * g0;
        let c1 = f1 * -1.0 + i1 * g1;
        // hidden state
        let h0 = o0 * tanh(c0);
        let h1 = o1 * tanh(c1);

        assert!((c.index(&[0, 0]) - c0).abs() < 1e-6, "c0");
        assert!((c.index(&[0, 1]) - c1).abs() < 1e-6, "c1");
        assert!((out.index(&[0, 0]) - h0).abs() < 1e-6, "h0");
        assert!((out.index(&[0, 1]) - h1).abs() < 1e-6, "h1");
        // h is updated in place and matches the return value.
        assert_eq!(h.data, out.data);

        // Concrete numeric spot checks (independent of the expressions above),
        // computed in double precision and rounded here.
        assert!((c0 - 1.3491127).abs() < 1e-6, "c0 = {c0}");
        assert!((c1 - (-1.3628109)).abs() < 1e-6, "c1 = {c1}");
        assert!((h0 - 0.4369218).abs() < 1e-6, "h0 = {h0}");
        assert!((h1 - (-0.8612687)).abs() < 1e-6, "h1 = {h1}");
    }

    #[test]
    fn lstm_cell_zero_weights_halves_the_state() {
        // All-zero weights and bias: gates are 0 -> i = f = o = 0.5, g = 0.
        let hidden = 2usize;
        let x = Tensor::from_slice(&[3.0], &[1, 1]);
        let mut h = Tensor::from_slice(&[0.5, -0.5], &[1, 2]);
        let mut c = Tensor::from_slice(&[0.0, 0.0], &[1, 2]);
        let w_ih = Tensor::zeros(&[8, 1]);
        let w_hh = Tensor::zeros(&[8, 2]);

        let out = lstm_cell(&x, &mut h, &mut c, &w_ih, &w_hh, None, hidden);
        // c_new = 0.5 * 0 + 0.5 * 0 = 0; h_new = 0.5 * tanh(0) = 0
        assert_eq!(c.data, vec![0.0, 0.0]);
        assert_eq!(out.data, vec![0.0, 0.0]);
    }

    #[test]
    fn lstm_cell_multi_batch_and_recurrence() {
        // hidden = 1, input = 1, batch = 2, with a real h -> gate path.
        let hidden = 1usize;
        let x = Tensor::from_slice(&[1.0, -1.0], &[2, 1]);
        let mut h = Tensor::from_slice(&[0.25, -0.25], &[2, 1]);
        let mut c = Tensor::from_slice(&[0.1, 0.2], &[2, 1]);
        // rows: i, f, g, o
        let w_ih = Tensor::from_slice(&[0.5, -0.5, 1.0, 0.25], &[4, 1]);
        let w_hh = Tensor::from_slice(&[0.1, 0.2, -0.3, 0.4], &[4, 1]);
        let bias = Tensor::from_slice(&[0.05, -0.05, 0.1, 0.0], &[4]);

        let h_before = h.data.clone();
        let c_before = c.data.clone();
        let out = lstm_cell(&x, &mut h, &mut c, &w_ih, &w_hh, Some(&bias), hidden);
        assert_eq!(out.shape, vec![2, 1]);

        // Independent scalar recomputation per batch row.
        for bi in 0..2 {
            let xv = x.data[bi];
            let hv = h_before[bi];
            let cv = c_before[bi];
            let pre = |g: usize| -> f32 {
                w_ih.data[g] * xv + w_hh.data[g] * hv + bias.data[g]
            };
            let ig = sigmoid(pre(0));
            let fg = sigmoid(pre(1));
            let gg = tanh(pre(2));
            let og = sigmoid(pre(3));
            let want_c = fg * cv + ig * gg;
            let want_h = og * tanh(want_c);
            assert!(
                (c.data[bi] - want_c).abs() < 1e-6,
                "batch {bi} c: {} vs {want_c}",
                c.data[bi]
            );
            assert!(
                (out.data[bi] - want_h).abs() < 1e-6,
                "batch {bi} h: {} vs {want_h}",
                out.data[bi]
            );
        }
    }

    #[test]
    fn lstm_cell_rejects_bad_shapes() {
        let mut h = Tensor::zeros(&[1, 2]);
        let mut c = Tensor::zeros(&[1, 2]);
        let x = Tensor::from_slice(&[1.0], &[1, 1]);
        let w_ih = Tensor::zeros(&[8, 1]);
        let w_hh = Tensor::zeros(&[8, 2]);
        assert!(try_lstm_cell(&x, &mut h, &mut c, &w_ih, &w_hh, None, 2).is_ok());

        let bad_h = &mut Tensor::zeros(&[1, 3]);
        assert!(try_lstm_cell(&x, bad_h, &mut c, &w_ih, &w_hh, None, 2).is_err());

        let bad_wih = Tensor::zeros(&[8, 4]);
        assert!(try_lstm_cell(&x, &mut h, &mut c, &bad_wih, &w_hh, None, 2).is_err());

        let bad_bias = Tensor::zeros(&[3]);
        assert!(try_lstm_cell(&x, &mut h, &mut c, &w_ih, &w_hh, Some(&bad_bias), 2).is_err());

        assert!(try_lstm_cell(&Tensor::zeros(&[1]), &mut h, &mut c, &w_ih, &w_hh, None, 2).is_err());
    }
}
