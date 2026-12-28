//! Benchmark harness: scalar reference versus the dispatched SIMD path.
//!
//! The harness is deliberately blunt. For each kernel and each buffer size it
//! builds the buffers once, warms the code path, then takes **15 timed runs**
//! and reports the **median**. Median rather than mean because a DAW benchmark
//! on a shared box always has one scheduler hiccup in it, and a mean lets that
//! one sample poison the number.
//!
//! Setup work (restoring the input buffer, resetting filter state) happens
//! *outside* the timed region, so the number is the kernel and nothing else.
//! Results are passed through [`std::hint::black_box`] so the optimiser cannot
//! delete a kernel whose output nobody reads.
//!
//! ## Throughput
//!
//! `throughput_gbps` is `bytes_touched / simd_ns`. "Bytes touched" counts every
//! `f32` the kernel reads plus every one it writes, times four. It is a
//! bandwidth figure, not an operation count, so `peak` (read-only) reports half
//! the traffic of `add_into` (two reads, one write) at the same length.

use std::hint::black_box;
use std::time::Instant;

use crate::kernels::{self, scalar, BiquadCoeffs, BiquadState};
use crate::SimdLevel;

/// One measured kernel at one buffer size.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BenchResult {
    /// Kernel name, suffixed with `@<samples>`.
    pub name: &'static str,
    /// Median wall time of the scalar reference, nanoseconds.
    pub scalar_ns: u64,
    /// Median wall time of the dispatched path, nanoseconds.
    pub simd_ns: u64,
    /// `scalar_ns / simd_ns`. Below 1.0 means the SIMD path lost.
    pub speedup: f32,
    /// Effective bandwidth of the dispatched path, gigabytes per second.
    pub throughput_gbps: f32,
}

const RUNS: usize = 15;
const WARMUP: usize = 3;
/// Target duration of one timed batch, in nanoseconds. Batches this long make
/// the `Instant::now()` pair (tens of nanoseconds) statistically irrelevant,
/// which matters because a 256-sample kernel runs in ~30 ns.
const BATCH_NS: u64 = 50_000;

/// Times `run` after `setup`, returning the median per-call cost in nanoseconds.
///
/// The timed region contains `setup + run` repeated enough times to fill
/// [`BATCH_NS`]; a second batch of `setup` alone is measured and subtracted, so
/// what comes back is the kernel and only the kernel. Doing it this way (rather
/// than one call per sample) is what makes the 256-sample rows trustworthy:
/// at that size the raw measurement is smaller than the clock's own overhead.
fn measure<C, S, F>(ctx: &mut C, mut setup: S, mut run: F) -> u64
where
    S: FnMut(&mut C),
    F: FnMut(&mut C),
{
    for _ in 0..WARMUP {
        {
            let c = black_box(&mut *ctx);
            setup(c);
        }
        {
            let c = black_box(&mut *ctx);
            run(c);
        }
    }

    let t0 = Instant::now();
    {
        let c = black_box(&mut *ctx);
        setup(c);
    }
    {
        let c = black_box(&mut *ctx);
        run(c);
    }
    let one = (t0.elapsed().as_nanos() as u64).max(1);
    let reps = (BATCH_NS / one).clamp(1, 4096) as usize;

    let mut both = [0u64; RUNS];
    let mut bare = [0u64; RUNS];
    for k in 0..RUNS {
        let t = Instant::now();
        for _ in 0..reps {
            // `black_box` on the context keeps the optimiser from fusing the
            // restore and the kernel into one loop, which would make the
            // subtraction below measure a fraction of the real work.
            {
                let c = black_box(&mut *ctx);
                setup(c);
            }
            {
                let c = black_box(&mut *ctx);
                run(c);
            }
        }
        both[k] = t.elapsed().as_nanos() as u64;

        let t = Instant::now();
        for _ in 0..reps {
            let c = black_box(&mut *ctx);
            setup(c);
        }
        bare[k] = t.elapsed().as_nanos() as u64;
    }
    both.sort_unstable();
    bare.sort_unstable();

    let total = both[RUNS / 2] / reps as u64;
    let overhead = bare[RUNS / 2] / reps as u64;
    // Subtract the setup cost unless it dominates the batch (which would mean
    // the kernel is free and the measurement is all memcpy).
    if overhead * 10 < total * 9 {
        total.saturating_sub(overhead).max(1)
    } else {
        total.max(1)
    }
}

/// Deterministic test signal in `[-1, 1)`, so runs are reproducible.
fn signal(n: usize, seed: u32) -> Vec<f32> {
    let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            ((s >> 8) as f32 / 8_388_608.0) - 1.0
        })
        .collect()
}

/// Leaks a formatted name so it can live in [`BenchResult::name`].
fn name_for(base: &str, n: usize) -> &'static str {
    Box::leak(format!("{base}@{n}").into_boxed_str())
}

fn push(
    out: &mut Vec<BenchResult>,
    base: &str,
    n: usize,
    scalar_ns: u64,
    simd_ns: u64,
    floats_touched: usize,
) {
    let bytes = (floats_touched * std::mem::size_of::<f32>()) as f32;
    let secs = simd_ns as f32 * 1e-9;
    out.push(BenchResult {
        name: name_for(base, n),
        scalar_ns,
        simd_ns,
        speedup: scalar_ns as f32 / simd_ns as f32,
        throughput_gbps: bytes / secs / 1e9,
    });
}

/// Runs every kernel at every size in `sizes`.
///
/// Total wall time for the default size set is a couple of seconds; the
/// `fs-simd-bench` binary stays well inside its 30-second budget.
pub fn run_all(sizes: &[usize]) -> Vec<BenchResult> {
    let mut out = Vec::with_capacity(sizes.len() * 13);

    let coeffs = BiquadCoeffs {
        b0: 0.067_455_18,
        b1: 0.134_910_36,
        b2: 0.067_455_18,
        a1: -1.142_980_3,
        a2: 0.412_801_03,
    };
    let taps = signal(32, 7);

    for &n in sizes {
        // add_into: dst += src
        // No restore between reps: the buffer saturates to +inf after ~128
        // doublings, and inf arithmetic runs at full speed on x86 (unlike
        // denormals), so the timed loop stays representative.
        {
            let mut c = (vec![0.0f32; n], signal(n, 1), signal(n, 2));
            let s = measure(&mut c, |_| {}, |c| scalar::add_into(&mut c.0, &c.1));
            let v = measure(&mut c, |_| {}, |c| kernels::add_into(&mut c.0, &c.1));
            push(&mut out, "add_into", n, s, v, 3 * n);
        }

        // scale_into: dst *= g
        {
            let mut c = (vec![0.0f32; n], signal(n, 3));
            let s = measure(&mut c, |c| c.0.copy_from_slice(&c.1), |c| {
                scalar::scale_into(&mut c.0, 0.737)
            });
            let v = measure(&mut c, |c| c.0.copy_from_slice(&c.1), |c| {
                kernels::scale_into(&mut c.0, 0.737)
            });
            push(&mut out, "scale_into", n, s, v, 2 * n);
        }

        // mix_into: dst += src * g
        {
            let mut c = (vec![0.0f32; n], signal(n, 4), signal(n, 5));
            let s = measure(&mut c, |_| {}, |c| scalar::mix_into(&mut c.0, &c.1, 0.618));
            let v = measure(&mut c, |_| {}, |c| kernels::mix_into(&mut c.0, &c.1, 0.618));
            push(&mut out, "mix_into", n, s, v, 3 * n);
        }

        // gain_pan_into: stereo gain write
        {
            let mut c = (
                vec![0.0f32; n],
                vec![0.0f32; n],
                signal(n, 6),
                signal(n, 7),
            );
            let s = measure(
                &mut c,
                |_| {},
                |c| scalar::gain_pan_into(&mut c.0, &mut c.1, &c.2, &c.3, 0.75, 0.5),
            );
            let v = measure(
                &mut c,
                |_| {},
                |c| kernels::gain_pan_into(&mut c.0, &mut c.1, &c.2, &c.3, 0.75, 0.5),
            );
            push(&mut out, "gain_pan_into", n, s, v, 4 * n);
        }

        // soft_clip_into — the curve contracts (f(1) ≈ 0.78), so the buffer has
        // to be restored between reps or it would decay into denormals.
        {
            let mut c = (vec![0.0f32; n], signal(n, 8));
            let s = measure(&mut c, |c| c.0.copy_from_slice(&c.1), |c| {
                scalar::soft_clip_into(&mut c.0)
            });
            let v = measure(&mut c, |c| c.0.copy_from_slice(&c.1), |c| {
                kernels::soft_clip_into(&mut c.0)
            });
            push(&mut out, "soft_clip_into", n, s, v, 2 * n);
        }

        // peak
        {
            let mut c = (signal(n, 9),);
            let s = measure(
                &mut c,
                |_| {},
                |c| {
                    black_box(scalar::peak(&c.0));
                },
            );
            let v = measure(
                &mut c,
                |_| {},
                |c| {
                    black_box(kernels::peak(&c.0));
                },
            );
            push(&mut out, "peak", n, s, v, n);
        }

        // rms
        {
            let mut c = (signal(n, 10),);
            let s = measure(
                &mut c,
                |_| {},
                |c| {
                    black_box(scalar::rms(&c.0));
                },
            );
            let v = measure(
                &mut c,
                |_| {},
                |c| {
                    black_box(kernels::rms(&c.0));
                },
            );
            push(&mut out, "rms", n, s, v, n);
        }

        // interleave_into
        {
            let mut c = (vec![0.0f32; 2 * n], signal(n, 11), signal(n, 12));
            let s = measure(
                &mut c,
                |_| {},
                |c| scalar::interleave_into(&mut c.0, &c.1, &c.2),
            );
            let v = measure(
                &mut c,
                |_| {},
                |c| kernels::interleave_into(&mut c.0, &c.1, &c.2),
            );
            push(&mut out, "interleave_into", n, s, v, 4 * n);
        }

        // deinterleave
        {
            let mut c = (
                vec![0.0f32; n],
                vec![0.0f32; n],
                signal(2 * n, 13),
            );
            let s = measure(
                &mut c,
                |_| {},
                |c| scalar::deinterleave(&mut c.0, &mut c.1, &c.2),
            );
            let v = measure(
                &mut c,
                |_| {},
                |c| kernels::deinterleave(&mut c.0, &mut c.1, &c.2),
            );
            push(&mut out, "deinterleave", n, s, v, 4 * n);
        }

        // biquad_process
        {
            let mut c = (vec![0.0f32; n], signal(n, 14), BiquadState::default());
            let s = measure(
                &mut c,
                |c| {
                    c.0.copy_from_slice(&c.1);
                    c.2 = BiquadState::default();
                },
                |c| scalar::biquad_process(&coeffs, &mut c.2, &mut c.0),
            );
            let v = measure(
                &mut c,
                |c| {
                    c.0.copy_from_slice(&c.1);
                    c.2 = BiquadState::default();
                },
                |c| kernels::biquad_process(&coeffs, &mut c.2, &mut c.0),
            );
            push(&mut out, "biquad_process", n, s, v, 2 * n);
        }

        // biquad_process4
        {
            let mut c = (
                vec![0.0f32; n],
                vec![0.0f32; n],
                vec![0.0f32; n],
                vec![0.0f32; n],
                signal(n, 15),
                signal(n, 16),
                signal(n, 17),
                signal(n, 18),
                [BiquadState::default(); 4],
            );
            let s = measure(
                &mut c,
                |c| {
                    c.0.copy_from_slice(&c.4);
                    c.1.copy_from_slice(&c.5);
                    c.2.copy_from_slice(&c.6);
                    c.3.copy_from_slice(&c.7);
                    c.8 = [BiquadState::default(); 4];
                },
                |c| {
                    scalar::biquad_process4(
                        &coeffs,
                        &mut c.8,
                        &mut c.0,
                        &mut c.1,
                        &mut c.2,
                        &mut c.3,
                    )
                },
            );
            let v = measure(
                &mut c,
                |c| {
                    c.0.copy_from_slice(&c.4);
                    c.1.copy_from_slice(&c.5);
                    c.2.copy_from_slice(&c.6);
                    c.3.copy_from_slice(&c.7);
                    c.8 = [BiquadState::default(); 4];
                },
                |c| {
                    kernels::biquad_process4(
                        &coeffs,
                        &mut c.8,
                        &mut c.0,
                        &mut c.1,
                        &mut c.2,
                        &mut c.3,
                    )
                },
            );
            push(&mut out, "biquad_process4", n, s, v, 8 * n);
        }

        // fir_process
        {
            let mut c = (vec![0.0f32; n], signal(n, 19), vec![0.0f32; taps.len()]);
            let s = measure(
                &mut c,
                |c| {
                    c.0.copy_from_slice(&c.1);
                    c.2.fill(0.0);
                },
                |c| scalar::fir_process(&taps, &mut c.2, &mut c.0),
            );
            let v = measure(
                &mut c,
                |c| {
                    c.0.copy_from_slice(&c.1);
                    c.2.fill(0.0);
                },
                |c| kernels::fir_process(&taps, &mut c.2, &mut c.0),
            );
            push(&mut out, "fir_process", n, s, v, 2 * n + taps.len());
        }

        // conv_into
        {
            let kernel = signal(32, 20);
            let mut c = (vec![0.0f32; n], signal(n, 21), kernel);
            let s = measure(&mut c, |_| {}, |c| scalar::conv_into(&mut c.0, &c.1, &c.2));
            let v = measure(&mut c, |_| {}, |c| kernels::conv_into(&mut c.0, &c.1, &c.2));
            push(&mut out, "conv_into", n, s, v, 2 * n + c.2.len());
        }
    }

    out
}

/// Formats results as a fixed-width table with a summary footer.
pub fn report(results: &[BenchResult]) -> String {
    let mut s = String::with_capacity(results.len() * 80 + 256);
    s.push_str(&format!("fs-simd benchmark — {}\n", crate::describe()));
    s.push_str(&format!(
        "{:<24} {:>10} {:>10} {:>9} {:>10}\n",
        "kernel", "scalar ns", "simd ns", "speedup", "GB/s"
    ));
    s.push_str(&format!("{}\n", "-".repeat(67)));
    for r in results {
        s.push_str(&format!(
            "{:<24} {:>10} {:>10} {:>8.2}x {:>10.2}\n",
            r.name, r.scalar_ns, r.simd_ns, r.speedup, r.throughput_gbps
        ));
    }
    s.push_str(&format!("{}\n", "-".repeat(67)));
    s.push_str(
        "note: the scalar column is the portable reference as compiled by LLVM for the\n\
         baseline target (SSE2 on x86_64), so the ratio is the *additional* win from\n\
         the hand-written AVX2/NEON path, not AVX2 versus an unvectorised loop.\n\
         GB/s counts buffer traffic (reads + writes x 4 bytes); fir/conv are compute\n\
         bound, so their GB/s reflects memory movement only.\n",
    );
    if !results.is_empty() {
        let geo = results
            .iter()
            .map(|r| r.speedup.max(1e-6).ln())
            .sum::<f32>()
            / results.len() as f32;
        let best = results
            .iter()
            .fold(results[0], |a, b| if b.speedup > a.speedup { *b } else { a });
        let worst = results
            .iter()
            .fold(results[0], |a, b| if b.speedup < a.speedup { *b } else { a });
        s.push_str(&format!(
            "geomean {:.2}x | best {} {:.2}x | worst {} {:.2}x | level {}\n",
            geo.exp(),
            best.name,
            best.speedup,
            worst.name,
            worst.speedup,
            crate::detected().as_str()
        ));
    }
    s
}

/// Convenience: the level the harness will actually exercise.
pub fn level() -> SimdLevel {
    crate::detected()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_all_produces_rows() {
        let r = run_all(&[64, 512]);
        assert_eq!(r.len(), 26);
        for row in &r {
            assert!(row.simd_ns > 0);
            assert!(row.scalar_ns > 0);
            assert!(row.throughput_gbps > 0.0);
        }
    }

    #[test]
    fn report_has_a_row_per_result() {
        let r = run_all(&[64]);
        let text = report(&r);
        for row in &r {
            assert!(text.contains(row.name), "missing {}", row.name);
        }
        assert!(text.contains("geomean"));
    }

    #[test]
    fn level_matches_detected() {
        assert_eq!(level(), crate::detected());
    }
}
