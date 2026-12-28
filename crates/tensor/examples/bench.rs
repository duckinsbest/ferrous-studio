//! Throughput probe for the matrix-multiply kernel.
//!
//! Run with `cargo run --release --example bench`.
//!
//! Prints GFLOPS for the dispatched (AVX2/FMA if available) path and the
//! portable path, single threaded and at the configured thread count.

use fs_tensor::{has_avx2_fma, matmul, num_threads, set_num_threads, Tensor};
use std::time::Instant;

fn rng(seed: &mut u64) -> f32 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    ((*seed >> 33) as u32 as f32 / u32::MAX as f32) * 2.0 - 1.0
}

fn random(shape: &[usize], seed: &mut u64) -> Tensor {
    let n: usize = shape.iter().product();
    let data: Vec<f32> = (0..n).map(|_| rng(seed)).collect();
    Tensor::from_slice(&data, shape)
}

fn bench(m: usize, k: usize, n: usize, threads: usize) -> f64 {
    let mut seed = 0x1234_5678_9ABC_DEF0u64;
    let a = random(&[m, k], &mut seed);
    let b = random(&[k, n], &mut seed);

    set_num_threads(threads);

    // Warm up: page in, populate caches, let the CPU ramp its clock.
    let _ = matmul(&a, &b);

    let mut best = f64::MAX;
    let reps = if m * k * n > 50_000_000 { 5 } else { 20 };
    for _ in 0..reps {
        let t0 = Instant::now();
        let out = matmul(&a, &b);
        let dt = t0.elapsed().as_secs_f64();
        std::hint::black_box(&out);
        best = best.min(dt);
    }
    let flops = 2.0 * (m as f64) * (k as f64) * (n as f64);
    flops / best / 1e9
}

fn main() {
    println!("fs-tensor matmul benchmark");
    println!("  avx2+fma available: {}", has_avx2_fma());
    println!("  threads configured: {}", num_threads());
    println!();

    let sizes = [
        (128usize, 128usize, 128usize),
        (256, 256, 256),
        (512, 512, 512),
        (1024, 1024, 1024),
        (512, 2048, 512),
    ];

    println!("  {:<20} {:>10} {:>12}", "shape", "threads", "GFLOPS");
    println!("  {:-<20} {:->10} {:->12}", "", "", "");
    for (m, k, n) in sizes {
        for threads in [1usize, 2] {
            let g = bench(m, k, n, threads);
            println!(
                "  {:<20} {:>10} {:>12.2}",
                format!("{m}x{k}x{n}"),
                threads,
                g
            );
        }
    }

    set_num_threads(1);
}
