//! `fs-simd-bench` — prints the scalar-vs-SIMD table for every kernel.
//!
//! Run with `cargo run --release --bin fs-simd-bench`. Sizes are chosen to cover
//! the DAW's real block sizes (256 = 48 kHz / 187 Hz, 4096 = a long lookahead
//! block) plus one buffer big enough to show streaming bandwidth rather than
//! per-call overhead.

use fs_simd::bench;

fn main() {
    let sizes = [256usize, 4096, 65536];
    let started = std::time::Instant::now();
    let results = bench::run_all(&sizes);
    print!("{}", bench::report(&results));
    println!(
        "{} cases in {:.2}s",
        results.len(),
        started.elapsed().as_secs_f64()
    );
}
