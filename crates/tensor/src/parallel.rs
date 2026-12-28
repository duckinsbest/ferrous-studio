//! Global thread-count control and the work-splitting helper built on it.
//!
//! Threads are only ever spawned for large, embarrassingly parallel outer
//! loops. Small ops run inline so a model made of many tiny kernels does not
//! pay spawn cost per call.

use std::sync::atomic::{AtomicUsize, Ordering};

/// Process-wide worker count for the parallel kernels. Defaults to `1`.
static NUM_THREADS: AtomicUsize = AtomicUsize::new(1);

/// Below this many floating-point operations an op runs single threaded.
///
/// 2^23 FLOPs is about 100 microseconds of work at 80 GFLOPS — comfortably
/// more than the cost of spawning a worker, so small layers stay inline.
const PAR_MIN_FLOPS: u64 = 1 << 23;

/// Set how many worker threads `matmul` and `conv2d` may use.
///
/// The value is clamped to at least `1`. Threads are only spawned when an
/// operation exceeds an internal FLOP threshold, so this is a ceiling rather
/// than a promise.
///
/// ```
/// fs_tensor::set_num_threads(4);
/// assert_eq!(fs_tensor::num_threads(), 4);
/// fs_tensor::set_num_threads(1);
/// ```
pub fn set_num_threads(n: usize) {
    NUM_THREADS.store(n.max(1), Ordering::Relaxed);
}

/// Current worker-count ceiling. See [`set_num_threads`].
pub fn num_threads() -> usize {
    NUM_THREADS.load(Ordering::Relaxed)
}

/// How many threads to actually use for `flops` of work with `parallelism` independent tasks.
pub(crate) fn effective_threads(flops: u64, parallelism: usize) -> usize {
    if flops < PAR_MIN_FLOPS || parallelism <= 1 {
        return 1;
    }
    num_threads().min(parallelism).max(1)
}

/// Split `data` into fixed `unit`-sized tasks and run them over `threads` workers.
///
/// `data.len()` must be a whole multiple of `unit`. Every task gets a disjoint
/// mutable slice, which is what lets the scoped threads borrow without any
/// interior mutability. `threads <= 1` runs every task inline in order.
pub(crate) fn parallel_units<T, F>(data: &mut [T], unit: usize, threads: usize, f: F)
where
    T: Send,
    F: Fn(usize, &mut [T]) + Sync,
{
    let unit = unit.max(1);
    let tasks = data.len() / unit;
    if tasks == 0 {
        return;
    }
    if threads <= 1 || tasks == 1 {
        for (i, task) in data.chunks_mut(unit).enumerate() {
            f(i, task);
        }
        return;
    }

    let per_worker = tasks.div_ceil(threads);
    let chunk = per_worker * unit;
    std::thread::scope(|scope| {
        for (w, group) in data.chunks_mut(chunk).enumerate() {
            let f_ref = &f;
            scope.spawn(move || {
                for (j, task) in group.chunks_mut(unit).enumerate() {
                    f_ref(w * per_worker + j, task);
                }
            });
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thread_count_clamps_to_one() {
        set_num_threads(0);
        assert_eq!(num_threads(), 1);
        set_num_threads(3);
        assert_eq!(num_threads(), 3);
        set_num_threads(1);
        assert_eq!(num_threads(), 1);
    }

    #[test]
    fn small_work_stays_single_threaded() {
        assert_eq!(effective_threads(1, 64), 1);
        assert_eq!(effective_threads(1 << 20, 64), 1);
        set_num_threads(8);
        assert_eq!(effective_threads(1 << 24, 64), 8);
        assert_eq!(effective_threads(1 << 24, 2), 2);
        assert_eq!(effective_threads(1 << 24, 1), 1);
        set_num_threads(1);
    }

    #[test]
    fn parallel_units_visits_every_task_once() {
        // 8 tasks of 2 elements, 2 workers -> task indices must be 0..8 exactly.
        let mut data = vec![usize::MAX; 16];
        parallel_units(&mut data, 2, 2, |task, chunk| {
            assert_eq!(chunk.len(), 2);
            for slot in chunk.iter_mut() {
                *slot = task;
            }
        });
        assert_eq!(data, vec![0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7]);

        // Single-threaded path must be identical.
        let mut single = vec![usize::MAX; 16];
        parallel_units(&mut single, 2, 1, |task, chunk| {
            for slot in chunk.iter_mut() {
                *slot = task;
            }
        });
        assert_eq!(single, data);
    }
}
