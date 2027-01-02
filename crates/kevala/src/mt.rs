//! Lock-free atomic row-range thread pool for shared-memory WebAssembly (`+atomics`).
//!
//! Designed to pair with `js/thread.js`, which instantiates the shared `WebAssembly.Module`
//! on shared `WebAssembly.Memory`, assigns each worker a private `--stack_pointer`, and
//! calls `worker_loop()`.
//!
//! - When `num_workers == 0` (the default) or `cfg!(not(all(target_arch = "wasm32", target_feature = "atomics")))`,
//!   every dispatch helper runs directly on the calling thread with zero atomic overhead.
//! - On worker threads, idle waiting uses `memory.atomic.wait32` (zero CPU burn).
//! - On the main thread (tid 0), completion waiting uses a short spin loop so it never calls
//!   `memory.atomic.wait32` on a browser UI thread (where `Atomics.wait` is forbidden).

use core::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

pub const MAX_THREADS: usize = 16;

pub const JOB_IDLE: u32 = 0;
pub const JOB_Q4_MATVEC: u32 = 1;
pub const JOB_Q8_MATVEC: u32 = 2;
pub const JOB_Q4_BATCH: u32 = 3;
pub const JOB_Q8_BATCH: u32 = 4;
pub const JOB_Q4_ARGMAX: u32 = 5;
pub const JOB_Q8_ARGMAX: u32 = 6;
pub const JOB_KERNELS_Q8: u32 = 7;
pub const JOB_MULTI_MATVEC: u32 = 8;
pub const JOB_MULTI_BATCH: u32 = 9;
pub const JOB_ATTN: u32 = 10;
pub const JOB_PREFILL_ATTN: u32 = 11;

#[repr(C, align(64))]
pub struct Task {
    pub epoch: AtomicU32,
    pub done: AtomicU32,
    pub num_workers: AtomicU32,
    pub worker_next_id: AtomicU32,
    pub workers_parked: AtomicU32,
    pub shutdown: AtomicU32,
    pub kind: AtomicU32,
    pub _pad: AtomicU32,
    pub rows: AtomicUsize,
    pub cols: AtomicUsize,
    pub block: AtomicUsize,
    pub t_len: AtomicUsize,
    pub stride: AtomicUsize,
    pub out_stride: AtomicUsize,
    pub w_data: AtomicUsize,
    pub w_scales: AtomicUsize,
    pub xq: AtomicUsize,
    pub xs: AtomicUsize,
    pub xb: AtomicUsize,
    pub out: AtomicUsize,
    pub next_row: AtomicUsize,
    pub multi_count: AtomicU32,
    pub multi_is_q8: AtomicU32,
    pub multi_rows: [AtomicUsize; 3],
    pub multi_w_data: [AtomicUsize; 3],
    pub multi_w_scales: [AtomicUsize; 3],
    pub multi_out: [AtomicUsize; 3],
    pub argmax_id: [AtomicU32; MAX_THREADS],
    pub argmax_val: [AtomicU32; MAX_THREADS],
}

impl Task {
    const fn new() -> Self {
        const Z32: AtomicU32 = AtomicU32::new(0);
        const ZUS: AtomicUsize = AtomicUsize::new(0);
        Self {
            epoch: Z32,
            done: Z32,
            num_workers: Z32,
            worker_next_id: AtomicU32::new(1),
            workers_parked: Z32,
            shutdown: Z32,
            kind: Z32,
            _pad: Z32,
            rows: ZUS,
            cols: ZUS,
            block: ZUS,
            t_len: ZUS,
            stride: ZUS,
            out_stride: ZUS,
            w_data: ZUS,
            w_scales: ZUS,
            xq: ZUS,
            xs: ZUS,
            xb: ZUS,
            out: ZUS,
            next_row: ZUS,
            multi_count: Z32,
            multi_is_q8: Z32,
            multi_rows: [ZUS; 3],
            multi_w_data: [ZUS; 3],
            multi_w_scales: [ZUS; 3],
            multi_out: [ZUS; 3],
            argmax_id: [Z32; MAX_THREADS],
            argmax_val: [Z32; MAX_THREADS],
        }
    }
}

pub static TASK: Task = Task::new();

/// Computes an aligned `[start..end)` row partition for thread `tid` out of `n_total`.
#[inline]
pub fn row_range(rows: usize, tid: usize, n_total: usize) -> (usize, usize) {
    if n_total <= 1 || rows == 0 {
        return if tid == 0 { (0, rows) } else { (0, 0) };
    }
    let blocks = (rows + 3) / 4;
    let per = (blocks + n_total - 1) / n_total;
    let start = (tid * per * 4).min(rows);
    let end = (((tid + 1) * per) * 4).min(rows);
    (start, end)
}

/// Picks a 16-row-aligned (64-byte `f32` cache-line) dynamic chunk size targeting
/// ~16 chunks per thread, clamped to `[16, 64]` rows so fast cores steal more work
/// than slow cores on big.LITTLE CPUs without false sharing or excessive contention.
#[inline]
pub fn pick_chunk_rows(rows: usize, n_total: usize) -> usize {
    let blocks16 = (rows + 15) / 16;
    let target_chunks = (n_total.max(1) * 16).max(1);
    let per_blocks = (blocks16 + target_chunks - 1) / target_chunks;
    (per_blocks * 16).clamp(16, 64)
}

/// Claims the next `[r0..r1)` row chunk from the lock-free work queue.
#[inline]
pub fn next_chunk(rows: usize, chunk_rows: usize) -> Option<(usize, usize)> {
    let r0 = TASK.next_row.fetch_add(chunk_rows, Ordering::Relaxed);
    if r0 >= rows {
        return None;
    }
    Some((r0, (r0 + chunk_rows).min(rows)))
}

#[inline]
pub fn active_workers() -> u32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    {
        let n = TASK.num_workers.load(Ordering::Relaxed);
        let parked = TASK.workers_parked.load(Ordering::Acquire);
        n.min(parked).min((MAX_THREADS - 1) as u32)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
    {
        0
    }
}

pub fn set_workers(n: u32) {
    TASK.shutdown.store(0, Ordering::Release);
    TASK.num_workers.store(n.min((MAX_THREADS - 1) as u32), Ordering::Release);
}

pub fn worker_count() -> u32 {
    TASK.workers_parked.load(Ordering::Acquire)
}

pub fn shutdown() {
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    unsafe {
        TASK.shutdown.store(1, Ordering::Release);
        TASK.epoch.fetch_add(1, Ordering::Release);
        core::arch::wasm32::memory_atomic_notify(TASK.epoch.as_ptr() as *mut i32, u32::MAX);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "atomics")))]
    {
        TASK.shutdown.store(1, Ordering::Release);
    }
}

/// Entry point called by helper Workers in `js/thread.js`.
pub fn worker_loop() {
    #[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
    unsafe {
        let tid = TASK.worker_next_id.fetch_add(1, Ordering::AcqRel) as usize;
        if tid == 0 || tid >= MAX_THREADS {
            return;
        }
        let mut seen = TASK.epoch.load(Ordering::Acquire);
        let mut panel: Vec<f32> = Vec::new();
        let mut scores: Vec<f32> = Vec::new();
        let mut spins = 0u32;
        const WORKER_SPIN_ITERS: u32 = 1024;
        TASK.workers_parked.fetch_add(1, Ordering::Release);
        loop {
            if TASK.shutdown.load(Ordering::Acquire) != 0 {
                TASK.workers_parked.fetch_sub(1, Ordering::Release);
                return;
            }
            let cur = TASK.epoch.load(Ordering::Acquire);
            if cur == seen {
                if spins < WORKER_SPIN_ITERS {
                    spins += 1;
                    core::hint::spin_loop();
                    continue;
                }
                spins = 0;
                core::arch::wasm32::memory_atomic_wait32(TASK.epoch.as_ptr() as *mut i32, seen as i32, -1);
                continue;
            }
            spins = 0;
            seen = cur;
            if TASK.shutdown.load(Ordering::Acquire) != 0 {
                TASK.workers_parked.fetch_sub(1, Ordering::Release);
                return;
            }
            let n_workers = TASK.num_workers.load(Ordering::Relaxed).min((MAX_THREADS - 1) as u32);
            let n_total = (n_workers as usize) + 1;
            if tid < n_total {
                match TASK.kind.load(Ordering::Relaxed) {
                    JOB_KERNELS_Q8 => crate::kernels::mt_exec_q8(tid, n_total, &mut panel),
                    JOB_ATTN => crate::gemma3::mt_exec_attn(&mut scores),
                    JOB_PREFILL_ATTN => crate::gemma3::mt_exec_prefill_attn(),
                    _ => crate::gemma3::mt_exec_job(tid, n_total),
                }
                TASK.done.fetch_add(1, Ordering::AcqRel);
            }
        }
    }
}

/// Publishes the currently staged `TASK` fields and runs chunk 0 on the main thread
/// while waiting for all active workers to finish.
#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub fn dispatch_and_wait(n_workers: u32) {
    let n_total = (n_workers as usize) + 1;
    TASK.done.store(0, Ordering::Relaxed);
    TASK.next_row.store(0, Ordering::Relaxed);
    TASK.epoch.fetch_add(1, Ordering::Release);
    unsafe {
        core::arch::wasm32::memory_atomic_notify(TASK.epoch.as_ptr() as *mut i32, u32::MAX);
    }
    crate::gemma3::mt_exec_job(0, n_total);
    while TASK.done.load(Ordering::Acquire) < n_workers {
        core::hint::spin_loop();
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub fn dispatch_kernels_q8_and_wait(n_workers: u32, panel: &mut Vec<f32>) {
    let n_total = (n_workers as usize) + 1;
    TASK.done.store(0, Ordering::Relaxed);
    TASK.next_row.store(0, Ordering::Relaxed);
    TASK.epoch.fetch_add(1, Ordering::Release);
    unsafe {
        core::arch::wasm32::memory_atomic_notify(TASK.epoch.as_ptr() as *mut i32, u32::MAX);
    }
    crate::kernels::mt_exec_q8(0, n_total, panel);
    while TASK.done.load(Ordering::Acquire) < n_workers {
        core::hint::spin_loop();
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub fn dispatch_attn_and_wait(n_workers: u32, scores: &mut Vec<f32>) {
    TASK.done.store(0, Ordering::Relaxed);
    TASK.next_row.store(0, Ordering::Relaxed);
    TASK.epoch.fetch_add(1, Ordering::Release);
    unsafe {
        core::arch::wasm32::memory_atomic_notify(TASK.epoch.as_ptr() as *mut i32, u32::MAX);
    }
    crate::gemma3::mt_exec_attn(scores);
    while TASK.done.load(Ordering::Acquire) < n_workers {
        core::hint::spin_loop();
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "atomics"))]
pub fn dispatch_prefill_attn_and_wait(n_workers: u32) {
    TASK.done.store(0, Ordering::Relaxed);
    TASK.next_row.store(0, Ordering::Relaxed);
    TASK.epoch.fetch_add(1, Ordering::Release);
    unsafe {
        core::arch::wasm32::memory_atomic_notify(TASK.epoch.as_ptr() as *mut i32, u32::MAX);
    }
    crate::gemma3::mt_exec_prefill_attn();
    while TASK.done.load(Ordering::Acquire) < n_workers {
        core::hint::spin_loop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn row_range_covers_all_rows_disjoint_and_aligned() {
        for &rows in &[0usize, 1, 3, 4, 5, 7, 8, 63, 64, 65, 640, 2048, 262144] {
            for &nt in &[1usize, 2, 3, 4, 8, 16] {
                let mut covered = 0usize;
                let mut prev_end = 0usize;
                for tid in 0..nt {
                    let (s, e) = row_range(rows, tid, nt);
                    assert!(s <= e, "rows={rows} nt={nt} tid={tid}: {s} > {e}");
                    assert!(e <= rows, "rows={rows} nt={nt} tid={tid}: {e} > {rows}");
                    assert_eq!(s, prev_end, "gap/overlap rows={rows} nt={nt} tid={tid}");
                    if e < rows {
                        assert_eq!((e - s) % 4, 0, "unaligned chunk rows={rows} nt={nt} tid={tid}: {s}..{e}");
                    }
                    covered += e - s;
                    prev_end = e;
                }
                assert_eq!(covered, rows, "rows={rows} nt={nt}");
            }
        }
    }

    #[test]
    fn set_workers_clamps_to_max_threads() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_workers(0);
        assert_eq!(TASK.num_workers.load(Ordering::Relaxed), 0);
        set_workers(3);
        assert_eq!(TASK.num_workers.load(Ordering::Relaxed), 3);
        set_workers(999);
        assert_eq!(TASK.num_workers.load(Ordering::Relaxed), (MAX_THREADS - 1) as u32);
        set_workers(0);
    }

    #[test]
    fn shutdown_sets_flag_and_set_workers_clears_it() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        shutdown();
        assert_eq!(TASK.shutdown.load(Ordering::Acquire), 1);
        set_workers(0);
        assert_eq!(TASK.shutdown.load(Ordering::Acquire), 0);
    }

    #[test]
    fn active_workers_is_zero_on_non_atomic_host() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        set_workers(3);
        assert_eq!(worker_count(), 0);
        assert_eq!(active_workers(), 0);
        set_workers(0);
    }

    #[test]
    fn next_chunk_covers_all_rows_disjoint_and_aligned() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        for &rows in &[0usize, 1, 3, 4, 5, 7, 63, 64, 65, 640, 2048] {
            for &nt in &[1usize, 2, 4, 8] {
                let chunk = pick_chunk_rows(rows, nt);
                assert_eq!(chunk % 16, 0, "chunk={chunk} not 16-aligned");
                assert!((16..=64).contains(&chunk), "chunk={chunk} out of bounds");
                TASK.next_row.store(0, Ordering::Relaxed);
                let mut covered = 0usize;
                let mut prev_end = 0usize;
                while let Some((s, e)) = next_chunk(rows, chunk) {
                    assert!(s < e && e <= rows);
                    assert_eq!(s, prev_end);
                    if e < rows {
                        assert_eq!((e - s) % 4, 0);
                    }
                    covered += e - s;
                    prev_end = e;
                }
                assert_eq!(covered, rows, "rows={rows} nt={nt} chunk={chunk}");
            }
        }
        TASK.next_row.store(0, Ordering::Relaxed);
    }
}
