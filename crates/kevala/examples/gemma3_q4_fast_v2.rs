//! Optimized pure-Rust `gemma3-270m-q4_0.kevala` runner addressing ONNX Runtime's decode & prefill advantages:
//!   1. Persistent 2-thread spin-barrier worker pool (zero thread spawn/join per matmul, used on ALL layers + lm_head)
//!   2. 4-row register-blocked AVX2 q4_0 kernel (`dot4_rows_avx2`) with deferred horizontal reduction (zero hadd in loop!)
//!   3. 4-token tiled prefill (`matmul_tiled_avx2`) unpacking each weight row once per 4 tokens
//!   4. Zero external crates, loads pre-compiled `output/gemma3-270m-q4_0.kevala` directly

use kevala::json::Value;
use std::collections::HashMap;
use std::fs;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Instant;

const ALIGN: usize = 64;
const BLOCK: usize = 32;
const D: usize = 640;
const INTER: usize = 2048;
const N_LAYERS: usize = 18;
const N_Q: usize = 4;
const N_KV: usize = 1;
const HD: usize = 256;
const VOCAB: usize = 262144;
const EPS: f32 = 1e-6;

fn align_up(n: usize) -> usize {
    (n + ALIGN - 1) & !(ALIGN - 1)
}

#[derive(Clone)]
struct KTensor {
    shape: Vec<usize>,
    offset: usize,
    size: usize,
    scales_offset: usize,
    scales_size: usize,
}

struct KvlaPack {
    bytes: Vec<u8>,
    tensors: HashMap<String, KTensor>,
}

impl KvlaPack {
    fn load(path: &str) -> Self {
        let bytes = fs::read(path).expect("read .kevala");
        assert_eq!(&bytes[0..4], b"KVLA");
        let hlen = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let hstr = std::str::from_utf8(&bytes[16..16 + hlen]).expect("header utf8");
        let header = Value::parse(hstr).expect("header json");
        let data_start = align_up(16 + hlen);
        let mut tensors = HashMap::new();
        for tv in header.get("tensors").and_then(Value::as_array).unwrap() {
            let name = tv.get("name").and_then(Value::as_str).unwrap().to_string();
            let shape = tv.get("shape").and_then(Value::as_array).unwrap().iter().map(|x| x.as_usize().unwrap()).collect();
            let offset = data_start + tv.get("offset").and_then(Value::as_usize).unwrap();
            let size = tv.get("size").and_then(Value::as_usize).unwrap();
            let so_raw = tv.get("scales_offset").and_then(Value::as_usize).unwrap();
            let ss = tv.get("scales_size").and_then(Value::as_usize).unwrap();
            let scales_offset = if ss > 0 { data_start + so_raw } else { 0 };
            tensors.insert(name, KTensor { shape, offset, size, scales_offset, scales_size: ss });
        }
        Self { bytes, tensors }
    }

    fn f32_vec(&self, name: &str) -> Vec<f32> {
        let t = &self.tensors[name];
        let b = &self.bytes[t.offset..t.offset + t.size];
        b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
    }

    fn q4_0_mat(&self, name: &str) -> Q40Mat {
        let t = &self.tensors[name];
        let rows = t.shape[0];
        let cols = t.shape[1];
        let data = self.bytes[t.offset..t.offset + t.size].to_vec();
        let sb = &self.bytes[t.scales_offset..t.scales_offset + t.scales_size];
        let scales = sb.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        Q40Mat { rows, cols, bpr: cols / BLOCK, data, scales }
    }
}

struct Q40Mat {
    rows: usize,
    cols: usize,
    bpr: usize,
    data: Vec<u8>,
    scales: Vec<f32>,
}

// ============================================================
// Persistent 2-thread spin-wait pool (zero OS spawn per matmul)
// ============================================================
#[derive(Clone, Copy)]
struct MatvecJob {
    mat: *const Q40Mat,
    xq: *const i8,
    xs: *const f32,
    xb: *const i32,
    out: *mut f32,
    r0: usize,
    r1: usize,
}
unsafe impl Send for MatvecJob {}
unsafe impl Sync for MatvecJob {}

#[derive(Clone, Copy)]
struct PrefillJob {
    mat: *const Q40Mat,
    xq: *const i8,
    xs: *const f32,
    xb: *const i32,
    out: *mut f32,
    t: usize,
    r0: usize,
    r1: usize,
}
unsafe impl Send for PrefillJob {}
unsafe impl Sync for PrefillJob {}

enum JobKind {
    None,
    Matvec(MatvecJob),
    Prefill(PrefillJob),
}

struct SharedPool {
    epoch: AtomicUsize,
    done: AtomicBool,
    stop: AtomicBool,
    job: std::cell::UnsafeCell<JobKind>,
}
unsafe impl Send for SharedPool {}
unsafe impl Sync for SharedPool {}

struct WorkerPool {
    shared: Arc<SharedPool>,
    last_epoch: usize,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl WorkerPool {
    fn new() -> Self {
        let shared = Arc::new(SharedPool {
            epoch: AtomicUsize::new(0),
            done: AtomicBool::new(true),
            stop: AtomicBool::new(false),
            job: std::cell::UnsafeCell::new(JobKind::None),
        });
        let s2 = Arc::clone(&shared);
        let handle = std::thread::spawn(move || {
            let mut seen = 0usize;
            loop {
                loop {
                    let e = s2.epoch.load(Ordering::Acquire);
                    if e != seen {
                        seen = e;
                        break;
                    }
                    if s2.stop.load(Ordering::Relaxed) {
                        return;
                    }
                    std::hint::spin_loop();
                }
                if s2.stop.load(Ordering::Acquire) {
                    return;
                }
                unsafe {
                    match *s2.job.get() {
                        JobKind::Matvec(j) => {
                            (*j.mat).matvec_range(j.r0, j.r1, j.xq, j.xs, j.xb, j.out);
                        }
                        JobKind::Prefill(j) => {
                            (*j.mat).prefill_range(j.r0, j.r1, j.t, j.xq, j.xs, j.xb, j.out);
                        }
                        JobKind::None => {}
                    }
                }
                s2.done.store(true, Ordering::Release);
            }
        });
        Self { shared, last_epoch: 0, handle: Some(handle) }
    }

    #[inline]
    fn matvec(&mut self, mat: &Q40Mat, xq: &[i8], xs: &[f32], xb: &[i32], out: &mut [f32], nt: usize) {
        if nt <= 1 || mat.rows < 256 {
            unsafe { mat.matvec_range(0, mat.rows, xq.as_ptr(), xs.as_ptr(), xb.as_ptr(), out.as_mut_ptr()); }
            return;
        }
        let mid = (mat.rows / 2) & !3; // align split to 4-row block!
        let job = MatvecJob {
            mat: mat as *const Q40Mat,
            xq: xq.as_ptr(),
            xs: xs.as_ptr(),
            xb: xb.as_ptr(),
            out: out.as_mut_ptr(),
            r0: mid,
            r1: mat.rows,
        };
        unsafe { *self.shared.job.get() = JobKind::Matvec(job); }
        self.shared.done.store(false, Ordering::Release);
        self.last_epoch += 1;
        self.shared.epoch.store(self.last_epoch, Ordering::Release);

        unsafe { mat.matvec_range(0, mid, xq.as_ptr(), xs.as_ptr(), xb.as_ptr(), out.as_mut_ptr()); }
        while !self.shared.done.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }

    #[inline]
    fn matmul(&mut self, mat: &Q40Mat, xq: &[i8], xs: &[f32], xb: &[i32], t: usize, out: &mut [f32], nt: usize) {
        if nt <= 1 || mat.rows < 128 {
            unsafe { mat.prefill_range(0, mat.rows, t, xq.as_ptr(), xs.as_ptr(), xb.as_ptr(), out.as_mut_ptr()); }
            return;
        }
        let mid = (mat.rows / 2) & !3;
        let job = PrefillJob {
            mat: mat as *const Q40Mat,
            xq: xq.as_ptr(),
            xs: xs.as_ptr(),
            xb: xb.as_ptr(),
            out: out.as_mut_ptr(),
            t,
            r0: mid,
            r1: mat.rows,
        };
        unsafe { *self.shared.job.get() = JobKind::Prefill(job); }
        self.shared.done.store(false, Ordering::Release);
        self.last_epoch += 1;
        self.shared.epoch.store(self.last_epoch, Ordering::Release);

        unsafe { mat.prefill_range(0, mid, t, xq.as_ptr(), xs.as_ptr(), xb.as_ptr(), out.as_mut_ptr()); }
        while !self.shared.done.load(Ordering::Acquire) {
            std::hint::spin_loop();
        }
    }
}

impl Drop for WorkerPool {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Release);
        self.last_epoch += 1;
        self.shared.epoch.store(self.last_epoch, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

// ============================================================
// 4-row register-blocked AVX2 kernel (deferred horizontal sum!)
// ============================================================
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn hsum_ps256(v: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;
    let hi = _mm256_extractf128_ps(v, 1);
    let lo = _mm256_castps256_ps128(v);
    let s4 = _mm_add_ps(lo, hi);
    let s2 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
    let s1 = _mm_add_ss(s2, _mm_shuffle_ps(s2, s2, 1));
    _mm_cvtss_f32(s1)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot1_row_avx2(rb: *const u8, rs: *const f32, bpr: usize, xq: *const i8, xs: *const f32, xb: *const i32) -> f32 {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut acc = _mm256_setzero_ps();
    let mut min_acc = 0.0f32;
    let xp = xq as *const __m256i;
    for b in 0..bpr {
        let v = _mm_loadu_si128(rb.add(b * 16) as *const __m128i);
        let wq = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), mask_lo), _mm_and_si128(v, mask_lo));
        let xv = _mm256_loadu_si256(xp.add(b));
        let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wq, xv), ones);
        let s = *rs.add(b) * *xs.add(b);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_cvtepi32_ps(p32), _mm256_set1_ps(s)));
        min_acc += (*xb.add(b) as f32) * s;
    }
    hsum_ps256(acc) - 8.0 * min_acc
}

/// Computes 4 output rows simultaneously, loading activation `xv` ONCE per block and deferring all hsums.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot4_rows_avx2(
    rb0: *const u8, rs0: *const f32,
    rb1: *const u8, rs1: *const f32,
    rb2: *const u8, rs2: *const f32,
    rb3: *const u8, rs3: *const f32,
    bpr: usize,
    xq: *const i8, xs: *const f32, xb: *const i32,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let mut m0 = 0.0f32;
    let mut m1 = 0.0f32;
    let mut m2 = 0.0f32;
    let mut m3 = 0.0f32;
    let xp = xq as *const __m256i;
    for b in 0..bpr {
        let xv = _mm256_loadu_si256(xp.add(b));
        let xsb = *xs.add(b);
        let xbb = *xb.add(b) as f32;
        let bo = b * 16;

        let v0 = _mm_loadu_si128(rb0.add(bo) as *const __m128i);
        let w0 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v0, 4), mask_lo), _mm_and_si128(v0, mask_lo));
        let s0 = *rs0.add(b) * xsb;
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w0, xv), ones)), _mm256_set1_ps(s0)));
        m0 += xbb * s0;

        let v1 = _mm_loadu_si128(rb1.add(bo) as *const __m128i);
        let w1 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v1, 4), mask_lo), _mm_and_si128(v1, mask_lo));
        let s1 = *rs1.add(b) * xsb;
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w1, xv), ones)), _mm256_set1_ps(s1)));
        m1 += xbb * s1;

        let v2 = _mm_loadu_si128(rb2.add(bo) as *const __m128i);
        let w2 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v2, 4), mask_lo), _mm_and_si128(v2, mask_lo));
        let s2 = *rs2.add(b) * xsb;
        a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w2, xv), ones)), _mm256_set1_ps(s2)));
        m2 += xbb * s2;

        let v3 = _mm_loadu_si128(rb3.add(bo) as *const __m128i);
        let w3 = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v3, 4), mask_lo), _mm_and_si128(v3, mask_lo));
        let s3 = *rs3.add(b) * xsb;
        a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(w3, xv), ones)), _mm256_set1_ps(s3)));
        m3 += xbb * s3;
    }
    (hsum_ps256(a0) - 8.0 * m0, hsum_ps256(a1) - 8.0 * m1, hsum_ps256(a2) - 8.0 * m2, hsum_ps256(a3) - 8.0 * m3)
}

/// 4-token tiled prefill: unpacks each q4_0 weight block ONCE and multiplies against 4 tokens simultaneously!
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_row_4tok_avx2(
    rb: *const u8, rs: *const f32, bpr: usize,
    xq0: *const i8, xs0: *const f32, xb0: *const i32,
    xq1: *const i8, xs1: *const f32, xb1: *const i32,
    xq2: *const i8, xs2: *const f32, xb2: *const i32,
    xq3: *const i8, xs3: *const f32, xb3: *const i32,
) -> (f32, f32, f32, f32) {
    use std::arch::x86_64::*;
    let mask_lo = _mm_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut a0 = _mm256_setzero_ps();
    let mut a1 = _mm256_setzero_ps();
    let mut a2 = _mm256_setzero_ps();
    let mut a3 = _mm256_setzero_ps();
    let (mut m0, mut m1, mut m2, mut m3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
    let (p0, p1, p2, p3) = (xq0 as *const __m256i, xq1 as *const __m256i, xq2 as *const __m256i, xq3 as *const __m256i);
    for b in 0..bpr {
        let v = _mm_loadu_si128(rb.add(b * 16) as *const __m128i);
        let wq = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), mask_lo), _mm_and_si128(v, mask_lo));
        let rsb = *rs.add(b);

        let s0 = rsb * *xs0.add(b);
        a0 = _mm256_add_ps(a0, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(wq, _mm256_loadu_si256(p0.add(b))), ones)), _mm256_set1_ps(s0)));
        m0 += (*xb0.add(b) as f32) * s0;

        let s1 = rsb * *xs1.add(b);
        a1 = _mm256_add_ps(a1, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(wq, _mm256_loadu_si256(p1.add(b))), ones)), _mm256_set1_ps(s1)));
        m1 += (*xb1.add(b) as f32) * s1;

        let s2 = rsb * *xs2.add(b);
        a2 = _mm256_add_ps(a2, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(wq, _mm256_loadu_si256(p2.add(b))), ones)), _mm256_set1_ps(s2)));
        m2 += (*xb2.add(b) as f32) * s2;

        let s3 = rsb * *xs3.add(b);
        a3 = _mm256_add_ps(a3, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_madd_epi16(_mm256_maddubs_epi16(wq, _mm256_loadu_si256(p3.add(b))), ones)), _mm256_set1_ps(s3)));
        m3 += (*xb3.add(b) as f32) * s3;
    }
    (hsum_ps256(a0) - 8.0 * m0, hsum_ps256(a1) - 8.0 * m1, hsum_ps256(a2) - 8.0 * m2, hsum_ps256(a3) - 8.0 * m3)
}

impl Q40Mat {
    fn row_dequant(&self, r: usize, out: &mut [f32]) {
        let rb = &self.data[r * self.bpr * 16..(r + 1) * self.bpr * 16];
        let rs = &self.scales[r * self.bpr..(r + 1) * self.bpr];
        for b in 0..self.bpr {
            let s = rs[b];
            let bd = &rb[b * 16..(b + 1) * 16];
            let dst = &mut out[b * BLOCK..(b + 1) * BLOCK];
            for i in 0..16 {
                dst[i] = ((bd[i] & 0x0f) as i32 - 8) as f32 * s;
                dst[i + 16] = ((bd[i] >> 4) as i32 - 8) as f32 * s;
            }
        }
    }

    unsafe fn matvec_range(&self, r0: usize, r1: usize, xq: *const i8, xs: *const f32, xb: *const i32, out: *mut f32) {
        let bpr = self.bpr;
        let stride_d = bpr * 16;
        let dp = self.data.as_ptr();
        let sp = self.scales.as_ptr();
        let mut r = r0;
        while r + 4 <= r1 {
            let (o0, o1, o2, o3) = dot4_rows_avx2(
                dp.add(r * stride_d), sp.add(r * bpr),
                dp.add((r + 1) * stride_d), sp.add((r + 1) * bpr),
                dp.add((r + 2) * stride_d), sp.add((r + 2) * bpr),
                dp.add((r + 3) * stride_d), sp.add((r + 3) * bpr),
                bpr, xq, xs, xb,
            );
            *out.add(r) = o0;
            *out.add(r + 1) = o1;
            *out.add(r + 2) = o2;
            *out.add(r + 3) = o3;
            r += 4;
        }
        while r < r1 {
            *out.add(r) = dot1_row_avx2(dp.add(r * stride_d), sp.add(r * bpr), bpr, xq, xs, xb);
            r += 1;
        }
    }

    unsafe fn prefill_range(&self, r0: usize, r1: usize, t: usize, xq: *const i8, xs: *const f32, xb: *const i32, out: *mut f32) {
        let bpr = self.bpr;
        let cols = self.cols;
        let rows = self.rows;
        let stride_d = bpr * 16;
        let dp = self.data.as_ptr();
        let sp = self.scales.as_ptr();
        for r in r0..r1 {
            let rb = dp.add(r * stride_d);
            let rs = sp.add(r * bpr);
            let mut ti = 0usize;
            while ti + 4 <= t {
                let (o0, o1, o2, o3) = dot_row_4tok_avx2(
                    rb, rs, bpr,
                    xq.add(ti * cols), xs.add(ti * bpr), xb.add(ti * bpr),
                    xq.add((ti + 1) * cols), xs.add((ti + 1) * bpr), xb.add((ti + 1) * bpr),
                    xq.add((ti + 2) * cols), xs.add((ti + 2) * bpr), xb.add((ti + 2) * bpr),
                    xq.add((ti + 3) * cols), xs.add((ti + 3) * bpr), xb.add((ti + 3) * bpr),
                );
                *out.add(ti * rows + r) = o0;
                *out.add((ti + 1) * rows + r) = o1;
                *out.add((ti + 2) * rows + r) = o2;
                *out.add((ti + 3) * rows + r) = o3;
                ti += 4;
            }
            while ti < t {
                *out.add(ti * rows + r) = dot1_row_avx2(rb, rs, bpr, xq.add(ti * cols), xs.add(ti * bpr), xb.add(ti * bpr));
                ti += 1;
            }
        }
    }
}

#[inline]
fn quantize_act_q8(x: &[f32], xq: &mut [i8], xs: &mut [f32], xb: &mut [i32]) {
    let nb = x.len() / BLOCK;
    for b in 0..nb {
        let bx = &x[b * BLOCK..(b + 1) * BLOCK];
        let mut mx = 0.0f32;
        for &v in bx { let a = v.abs(); if a > mx { mx = a; } }
        let s = if mx == 0.0 { 0.0 } else { mx / 127.0 };
        let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
        xs[b] = s;
        let qdst = &mut xq[b * BLOCK..(b + 1) * BLOCK];
        let mut bs = 0i32;
        for i in 0..BLOCK {
            let q = (bx[i] * inv).round().clamp(-127.0, 127.0) as i8;
            qdst[i] = q;
            bs += q as i32;
        }
        xb[b] = bs;
    }
}

struct RopeTable { cos: Vec<f32>, sin: Vec<f32>, half: usize }
impl RopeTable {
    fn new(max_seq: usize, hd: usize, theta: f32) -> Self {
        let half = hd / 2;
        let mut cos = vec![0.0f32; max_seq * half];
        let mut sin = vec![0.0f32; max_seq * half];
        for p in 0..max_seq {
            for i in 0..half {
                let ang = p as f32 * theta.powf(-((2 * i) as f32) / hd as f32);
                cos[p * half + i] = ang.cos();
                sin[p * half + i] = ang.sin();
            }
        }
        Self { cos, sin, half }
    }
    #[inline]
    fn apply(&self, x: &mut [f32], pos: usize) {
        let h = self.half;
        let c = &self.cos[pos * h..(pos + 1) * h];
        let s = &self.sin[pos * h..(pos + 1) * h];
        for i in 0..h {
            let x0 = x[i]; let x1 = x[i + h];
            x[i] = x0 * c[i] - x1 * s[i];
            x[i + h] = x0 * s[i] + x1 * c[i];
        }
    }
}

#[inline]
fn rms_norm_add1(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let n = w.len();
    let rows = x.len() / n;
    for r in 0..rows {
        let xr = &x[r * n..(r + 1) * n];
        let or = &mut out[r * n..(r + 1) * n];
        let mut ss = 0.0f32;
        for &v in xr { ss += v * v; }
        let inv = 1.0 / (ss / n as f32 + eps).sqrt();
        for i in 0..n { or[i] = xr[i] * inv * (1.0 + w[i]); }
    }
}

#[inline] fn gelu_tanh(x: f32) -> f32 { 0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh()) }

fn main() {
    let path = "../../../output/gemma3-270m-q4_0.kevala";
    let t0 = Instant::now();
    let pack = KvlaPack::load(path);
    let embed = pack.q4_0_mat("model.embed_tokens.weight");
    let final_norm = pack.f32_vec("model.norm.weight");
    struct GL { in_ln: Vec<f32>, q: Q40Mat, k: Q40Mat, v: Q40Mat, qn: Vec<f32>, kn: Vec<f32>, o: Q40Mat, post_a: Vec<f32>, pre_f: Vec<f32>, g: Q40Mat, u: Q40Mat, d: Q40Mat, post_f: Vec<f32> }
    let mut layers = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        let p = format!("model.layers.{l}");
        layers.push(GL {
            in_ln: pack.f32_vec(&format!("{p}.input_layernorm.weight")),
            q: pack.q4_0_mat(&format!("{p}.self_attn.q_proj.weight")),
            k: pack.q4_0_mat(&format!("{p}.self_attn.k_proj.weight")),
            v: pack.q4_0_mat(&format!("{p}.self_attn.v_proj.weight")),
            qn: pack.f32_vec(&format!("{p}.self_attn.q_norm.weight")),
            kn: pack.f32_vec(&format!("{p}.self_attn.k_norm.weight")),
            o: pack.q4_0_mat(&format!("{p}.self_attn.o_proj.weight")),
            post_a: pack.f32_vec(&format!("{p}.post_attention_layernorm.weight")),
            pre_f: pack.f32_vec(&format!("{p}.pre_feedforward_layernorm.weight")),
            g: pack.q4_0_mat(&format!("{p}.mlp.gate_proj.weight")),
            u: pack.q4_0_mat(&format!("{p}.mlp.up_proj.weight")),
            d: pack.q4_0_mat(&format!("{p}.mlp.down_proj.weight")),
            post_f: pack.f32_vec(&format!("{p}.post_feedforward_layernorm.weight")),
        });
    }
    let file_mib = pack.bytes.len() as f64 / 1048576.0;
    drop(pack);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("Loaded gemma3-270m-q4_0.kevala ({file_mib:.2} MiB) in {load_ms:.1} ms");

    let mut pool = WorkerPool::new();
    let escale = (D as f32).sqrt();
    let ascale = 1.0 / (HD as f32).sqrt();
    let rope_l = RopeTable::new(256, HD, 10_000.0);
    let rope_g = RopeTable::new(256, HD, 1_000_000.0);

    let mt = 128usize;
    let mut h = vec![0.0f32; mt * D];
    let mut xn = vec![0.0f32; mt * D];
    let mut q = vec![0.0f32; mt * N_Q * HD];
    let mut k = vec![0.0f32; mt * N_KV * HD];
    let mut v = vec![0.0f32; mt * N_KV * HD];
    let mut qn = vec![0.0f32; mt * N_Q * HD];
    let mut kn = vec![0.0f32; mt * N_KV * HD];
    let mut attn = vec![0.0f32; mt * N_Q * HD];
    let mut proj = vec![0.0f32; mt * D];
    let mut gate = vec![0.0f32; mt * INTER];
    let mut up = vec![0.0f32; mt * INTER];
    let mut mlp = vec![0.0f32; mt * D];
    let mut xq = vec![0i8; mt * INTER];
    let mut xs = vec![0.0f32; mt * (INTER / BLOCK)];
    let mut xb = vec![0i32; mt * (INTER / BLOCK)];
    let mut logits = vec![0.0f32; VOCAB];
    let mut kc: Vec<Vec<f32>> = (0..N_LAYERS).map(|_| Vec::with_capacity(256 * HD)).collect();
    let mut vc: Vec<Vec<f32>> = (0..N_LAYERS).map(|_| Vec::with_capacity(256 * HD)).collect();

    let g_raft: Vec<usize> = vec![2, 105, 2364, 107, 160773, 969, 672, 5433, 528, 886, 2822, 13315, 236761, 108, 236794, 16373, 4568, 187600, 236787, 799, 11141, 765, 236764, 506, 8575, 850, 2068, 496, 861, 4991, 531, 1061, 2263, 2212, 236764, 25017, 81806, 45671, 111433, 236751, 528, 10616, 531, 23073, 236764, 532, 71038, 506, 7234, 1186, 3622, 496, 8862, 99623, 62687, 625, 236761, 1637, 496, 84014, 99146, 653, 53528, 236764, 506, 8575, 2461, 2302, 68535, 532, 5161, 1230, 2148, 3532, 3097, 25716, 4241, 236761, 106, 107, 105, 4368, 107];
    let g_lsm: Vec<usize> = vec![2, 105, 2364, 107, 160773, 969, 672, 5433, 528, 886, 2822, 13315, 236761, 108, 236798, 13215, 236772, 99242, 7728, 603, 236862, 99242, 236787, 4568, 236772, 212169, 84039, 51697, 30726, 4903, 53350, 684, 173739, 28740, 528, 614, 528, 236772, 20624, 7065, 5010, 236764, 92550, 19372, 123448, 2639, 531, 13403, 236764, 532, 66486, 1091, 4323, 1695, 141023, 236761, 33438, 18774, 6439, 24837, 13403, 20838, 573, 9724, 13272, 236764, 3635, 1676, 50733, 7474, 3715, 1082, 603, 236862, 99242, 236761, 106, 107, 105, 4368, 107];

    for nt in [1usize, 2usize] {
        println!("\n=== kevala v2: 4-row AVX2 + deferred hsum + 4-tok tiled prefill + persistent pool (threads={nt}) ===");
        for (name, prompt) in [("raft", &g_raft), ("lsm", &g_lsm)] {
            for c in &mut kc { c.clear(); }
            for c in &mut vc { c.clear(); }
            let mut layers_ms = 0.0f64;
            let mut lm_ms = 0.0f64;
            let mut step = |toks: &[usize], pos0: usize, record_split: bool| -> usize {
                let tl0 = Instant::now();
                let t = toks.len();
                for (ti, &tk) in toks.iter().enumerate() {
                    embed.row_dequant(tk, &mut h[ti * D..(ti + 1) * D]);
                    for val in &mut h[ti * D..(ti + 1) * D] { *val *= escale; }
                }
                let nb = D / BLOCK; let an = N_Q * HD; let anb = an / BLOCK; let inb = INTER / BLOCK;
                for (l, lay) in layers.iter().enumerate() {
                    rms_norm_add1(&h[..t * D], &lay.in_ln, EPS, &mut xn[..t * D]);
                    quantize_act_q8(&xn[..t * D], &mut xq[..t * D], &mut xs[..t * nb], &mut xb[..t * nb]);
                    if t == 1 {
                        pool.matvec(&lay.q, &xq[..D], &xs[..nb], &xb[..nb], &mut q[..an], nt);
                        pool.matvec(&lay.k, &xq[..D], &xs[..nb], &xb[..nb], &mut k[..HD], nt);
                        pool.matvec(&lay.v, &xq[..D], &xs[..nb], &xb[..nb], &mut v[..HD], nt);
                    } else {
                        pool.matmul(&lay.q, &xq[..t * D], &xs[..t * nb], &xb[..t * nb], t, &mut q[..t * an], nt);
                        pool.matmul(&lay.k, &xq[..t * D], &xs[..t * nb], &xb[..t * nb], t, &mut k[..t * HD], nt);
                        pool.matmul(&lay.v, &xq[..t * D], &xs[..t * nb], &xb[..t * nb], t, &mut v[..t * HD], nt);
                    }
                    let rp = if (l + 1) % 6 == 0 { &rope_g } else { &rope_l };
                    let mut sc = [0.0f32; 256];
                    for ti in 0..t {
                        rms_norm_add1(&q[ti * an..(ti + 1) * an], &lay.qn, EPS, &mut qn[ti * an..(ti + 1) * an]);
                        rms_norm_add1(&k[ti * HD..(ti + 1) * HD], &lay.kn, EPS, &mut kn[ti * HD..(ti + 1) * HD]);
                        let p = pos0 + ti;
                        for hh in 0..N_Q { rp.apply(&mut qn[ti * an + hh * HD..ti * an + (hh + 1) * HD], p); }
                        rp.apply(&mut kn[ti * HD..(ti + 1) * HD], p);
                        kc[l].extend_from_slice(&kn[ti * HD..(ti + 1) * HD]);
                        vc[l].extend_from_slice(&v[ti * HD..(ti + 1) * HD]);
                        let sl = p + 1;
                        for hh in 0..N_Q {
                            let qh = &qn[ti * an + hh * HD..ti * an + (hh + 1) * HD];
                            let mut mx = f32::NEG_INFINITY;
                            for tt in 0..sl {
                                let kh = &kc[l][tt * HD..(tt + 1) * HD];
                                let mut dot = 0.0f32;
                                for i in 0..HD { dot += qh[i] * kh[i]; }
                                let sv = dot * ascale; sc[tt] = sv; if sv > mx { mx = sv; }
                            }
                            let mut den = 0.0f32;
                            for tt in 0..sl { let e = (sc[tt] - mx).exp(); sc[tt] = e; den += e; }
                            let inv = 1.0 / den;
                            let oh = &mut attn[ti * an + hh * HD..ti * an + (hh + 1) * HD];
                            oh.fill(0.0);
                            for tt in 0..sl {
                                let w = sc[tt] * inv;
                                let vh = &vc[l][tt * HD..(tt + 1) * HD];
                                for i in 0..HD { oh[i] += w * vh[i]; }
                            }
                        }
                    }
                    quantize_act_q8(&attn[..t * an], &mut xq[..t * an], &mut xs[..t * anb], &mut xb[..t * anb]);
                    if t == 1 { pool.matvec(&lay.o, &xq[..an], &xs[..anb], &xb[..anb], &mut proj[..D], nt); }
                    else { pool.matmul(&lay.o, &xq[..t * an], &xs[..t * anb], &xb[..t * anb], t, &mut proj[..t * D], nt); }
                    rms_norm_add1(&proj[..t * D], &lay.post_a, EPS, &mut xn[..t * D]);
                    for i in 0..t * D { h[i] += xn[i]; }
                    rms_norm_add1(&h[..t * D], &lay.pre_f, EPS, &mut xn[..t * D]);
                    quantize_act_q8(&xn[..t * D], &mut xq[..t * D], &mut xs[..t * nb], &mut xb[..t * nb]);
                    if t == 1 {
                        pool.matvec(&lay.g, &xq[..D], &xs[..nb], &xb[..nb], &mut gate[..INTER], nt);
                        pool.matvec(&lay.u, &xq[..D], &xs[..nb], &xb[..nb], &mut up[..INTER], nt);
                    } else {
                        pool.matmul(&lay.g, &xq[..t * D], &xs[..t * nb], &xb[..t * nb], t, &mut gate[..t * INTER], nt);
                        pool.matmul(&lay.u, &xq[..t * D], &xs[..t * nb], &xb[..t * nb], t, &mut up[..t * INTER], nt);
                    }
                    for i in 0..t * INTER { gate[i] = gelu_tanh(gate[i]) * up[i]; }
                    quantize_act_q8(&gate[..t * INTER], &mut xq[..t * INTER], &mut xs[..t * inb], &mut xb[..t * inb]);
                    if t == 1 { pool.matvec(&lay.d, &xq[..INTER], &xs[..inb], &xb[..inb], &mut mlp[..D], nt); }
                    else { pool.matmul(&lay.d, &xq[..t * INTER], &xs[..t * inb], &xb[..t * inb], t, &mut mlp[..t * D], nt); }
                    rms_norm_add1(&mlp[..t * D], &lay.post_f, EPS, &mut xn[..t * D]);
                    for i in 0..t * D { h[i] += xn[i]; }
                }
                if record_split { layers_ms += tl0.elapsed().as_secs_f64() * 1000.0; }
                let tm0 = Instant::now();
                rms_norm_add1(&h[(t - 1) * D..t * D], &final_norm, EPS, &mut xn[..D]);
                quantize_act_q8(&xn[..D], &mut xq[..D], &mut xs[..nb], &mut xb[..nb]);
                pool.matvec(&embed, &xq[..D], &xs[..nb], &xb[..nb], &mut logits, nt);
                let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                for (i, &val) in logits.iter().enumerate() { if val > bv { bv = val; bi = i; } }
                if record_split { lm_ms += tm0.elapsed().as_secs_f64() * 1000.0; }
                bi
            };
            let tp = Instant::now();
            let mut next = step(prompt, 0, false);
            let p_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let mut gen = vec![next];
            let td = Instant::now();
            let mut pos = prompt.len();
            while gen.len() < 36 && next != 1 && next != 106 {
                next = step(&[next], pos, true);
                gen.push(next);
                pos += 1;
            }
            let d_ms = td.elapsed().as_secs_f64() * 1000.0;
            let dt = (gen.len() - 1).max(1) as f64;
            println!(
                "  [{name:4}] prefill={p_ms:.0}ms | decode={d_ms:.0}ms ({:.1} tok/s; layers={layers_ms:.0}ms lm_head={lm_ms:.0}ms) | total={:.0}ms | ids_head={:?}",
                dt / (d_ms / 1000.0),
                p_ms + d_ms,
                &gen[..6]
            );
        }
    }
}
