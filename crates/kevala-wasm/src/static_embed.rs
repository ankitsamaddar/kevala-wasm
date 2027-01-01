//! Stage 1 static-embedding and retrieval kernels for WebAssembly:
//! - `kevala_embed_q8_mean_l2`: `model2vec` block-32 symmetric `q8` lookup + mean-pool + L2 norm
//!   (`potion-base-8m-q8.kevala`, 29,528 × 256).
//! - `kevala_embed_i8_mean_l2`: lossless `int8` lookup + exact `i32` accumulation + L2 norm
//!   (`blink-multilingual-64m-int8.kevala`, 250,000 × 256).
//! - `kevala_batch_cosine_f32`: 4-row unrolled deferred-hsum cosine/dot scorer over `N × dim` f32.
//! - `kevala_batch_dot_i8`: 4-row unrolled `i8` dot scorer using `i32x4_dot_i16x8` for compact
//!   quantized retrieval indices (`4×` smaller than `f32`).
//! - `kevala_top_k_f32`: zero-allocation partial top-K selection inside linear memory.
//! - `kevala_norm_quantize_i8`: fused RMSNorm + block-32 symmetric `int8` activation quantization
//!   with block-sum (`xb`) for direct hand-off to `kevala_q4_matvec`.

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod imp {
    use core::arch::wasm32::*;

    #[inline(always)]
    unsafe fn hsum_f32x4(v: v128) -> f32 {
        let shuf = i32x4_shuffle::<2, 3, 0, 1>(v, v);
        let s2 = f32x4_add(v, shuf);
        let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(s2, s2);
        f32x4_extract_lane::<0>(f32x4_add(s2, shuf2))
    }

    #[inline(always)]
    unsafe fn hsum_i32x4(v: v128) -> i32 {
        let shuf = i32x4_shuffle::<2, 3, 0, 1>(v, v);
        let s2 = i32x4_add(v, shuf);
        let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(s2, s2);
        i32x4_extract_lane::<0>(i32x4_add(s2, shuf2))
    }

    #[inline(always)]
    unsafe fn l2_normalize_inplace(out: *mut f32, dim: usize) {
        let mut sq = f32x4_splat(0.0);
        let mut d = 0usize;
        while d + 4 <= dim {
            let v = v128_load(out.add(d) as *const v128);
            #[cfg(target_feature = "relaxed-simd")]
            {
                sq = f32x4_relaxed_madd(v, v, sq);
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                sq = f32x4_add(sq, f32x4_mul(v, v));
            }
            d += 4;
        }
        let mut norm_sq = hsum_f32x4(sq);
        while d < dim {
            let x = *out.add(d);
            norm_sq += x * x;
            d += 1;
        }
        if norm_sq > 1e-24 {
            let inv = 1.0f32 / norm_sq.sqrt();
            let vinv = f32x4_splat(inv);
            let mut d2 = 0usize;
            while d2 + 4 <= dim {
                let v = v128_load(out.add(d2) as *const v128);
                v128_store(out.add(d2) as *mut v128, f32x4_mul(v, vinv));
                d2 += 4;
            }
            while d2 < dim {
                *out.add(d2) *= inv;
                d2 += 1;
            }
        }
    }

    /// Block-32 symmetric `q8` static embedding lookup + mean-pool + L2 normalize.
    /// `dim` must be a multiple of 32. Returns the number of valid tokens pooled.
    #[no_mangle]
    pub unsafe extern "C" fn kevala_embed_q8_mean_l2(
        w_data: *const i8,
        w_scales: *const f32,
        vocab_size: usize,
        token_ids: *const u32,
        n_tokens: usize,
        out: *mut f32,
        dim: usize,
    ) -> u32 {
        let mut d = 0usize;
        while d + 4 <= dim {
            v128_store(out.add(d) as *mut v128, f32x4_splat(0.0));
            d += 4;
        }
        while d < dim {
            *out.add(d) = 0.0;
            d += 1;
        }

        let bpr = dim / 32;
        let mut used = 0u32;
        for t in 0..n_tokens {
            let id = *token_ids.add(t) as usize;
            if id >= vocab_size {
                continue;
            }
            let row_w = w_data.add(id * dim);
            let row_s = w_scales.add(id * bpr);
            for b in 0..bpr {
                let vs = f32x4_splat(*row_s.add(b));
                let base_d = b * 32;
                let w0 = v128_load(row_w.add(base_d) as *const v128);
                let w1 = v128_load(row_w.add(base_d + 16) as *const v128);

                let lo0 = i16x8_extend_low_i8x16(w0);
                let hi0 = i16x8_extend_high_i8x16(w0);
                let lo1 = i16x8_extend_low_i8x16(w1);
                let hi1 = i16x8_extend_high_i8x16(w1);

                macro_rules! acc4 {
                    ($i16_vec:expr, $half:ident, $off:expr) => {{
                        let fv = f32x4_convert_i32x4($half($i16_vec));
                        let p = out.add(base_d + $off) as *mut v128;
                        let cur = v128_load(p as *const v128);
                        #[cfg(target_feature = "relaxed-simd")]
                        let nxt = f32x4_relaxed_madd(fv, vs, cur);
                        #[cfg(not(target_feature = "relaxed-simd"))]
                        let nxt = f32x4_add(cur, f32x4_mul(fv, vs));
                        v128_store(p, nxt);
                    }};
                }
                acc4!(lo0, i32x4_extend_low_i16x8, 0);
                acc4!(lo0, i32x4_extend_high_i16x8, 4);
                acc4!(hi0, i32x4_extend_low_i16x8, 8);
                acc4!(hi0, i32x4_extend_high_i16x8, 12);
                acc4!(lo1, i32x4_extend_low_i16x8, 16);
                acc4!(lo1, i32x4_extend_high_i16x8, 20);
                acc4!(hi1, i32x4_extend_low_i16x8, 24);
                acc4!(hi1, i32x4_extend_high_i16x8, 28);
            }
            used += 1;
        }

        if used > 0 {
            l2_normalize_inplace(out, dim);
        }
        used
    }

    /// Lossless `int8` static embedding lookup + exact `i32` accumulation + L2 normalize.
    /// `dim` must be a multiple of 16. Global int8 scale and mean factor cancel under L2 norm.
    #[no_mangle]
    pub unsafe extern "C" fn kevala_embed_i8_mean_l2(
        w_data: *const i8,
        vocab_size: usize,
        token_ids: *const u32,
        n_tokens: usize,
        acc_i32: *mut i32,
        out: *mut f32,
        dim: usize,
    ) -> u32 {
        let mut d = 0usize;
        while d + 4 <= dim {
            v128_store(acc_i32.add(d) as *mut v128, i32x4_splat(0));
            d += 4;
        }

        let mut used = 0u32;
        for t in 0..n_tokens {
            let id = *token_ids.add(t) as usize;
            if id >= vocab_size {
                continue;
            }
            let row_w = w_data.add(id * dim);
            let mut c = 0usize;
            while c + 16 <= dim {
                let w = v128_load(row_w.add(c) as *const v128);
                let lo = i16x8_extend_low_i8x16(w);
                let hi = i16x8_extend_high_i8x16(w);

                let p0 = acc_i32.add(c) as *mut v128;
                v128_store(p0, i32x4_add(v128_load(p0), i32x4_extend_low_i16x8(lo)));
                let p1 = acc_i32.add(c + 4) as *mut v128;
                v128_store(p1, i32x4_add(v128_load(p1), i32x4_extend_high_i16x8(lo)));
                let p2 = acc_i32.add(c + 8) as *mut v128;
                v128_store(p2, i32x4_add(v128_load(p2), i32x4_extend_low_i16x8(hi)));
                let p3 = acc_i32.add(c + 12) as *mut v128;
                v128_store(p3, i32x4_add(v128_load(p3), i32x4_extend_high_i16x8(hi)));
                c += 16;
            }
            used += 1;
        }

        if used > 0 {
            let mut sq = f32x4_splat(0.0);
            let mut c = 0usize;
            while c + 4 <= dim {
                let fv = f32x4_convert_i32x4(v128_load(acc_i32.add(c) as *const v128));
                v128_store(out.add(c) as *mut v128, fv);
                #[cfg(target_feature = "relaxed-simd")]
                {
                    sq = f32x4_relaxed_madd(fv, fv, sq);
                }
                #[cfg(not(target_feature = "relaxed-simd"))]
                {
                    sq = f32x4_add(sq, f32x4_mul(fv, fv));
                }
                c += 4;
            }
            let norm_sq = hsum_f32x4(sq);
            if norm_sq > 1e-24 {
                let vinv = f32x4_splat(1.0f32 / norm_sq.sqrt());
                let mut c2 = 0usize;
                while c2 + 4 <= dim {
                    let v = v128_load(out.add(c2) as *const v128);
                    v128_store(out.add(c2) as *mut v128, f32x4_mul(v, vinv));
                    c2 += 4;
                }
            }
        } else {
            let mut c = 0usize;
            while c + 4 <= dim {
                v128_store(out.add(c) as *mut v128, f32x4_splat(0.0));
                c += 4;
            }
        }
        used
    }

    /// 4-row unrolled deferred-hsum dot product for pre-normalized `f32` corpora (`N × dim`).
    #[no_mangle]
    pub unsafe extern "C" fn kevala_batch_cosine_f32(
        corpus: *const f32,
        query: *const f32,
        out_scores: *mut f32,
        n_docs: usize,
        dim: usize,
    ) -> f32 {
        let mut r = 0usize;
        while r + 4 <= n_docs {
            let p0 = corpus.add(r * dim);
            let p1 = corpus.add((r + 1) * dim);
            let p2 = corpus.add((r + 2) * dim);
            let p3 = corpus.add((r + 3) * dim);
            let mut a0 = f32x4_splat(0.0);
            let mut a1 = f32x4_splat(0.0);
            let mut a2 = f32x4_splat(0.0);
            let mut a3 = f32x4_splat(0.0);
            let mut c = 0usize;
            while c + 4 <= dim {
                let qv = v128_load(query.add(c) as *const v128);
                let v0 = v128_load(p0.add(c) as *const v128);
                let v1 = v128_load(p1.add(c) as *const v128);
                let v2 = v128_load(p2.add(c) as *const v128);
                let v3 = v128_load(p3.add(c) as *const v128);
                #[cfg(target_feature = "relaxed-simd")]
                {
                    a0 = f32x4_relaxed_madd(v0, qv, a0);
                    a1 = f32x4_relaxed_madd(v1, qv, a1);
                    a2 = f32x4_relaxed_madd(v2, qv, a2);
                    a3 = f32x4_relaxed_madd(v3, qv, a3);
                }
                #[cfg(not(target_feature = "relaxed-simd"))]
                {
                    a0 = f32x4_add(a0, f32x4_mul(v0, qv));
                    a1 = f32x4_add(a1, f32x4_mul(v1, qv));
                    a2 = f32x4_add(a2, f32x4_mul(v2, qv));
                    a3 = f32x4_add(a3, f32x4_mul(v3, qv));
                }
                c += 4;
            }
            *out_scores.add(r) = hsum_f32x4(a0);
            *out_scores.add(r + 1) = hsum_f32x4(a1);
            *out_scores.add(r + 2) = hsum_f32x4(a2);
            *out_scores.add(r + 3) = hsum_f32x4(a3);
            r += 4;
        }
        while r < n_docs {
            let p = corpus.add(r * dim);
            let mut a = f32x4_splat(0.0);
            let mut c = 0usize;
            while c + 4 <= dim {
                let qv = v128_load(query.add(c) as *const v128);
                let v = v128_load(p.add(c) as *const v128);
                #[cfg(target_feature = "relaxed-simd")]
                {
                    a = f32x4_relaxed_madd(v, qv, a);
                }
                #[cfg(not(target_feature = "relaxed-simd"))]
                {
                    a = f32x4_add(a, f32x4_mul(v, qv));
                }
                c += 4;
            }
            *out_scores.add(r) = hsum_f32x4(a);
            r += 1;
        }
        if n_docs > 0 { *out_scores } else { 0.0 }
    }

    /// 4-row unrolled signed `i8` dot product for compact quantized retrieval indices (`N × dim`).
    #[no_mangle]
    pub unsafe extern "C" fn kevala_batch_dot_i8(
        corpus: *const i8,
        query: *const i8,
        out_scores: *mut i32,
        n_docs: usize,
        dim: usize,
    ) -> i32 {
        let mut r = 0usize;
        while r + 4 <= n_docs {
            let p0 = corpus.add(r * dim);
            let p1 = corpus.add((r + 1) * dim);
            let p2 = corpus.add((r + 2) * dim);
            let p3 = corpus.add((r + 3) * dim);
            let mut a0 = i32x4_splat(0);
            let mut a1 = i32x4_splat(0);
            let mut a2 = i32x4_splat(0);
            let mut a3 = i32x4_splat(0);
            let mut c = 0usize;
            while c + 16 <= dim {
                let qv = v128_load(query.add(c) as *const v128);
                let ql = i16x8_extend_low_i8x16(qv);
                let qh = i16x8_extend_high_i8x16(qv);
                macro_rules! dot_row {
                    ($p:expr, $a:expr) => {{
                        let v = v128_load($p.add(c) as *const v128);
                        let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(v), ql);
                        let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(v), qh);
                        $a = i32x4_add($a, i32x4_add(d0, d1));
                    }};
                }
                dot_row!(p0, a0);
                dot_row!(p1, a1);
                dot_row!(p2, a2);
                dot_row!(p3, a3);
                c += 16;
            }
            *out_scores.add(r) = hsum_i32x4(a0);
            *out_scores.add(r + 1) = hsum_i32x4(a1);
            *out_scores.add(r + 2) = hsum_i32x4(a2);
            *out_scores.add(r + 3) = hsum_i32x4(a3);
            r += 4;
        }
        while r < n_docs {
            let p = corpus.add(r * dim);
            let mut a = i32x4_splat(0);
            let mut c = 0usize;
            while c + 16 <= dim {
                let qv = v128_load(query.add(c) as *const v128);
                let v = v128_load(p.add(c) as *const v128);
                let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(v), i16x8_extend_low_i8x16(qv));
                let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(v), i16x8_extend_high_i8x16(qv));
                a = i32x4_add(a, i32x4_add(d0, d1));
                c += 16;
            }
            *out_scores.add(r) = hsum_i32x4(a);
            r += 1;
        }
        if n_docs > 0 { *out_scores } else { 0 }
    }

    /// Zero-allocation partial top-K selection over `scores[0..n_docs]`.
    #[no_mangle]
    pub unsafe extern "C" fn kevala_top_k_f32(
        scores: *const f32,
        n_docs: usize,
        k: usize,
        out_idx: *mut u32,
        out_val: *mut f32,
    ) -> usize {
        let m = if k < n_docs { k } else { n_docs };
        if m == 0 {
            return 0;
        }
        let mut count = 0usize;
        for i in 0..n_docs {
            let s = *scores.add(i);
            if count < m {
                let mut pos = count;
                while pos > 0 && *out_val.add(pos - 1) < s {
                    *out_val.add(pos) = *out_val.add(pos - 1);
                    *out_idx.add(pos) = *out_idx.add(pos - 1);
                    pos -= 1;
                }
                *out_val.add(pos) = s;
                *out_idx.add(pos) = i as u32;
                count += 1;
            } else if s > *out_val.add(m - 1) {
                let mut pos = m - 1;
                while pos > 0 && *out_val.add(pos - 1) < s {
                    *out_val.add(pos) = *out_val.add(pos - 1);
                    *out_idx.add(pos) = *out_idx.add(pos - 1);
                    pos -= 1;
                }
                *out_val.add(pos) = s;
                *out_idx.add(pos) = i as u32;
            }
        }
        count
    }

    /// Fused RMSNorm + block-32 symmetric `int8` activation quantization with block-sum `xb`
    /// for direct feeding into `kevala_q4_matvec`. `len` must be a multiple of 32.
    #[no_mangle]
    pub unsafe extern "C" fn kevala_norm_quantize_i8(
        x: *const f32,
        w_norm: *const f32,
        eps: f32,
        out_q: *mut i8,
        out_s: *mut f32,
        out_b: *mut f32,
        len: usize,
    ) {
        let mut sq = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= len {
            let v = v128_load(x.add(i) as *const v128);
            #[cfg(target_feature = "relaxed-simd")]
            {
                sq = f32x4_relaxed_madd(v, v, sq);
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                sq = f32x4_add(sq, f32x4_mul(v, v));
            }
            i += 4;
        }
        let inv_rms = 1.0f32 / (hsum_f32x4(sq) / (len as f32) + eps).sqrt();
        let vinv = f32x4_splat(inv_rms);
        let bpr = len / 32;

        for b in 0..bpr {
            let base = b * 32;
            let mut vals = [0.0f32; 32];
            let mut amax = 0.0f32;
            for j in 0..8 {
                let off = base + j * 4;
                let xv = v128_load(x.add(off) as *const v128);
                let wv = v128_load(w_norm.add(off) as *const v128);
                let y = f32x4_mul(f32x4_mul(xv, vinv), wv);
                v128_store(vals.as_mut_ptr().add(j * 4) as *mut v128, y);
            }
            for &v in &vals {
                let av = v.abs();
                if av > amax {
                    amax = av;
                }
            }
            let scale = if amax > 1e-12 { amax / 127.0 } else { 1.0 };
            let iscale = 1.0f32 / scale;
            let mut bsum = 0i32;
            for j in 0..32 {
                let mut q = (vals[j] * iscale).round() as i32;
                if q > 127 { q = 127; }
                if q < -127 { q = -127; }
                *out_q.add(base + j) = q as i8;
                bsum += q;
            }
            *out_s.add(b) = scale;
            *out_b.add(b) = bsum as f32;
        }
    }
}
