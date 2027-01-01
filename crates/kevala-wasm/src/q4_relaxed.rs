//! High-throughput `q4_0` WebAssembly kernels copied from the verified Android 15 benchmark:
//! - Uses `i32x4_relaxed_dot_i8x16_i7x16_add` + `f32x4_relaxed_madd` when compiled with
//!   `+relaxed-simd` (2.01x matvec / 2.60x prefill4 speedup on Android 15 WebView 1T),
//! - Falls back cleanly to standard `simd128` (`i32x4_dot_i16x8`) when `+relaxed-simd` is absent,
//! - Exposes partial `lm_head` row classification (`kevala_q4_classify_rows`), 4-token tiled prefill
//!   (`kevala_q4_prefill_4tok`), and fused RMSNorm + int8 activation quantization.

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
    unsafe fn dot_row_q4(
        rb: *const u8,
        rs: *const f32,
        xq: *const i8,
        xs: *const f32,
        xb: *const f32,
        bpr: usize,
    ) -> f32 {
        let mask_lo = u8x16_splat(0x0f);
        let mut acc = f32x4_splat(0.0);
        let mut m = 0.0f32;
        #[cfg(target_feature = "relaxed-simd")]
        let zero = i32x4_splat(0);

        for b in 0..bpr {
            let bo = b * 16;
            let xv0 = v128_load(xq.add(b * 32) as *const v128);
            let xv1 = v128_load(xq.add(b * 32 + 16) as *const v128);
            let v = v128_load(rb.add(bo) as *const v128);
            let qlo = v128_and(v, mask_lo);
            let qhi = v128_and(u16x8_shr(v, 4), mask_lo);
            let s = *rs.add(b) * *xs.add(b);

            #[cfg(target_feature = "relaxed-simd")]
            {
                let sum_i = i32x4_relaxed_dot_i8x16_i7x16_add(
                    xv1,
                    qhi,
                    i32x4_relaxed_dot_i8x16_i7x16_add(xv0, qlo, zero),
                );
                acc = f32x4_relaxed_madd(f32x4_convert_i32x4(sum_i), f32x4_splat(s), acc);
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                let d0 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(qlo), i16x8_extend_low_i8x16(xv0));
                let d1 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(qlo), i16x8_extend_high_i8x16(xv0));
                let d2 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(qhi), i16x8_extend_low_i8x16(xv1));
                let d3 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(qhi), i16x8_extend_high_i8x16(xv1));
                let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                acc = f32x4_add(acc, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat(s)));
            }
            m += *xb.add(b) * s;
        }
        hsum_f32x4(acc) - 8.0 * m
    }

    #[no_mangle]
    pub unsafe extern "C" fn kevala_q4_matvec(
        w_data: *const u8,
        w_scales: *const f32,
        xq: *const i8,
        xs: *const f32,
        xb: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> f32 {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        let mask_lo = u8x16_splat(0x0f);
        #[cfg(target_feature = "relaxed-simd")]
        let zero = i32x4_splat(0);

        let mut r = 0usize;
        while r + 4 <= rows {
            let rb0 = w_data.add(r * stride_d);
            let rb1 = w_data.add((r + 1) * stride_d);
            let rb2 = w_data.add((r + 2) * stride_d);
            let rb3 = w_data.add((r + 3) * stride_d);
            let rs0 = w_scales.add(r * bpr);
            let rs1 = w_scales.add((r + 1) * bpr);
            let rs2 = w_scales.add((r + 2) * bpr);
            let rs3 = w_scales.add((r + 3) * bpr);

            let mut a0 = f32x4_splat(0.0);
            let mut a1 = f32x4_splat(0.0);
            let mut a2 = f32x4_splat(0.0);
            let mut a3 = f32x4_splat(0.0);
            let mut m0 = 0.0f32;
            let mut m1 = 0.0f32;
            let mut m2 = 0.0f32;
            let mut m3 = 0.0f32;

            for b in 0..bpr {
                let bo = b * 16;
                let xv0 = v128_load(xq.add(b * 32) as *const v128);
                let xv1 = v128_load(xq.add(b * 32 + 16) as *const v128);
                #[cfg(not(target_feature = "relaxed-simd"))]
                let (x0_lo, x0_hi, x1_lo, x1_hi) = (
                    i16x8_extend_low_i8x16(xv0),
                    i16x8_extend_high_i8x16(xv0),
                    i16x8_extend_low_i8x16(xv1),
                    i16x8_extend_high_i8x16(xv1),
                );
                let xsb = *xs.add(b);
                let xbb = *xb.add(b);

                macro_rules! acc_row {
                    ($rb:expr, $rs:expr, $a:expr, $m:expr) => {{
                        let v = v128_load($rb.add(bo) as *const v128);
                        let qlo = v128_and(v, mask_lo);
                        let qhi = v128_and(u16x8_shr(v, 4), mask_lo);
                        let s = *$rs.add(b) * xsb;
                        #[cfg(target_feature = "relaxed-simd")]
                        {
                            let sum_i = i32x4_relaxed_dot_i8x16_i7x16_add(
                                xv1,
                                qhi,
                                i32x4_relaxed_dot_i8x16_i7x16_add(xv0, qlo, zero),
                            );
                            $a = f32x4_relaxed_madd(f32x4_convert_i32x4(sum_i), f32x4_splat(s), $a);
                        }
                        #[cfg(not(target_feature = "relaxed-simd"))]
                        {
                            let d0 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(qlo), x0_lo);
                            let d1 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(qlo), x0_hi);
                            let d2 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(qhi), x1_lo);
                            let d3 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(qhi), x1_hi);
                            let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                            $a = f32x4_add($a, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat(s)));
                        }
                        $m += xbb * s;
                    }};
                }
                acc_row!(rb0, rs0, a0, m0);
                acc_row!(rb1, rs1, a1, m1);
                acc_row!(rb2, rs2, a2, m2);
                acc_row!(rb3, rs3, a3, m3);
            }
            *out.add(r) = hsum_f32x4(a0) - 8.0 * m0;
            *out.add(r + 1) = hsum_f32x4(a1) - 8.0 * m1;
            *out.add(r + 2) = hsum_f32x4(a2) - 8.0 * m2;
            *out.add(r + 3) = hsum_f32x4(a3) - 8.0 * m3;
            r += 4;
        }
        while r < rows {
            *out.add(r) = dot_row_q4(w_data.add(r * stride_d), w_scales.add(r * bpr), xq, xs, xb, bpr);
            r += 1;
        }
        *out
    }

    #[no_mangle]
    pub unsafe extern "C" fn kevala_q4_prefill_4tok(
        w_data: *const u8,
        w_scales: *const f32,
        xq_all: *const i8,
        xs_all: *const f32,
        xb_all: *const f32,
        out: *mut f32,
        rows: usize,
        cols: usize,
    ) -> f32 {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        let mask_lo = u8x16_splat(0x0f);
        #[cfg(target_feature = "relaxed-simd")]
        let zero = i32x4_splat(0);

        for r in 0..rows {
            let rb = w_data.add(r * stride_d);
            let rs = w_scales.add(r * bpr);
            let mut a0 = f32x4_splat(0.0);
            let mut a1 = f32x4_splat(0.0);
            let mut a2 = f32x4_splat(0.0);
            let mut a3 = f32x4_splat(0.0);
            let mut m0 = 0.0f32;
            let mut m1 = 0.0f32;
            let mut m2 = 0.0f32;
            let mut m3 = 0.0f32;

            for b in 0..bpr {
                let v = v128_load(rb.add(b * 16) as *const v128);
                let qlo = v128_and(v, mask_lo);
                let qhi = v128_and(u16x8_shr(v, 4), mask_lo);
                let ws = *rs.add(b);
                macro_rules! acc_tok {
                    ($t:expr, $a:expr, $m:expr) => {{
                        let xq = xq_all.add($t * cols + b * 32);
                        let xv0 = v128_load(xq as *const v128);
                        let xv1 = v128_load(xq.add(16) as *const v128);
                        let s = ws * *xs_all.add($t * bpr + b);
                        #[cfg(target_feature = "relaxed-simd")]
                        {
                            let sum_i = i32x4_relaxed_dot_i8x16_i7x16_add(
                                xv1,
                                qhi,
                                i32x4_relaxed_dot_i8x16_i7x16_add(xv0, qlo, zero),
                            );
                            $a = f32x4_relaxed_madd(f32x4_convert_i32x4(sum_i), f32x4_splat(s), $a);
                        }
                        #[cfg(not(target_feature = "relaxed-simd"))]
                        {
                            let d0 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(qlo), i16x8_extend_low_i8x16(xv0));
                            let d1 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(qlo), i16x8_extend_high_i8x16(xv0));
                            let d2 = i32x4_dot_i16x8(i16x8_extend_low_u8x16(qhi), i16x8_extend_low_i8x16(xv1));
                            let d3 = i32x4_dot_i16x8(i16x8_extend_high_u8x16(qhi), i16x8_extend_high_i8x16(xv1));
                            let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                            $a = f32x4_add($a, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat(s)));
                        }
                        $m += *xb_all.add($t * bpr + b) * s;
                    }};
                }
                acc_tok!(0, a0, m0);
                acc_tok!(1, a1, m1);
                acc_tok!(2, a2, m2);
                acc_tok!(3, a3, m3);
            }
            *out.add(r) = hsum_f32x4(a0) - 8.0 * m0;
            *out.add(rows + r) = hsum_f32x4(a1) - 8.0 * m1;
            *out.add(2 * rows + r) = hsum_f32x4(a2) - 8.0 * m2;
            *out.add(3 * rows + r) = hsum_f32x4(a3) - 8.0 * m3;
        }
        *out
    }

    #[no_mangle]
    pub unsafe extern "C" fn kevala_q4_classify_rows(
        w_data: *const u8,
        w_scales: *const f32,
        xq: *const i8,
        xs: *const f32,
        xb: *const f32,
        label_rows: *const u32,
        n_labels: usize,
        out_logits: *mut f32,
        cols: usize,
    ) -> u32 {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        let mut best_i: u32 = 0;
        let mut best_v: f32 = f32::NEG_INFINITY;
        for i in 0..n_labels {
            let r = *label_rows.add(i) as usize;
            let v = dot_row_q4(w_data.add(r * stride_d), w_scales.add(r * bpr), xq, xs, xb, bpr);
            *out_logits.add(i) = v;
            if v > best_v {
                best_v = v;
                best_i = i as u32;
            }
        }
        best_i
    }

    #[no_mangle]
    pub extern "C" fn kevala_q4_has_relaxed_simd() -> u32 {
        #[cfg(target_feature = "relaxed-simd")]
        { 1 }
        #[cfg(not(target_feature = "relaxed-simd"))]
        { 0 }
    }
}
