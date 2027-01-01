//! Gemma 3 text decoder (`arch = "gemma3_text"`) supporting both `q4_0` split and `q8` packs.
//!
//! Implements the full causal transformer graph with zero-allocation decode scratch buffers,
//! shared per-layer activation quantization, 4-row tiled `simd128` / `relaxed-simd` kernels for
//! both `q4_0` and `q8` projections + tied `lm_head`, and optional partial-vocab row scoring:
//! - Embedding lookup scaled by `sqrt(hidden_size)`
//! - Gemma-style RMSNorm: `x * inv_rms * (1.0 + weight)`
//! - Q/K RMSNorm + dual RoPE (`rope_local_base_freq` for sliding layers, `rope_theta` for full)
//! - Grouped-query causal attention with sliding window (`sliding_window`) and KV cache
//! - `gelu_pytorch_tanh` gated MLP (`down(gelu(gate(x)) * up(x))`)
//! - Final RMSNorm + tied `lm_head` (`model.embed_tokens.weight`)
//! - `Model::decide`, `Gemma3Engine::generate`, and `Gemma3Engine::score_tokens`

use crate::content::{Modality, Request};
use crate::json::Value;
use crate::pack::{self, DType, TensorInfo};
use crate::runtime::Model;
use crate::store::{AlignedBuf, Store};
use crate::tokenizer::Tokenizer;
use std::any::Any;

#[derive(Clone, Debug)]
pub struct Gemma3Config {
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub head_dim: usize,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    pub rope_local_base_freq: f32,
    pub sliding_window: usize,
    pub query_pre_attn_scalar: f32,
    pub bos_token_id: u32,
    pub eos_token_id: u32,
    pub is_sliding: Vec<bool>,
}

impl Gemma3Config {
    pub fn from_json(v: &Value) -> Result<Self, String> {
        let req_usize = |k: &str| {
            v.get(k)
                .and_then(Value::as_usize)
                .ok_or_else(|| format!("gemma3 config: missing {k}"))
        };
        let num_hidden_layers = req_usize("num_hidden_layers")?;
        let head_dim = v.get("head_dim").and_then(Value::as_usize).unwrap_or(256);
        let is_sliding = match v.get("layer_types").and_then(Value::as_array) {
            Some(arr) => arr
                .iter()
                .map(|x| x.as_str() == Some("sliding_attention"))
                .collect(),
            None => (0..num_hidden_layers).map(|i| (i + 1) % 6 != 0).collect(),
        };
        Ok(Self {
            vocab_size: req_usize("vocab_size")?,
            hidden_size: req_usize("hidden_size")?,
            intermediate_size: req_usize("intermediate_size")?,
            num_hidden_layers,
            num_attention_heads: req_usize("num_attention_heads")?,
            num_key_value_heads: req_usize("num_key_value_heads")?,
            head_dim,
            rms_norm_eps: v.get("rms_norm_eps").and_then(Value::as_f64).unwrap_or(1e-6) as f32,
            rope_theta: v.get("rope_theta").and_then(Value::as_f64).unwrap_or(1_000_000.0) as f32,
            rope_local_base_freq: v
                .get("rope_local_base_freq")
                .and_then(Value::as_f64)
                .unwrap_or(10_000.0) as f32,
            sliding_window: v.get("sliding_window").and_then(Value::as_usize).unwrap_or(512),
            query_pre_attn_scalar: v
                .get("query_pre_attn_scalar")
                .and_then(Value::as_f64)
                .unwrap_or(head_dim as f64) as f32,
            bos_token_id: v.get("bos_token_id").and_then(Value::as_usize).unwrap_or(2) as u32,
            eos_token_id: v.get("eos_token_id").and_then(Value::as_usize).unwrap_or(106) as u32,
            is_sliding,
        })
    }
}

struct LayerInfos {
    input_ln: TensorInfo,
    q_proj: TensorInfo,
    k_proj: TensorInfo,
    v_proj: TensorInfo,
    o_proj: TensorInfo,
    q_norm: TensorInfo,
    k_norm: TensorInfo,
    post_attn_ln: TensorInfo,
    pre_ff_ln: TensorInfo,
    gate_proj: TensorInfo,
    up_proj: TensorInfo,
    down_proj: TensorInfo,
    post_ff_ln: TensorInfo,
}

struct Scratch {
    x: Vec<f32>,
    norm_buf: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    tmp_hd: Vec<f32>,
    scores: Vec<f32>,
    out: Vec<f32>,
    xq: Vec<i8>,
    xs: Vec<f32>,
    xb: Vec<f32>,
}

impl Scratch {
    fn new(cfg: &Gemma3Config) -> Self {
        let h = cfg.hidden_size;
        let inter = cfg.intermediate_size;
        let q_dim = cfg.num_attention_heads * cfg.head_dim;
        let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
        let max_in = h.max(inter).max(q_dim);
        let max_bpr = (max_in + 31) / 32;
        Self {
            x: vec![0.0; h],
            norm_buf: vec![0.0; h],
            q: vec![0.0; q_dim],
            k: vec![0.0; kv_dim],
            v: vec![0.0; kv_dim],
            attn_out: vec![0.0; q_dim],
            proj: vec![0.0; h],
            gate: vec![0.0; inter],
            up: vec![0.0; inter],
            tmp_hd: vec![0.0; cfg.head_dim],
            scores: Vec::with_capacity(cfg.sliding_window.max(64)),
            out: vec![0.0; h],
            xq: vec![0; max_bpr * 32],
            xs: vec![0.0; max_bpr],
            xb: vec![0.0; max_bpr],
        }
    }
}

pub struct Gemma3Engine {
    cfg: Gemma3Config,
    info: Value,
    tok: Tokenizer,
    store: Store,
    embed: TensorInfo,
    final_norm: TensorInfo,
    layers: Vec<LayerInfos>,
    inv_freq_local: Vec<f32>,
    inv_freq_global: Vec<f32>,
    k_cache: Vec<Vec<f32>>,
    v_cache: Vec<Vec<f32>>,
    pos: usize,
    scratch: Scratch,
    modalities: [Modality; 1],
}

#[inline]
fn gelu_pytorch_tanh(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608028654;
    let inner = SQRT_2_OVER_PI * (x + 0.044715 * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

#[inline]
fn rms_norm_gemma(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mut sq = 0.0f32;
    for &v in x {
        sq += v * v;
    }
    let inv = 1.0f32 / (sq / x.len() as f32 + eps).sqrt();
    for i in 0..x.len() {
        out[i] = x[i] * inv * (1.0 + w[i]);
    }
}

#[inline]
fn apply_rope(v: &mut [f32], head_dim: usize, pos: usize, inv_freq: &[f32]) {
    let half = head_dim / 2;
    for i in 0..half {
        let ang = pos as f32 * inv_freq[i];
        let (s, c) = ang.sin_cos();
        let x0 = v[i];
        let x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

#[inline]
fn dot_f32_slice(a: &[f32], b: &[f32]) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = a.len();
        let mut acc = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let va = v128_load(a.as_ptr().add(i) as *const v128);
            let vb = v128_load(b.as_ptr().add(i) as *const v128);
            #[cfg(target_feature = "relaxed-simd")]
            {
                acc = f32x4_relaxed_madd(va, vb, acc);
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                acc = f32x4_add(acc, f32x4_mul(va, vb));
            }
            i += 4;
        }
        let shuf = i32x4_shuffle::<2, 3, 0, 1>(acc, acc);
        let s2 = f32x4_add(acc, shuf);
        let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(s2, s2);
        let mut sum = f32x4_extract_lane::<0>(f32x4_add(s2, shuf2));
        while i < n {
            sum += a[i] * b[i];
            i += 1;
        }
        sum
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum = 0.0f32;
        for i in 0..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
}

#[inline]
fn axpy_f32_slice(dst: &mut [f32], p: f32, src: &[f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = dst.len();
        let vp = f32x4_splat(p);
        let mut i = 0usize;
        while i + 4 <= n {
            let vd = v128_load(dst.as_ptr().add(i) as *const v128);
            let vs = v128_load(src.as_ptr().add(i) as *const v128);
            #[cfg(target_feature = "relaxed-simd")]
            let res = f32x4_relaxed_madd(vp, vs, vd);
            #[cfg(not(target_feature = "relaxed-simd"))]
            let res = f32x4_add(vd, f32x4_mul(vp, vs));
            v128_store(dst.as_mut_ptr().add(i) as *mut v128, res);
            i += 4;
        }
        while i < n {
            dst[i] += p * src[i];
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..dst.len() {
            dst[i] += p * src[i];
        }
    }
}

#[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
fn dot_q4_0_row(data: &[u8], scales: &[f32], row: usize, cols: usize, x: &[f32]) -> f32 {
    let bpr = cols / 32;
    let rb = &data[row * bpr * 16..(row + 1) * bpr * 16];
    let rs = &scales[row * bpr..(row + 1) * bpr];
    let mut acc = 0.0f32;
    for b in 0..bpr {
        let s = rs[b];
        let block = &rb[b * 16..(b + 1) * 16];
        let xb = &x[b * 32..(b + 1) * 32];
        let mut bacc = 0.0f32;
        for j in 0..16 {
            let byte = block[j];
            let lo = (byte & 0x0f) as f32 - 8.0;
            let hi = ((byte >> 4) & 0x0f) as f32 - 8.0;
            bacc += lo * xb[j] + hi * xb[j + 16];
        }
        acc += bacc * s;
    }
    acc
}

fn dot_q8_row(store: &Store, t: &TensorInfo, row: usize, x: &[f32]) -> f32 {
    let cols = t.cols();
    let bpr = cols / t.block;
    let mat = store.mat(t);
    match mat {
        crate::kernels::Mat::Q8 { q, scales, block, .. } => {
            let rq = &q[row * cols..(row + 1) * cols];
            let rs = &scales[row * bpr..(row + 1) * bpr];
            let mut acc = 0.0f32;
            for b in 0..bpr {
                let s = rs[b];
                let off = b * block;
                let mut bacc = 0.0f32;
                for j in 0..block {
                    bacc += (rq[off + j] as f32) * x[off + j];
                }
                acc += bacc * s;
            }
            acc
        }
        _ => 0.0,
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
mod q_simd {
    use core::arch::wasm32::*;

    #[inline(always)]
    unsafe fn hsum_f32x4(v: v128) -> f32 {
        let shuf = i32x4_shuffle::<2, 3, 0, 1>(v, v);
        let s2 = f32x4_add(v, shuf);
        let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(s2, s2);
        f32x4_extract_lane::<0>(f32x4_add(s2, shuf2))
    }

    pub fn quantize_x_q8_into(x: &[f32], xq: &mut [i8], xs: &mut [f32], xb: &mut [f32]) {
        let bpr = x.len() / 32;
        for b in 0..bpr {
            let src = &x[b * 32..(b + 1) * 32];
            let mut max_abs = 0.0f32;
            for &v in src {
                let a = v.abs();
                if a > max_abs {
                    max_abs = a;
                }
            }
            if max_abs < 1e-30 {
                xs[b] = 0.0;
                xb[b] = 0.0;
                xq[b * 32..(b + 1) * 32].fill(0);
                continue;
            }
            let scale = max_abs / 127.0;
            let inv = 127.0 / max_abs;
            xs[b] = scale;
            let mut sum_q = 0i32;
            let dst = &mut xq[b * 32..(b + 1) * 32];
            for j in 0..32 {
                let q = (src[j] * inv).round().clamp(-127.0, 127.0) as i8;
                dst[j] = q;
                sum_q += q as i32;
            }
            xb[b] = sum_q as f32;
        }
    }

    #[inline(always)]
    pub unsafe fn dot_row_q4(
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

    pub fn matvec_q4_0_preq(
        data: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        xq: &[i8],
        xs: &[f32],
        xb: &[f32],
        out: &mut [f32],
    ) {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        unsafe {
            let w_data = data.as_ptr();
            let w_scales = scales.as_ptr();
            let xq_p = xq.as_ptr();
            let xs_p = xs.as_ptr();
            let xb_p = xb.as_ptr();
            let out_p = out.as_mut_ptr();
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
                    let xv0 = v128_load(xq_p.add(b * 32) as *const v128);
                    let xv1 = v128_load(xq_p.add(b * 32 + 16) as *const v128);
                    #[cfg(not(target_feature = "relaxed-simd"))]
                    let (x0_lo, x0_hi, x1_lo, x1_hi) = (
                        i16x8_extend_low_i8x16(xv0),
                        i16x8_extend_high_i8x16(xv0),
                        i16x8_extend_low_i8x16(xv1),
                        i16x8_extend_high_i8x16(xv1),
                    );
                    let xsb = *xs_p.add(b);
                    let xbb = *xb_p.add(b);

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
                *out_p.add(r) = hsum_f32x4(a0) - 8.0 * m0;
                *out_p.add(r + 1) = hsum_f32x4(a1) - 8.0 * m1;
                *out_p.add(r + 2) = hsum_f32x4(a2) - 8.0 * m2;
                *out_p.add(r + 3) = hsum_f32x4(a3) - 8.0 * m3;
                r += 4;
            }
            while r < rows {
                *out_p.add(r) = dot_row_q4(w_data.add(r * stride_d), w_scales.add(r * bpr), xq_p, xs_p, xb_p, bpr);
                r += 1;
            }
        }
    }

    pub fn argmax_q4_0_preq(
        data: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        xq: &[i8],
        xs: &[f32],
        xb: &[f32],
    ) -> (u32, f32) {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        unsafe {
            let w_data = data.as_ptr();
            let w_scales = scales.as_ptr();
            let xq_p = xq.as_ptr();
            let xs_p = xs.as_ptr();
            let xb_p = xb.as_ptr();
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
                    let xv0 = v128_load(xq_p.add(b * 32) as *const v128);
                    let xv1 = v128_load(xq_p.add(b * 32 + 16) as *const v128);
                    #[cfg(not(target_feature = "relaxed-simd"))]
                    let (x0_lo, x0_hi, x1_lo, x1_hi) = (
                        i16x8_extend_low_i8x16(xv0),
                        i16x8_extend_high_i8x16(xv0),
                        i16x8_extend_low_i8x16(xv1),
                        i16x8_extend_high_i8x16(xv1),
                    );
                    let xsb = *xs_p.add(b);
                    let xbb = *xb_p.add(b);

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
                let vals = [
                    hsum_f32x4(a0) - 8.0 * m0,
                    hsum_f32x4(a1) - 8.0 * m1,
                    hsum_f32x4(a2) - 8.0 * m2,
                    hsum_f32x4(a3) - 8.0 * m3,
                ];
                for (i, &v) in vals.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_id = (r + i) as u32;
                    }
                }
                r += 4;
            }
            while r < rows {
                let v = dot_row_q4(w_data.add(r * stride_d), w_scales.add(r * bpr), xq_p, xs_p, xb_p, bpr);
                if v > best_v {
                    best_v = v;
                    best_id = r as u32;
                }
                r += 1;
            }
        }
        (best_id, best_v)
    }

    #[inline(always)]
    pub unsafe fn dot_row_q8(
        rq: *const i8,
        rs: *const f32,
        xq: *const i8,
        xs: *const f32,
        cols: usize,
        block: usize,
    ) -> f32 {
        let sub_per_block = block / 32;
        let bpr = cols / block;
        let mut acc = f32x4_splat(0.0);
        for b in 0..bpr {
            let ws = *rs.add(b);
            let base = b * block;
            for sb in 0..sub_per_block {
                let off = base + sb * 32;
                let xv0 = v128_load(xq.add(off) as *const v128);
                let xv1 = v128_load(xq.add(off + 16) as *const v128);
                let wv0 = v128_load(rq.add(off) as *const v128);
                let wv1 = v128_load(rq.add(off + 16) as *const v128);
                let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv0), i16x8_extend_low_i8x16(xv0));
                let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv0), i16x8_extend_high_i8x16(xv0));
                let d2 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv1), i16x8_extend_low_i8x16(xv1));
                let d3 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv1), i16x8_extend_high_i8x16(xv1));
                let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                let s = ws * *xs.add(off / 32);
                acc = f32x4_add(acc, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat(s)));
            }
        }
        hsum_f32x4(acc)
    }

    pub fn matvec_q8_preq(
        q: &[i8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block: usize,
        xq: &[i8],
        xs: &[f32],
        out: &mut [f32],
    ) {
        let bpr = cols / block;
        let sub_per_block = block / 32;
        unsafe {
            let qp = q.as_ptr();
            let sp = scales.as_ptr();
            let xq_p = xq.as_ptr();
            let xs_p = xs.as_ptr();
            let out_p = out.as_mut_ptr();

            let mut r = 0usize;
            while r + 4 <= rows {
                let rq0 = qp.add(r * cols);
                let rq1 = qp.add((r + 1) * cols);
                let rq2 = qp.add((r + 2) * cols);
                let rq3 = qp.add((r + 3) * cols);
                let rs0 = sp.add(r * bpr);
                let rs1 = sp.add((r + 1) * bpr);
                let rs2 = sp.add((r + 2) * bpr);
                let rs3 = sp.add((r + 3) * bpr);

                let mut a0 = f32x4_splat(0.0);
                let mut a1 = f32x4_splat(0.0);
                let mut a2 = f32x4_splat(0.0);
                let mut a3 = f32x4_splat(0.0);

                for b in 0..bpr {
                    let ws0 = *rs0.add(b);
                    let ws1 = *rs1.add(b);
                    let ws2 = *rs2.add(b);
                    let ws3 = *rs3.add(b);
                    let base = b * block;
                    for sb in 0..sub_per_block {
                        let off = base + sb * 32;
                        let xv0 = v128_load(xq_p.add(off) as *const v128);
                        let xv1 = v128_load(xq_p.add(off + 16) as *const v128);
                        let x0_lo = i16x8_extend_low_i8x16(xv0);
                        let x0_hi = i16x8_extend_high_i8x16(xv0);
                        let x1_lo = i16x8_extend_low_i8x16(xv1);
                        let x1_hi = i16x8_extend_high_i8x16(xv1);
                        let xsb = *xs_p.add(off / 32);

                        macro_rules! acc_q8 {
                            ($rq:expr, $ws:expr, $a:expr) => {{
                                let wv0 = v128_load($rq.add(off) as *const v128);
                                let wv1 = v128_load($rq.add(off + 16) as *const v128);
                                let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv0), x0_lo);
                                let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv0), x0_hi);
                                let d2 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv1), x1_lo);
                                let d3 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv1), x1_hi);
                                let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                                $a = f32x4_add($a, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat($ws * xsb)));
                            }};
                        }
                        acc_q8!(rq0, ws0, a0);
                        acc_q8!(rq1, ws1, a1);
                        acc_q8!(rq2, ws2, a2);
                        acc_q8!(rq3, ws3, a3);
                    }
                }
                *out_p.add(r) = hsum_f32x4(a0);
                *out_p.add(r + 1) = hsum_f32x4(a1);
                *out_p.add(r + 2) = hsum_f32x4(a2);
                *out_p.add(r + 3) = hsum_f32x4(a3);
                r += 4;
            }
            while r < rows {
                *out_p.add(r) = dot_row_q8(qp.add(r * cols), sp.add(r * bpr), xq_p, xs_p, cols, block);
                r += 1;
            }
        }
    }

    pub fn argmax_q8_preq(
        q: &[i8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block: usize,
        xq: &[i8],
        xs: &[f32],
    ) -> (u32, f32) {
        let bpr = cols / block;
        let sub_per_block = block / 32;
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        unsafe {
            let qp = q.as_ptr();
            let sp = scales.as_ptr();
            let xq_p = xq.as_ptr();
            let xs_p = xs.as_ptr();

            let mut r = 0usize;
            while r + 4 <= rows {
                let rq0 = qp.add(r * cols);
                let rq1 = qp.add((r + 1) * cols);
                let rq2 = qp.add((r + 2) * cols);
                let rq3 = qp.add((r + 3) * cols);
                let rs0 = sp.add(r * bpr);
                let rs1 = sp.add((r + 1) * bpr);
                let rs2 = sp.add((r + 2) * bpr);
                let rs3 = sp.add((r + 3) * bpr);

                let mut a0 = f32x4_splat(0.0);
                let mut a1 = f32x4_splat(0.0);
                let mut a2 = f32x4_splat(0.0);
                let mut a3 = f32x4_splat(0.0);

                for b in 0..bpr {
                    let ws0 = *rs0.add(b);
                    let ws1 = *rs1.add(b);
                    let ws2 = *rs2.add(b);
                    let ws3 = *rs3.add(b);
                    let base = b * block;
                    for sb in 0..sub_per_block {
                        let off = base + sb * 32;
                        let xv0 = v128_load(xq_p.add(off) as *const v128);
                        let xv1 = v128_load(xq_p.add(off + 16) as *const v128);
                        let x0_lo = i16x8_extend_low_i8x16(xv0);
                        let x0_hi = i16x8_extend_high_i8x16(xv0);
                        let x1_lo = i16x8_extend_low_i8x16(xv1);
                        let x1_hi = i16x8_extend_high_i8x16(xv1);
                        let xsb = *xs_p.add(off / 32);

                        macro_rules! acc_q8 {
                            ($rq:expr, $ws:expr, $a:expr) => {{
                                let wv0 = v128_load($rq.add(off) as *const v128);
                                let wv1 = v128_load($rq.add(off + 16) as *const v128);
                                let d0 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv0), x0_lo);
                                let d1 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv0), x0_hi);
                                let d2 = i32x4_dot_i16x8(i16x8_extend_low_i8x16(wv1), x1_lo);
                                let d3 = i32x4_dot_i16x8(i16x8_extend_high_i8x16(wv1), x1_hi);
                                let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                                $a = f32x4_add($a, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat($ws * xsb)));
                            }};
                        }
                        acc_q8!(rq0, ws0, a0);
                        acc_q8!(rq1, ws1, a1);
                        acc_q8!(rq2, ws2, a2);
                        acc_q8!(rq3, ws3, a3);
                    }
                }
                let vals = [hsum_f32x4(a0), hsum_f32x4(a1), hsum_f32x4(a2), hsum_f32x4(a3)];
                for (i, &v) in vals.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_id = (r + i) as u32;
                    }
                }
                r += 4;
            }
            while r < rows {
                let v = dot_row_q8(qp.add(r * cols), sp.add(r * bpr), xq_p, xs_p, cols, block);
                if v > best_v {
                    best_v = v;
                    best_id = r as u32;
                }
                r += 1;
            }
        }
        (best_id, best_v)
    }
}

fn matvec_preq(
    store: &Store,
    t: &TensorInfo,
    x: &[f32],
    xq: &[i8],
    xs: &[f32],
    xb: &[f32],
    out: &mut [f32],
) {
    let rows = t.rows();
    let cols = t.cols();
    match t.dtype {
        DType::Q4_0 => {
            let (data, scales, _, _, _) = store.q4_0_view(t);
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let _ = x;
                q_simd::matvec_q4_0_preq(data, scales, rows, cols, xq, xs, xb, out);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let _ = (xq, xs, xb);
                for r in 0..rows {
                    out[r] = dot_q4_0_row(data, scales, r, cols, x);
                }
            }
        }
        DType::Q8 => {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if t.block % 32 == 0 {
                if let crate::kernels::Mat::Q8 { q, scales, block, .. } = store.mat(t) {
                    let _ = (x, xb);
                    q_simd::matvec_q8_preq(q, scales, rows, cols, block, xq, xs, out);
                    return;
                }
            }
            let _ = (xq, xs, xb);
            for r in 0..rows {
                out[r] = dot_q8_row(store, t, r, x);
            }
        }
        DType::F32 => {
            let _ = (xq, xs, xb);
            let w = store.f32s(t);
            for r in 0..rows {
                out[r] = dot_f32_slice(&w[r * cols..(r + 1) * cols], x);
            }
        }
        DType::Bf16 => {
            let _ = (xq, xs, xb);
            let mut row_buf = vec![0.0f32; cols];
            for r in 0..rows {
                store.row(t, r, &mut row_buf);
                out[r] = dot_f32_slice(&row_buf, x);
            }
        }
    }
}

#[inline]
fn prepare_x(x: &[f32], xq: &mut [i8], xs: &mut [f32], xb: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        q_simd::quantize_x_q8_into(x, xq, xs, xb);
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let _ = (x, xq, xs, xb);
    }
}

fn embed_lookup(store: &Store, t: &TensorInfo, token_id: usize, scale: f32, out: &mut [f32]) {
    let cols = t.cols();
    match t.dtype {
        DType::Q4_0 => {
            let (data, scales, _, _, _) = store.q4_0_view(t);
            let bpr = cols / 32;
            let rb = &data[token_id * bpr * 16..(token_id + 1) * bpr * 16];
            let rs = &scales[token_id * bpr..(token_id + 1) * bpr];
            for b in 0..bpr {
                let s = rs[b] * scale;
                let block = &rb[b * 16..(b + 1) * 16];
                let ob = &mut out[b * 32..(b + 1) * 32];
                for j in 0..16 {
                    let byte = block[j];
                    ob[j] = ((byte & 0x0f) as f32 - 8.0) * s;
                    ob[j + 16] = (((byte >> 4) & 0x0f) as f32 - 8.0) * s;
                }
            }
        }
        _ => {
            store.row(t, token_id, out);
            for v in out.iter_mut() {
                *v *= scale;
            }
        }
    }
}

impl Gemma3Engine {
    pub fn load(buf: AlignedBuf) -> Result<Self, String> {
        let header = pack::parse_header(buf.as_slice())?;
        let cfg = Gemma3Config::from_json(header.config())?;
        let info = header.json.get("model").cloned().unwrap_or(Value::Null);
        let tok_bytes = &buf.as_slice()[header.tokenizer_offset..header.tokenizer_offset + header.tokenizer_size];
        let tok = if tok_bytes.starts_with(b"{") {
            let json = std::str::from_utf8(tok_bytes).map_err(|e| e.to_string())?;
            Tokenizer::from_hf_json(json)?
        } else {
            Tokenizer::from_bytes(tok_bytes)?
        };
        let store = Store::new(buf, header.tensors)?;

        let get = |name: &str| store.info(name).cloned();
        let embed = get("model.embed_tokens.weight")?;
        let final_norm = get("model.norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            layers.push(LayerInfos {
                input_ln: get(&format!("model.layers.{i}.input_layernorm.weight"))?,
                q_proj: get(&format!("model.layers.{i}.self_attn.q_proj.weight"))?,
                k_proj: get(&format!("model.layers.{i}.self_attn.k_proj.weight"))?,
                v_proj: get(&format!("model.layers.{i}.self_attn.v_proj.weight"))?,
                o_proj: get(&format!("model.layers.{i}.self_attn.o_proj.weight"))?,
                q_norm: get(&format!("model.layers.{i}.self_attn.q_norm.weight"))?,
                k_norm: get(&format!("model.layers.{i}.self_attn.k_norm.weight"))?,
                post_attn_ln: get(&format!("model.layers.{i}.post_attention_layernorm.weight"))?,
                pre_ff_ln: get(&format!("model.layers.{i}.pre_feedforward_layernorm.weight"))?,
                gate_proj: get(&format!("model.layers.{i}.mlp.gate_proj.weight"))?,
                up_proj: get(&format!("model.layers.{i}.mlp.up_proj.weight"))?,
                down_proj: get(&format!("model.layers.{i}.mlp.down_proj.weight"))?,
                post_ff_ln: get(&format!("model.layers.{i}.post_feedforward_layernorm.weight"))?,
            });
        }

        let half = cfg.head_dim / 2;
        let inv_freq_local = (0..half)
            .map(|i| 1.0f32 / cfg.rope_local_base_freq.powf((2 * i) as f32 / cfg.head_dim as f32))
            .collect();
        let inv_freq_global = (0..half)
            .map(|i| 1.0f32 / cfg.rope_theta.powf((2 * i) as f32 / cfg.head_dim as f32))
            .collect();

        let k_cache = vec![Vec::new(); cfg.num_hidden_layers];
        let v_cache = vec![Vec::new(); cfg.num_hidden_layers];
        let scratch = Scratch::new(&cfg);

        Ok(Self {
            cfg,
            info,
            tok,
            store,
            embed,
            final_norm,
            layers,
            inv_freq_local,
            inv_freq_global,
            k_cache,
            v_cache,
            pos: 0,
            scratch,
            modalities: [Modality::Text],
        })
    }

    pub fn reset_cache(&mut self) {
        for c in &mut self.k_cache {
            c.clear();
        }
        for c in &mut self.v_cache {
            c.clear();
        }
        self.pos = 0;
    }

    pub fn step_hidden_ref(&mut self, token_id: u32) -> &[f32] {
        let h = self.cfg.hidden_size;
        let inter = self.cfg.intermediate_size;
        let n_qh = self.cfg.num_attention_heads;
        let n_kh = self.cfg.num_key_value_heads;
        let hd = self.cfg.head_dim;
        let q_dim = n_qh * hd;
        let kv_dim = n_kh * hd;
        let gqa = n_qh / n_kh;
        let attn_scale = 1.0f32 / self.cfg.query_pre_attn_scalar.sqrt();
        let eps = self.cfg.rms_norm_eps;
        let pos = self.pos;

        let sc = &mut self.scratch;
        embed_lookup(&self.store, &self.embed, token_id as usize, (h as f32).sqrt(), &mut sc.x);

        let bpr_h = h / 32;
        let bpr_q = q_dim / 32;
        let bpr_inter = inter / 32;

        for l in 0..self.cfg.num_hidden_layers {
            let lw = &self.layers[l];
            rms_norm_gemma(&sc.x, self.store.f32s(&lw.input_ln), eps, &mut sc.norm_buf);
            prepare_x(&sc.norm_buf, &mut sc.xq[..h], &mut sc.xs[..bpr_h], &mut sc.xb[..bpr_h]);
            matvec_preq(&self.store, &lw.q_proj, &sc.norm_buf, &sc.xq[..h], &sc.xs[..bpr_h], &sc.xb[..bpr_h], &mut sc.q);
            matvec_preq(&self.store, &lw.k_proj, &sc.norm_buf, &sc.xq[..h], &sc.xs[..bpr_h], &sc.xb[..bpr_h], &mut sc.k);
            matvec_preq(&self.store, &lw.v_proj, &sc.norm_buf, &sc.xq[..h], &sc.xs[..bpr_h], &sc.xb[..bpr_h], &mut sc.v);

            let qn = self.store.f32s(&lw.q_norm);
            let kn = self.store.f32s(&lw.k_norm);
            let freqs = if self.cfg.is_sliding[l] {
                &self.inv_freq_local
            } else {
                &self.inv_freq_global
            };

            for qh in 0..n_qh {
                let s = &mut sc.q[qh * hd..(qh + 1) * hd];
                rms_norm_gemma(s, qn, eps, &mut sc.tmp_hd);
                s.copy_from_slice(&sc.tmp_hd);
                apply_rope(s, hd, pos, freqs);
            }
            for kh in 0..n_kh {
                let s = &mut sc.k[kh * hd..(kh + 1) * hd];
                rms_norm_gemma(s, kn, eps, &mut sc.tmp_hd);
                s.copy_from_slice(&sc.tmp_hd);
                apply_rope(s, hd, pos, freqs);
            }

            self.k_cache[l].extend_from_slice(&sc.k);
            self.v_cache[l].extend_from_slice(&sc.v);
            let total_t = self.k_cache[l].len() / kv_dim;
            let start_t = if self.cfg.is_sliding[l] && total_t > self.cfg.sliding_window {
                total_t - self.cfg.sliding_window
            } else {
                0
            };

            sc.attn_out.fill(0.0);
            for qh in 0..n_qh {
                let kh = qh / gqa;
                let qs = &sc.q[qh * hd..(qh + 1) * hd];
                sc.scores.clear();
                let mut max_s = f32::NEG_INFINITY;
                for t in start_t..total_t {
                    let ks = &self.k_cache[l][t * kv_dim + kh * hd..t * kv_dim + (kh + 1) * hd];
                    let score = dot_f32_slice(qs, ks) * attn_scale;
                    if score > max_s {
                        max_s = score;
                    }
                    sc.scores.push(score);
                }
                let mut sum_e = 0.0f32;
                for s in &mut sc.scores {
                    *s = (*s - max_s).exp();
                    sum_e += *s;
                }
                let inv_e = 1.0 / sum_e;
                let ao = &mut sc.attn_out[qh * hd..(qh + 1) * hd];
                for (idx, t) in (start_t..total_t).enumerate() {
                    let p = sc.scores[idx] * inv_e;
                    let vs = &self.v_cache[l][t * kv_dim + kh * hd..t * kv_dim + (kh + 1) * hd];
                    axpy_f32_slice(ao, p, vs);
                }
            }

            prepare_x(&sc.attn_out, &mut sc.xq[..q_dim], &mut sc.xs[..bpr_q], &mut sc.xb[..bpr_q]);
            matvec_preq(&self.store, &lw.o_proj, &sc.attn_out, &sc.xq[..q_dim], &sc.xs[..bpr_q], &sc.xb[..bpr_q], &mut sc.proj);
            rms_norm_gemma(&sc.proj, self.store.f32s(&lw.post_attn_ln), eps, &mut sc.norm_buf);
            for i in 0..h {
                sc.x[i] += sc.norm_buf[i];
            }

            rms_norm_gemma(&sc.x, self.store.f32s(&lw.pre_ff_ln), eps, &mut sc.norm_buf);
            prepare_x(&sc.norm_buf, &mut sc.xq[..h], &mut sc.xs[..bpr_h], &mut sc.xb[..bpr_h]);
            matvec_preq(&self.store, &lw.gate_proj, &sc.norm_buf, &sc.xq[..h], &sc.xs[..bpr_h], &sc.xb[..bpr_h], &mut sc.gate);
            matvec_preq(&self.store, &lw.up_proj, &sc.norm_buf, &sc.xq[..h], &sc.xs[..bpr_h], &sc.xb[..bpr_h], &mut sc.up);
            for i in 0..inter {
                sc.gate[i] = gelu_pytorch_tanh(sc.gate[i]) * sc.up[i];
            }
            prepare_x(&sc.gate, &mut sc.xq[..inter], &mut sc.xs[..bpr_inter], &mut sc.xb[..bpr_inter]);
            matvec_preq(&self.store, &lw.down_proj, &sc.gate, &sc.xq[..inter], &sc.xs[..bpr_inter], &sc.xb[..bpr_inter], &mut sc.proj);
            rms_norm_gemma(&sc.proj, self.store.f32s(&lw.post_ff_ln), eps, &mut sc.norm_buf);
            for i in 0..h {
                sc.x[i] += sc.norm_buf[i];
            }
        }

        self.pos += 1;
        rms_norm_gemma(&sc.x, self.store.f32s(&self.final_norm), eps, &mut sc.out);
        &sc.out
    }

    pub fn argmax_lm_head_scratch(&mut self) -> (u32, f32) {
        let cols = self.embed.cols();
        let bpr = cols / 32;
        let sc = &mut self.scratch;
        prepare_x(&sc.out, &mut sc.xq[..cols], &mut sc.xs[..bpr], &mut sc.xb[..bpr]);
        match self.embed.dtype {
            DType::Q4_0 => {
                let (data, scales, rows, _, _) = self.store.q4_0_view(&self.embed);
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                {
                    return q_simd::argmax_q4_0_preq(data, scales, rows, cols, &sc.xq[..cols], &sc.xs[..bpr], &sc.xb[..bpr]);
                }
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                {
                    let mut best_id = 0u32;
                    let mut best_v = f32::NEG_INFINITY;
                    for r in 0..rows {
                        let v = dot_q4_0_row(data, scales, r, cols, &sc.out);
                        if v > best_v {
                            best_v = v;
                            best_id = r as u32;
                        }
                    }
                    (best_id, best_v)
                }
            }
            DType::Q8 => {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if self.embed.block % 32 == 0 {
                    if let crate::kernels::Mat::Q8 { q, scales, block, .. } = self.store.mat(&self.embed) {
                        return q_simd::argmax_q8_preq(
                            q,
                            scales,
                            self.embed.rows(),
                            cols,
                            block,
                            &sc.xq[..cols],
                            &sc.xs[..bpr],
                        );
                    }
                }
                let mut best_id = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                for r in 0..self.embed.rows() {
                    let v = dot_q8_row(&self.store, &self.embed, r, &sc.out);
                    if v > best_v {
                        best_v = v;
                        best_id = r as u32;
                    }
                }
                (best_id, best_v)
            }
            _ => {
                let mut best_id = 0u32;
                let mut best_v = f32::NEG_INFINITY;
                let mut row_buf = vec![0.0f32; cols];
                for r in 0..self.embed.rows() {
                    self.store.row(&self.embed, r, &mut row_buf);
                    let v = dot_f32_slice(&row_buf, &sc.out);
                    if v > best_v {
                        best_v = v;
                        best_id = r as u32;
                    }
                }
                (best_id, best_v)
            }
        }
    }

    /// Scores only the requested token IDs against the tied `lm_head` (microseconds vs full vocab scan).
    pub fn score_token_ids(&mut self, token_ids: &[u32]) -> Vec<f32> {
        let cols = self.embed.cols();
        let bpr = cols / 32;
        let sc = &mut self.scratch;
        prepare_x(&sc.out, &mut sc.xq[..cols], &mut sc.xs[..bpr], &mut sc.xb[..bpr]);
        let mut scores = Vec::with_capacity(token_ids.len());
        let rows = self.embed.rows();
        match self.embed.dtype {
            DType::Q4_0 => {
                let (data, scales, _, _, _) = self.store.q4_0_view(&self.embed);
                let stride_d = bpr * 16;
                for &id in token_ids {
                    let r = id as usize;
                    if r >= rows {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                    unsafe {
                        scores.push(q_simd::dot_row_q4(
                            data.as_ptr().add(r * stride_d),
                            scales.as_ptr().add(r * bpr),
                            sc.xq.as_ptr(),
                            sc.xs.as_ptr(),
                            sc.xb.as_ptr(),
                            bpr,
                        ));
                    }
                    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
                    {
                        let _ = stride_d;
                        scores.push(dot_q4_0_row(data, scales, r, cols, &sc.out));
                    }
                }
            }
            DType::Q8 => {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
                if self.embed.block % 32 == 0 {
                    if let crate::kernels::Mat::Q8 { q, scales, block, .. } = self.store.mat(&self.embed) {
                        let wbpr = cols / block;
                        for &id in token_ids {
                            let r = id as usize;
                            if r >= rows {
                                scores.push(f32::NEG_INFINITY);
                                continue;
                            }
                            unsafe {
                                scores.push(q_simd::dot_row_q8(
                                    q.as_ptr().add(r * cols),
                                    scales.as_ptr().add(r * wbpr),
                                    sc.xq.as_ptr(),
                                    sc.xs.as_ptr(),
                                    cols,
                                    block,
                                ));
                            }
                        }
                        return scores;
                    }
                }
                for &id in token_ids {
                    let r = id as usize;
                    scores.push(if r >= rows { f32::NEG_INFINITY } else { dot_q8_row(&self.store, &self.embed, r, &sc.out) });
                }
            }
            _ => {
                let mut row_buf = vec![0.0f32; cols];
                for &id in token_ids {
                    let r = id as usize;
                    if r >= rows {
                        scores.push(f32::NEG_INFINITY);
                        continue;
                    }
                    self.store.row(&self.embed, r, &mut row_buf);
                    scores.push(dot_f32_slice(&row_buf, &sc.out));
                }
            }
        }
        scores
    }

    pub fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<(String, usize, usize), String> {
        self.reset_cache();
        let mut ids = vec![self.cfg.bos_token_id];
        ids.extend(self.tok.encode(prompt));
        let prompt_len = ids.len();
        for &id in &ids {
            let _ = self.step_hidden_ref(id);
        }
        let mut gen_ids = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let (next_id, _) = self.argmax_lm_head_scratch();
            if next_id == self.cfg.eos_token_id {
                break;
            }
            gen_ids.push(next_id);
            let _ = self.step_hidden_ref(next_id);
        }
        let text = self.tok.decode(&gen_ids)?;
        Ok((text, prompt_len, gen_ids.len()))
    }
}

impl Model for Gemma3Engine {
    fn arch(&self) -> &'static str {
        "gemma3_text"
    }
    fn info(&self) -> &Value {
        &self.info
    }
    fn modalities(&self) -> &[Modality] {
        &self.modalities
    }
    fn tokenizer(&self) -> &Tokenizer {
        &self.tok
    }
    fn decide(&mut self, requests: &[Request]) -> Result<Vec<Value>, String> {
        let mut results = Vec::with_capacity(requests.len());
        for req in requests {
            let text = req.state.as_str().unwrap_or("");
            self.reset_cache();
            let mut ids = vec![self.cfg.bos_token_id];
            ids.extend(self.tok.encode(text));
            for &id in &ids {
                let _ = self.step_hidden_ref(id);
            }
            let (next_id, _) = self.argmax_lm_head_scratch();
            let next_ids = [next_id];
            let decoded = self.tok.decode(&next_ids)?;
            results.push(Value::Object(vec![
                ("text".into(), Value::Str(decoded)),
                (
                    "usage".into(),
                    Value::Object(vec![("total_tokens".into(), Value::Float(ids.len() as f64))]),
                ),
            ]));
        }
        Ok(results)
    }
    fn as_any(&mut self) -> &mut dyn Any {
        self
    }
}
