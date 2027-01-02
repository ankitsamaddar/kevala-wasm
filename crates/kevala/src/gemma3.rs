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
    prefill: Option<Box<PrefillScratch>>,
    batch: Option<Box<BatchScratch>>,
}

struct PrefillScratch {
    x4: [Vec<f32>; 4],
    n4: [Vec<f32>; 4],
    q4: [Vec<f32>; 4],
    k4: [Vec<f32>; 4],
    v4: [Vec<f32>; 4],
    ao4: [Vec<f32>; 4],
    p4: [Vec<f32>; 4],
    g4: [Vec<f32>; 4],
    u4: [Vec<f32>; 4],
    xq4: [Vec<i8>; 4],
    xs4: [Vec<f32>; 4],
    xb4: [Vec<f32>; 4],
}

impl PrefillScratch {
    fn new(h: usize, inter: usize, q_dim: usize, kv_dim: usize, max_bpr: usize) -> Self {
        let mk_f = |n: usize| [vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]];
        Self {
            x4: mk_f(h),
            n4: mk_f(h),
            q4: mk_f(q_dim),
            k4: mk_f(kv_dim),
            v4: mk_f(kv_dim),
            ao4: mk_f(q_dim),
            p4: mk_f(h),
            g4: mk_f(inter),
            u4: mk_f(inter),
            xq4: [vec![0i8; max_bpr * 32], vec![0i8; max_bpr * 32], vec![0i8; max_bpr * 32], vec![0i8; max_bpr * 32]],
            xs4: mk_f(max_bpr),
            xb4: mk_f(max_bpr),
        }
    }
}


struct BatchScratch {
    cap_t: usize,
    x: Vec<f32>,
    nbuf: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    ao: Vec<f32>,
    pbuf: Vec<f32>,
    gbuf: Vec<f32>,
    ubuf: Vec<f32>,
    xq: Vec<i8>,
    xs: Vec<f32>,
    xb: Vec<f32>,
}

impl BatchScratch {
    fn new(cap_t: usize, h: usize, inter: usize, q_dim: usize, kv_dim: usize, max_in: usize, max_bpr: usize) -> Self {
        Self {
            cap_t,
            x: vec![0.0f32; cap_t * h],
            nbuf: vec![0.0f32; cap_t * h],
            q: vec![0.0f32; cap_t * q_dim],
            k: vec![0.0f32; cap_t * kv_dim],
            v: vec![0.0f32; cap_t * kv_dim],
            ao: vec![0.0f32; cap_t * q_dim],
            pbuf: vec![0.0f32; cap_t * h],
            gbuf: vec![0.0f32; cap_t * inter],
            ubuf: vec![0.0f32; cap_t * inter],
            xq: vec![0i8; cap_t * max_in],
            xs: vec![0.0f32; cap_t * max_bpr],
            xb: vec![0.0f32; cap_t * max_bpr],
        }
    }

    fn ensure(&mut self, cap_t: usize, h: usize, inter: usize, q_dim: usize, kv_dim: usize, max_in: usize, max_bpr: usize) {
        if cap_t <= self.cap_t {
            return;
        }
        *self = Self::new(cap_t, h, inter, q_dim, kv_dim, max_in, max_bpr);
    }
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
            prefill: None,
            batch: None,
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
    kv_q8: Vec<KvCacheQ8>,
    pos: usize,
    cached_ids: Vec<u32>,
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
    let n = x.len();
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let mut acc = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let vx = v128_load(x.as_ptr().add(i) as *const v128);
            #[cfg(target_feature = "relaxed-simd")]
            {
                acc = f32x4_relaxed_madd(vx, vx, acc);
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                acc = f32x4_add(acc, f32x4_mul(vx, vx));
            }
            i += 4;
        }
        let shuf = i32x4_shuffle::<2, 3, 0, 1>(acc, acc);
        let s2 = f32x4_add(acc, shuf);
        let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(s2, s2);
        let mut sq = f32x4_extract_lane::<0>(f32x4_add(s2, shuf2));
        while i < n {
            sq += x[i] * x[i];
            i += 1;
        }
        let inv = 1.0f32 / (sq / n as f32 + eps).sqrt();
        let vinv = f32x4_splat(inv);
        let vone = f32x4_splat(1.0);
        let mut j = 0usize;
        while j + 4 <= n {
            let vx = v128_load(x.as_ptr().add(j) as *const v128);
            let vw = v128_load(w.as_ptr().add(j) as *const v128);
            let res = f32x4_mul(f32x4_mul(vx, vinv), f32x4_add(vone, vw));
            v128_store(out.as_mut_ptr().add(j) as *mut v128, res);
            j += 4;
        }
        while j < n {
            out[j] = x[j] * inv * (1.0 + w[j]);
            j += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sq = 0.0f32;
        for &v in x {
            sq += v * v;
        }
        let inv = 1.0f32 / (sq / n as f32 + eps).sqrt();
        for i in 0..n {
            out[i] = x[i] * inv * (1.0 + w[i]);
        }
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
fn apply_rope_cached(v: &mut [f32], head_dim: usize, cos: &[f32], sin: &[f32]) {
    let half = head_dim / 2;
    for i in 0..half {
        let s = sin[i];
        let c = cos[i];
        let x0 = v[i];
        let x1 = v[i + half];
        v[i] = x0 * c - x1 * s;
        v[i + half] = x1 * c + x0 * s;
    }
}

/// Appends one K/V token vector and keeps sliding-window caches contiguous and
/// bounded (at most `2 * window` tokens, compacted once every `window` tokens)
/// so 32K context never retains expired local-layer entries.
#[inline]
fn push_kv(
    k_cache: &mut Vec<f32>,
    v_cache: &mut Vec<f32>,
    k: &[f32],
    v: &[f32],
    is_sliding: bool,
    window: usize,
    kv_dim: usize,
) {
    k_cache.extend_from_slice(k);
    v_cache.extend_from_slice(v);
    if is_sliding && window > 0 {
        let cap = window * kv_dim;
        if k_cache.len() >= cap * 2 {
            let excess = k_cache.len() - cap;
            k_cache.drain(0..excess);
            v_cache.drain(0..excess);
        }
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

#[inline]
fn scale_f32_slice(dst: &mut [f32], s: f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = dst.len();
        let vs = f32x4_splat(s);
        let mut i = 0usize;
        while i + 4 <= n {
            let vd = v128_load(dst.as_ptr().add(i) as *const v128);
            v128_store(dst.as_mut_ptr().add(i) as *mut v128, f32x4_mul(vd, vs));
            i += 4;
        }
        while i < n {
            dst[i] *= s;
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for v in dst.iter_mut() {
            *v *= s;
        }
    }
}

/// Block-tiled online-softmax causal attention (`TILE = 64`) for one query head over `[start_t..total_t)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn online_softmax_attn_f32(
    qs: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    start_t: usize,
    total_t: usize,
    kv_dim: usize,
    kh: usize,
    hd: usize,
    attn_scale: f32,
    out: &mut [f32],
) {
    if start_t >= total_t {
        out.fill(0.0);
        return;
    }
    const TILE: usize = 64;
    let mut tile_s = [0.0f32; TILE];
    let mut max_s = f32::NEG_INFINITY;
    let mut sum_e = 0.0f32;
    out.fill(0.0);

    let mut base = start_t;
    while base < total_t {
        let end = (base + TILE).min(total_t);
        let n = end - base;
        let mut tile_max = f32::NEG_INFINITY;
        for j in 0..n {
            let off = (base + j) * kv_dim + kh * hd;
            let s = dot_f32_slice(qs, &k_cache[off..off + hd]) * attn_scale;
            tile_s[j] = s;
            if s > tile_max {
                tile_max = s;
            }
        }
        if tile_max > max_s {
            let corr = if max_s == f32::NEG_INFINITY {
                0.0
            } else {
                (max_s - tile_max).exp()
            };
            max_s = tile_max;
            if corr != 0.0 {
                sum_e *= corr;
                scale_f32_slice(out, corr);
            }
        }
        for j in 0..n {
            let d = tile_s[j] - max_s;
            if d > -18.5 {
                let w = d.exp();
                sum_e += w;
                let off = (base + j) * kv_dim + kh * hd;
                axpy_f32_slice(out, w, &v_cache[off..off + hd]);
            }
        }
        base = end;
    }
    if sum_e > 0.0 {
        scale_f32_slice(out, 1.0 / sum_e);
    }
}

/// Fused 4-query-head dot product against one shared KV head vector `k`.
/// Loads each `v128` of `k` ONCE and accumulates 4 independent dot products in parallel
/// (4x fewer K loads and 4x ILP on Gemma 3 GQA-4 global attention).
#[inline]
fn dot_f32_gqa4(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k: &[f32]) -> (f32, f32, f32, f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = k.len();
        let mut a0 = f32x4_splat(0.0);
        let mut a1 = f32x4_splat(0.0);
        let mut a2 = f32x4_splat(0.0);
        let mut a3 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 4 <= n {
            let vk = v128_load(k.as_ptr().add(i) as *const v128);
            let vq0 = v128_load(q0.as_ptr().add(i) as *const v128);
            let vq1 = v128_load(q1.as_ptr().add(i) as *const v128);
            let vq2 = v128_load(q2.as_ptr().add(i) as *const v128);
            let vq3 = v128_load(q3.as_ptr().add(i) as *const v128);
            #[cfg(target_feature = "relaxed-simd")]
            {
                a0 = f32x4_relaxed_madd(vq0, vk, a0);
                a1 = f32x4_relaxed_madd(vq1, vk, a1);
                a2 = f32x4_relaxed_madd(vq2, vk, a2);
                a3 = f32x4_relaxed_madd(vq3, vk, a3);
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                a0 = f32x4_add(a0, f32x4_mul(vq0, vk));
                a1 = f32x4_add(a1, f32x4_mul(vq1, vk));
                a2 = f32x4_add(a2, f32x4_mul(vq2, vk));
                a3 = f32x4_add(a3, f32x4_mul(vq3, vk));
            }
            i += 4;
        }
        #[inline(always)]
        unsafe fn hsum(acc: v128) -> f32 {
            let s1 = f32x4_add(acc, i32x4_shuffle::<2, 3, 0, 1>(acc, acc));
            f32x4_extract_lane::<0>(f32x4_add(s1, i32x4_shuffle::<1, 0, 3, 2>(s1, s1)))
        }
        let (mut s0, mut s1, mut s2, mut s3) = (hsum(a0), hsum(a1), hsum(a2), hsum(a3));
        while i < n {
            let kv = k[i];
            s0 += q0[i] * kv;
            s1 += q1[i] * kv;
            s2 += q2[i] * kv;
            s3 += q3[i] * kv;
            i += 1;
        }
        (s0, s1, s2, s3)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let (mut s0, mut s1, mut s2, mut s3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);
        for i in 0..k.len() {
            let kv = k[i];
            s0 += q0[i] * kv;
            s1 += q1[i] * kv;
            s2 += q2[i] * kv;
            s3 += q3[i] * kv;
        }
        (s0, s1, s2, s3)
    }
}

/// Fused 4-query-head axpy against one shared V head vector `v`.
/// Loads each `v128` of `v` ONCE and updates all 4 output heads in parallel.
#[inline]
#[allow(clippy::too_many_arguments)]
fn axpy_f32_gqa4(
    ao0: &mut [f32],
    ao1: &mut [f32],
    ao2: &mut [f32],
    ao3: &mut [f32],
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    v: &[f32],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = v.len();
        let vw0 = f32x4_splat(w0);
        let vw1 = f32x4_splat(w1);
        let vw2 = f32x4_splat(w2);
        let vw3 = f32x4_splat(w3);
        let mut i = 0usize;
        while i + 4 <= n {
            let vv = v128_load(v.as_ptr().add(i) as *const v128);
            let d0 = v128_load(ao0.as_ptr().add(i) as *const v128);
            let d1 = v128_load(ao1.as_ptr().add(i) as *const v128);
            let d2 = v128_load(ao2.as_ptr().add(i) as *const v128);
            let d3 = v128_load(ao3.as_ptr().add(i) as *const v128);
            #[cfg(target_feature = "relaxed-simd")]
            {
                v128_store(ao0.as_mut_ptr().add(i) as *mut v128, f32x4_relaxed_madd(vw0, vv, d0));
                v128_store(ao1.as_mut_ptr().add(i) as *mut v128, f32x4_relaxed_madd(vw1, vv, d1));
                v128_store(ao2.as_mut_ptr().add(i) as *mut v128, f32x4_relaxed_madd(vw2, vv, d2));
                v128_store(ao3.as_mut_ptr().add(i) as *mut v128, f32x4_relaxed_madd(vw3, vv, d3));
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                v128_store(ao0.as_mut_ptr().add(i) as *mut v128, f32x4_add(d0, f32x4_mul(vw0, vv)));
                v128_store(ao1.as_mut_ptr().add(i) as *mut v128, f32x4_add(d1, f32x4_mul(vw1, vv)));
                v128_store(ao2.as_mut_ptr().add(i) as *mut v128, f32x4_add(d2, f32x4_mul(vw2, vv)));
                v128_store(ao3.as_mut_ptr().add(i) as *mut v128, f32x4_add(d3, f32x4_mul(vw3, vv)));
            }
            i += 4;
        }
        while i < n {
            let vv = v[i];
            ao0[i] += w0 * vv;
            ao1[i] += w1 * vv;
            ao2[i] += w2 * vv;
            ao3[i] += w3 * vv;
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..v.len() {
            let vv = v[i];
            ao0[i] += w0 * vv;
            ao1[i] += w1 * vv;
            ao2[i] += w2 * vv;
            ao3[i] += w3 * vv;
        }
    }
}

/// Fast branchless `exp(x)` for softmax differences `x <= 0.0` (clamped at `-18.5`).
/// Uses range reduction `x = k * ln(2) + r` with a degree-4 polynomial for `exp(r)`
/// (`< 5e-7` relative error, zero libm calls).
#[inline]
fn fast_exp_f32(x: f32) -> f32 {
    if x <= -18.5 {
        return 0.0;
    }
    const INV_LN2: f32 = 1.4426950408889634;
    const LN2_HI: f32 = 0.693145751953125;
    const LN2_LO: f32 = 1.428606765330187e-6;
    let k = (x * INV_LN2).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    let p = 1.0 + r * (1.0 + r * (0.5 + r * (0.16666667 + r * 0.041666668)));
    let ki = (k as i32) + 127;
    let pow2 = f32::from_bits((ki as u32) << 23);
    p * pow2
}

/// SIMD 4-lane fast `exp([d0, d1, d2, d3])` for GQA-4 softmax weights (`d <= 0.0`).
/// Returns `[0.0; 4]` lanes wherever `d <= -18.5` so negligible V loads can be skipped.
#[inline]
fn fast_exp_gqa4(d0: f32, d1: f32, d2: f32, d3: f32) -> (f32, f32, f32, f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let x = f32x4(d0, d1, d2, d3);
        let cutoff = f32x4_splat(-18.5);
        let mask = f32x4_gt(x, cutoff);
        let x_safe = v128_bitselect(x, f32x4_splat(0.0), mask);
        let inv_ln2 = f32x4_splat(1.4426950408889634);
        let ln2_hi = f32x4_splat(0.693145751953125);
        let ln2_lo = f32x4_splat(1.428606765330187e-6);
        let k = f32x4_nearest(f32x4_mul(x_safe, inv_ln2));
        let r = f32x4_sub(f32x4_sub(x_safe, f32x4_mul(k, ln2_hi)), f32x4_mul(k, ln2_lo));
        let c1 = f32x4_splat(1.0);
        let c2 = f32x4_splat(0.5);
        let c3 = f32x4_splat(0.16666667);
        let c4 = f32x4_splat(0.041666668);
        #[cfg(target_feature = "relaxed-simd")]
        let p = {
            let t = f32x4_relaxed_madd(r, c4, c3);
            let t = f32x4_relaxed_madd(r, t, c2);
            let t = f32x4_relaxed_madd(r, t, c1);
            f32x4_relaxed_madd(r, t, c1)
        };
        #[cfg(not(target_feature = "relaxed-simd"))]
        let p = {
            let t = f32x4_add(f32x4_mul(r, c4), c3);
            let t = f32x4_add(f32x4_mul(r, t), c2);
            let t = f32x4_add(f32x4_mul(r, t), c1);
            f32x4_add(f32x4_mul(r, t), c1)
        };
        let ki = i32x4_add(i32x4_trunc_sat_f32x4(k), i32x4_splat(127));
        let pow2 = i32x4_shl(ki, 23);
        let res = v128_and(f32x4_mul(p, pow2), mask);
        (
            f32x4_extract_lane::<0>(res),
            f32x4_extract_lane::<1>(res),
            f32x4_extract_lane::<2>(res),
            f32x4_extract_lane::<3>(res),
        )
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        (fast_exp_f32(d0), fast_exp_f32(d1), fast_exp_f32(d2), fast_exp_f32(d3))
    }
}

/// Per-head symmetric INT8 quantized KV cache (`i8[hd]` + `1 f32 scale` per head).
/// Cuts 32K global KV cache from `192.0 MiB` (`f32`) down to `48.8 MiB` (`3.94x` smaller)
/// and reduces attention memory bandwidth by `~4x`.
pub struct KvCacheQ8 {
    pub k_q: Vec<i8>,
    pub k_s: Vec<f32>,
    pub v_q: Vec<i8>,
    pub v_s: Vec<f32>,
    pub kv_dim: usize,
    pub n_kh: usize,
    pub hd: usize,
}

impl KvCacheQ8 {
    pub fn new(n_kh: usize, hd: usize) -> Self {
        Self {
            k_q: Vec::new(),
            k_s: Vec::new(),
            v_q: Vec::new(),
            v_s: Vec::new(),
            kv_dim: n_kh * hd,
            n_kh,
            hd,
        }
    }

    pub fn clear(&mut self) {
        self.k_q.clear();
        self.k_s.clear();
        self.v_q.clear();
        self.v_s.clear();
    }

    #[inline]
    pub fn len_tokens(&self) -> usize {
        self.k_s.len() / self.n_kh
    }

    #[inline]
    #[allow(dead_code)]
    pub fn byte_len(&self) -> usize {
        (self.k_q.len() + self.v_q.len()) + (self.k_s.len() + self.v_s.len()) * 4
    }

    #[inline]
    fn quantize_head(src: &[f32], dst_q: &mut Vec<i8>, dst_s: &mut Vec<f32>) {
        let mut amax = 0.0f32;
        for &v in src {
            let av = v.abs();
            if av > amax {
                amax = av;
            }
        }
        let scale = if amax > 0.0 { amax / 127.0 } else { 1.0 };
        let inv = if amax > 0.0 { 127.0 / amax } else { 0.0 };
        dst_s.push(scale);
        dst_q.reserve(src.len());
        for &v in src {
            dst_q.push((v * inv).round().clamp(-127.0, 127.0) as i8);
        }
    }

    #[inline]
    pub fn push_token(&mut self, k: &[f32], v: &[f32]) {
        for kh in 0..self.n_kh {
            Self::quantize_head(&k[kh * self.hd..(kh + 1) * self.hd], &mut self.k_q, &mut self.k_s);
            Self::quantize_head(&v[kh * self.hd..(kh + 1) * self.hd], &mut self.v_q, &mut self.v_s);
        }
    }
}

#[inline]
fn dot_f32_i8_scaled(q: &[f32], k_q: &[i8], k_scale: f32) -> f32 {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = q.len();
        let mut acc0 = f32x4_splat(0.0);
        let mut acc1 = f32x4_splat(0.0);
        let mut i = 0usize;
        while i + 16 <= n {
            let k16 = v128_load(k_q.as_ptr().add(i) as *const v128);
            let k_lo = i16x8_extend_low_i8x16(k16);
            let k_hi = i16x8_extend_high_i8x16(k16);
            let vk0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(k_lo));
            let vk1 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(k_lo));
            let vk2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(k_hi));
            let vk3 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(k_hi));
            let qp = q.as_ptr().add(i);
            let vq0 = v128_load(qp as *const v128);
            let vq1 = v128_load(qp.add(4) as *const v128);
            let vq2 = v128_load(qp.add(8) as *const v128);
            let vq3 = v128_load(qp.add(12) as *const v128);
            #[cfg(target_feature = "relaxed-simd")]
            {
                acc0 = f32x4_relaxed_madd(vq0, vk0, acc0);
                acc1 = f32x4_relaxed_madd(vq1, vk1, acc1);
                acc0 = f32x4_relaxed_madd(vq2, vk2, acc0);
                acc1 = f32x4_relaxed_madd(vq3, vk3, acc1);
            }
            #[cfg(not(target_feature = "relaxed-simd"))]
            {
                acc0 = f32x4_add(acc0, f32x4_mul(vq0, vk0));
                acc1 = f32x4_add(acc1, f32x4_mul(vq1, vk1));
                acc0 = f32x4_add(acc0, f32x4_mul(vq2, vk2));
                acc1 = f32x4_add(acc1, f32x4_mul(vq3, vk3));
            }
            i += 16;
        }
        let mut acc = f32x4_add(acc0, acc1);
        while i + 4 <= n {
            let vq = v128_load(q.as_ptr().add(i) as *const v128);
            let vk = f32x4_convert_i32x4(i32x4(k_q[i] as i32, k_q[i + 1] as i32, k_q[i + 2] as i32, k_q[i + 3] as i32));
            acc = f32x4_add(acc, f32x4_mul(vq, vk));
            i += 4;
        }
        let shuf = i32x4_shuffle::<2, 3, 0, 1>(acc, acc);
        let s2 = f32x4_add(acc, shuf);
        let shuf2 = i32x4_shuffle::<1, 0, 3, 2>(s2, s2);
        let mut sum = f32x4_extract_lane::<0>(f32x4_add(s2, shuf2));
        while i < n {
            sum += q[i] * (k_q[i] as f32);
            i += 1;
        }
        sum * k_scale
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        let mut sum = 0.0f32;
        for i in 0..q.len() {
            sum += q[i] * (k_q[i] as f32);
        }
        sum * k_scale
    }
}

#[inline]
fn dot_f32_i8_gqa4(q0: &[f32], q1: &[f32], q2: &[f32], q3: &[f32], k_q: &[i8], k_scale: f32) -> (f32, f32, f32, f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = k_q.len();
        let (mut a0, mut a1, mut a2, mut a3) = (f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0), f32x4_splat(0.0));
        let mut i = 0usize;
        while i + 16 <= n {
            let k16 = v128_load(k_q.as_ptr().add(i) as *const v128);
            let k_lo = i16x8_extend_low_i8x16(k16);
            let k_hi = i16x8_extend_high_i8x16(k16);
            let ks = [
                f32x4_convert_i32x4(i32x4_extend_low_i16x8(k_lo)),
                f32x4_convert_i32x4(i32x4_extend_high_i16x8(k_lo)),
                f32x4_convert_i32x4(i32x4_extend_low_i16x8(k_hi)),
                f32x4_convert_i32x4(i32x4_extend_high_i16x8(k_hi)),
            ];
            let p0 = q0.as_ptr().add(i);
            let p1 = q1.as_ptr().add(i);
            let p2 = q2.as_ptr().add(i);
            let p3 = q3.as_ptr().add(i);
            for c in 0..4usize {
                let off = c * 4;
                let vk = ks[c];
                let v0 = v128_load(p0.add(off) as *const v128);
                let v1 = v128_load(p1.add(off) as *const v128);
                let v2 = v128_load(p2.add(off) as *const v128);
                let v3 = v128_load(p3.add(off) as *const v128);
                #[cfg(target_feature = "relaxed-simd")]
                {
                    a0 = f32x4_relaxed_madd(v0, vk, a0);
                    a1 = f32x4_relaxed_madd(v1, vk, a1);
                    a2 = f32x4_relaxed_madd(v2, vk, a2);
                    a3 = f32x4_relaxed_madd(v3, vk, a3);
                }
                #[cfg(not(target_feature = "relaxed-simd"))]
                {
                    a0 = f32x4_add(a0, f32x4_mul(v0, vk));
                    a1 = f32x4_add(a1, f32x4_mul(v1, vk));
                    a2 = f32x4_add(a2, f32x4_mul(v2, vk));
                    a3 = f32x4_add(a3, f32x4_mul(v3, vk));
                }
            }
            i += 16;
        }
        let hsum = |v: v128| -> f32 {
            let s1 = f32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
            f32x4_extract_lane::<0>(f32x4_add(s1, i32x4_shuffle::<1, 0, 3, 2>(s1, s1)))
        };
        let (mut r0, mut r1, mut r2, mut r3) = (hsum(a0), hsum(a1), hsum(a2), hsum(a3));
        while i < n {
            let kv = k_q[i] as f32;
            r0 += q0[i] * kv;
            r1 += q1[i] * kv;
            r2 += q2[i] * kv;
            r3 += q3[i] * kv;
            i += 1;
        }
        (r0 * k_scale, r1 * k_scale, r2 * k_scale, r3 * k_scale)
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        (
            dot_f32_i8_scaled(q0, k_q, k_scale),
            dot_f32_i8_scaled(q1, k_q, k_scale),
            dot_f32_i8_scaled(q2, k_q, k_scale),
            dot_f32_i8_scaled(q3, k_q, k_scale),
        )
    }
}

#[inline]
fn axpy_i8_scaled(dst: &mut [f32], p: f32, v_q: &[i8], v_scale: f32) {
    let ps = p * v_scale;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = dst.len();
        let vp = f32x4_splat(ps);
        let mut i = 0usize;
        while i + 16 <= n {
            let v16 = v128_load(v_q.as_ptr().add(i) as *const v128);
            let v_lo = i16x8_extend_low_i8x16(v16);
            let v_hi = i16x8_extend_high_i8x16(v16);
            let vs = [
                f32x4_convert_i32x4(i32x4_extend_low_i16x8(v_lo)),
                f32x4_convert_i32x4(i32x4_extend_high_i16x8(v_lo)),
                f32x4_convert_i32x4(i32x4_extend_low_i16x8(v_hi)),
                f32x4_convert_i32x4(i32x4_extend_high_i16x8(v_hi)),
            ];
            let dp = dst.as_mut_ptr().add(i);
            for c in 0..4usize {
                let off = c * 4;
                let vd = v128_load(dp.add(off) as *const v128);
                #[cfg(target_feature = "relaxed-simd")]
                let res = f32x4_relaxed_madd(vp, vs[c], vd);
                #[cfg(not(target_feature = "relaxed-simd"))]
                let res = f32x4_add(vd, f32x4_mul(vp, vs[c]));
                v128_store(dp.add(off) as *mut v128, res);
            }
            i += 16;
        }
        while i < n {
            dst[i] += ps * (v_q[i] as f32);
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..dst.len() {
            dst[i] += ps * (v_q[i] as f32);
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn axpy_i8_gqa4(
    d0: &mut [f32],
    d1: &mut [f32],
    d2: &mut [f32],
    d3: &mut [f32],
    w0: f32,
    w1: f32,
    w2: f32,
    w3: f32,
    v_q: &[i8],
    v_scale: f32,
) {
    let (s0, s1, s2, s3) = (w0 * v_scale, w1 * v_scale, w2 * v_scale, w3 * v_scale);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    unsafe {
        use core::arch::wasm32::*;
        let n = v_q.len();
        let (vw0, vw1, vw2, vw3) = (f32x4_splat(s0), f32x4_splat(s1), f32x4_splat(s2), f32x4_splat(s3));
        let mut i = 0usize;
        while i + 16 <= n {
            let v16 = v128_load(v_q.as_ptr().add(i) as *const v128);
            let v_lo = i16x8_extend_low_i8x16(v16);
            let v_hi = i16x8_extend_high_i8x16(v16);
            let vs = [
                f32x4_convert_i32x4(i32x4_extend_low_i16x8(v_lo)),
                f32x4_convert_i32x4(i32x4_extend_high_i16x8(v_lo)),
                f32x4_convert_i32x4(i32x4_extend_low_i16x8(v_hi)),
                f32x4_convert_i32x4(i32x4_extend_high_i16x8(v_hi)),
            ];
            let p0 = d0.as_mut_ptr().add(i);
            let p1 = d1.as_mut_ptr().add(i);
            let p2 = d2.as_mut_ptr().add(i);
            let p3 = d3.as_mut_ptr().add(i);
            for c in 0..4usize {
                let off = c * 4;
                let vv = vs[c];
                let vd0 = v128_load(p0.add(off) as *const v128);
                let vd1 = v128_load(p1.add(off) as *const v128);
                let vd2 = v128_load(p2.add(off) as *const v128);
                let vd3 = v128_load(p3.add(off) as *const v128);
                #[cfg(target_feature = "relaxed-simd")]
                {
                    v128_store(p0.add(off) as *mut v128, f32x4_relaxed_madd(vw0, vv, vd0));
                    v128_store(p1.add(off) as *mut v128, f32x4_relaxed_madd(vw1, vv, vd1));
                    v128_store(p2.add(off) as *mut v128, f32x4_relaxed_madd(vw2, vv, vd2));
                    v128_store(p3.add(off) as *mut v128, f32x4_relaxed_madd(vw3, vv, vd3));
                }
                #[cfg(not(target_feature = "relaxed-simd"))]
                {
                    v128_store(p0.add(off) as *mut v128, f32x4_add(vd0, f32x4_mul(vw0, vv)));
                    v128_store(p1.add(off) as *mut v128, f32x4_add(vd1, f32x4_mul(vw1, vv)));
                    v128_store(p2.add(off) as *mut v128, f32x4_add(vd2, f32x4_mul(vw2, vv)));
                    v128_store(p3.add(off) as *mut v128, f32x4_add(vd3, f32x4_mul(vw3, vv)));
                }
            }
            i += 16;
        }
        while i < n {
            let vv = v_q[i] as f32;
            d0[i] += s0 * vv;
            d1[i] += s1 * vv;
            d2[i] += s2 * vv;
            d3[i] += s3 * vv;
            i += 1;
        }
    }
    #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
    {
        for i in 0..v_q.len() {
            let vv = v_q[i] as f32;
            d0[i] += s0 * vv;
            d1[i] += s1 * vv;
            d2[i] += s2 * vv;
            d3[i] += s3 * vv;
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn online_softmax_attn_q8(
    qs: &[f32],
    k_q: &[i8],
    k_s: &[f32],
    v_q: &[i8],
    v_s: &[f32],
    start_t: usize,
    total_t: usize,
    kv_dim: usize,
    n_kh: usize,
    kh: usize,
    hd: usize,
    attn_scale: f32,
    out: &mut [f32],
) {
    if start_t >= total_t {
        out.fill(0.0);
        return;
    }
    const TILE: usize = 128;
    let mut tile_s = [0.0f32; TILE];
    let mut max_s = f32::NEG_INFINITY;
    let mut sum_e = 0.0f32;
    out.fill(0.0);

    let mut base = start_t;
    while base < total_t {
        let end = (base + TILE).min(total_t);
        let n = end - base;
        let mut tile_max = f32::NEG_INFINITY;
        for j in 0..n {
            let ti = base + j;
            let q_off = ti * kv_dim + kh * hd;
            let s_off = ti * n_kh + kh;
            let s = dot_f32_i8_scaled(qs, &k_q[q_off..q_off + hd], k_s[s_off] * attn_scale);
            tile_s[j] = s;
            if s > tile_max {
                tile_max = s;
            }
        }
        if tile_max > max_s {
            let corr = if max_s == f32::NEG_INFINITY { 0.0 } else { (max_s - tile_max).exp() };
            max_s = tile_max;
            if corr != 0.0 {
                sum_e *= corr;
                scale_f32_slice(out, corr);
            }
        }
        for j in 0..n {
            let d = tile_s[j] - max_s;
            if d > -18.5 {
                let w = d.exp();
                sum_e += w;
                let ti = base + j;
                let q_off = ti * kv_dim + kh * hd;
                let s_off = ti * n_kh + kh;
                axpy_i8_scaled(out, w, &v_q[q_off..q_off + hd], v_s[s_off]);
            }
        }
        base = end;
    }
    if sum_e > 0.0 {
        scale_f32_slice(out, 1.0 / sum_e);
    }
}

/// Block-tiled GQA online-softmax attention over raw INT8 KV slices.
/// Combines `4x` INT8 KV compression with `gqa` KV-head reuse (`~16x` less DRAM traffic on Gemma 3).
#[inline]
#[allow(clippy::too_many_arguments)]
fn online_softmax_gqa_q8_slices(
    q_token: &[f32],
    k_q: &[i8],
    k_s: &[f32],
    v_q: &[i8],
    v_s: &[f32],
    start_t: usize,
    total_t: usize,
    kv_dim: usize,
    n_kh: usize,
    kh: usize,
    gqa: usize,
    hd: usize,
    attn_scale: f32,
    ao_token: &mut [f32],
) {
    let q_start = kh * gqa;
    if start_t >= total_t {
        ao_token[q_start * hd..(q_start + gqa) * hd].fill(0.0);
        return;
    }
    if gqa == 1 {
        online_softmax_attn_q8(
            &q_token[q_start * hd..(q_start + 1) * hd],
            k_q,
            k_s,
            v_q,
            v_s,
            start_t,
            total_t,
            kv_dim,
            n_kh,
            kh,
            hd,
            attn_scale,
            &mut ao_token[q_start * hd..(q_start + 1) * hd],
        );
        return;
    }

    const TILE: usize = 128;
    if gqa == 4 {
        let q0 = &q_token[q_start * hd..(q_start + 1) * hd];
        let q1 = &q_token[(q_start + 1) * hd..(q_start + 2) * hd];
        let q2 = &q_token[(q_start + 2) * hd..(q_start + 3) * hd];
        let q3 = &q_token[(q_start + 3) * hd..(q_start + 4) * hd];
        let ao_slice = &mut ao_token[q_start * hd..(q_start + 4) * hd];
        ao_slice.fill(0.0);
        let (ao0, rest) = ao_slice.split_at_mut(hd);
        let (ao1, rest) = rest.split_at_mut(hd);
        let (ao2, ao3) = rest.split_at_mut(hd);

        let mut ts0 = [0.0f32; TILE];
        let mut ts1 = [0.0f32; TILE];
        let mut ts2 = [0.0f32; TILE];
        let mut ts3 = [0.0f32; TILE];
        let (mut m0, mut m1, mut m2, mut m3) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let (mut e0, mut e1, mut e2, mut e3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut base = start_t;
        while base < total_t {
            let end = (base + TILE).min(total_t);
            let n = end - base;
            let (mut tm0, mut tm1, mut tm2, mut tm3) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for j in 0..n {
                let ti = base + j;
                let q_off = ti * kv_dim + kh * hd;
                let s_off = ti * n_kh + kh;
                let (s0, s1, s2, s3) = dot_f32_i8_gqa4(q0, q1, q2, q3, &k_q[q_off..q_off + hd], k_s[s_off] * attn_scale);
                ts0[j] = s0;
                ts1[j] = s1;
                ts2[j] = s2;
                ts3[j] = s3;
                if s0 > tm0 { tm0 = s0; }
                if s1 > tm1 { tm1 = s1; }
                if s2 > tm2 { tm2 = s2; }
                if s3 > tm3 { tm3 = s3; }
            }
            if tm0 > m0 {
                let c = if m0 == f32::NEG_INFINITY { 0.0 } else { (m0 - tm0).exp() };
                m0 = tm0;
                if c != 0.0 { e0 *= c; scale_f32_slice(ao0, c); }
            }
            if tm1 > m1 {
                let c = if m1 == f32::NEG_INFINITY { 0.0 } else { (m1 - tm1).exp() };
                m1 = tm1;
                if c != 0.0 { e1 *= c; scale_f32_slice(ao1, c); }
            }
            if tm2 > m2 {
                let c = if m2 == f32::NEG_INFINITY { 0.0 } else { (m2 - tm2).exp() };
                m2 = tm2;
                if c != 0.0 { e2 *= c; scale_f32_slice(ao2, c); }
            }
            if tm3 > m3 {
                let c = if m3 == f32::NEG_INFINITY { 0.0 } else { (m3 - tm3).exp() };
                m3 = tm3;
                if c != 0.0 { e3 *= c; scale_f32_slice(ao3, c); }
            }
            for j in 0..n {
                let (w0, w1, w2, w3) = fast_exp_gqa4(ts0[j] - m0, ts1[j] - m1, ts2[j] - m2, ts3[j] - m3);
                e0 += w0;
                e1 += w1;
                e2 += w2;
                e3 += w3;
                if w0 != 0.0 || w1 != 0.0 || w2 != 0.0 || w3 != 0.0 {
                    let ti = base + j;
                    let q_off = ti * kv_dim + kh * hd;
                    let s_off = ti * n_kh + kh;
                    axpy_i8_gqa4(ao0, ao1, ao2, ao3, w0, w1, w2, w3, &v_q[q_off..q_off + hd], v_s[s_off]);
                }
            }
            base = end;
        }
        if e0 > 0.0 { scale_f32_slice(ao0, 1.0 / e0); }
        if e1 > 0.0 { scale_f32_slice(ao1, 1.0 / e1); }
        if e2 > 0.0 { scale_f32_slice(ao2, 1.0 / e2); }
        if e3 > 0.0 { scale_f32_slice(ao3, 1.0 / e3); }
        return;
    }

    const MAX_GQA: usize = 8;
    debug_assert!(gqa <= MAX_GQA);

    let mut tile_s = [[0.0f32; TILE]; MAX_GQA];
    let mut max_s = [f32::NEG_INFINITY; MAX_GQA];
    let mut sum_e = [0.0f32; MAX_GQA];
    ao_token[q_start * hd..(q_start + gqa) * hd].fill(0.0);

    let mut base = start_t;
    while base < total_t {
        let end = (base + TILE).min(total_t);
        let n = end - base;
        let mut tile_max = [f32::NEG_INFINITY; MAX_GQA];
        for j in 0..n {
            let ti = base + j;
            let q_off = ti * kv_dim + kh * hd;
            let s_off = ti * n_kh + kh;
            let ks = &k_q[q_off..q_off + hd];
            let k_sc = k_s[s_off] * attn_scale;
            for g in 0..gqa {
                let qh = q_start + g;
                let s = dot_f32_i8_scaled(&q_token[qh * hd..(qh + 1) * hd], ks, k_sc);
                tile_s[g][j] = s;
                if s > tile_max[g] {
                    tile_max[g] = s;
                }
            }
        }
        for g in 0..gqa {
            if tile_max[g] > max_s[g] {
                let corr = if max_s[g] == f32::NEG_INFINITY { 0.0 } else { (max_s[g] - tile_max[g]).exp() };
                max_s[g] = tile_max[g];
                if corr != 0.0 {
                    sum_e[g] *= corr;
                    let qh = q_start + g;
                    scale_f32_slice(&mut ao_token[qh * hd..(qh + 1) * hd], corr);
                }
            }
        }
        for j in 0..n {
            let ti = base + j;
            let q_off = ti * kv_dim + kh * hd;
            let s_off = ti * n_kh + kh;
            let vs = &v_q[q_off..q_off + hd];
            let v_sc = v_s[s_off];
            for g in 0..gqa {
                let d = tile_s[g][j] - max_s[g];
                if d > -18.5 {
                    let w = d.exp();
                    sum_e[g] += w;
                    let qh = q_start + g;
                    axpy_i8_scaled(&mut ao_token[qh * hd..(qh + 1) * hd], w, vs, v_sc);
                }
            }
        }
        base = end;
    }
    for g in 0..gqa {
        if sum_e[g] > 0.0 {
            let qh = q_start + g;
            scale_f32_slice(&mut ao_token[qh * hd..(qh + 1) * hd], 1.0 / sum_e[g]);
        }
    }
}

/// KV-outer tiled INT8 global attention for `4` consecutive query tokens (`16` query heads,
/// `gqa = 4`, `n_kh = 1`). Loads and widens each `K[ti]` / `V[ti]` vector ONCE per 4 tokens
/// (`4x` fewer DRAM reads and `4x` fewer `i8 -> f32` conversions vs single-token calls).
#[inline]
#[allow(clippy::too_many_arguments)]
fn online_softmax_gqa4_q8_2rows(
    q2: &[f32],
    k_q: &[i8],
    k_s: &[f32],
    v_q: &[i8],
    v_s: &[f32],
    kv_before: usize,
    i0: usize,
    hd: usize,
    attn_scale: f32,
    ao2: &mut [f32],
) {
    const TILE: usize = 64;
    let q_dim = 4 * hd;
    let total_max = kv_before + i0 + 2;
    let row0_end = kv_before + i0 + 1;
    ao2.fill(0.0);

    let mut ts = [[[0.0f32; TILE]; 4]; 2];
    let mut max_s = [[f32::NEG_INFINITY; 4]; 2];
    let mut sum_e = [[0.0f32; 4]; 2];

    let mut base = 0usize;
    while base < total_max {
        let end = (base + TILE).min(total_max);
        let n = end - base;
        let mut tile_max = [[f32::NEG_INFINITY; 4]; 2];

        for j in 0..n {
            let ti = base + j;
            let kv_off = ti * hd;
            let ks = &k_q[kv_off..kv_off + hd];
            let k_sc = k_s[ti] * attn_scale;
            let do_r0 = ti < row0_end;

            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            unsafe {
                use core::arch::wasm32::*;
                let mut acc00 = f32x4_splat(0.0);
                let mut acc01 = f32x4_splat(0.0);
                let mut acc02 = f32x4_splat(0.0);
                let mut acc03 = f32x4_splat(0.0);
                let mut acc10 = f32x4_splat(0.0);
                let mut acc11 = f32x4_splat(0.0);
                let mut acc12 = f32x4_splat(0.0);
                let mut acc13 = f32x4_splat(0.0);
                let q0p = q2.as_ptr();
                let q1p = q0p.add(q_dim);
                let mut c = 0usize;
                while c + 16 <= hd {
                    let k16 = v128_load(ks.as_ptr().add(c) as *const v128);
                    let k_lo = i16x8_extend_low_i8x16(k16);
                    let k_hi = i16x8_extend_high_i8x16(k16);
                    let vk0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(k_lo));
                    let vk1 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(k_lo));
                    let vk2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(k_hi));
                    let vk3 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(k_hi));

                    macro_rules! madd_vec {
                        ($acc:expr, $ptr:expr, $vk:expr) => {{
                            let vq = v128_load($ptr as *const v128);
                            #[cfg(target_feature = "relaxed-simd")]
                            { $acc = f32x4_relaxed_madd(vq, $vk, $acc); }
                            #[cfg(not(target_feature = "relaxed-simd"))]
                            { $acc = f32x4_add($acc, f32x4_mul(vq, $vk)); }
                        }};
                    }

                    if do_r0 {
                        let p0 = q0p.add(c);
                        let p1 = p0.add(hd);
                        let p2 = p1.add(hd);
                        let p3 = p2.add(hd);
                        madd_vec!(acc00, p0, vk0);
                        madd_vec!(acc00, p0.add(4), vk1);
                        madd_vec!(acc00, p0.add(8), vk2);
                        madd_vec!(acc00, p0.add(12), vk3);
                        madd_vec!(acc01, p1, vk0);
                        madd_vec!(acc01, p1.add(4), vk1);
                        madd_vec!(acc01, p1.add(8), vk2);
                        madd_vec!(acc01, p1.add(12), vk3);
                        madd_vec!(acc02, p2, vk0);
                        madd_vec!(acc02, p2.add(4), vk1);
                        madd_vec!(acc02, p2.add(8), vk2);
                        madd_vec!(acc02, p2.add(12), vk3);
                        madd_vec!(acc03, p3, vk0);
                        madd_vec!(acc03, p3.add(4), vk1);
                        madd_vec!(acc03, p3.add(8), vk2);
                        madd_vec!(acc03, p3.add(12), vk3);
                    }
                    let p0 = q1p.add(c);
                    let p1 = p0.add(hd);
                    let p2 = p1.add(hd);
                    let p3 = p2.add(hd);
                    madd_vec!(acc10, p0, vk0);
                    madd_vec!(acc10, p0.add(4), vk1);
                    madd_vec!(acc10, p0.add(8), vk2);
                    madd_vec!(acc10, p0.add(12), vk3);
                    madd_vec!(acc11, p1, vk0);
                    madd_vec!(acc11, p1.add(4), vk1);
                    madd_vec!(acc11, p1.add(8), vk2);
                    madd_vec!(acc11, p1.add(12), vk3);
                    madd_vec!(acc12, p2, vk0);
                    madd_vec!(acc12, p2.add(4), vk1);
                    madd_vec!(acc12, p2.add(8), vk2);
                    madd_vec!(acc12, p2.add(12), vk3);
                    madd_vec!(acc13, p3, vk0);
                    madd_vec!(acc13, p3.add(4), vk1);
                    madd_vec!(acc13, p3.add(8), vk2);
                    madd_vec!(acc13, p3.add(12), vk3);
                    c += 16;
                }
                let hsum = |v: v128| -> f32 {
                    let s1 = f32x4_add(v, i32x4_shuffle::<2, 3, 0, 1>(v, v));
                    f32x4_extract_lane::<0>(f32x4_add(s1, i32x4_shuffle::<1, 0, 3, 2>(s1, s1)))
                };
                if do_r0 {
                    let mut sums = [hsum(acc00), hsum(acc01), hsum(acc02), hsum(acc03)];
                    let mut tc = c;
                    while tc < hd {
                        let kv = ks[tc] as f32;
                        for g in 0..4usize {
                            sums[g] += q2[g * hd + tc] * kv;
                        }
                        tc += 1;
                    }
                    for g in 0..4usize {
                        let val = sums[g] * k_sc;
                        ts[0][g][j] = val;
                        if val > tile_max[0][g] {
                            tile_max[0][g] = val;
                        }
                    }
                } else {
                    for g in 0..4usize {
                        ts[0][g][j] = f32::NEG_INFINITY;
                    }
                }
                let mut sums = [hsum(acc10), hsum(acc11), hsum(acc12), hsum(acc13)];
                let mut tc = c;
                while tc < hd {
                    let kv = ks[tc] as f32;
                    for g in 0..4usize {
                        sums[g] += q2[q_dim + g * hd + tc] * kv;
                    }
                    tc += 1;
                }
                for g in 0..4usize {
                    let val = sums[g] * k_sc;
                    ts[1][g][j] = val;
                    if val > tile_max[1][g] {
                        tile_max[1][g] = val;
                    }
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                if do_r0 {
                    for g in 0..4usize {
                        let qh = &q2[g * hd..(g + 1) * hd];
                        let val = dot_f32_i8_scaled(qh, ks, k_sc);
                        ts[0][g][j] = val;
                        if val > tile_max[0][g] {
                            tile_max[0][g] = val;
                        }
                    }
                } else {
                    for g in 0..4usize {
                        ts[0][g][j] = f32::NEG_INFINITY;
                    }
                }
                for g in 0..4usize {
                    let qh = &q2[q_dim + g * hd..q_dim + (g + 1) * hd];
                    let val = dot_f32_i8_scaled(qh, ks, k_sc);
                    ts[1][g][j] = val;
                    if val > tile_max[1][g] {
                        tile_max[1][g] = val;
                    }
                }
            }
        }

        for r in 0..2usize {
            for g in 0..4usize {
                if tile_max[r][g] > max_s[r][g] {
                    let c = if max_s[r][g] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (max_s[r][g] - tile_max[r][g]).exp()
                    };
                    max_s[r][g] = tile_max[r][g];
                    if c != 0.0 {
                        sum_e[r][g] *= c;
                        let off = r * q_dim + g * hd;
                        scale_f32_slice(&mut ao2[off..off + hd], c);
                    }
                }
            }
        }

        for j in 0..n {
            let ti = base + j;
            let do_r0 = ti < row0_end;
            let mut w0 = [0.0f32; 4];
            let mut any = false;
            if do_r0 {
                let (a, b, c, d) = fast_exp_gqa4(
                    ts[0][0][j] - max_s[0][0],
                    ts[0][1][j] - max_s[0][1],
                    ts[0][2][j] - max_s[0][2],
                    ts[0][3][j] - max_s[0][3],
                );
                w0 = [a, b, c, d];
                sum_e[0][0] += a;
                sum_e[0][1] += b;
                sum_e[0][2] += c;
                sum_e[0][3] += d;
                if a != 0.0 || b != 0.0 || c != 0.0 || d != 0.0 {
                    any = true;
                }
            }
            let (e0, e1, e2, e3) = fast_exp_gqa4(
                ts[1][0][j] - max_s[1][0],
                ts[1][1][j] - max_s[1][1],
                ts[1][2][j] - max_s[1][2],
                ts[1][3][j] - max_s[1][3],
            );
            let w1 = [e0, e1, e2, e3];
            sum_e[1][0] += e0;
            sum_e[1][1] += e1;
            sum_e[1][2] += e2;
            sum_e[1][3] += e3;
            if e0 != 0.0 || e1 != 0.0 || e2 != 0.0 || e3 != 0.0 {
                any = true;
            }
            if !any {
                continue;
            }

            let kv_off = ti * hd;
            let vs = &v_q[kv_off..kv_off + hd];
            let v_sc = v_s[ti];

            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            unsafe {
                use core::arch::wasm32::*;
                let vw0 = [
                    f32x4_splat(w0[0] * v_sc),
                    f32x4_splat(w0[1] * v_sc),
                    f32x4_splat(w0[2] * v_sc),
                    f32x4_splat(w0[3] * v_sc),
                ];
                let vw1 = [
                    f32x4_splat(w1[0] * v_sc),
                    f32x4_splat(w1[1] * v_sc),
                    f32x4_splat(w1[2] * v_sc),
                    f32x4_splat(w1[3] * v_sc),
                ];
                let a0p = ao2.as_mut_ptr();
                let a1p = a0p.add(q_dim);
                let mut c = 0usize;
                while c + 16 <= hd {
                    let v16 = v128_load(vs.as_ptr().add(c) as *const v128);
                    let v_lo = i16x8_extend_low_i8x16(v16);
                    let v_hi = i16x8_extend_high_i8x16(v16);
                    let vv0 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(v_lo));
                    let vv1 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(v_lo));
                    let vv2 = f32x4_convert_i32x4(i32x4_extend_low_i16x8(v_hi));
                    let vv3 = f32x4_convert_i32x4(i32x4_extend_high_i16x8(v_hi));

                    macro_rules! axpy16 {
                        ($hp:expr, $vw:expr) => {{
                            let p = $hp;
                            let d0 = v128_load(p as *const v128);
                            let d1 = v128_load(p.add(4) as *const v128);
                            let d2 = v128_load(p.add(8) as *const v128);
                            let d3 = v128_load(p.add(12) as *const v128);
                            #[cfg(target_feature = "relaxed-simd")]
                            {
                                v128_store(p as *mut v128, f32x4_relaxed_madd($vw, vv0, d0));
                                v128_store(p.add(4) as *mut v128, f32x4_relaxed_madd($vw, vv1, d1));
                                v128_store(p.add(8) as *mut v128, f32x4_relaxed_madd($vw, vv2, d2));
                                v128_store(p.add(12) as *mut v128, f32x4_relaxed_madd($vw, vv3, d3));
                            }
                            #[cfg(not(target_feature = "relaxed-simd"))]
                            {
                                v128_store(p as *mut v128, f32x4_add(d0, f32x4_mul($vw, vv0)));
                                v128_store(p.add(4) as *mut v128, f32x4_add(d1, f32x4_mul($vw, vv1)));
                                v128_store(p.add(8) as *mut v128, f32x4_add(d2, f32x4_mul($vw, vv2)));
                                v128_store(p.add(12) as *mut v128, f32x4_add(d3, f32x4_mul($vw, vv3)));
                            }
                        }};
                    }

                    if do_r0 {
                        let p = a0p.add(c);
                        if w0[0] != 0.0 { axpy16!(p, vw0[0]); }
                        if w0[1] != 0.0 { axpy16!(p.add(hd), vw0[1]); }
                        if w0[2] != 0.0 { axpy16!(p.add(2 * hd), vw0[2]); }
                        if w0[3] != 0.0 { axpy16!(p.add(3 * hd), vw0[3]); }
                    }
                    let p = a1p.add(c);
                    if w1[0] != 0.0 { axpy16!(p, vw1[0]); }
                    if w1[1] != 0.0 { axpy16!(p.add(hd), vw1[1]); }
                    if w1[2] != 0.0 { axpy16!(p.add(2 * hd), vw1[2]); }
                    if w1[3] != 0.0 { axpy16!(p.add(3 * hd), vw1[3]); }
                    c += 16;
                }
                while c < hd {
                    let vv = vs[c] as f32 * v_sc;
                    if do_r0 {
                        for g in 0..4usize {
                            if w0[g] != 0.0 { ao2[g * hd + c] += w0[g] * vv; }
                        }
                    }
                    for g in 0..4usize {
                        if w1[g] != 0.0 { ao2[q_dim + g * hd + c] += w1[g] * vv; }
                    }
                    c += 1;
                }
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                if do_r0 {
                    for g in 0..4usize {
                        if w0[g] != 0.0 {
                            axpy_i8_scaled(&mut ao2[g * hd..(g + 1) * hd], w0[g], vs, v_sc);
                        }
                    }
                }
                for g in 0..4usize {
                    if w1[g] != 0.0 {
                        axpy_i8_scaled(&mut ao2[q_dim + g * hd..q_dim + (g + 1) * hd], w1[g], vs, v_sc);
                    }
                }
            }
        }
        base = end;
    }

    for r in 0..2usize {
        for g in 0..4usize {
            if sum_e[r][g] > 0.0 {
                let off = r * q_dim + g * hd;
                scale_f32_slice(&mut ao2[off..off + hd], 1.0 / sum_e[r][g]);
            }
        }
    }
}

/// Block-tiled GQA online-softmax attention over `f32` KV cache for all query heads
/// `[kh * gqa .. (kh + 1) * gqa)` sharing one KV head `kh`.
/// Loads each `K[ti]` and `V[ti]` vector ONCE per `gqa` query heads (4x fewer DRAM reads on Gemma 3).
#[inline]
#[allow(clippy::too_many_arguments)]
fn online_softmax_gqa_f32(
    q_token: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    start_t: usize,
    total_t: usize,
    kv_dim: usize,
    kh: usize,
    gqa: usize,
    hd: usize,
    attn_scale: f32,
    ao_token: &mut [f32],
) {
    let q_start = kh * gqa;
    if start_t >= total_t {
        ao_token[q_start * hd..(q_start + gqa) * hd].fill(0.0);
        return;
    }
    if gqa == 1 {
        online_softmax_attn_f32(
            &q_token[q_start * hd..(q_start + 1) * hd],
            k_cache,
            v_cache,
            start_t,
            total_t,
            kv_dim,
            kh,
            hd,
            attn_scale,
            &mut ao_token[q_start * hd..(q_start + 1) * hd],
        );
        return;
    }

    const TILE: usize = 128;
    if gqa == 4 {
        let q0 = &q_token[q_start * hd..(q_start + 1) * hd];
        let q1 = &q_token[(q_start + 1) * hd..(q_start + 2) * hd];
        let q2 = &q_token[(q_start + 2) * hd..(q_start + 3) * hd];
        let q3 = &q_token[(q_start + 3) * hd..(q_start + 4) * hd];
        let ao_slice = &mut ao_token[q_start * hd..(q_start + 4) * hd];
        ao_slice.fill(0.0);
        let (ao0, rest) = ao_slice.split_at_mut(hd);
        let (ao1, rest) = rest.split_at_mut(hd);
        let (ao2, ao3) = rest.split_at_mut(hd);

        let mut ts0 = [0.0f32; TILE];
        let mut ts1 = [0.0f32; TILE];
        let mut ts2 = [0.0f32; TILE];
        let mut ts3 = [0.0f32; TILE];
        let (mut m0, mut m1, mut m2, mut m3) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
        let (mut e0, mut e1, mut e2, mut e3) = (0.0f32, 0.0f32, 0.0f32, 0.0f32);

        let mut base = start_t;
        while base < total_t {
            let end = (base + TILE).min(total_t);
            let n = end - base;
            let (mut tm0, mut tm1, mut tm2, mut tm3) = (f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
            for j in 0..n {
                let off = (base + j) * kv_dim + kh * hd;
                let (s0, s1, s2, s3) = dot_f32_gqa4(q0, q1, q2, q3, &k_cache[off..off + hd]);
                let (s0, s1, s2, s3) = (s0 * attn_scale, s1 * attn_scale, s2 * attn_scale, s3 * attn_scale);
                ts0[j] = s0;
                ts1[j] = s1;
                ts2[j] = s2;
                ts3[j] = s3;
                if s0 > tm0 { tm0 = s0; }
                if s1 > tm1 { tm1 = s1; }
                if s2 > tm2 { tm2 = s2; }
                if s3 > tm3 { tm3 = s3; }
            }
            if tm0 > m0 {
                let c = if m0 == f32::NEG_INFINITY { 0.0 } else { (m0 - tm0).exp() };
                m0 = tm0;
                if c != 0.0 { e0 *= c; scale_f32_slice(ao0, c); }
            }
            if tm1 > m1 {
                let c = if m1 == f32::NEG_INFINITY { 0.0 } else { (m1 - tm1).exp() };
                m1 = tm1;
                if c != 0.0 { e1 *= c; scale_f32_slice(ao1, c); }
            }
            if tm2 > m2 {
                let c = if m2 == f32::NEG_INFINITY { 0.0 } else { (m2 - tm2).exp() };
                m2 = tm2;
                if c != 0.0 { e2 *= c; scale_f32_slice(ao2, c); }
            }
            if tm3 > m3 {
                let c = if m3 == f32::NEG_INFINITY { 0.0 } else { (m3 - tm3).exp() };
                m3 = tm3;
                if c != 0.0 { e3 *= c; scale_f32_slice(ao3, c); }
            }
            for j in 0..n {
                let (w0, w1, w2, w3) = fast_exp_gqa4(ts0[j] - m0, ts1[j] - m1, ts2[j] - m2, ts3[j] - m3);
                e0 += w0;
                e1 += w1;
                e2 += w2;
                e3 += w3;
                if w0 != 0.0 || w1 != 0.0 || w2 != 0.0 || w3 != 0.0 {
                    let off = (base + j) * kv_dim + kh * hd;
                    axpy_f32_gqa4(ao0, ao1, ao2, ao3, w0, w1, w2, w3, &v_cache[off..off + hd]);
                }
            }
            base = end;
        }
        if e0 > 0.0 { scale_f32_slice(ao0, 1.0 / e0); }
        if e1 > 0.0 { scale_f32_slice(ao1, 1.0 / e1); }
        if e2 > 0.0 { scale_f32_slice(ao2, 1.0 / e2); }
        if e3 > 0.0 { scale_f32_slice(ao3, 1.0 / e3); }
        return;
    }

    const MAX_GQA: usize = 8;
    debug_assert!(gqa <= MAX_GQA);

    let mut tile_s = [[0.0f32; TILE]; MAX_GQA];
    let mut max_s = [f32::NEG_INFINITY; MAX_GQA];
    let mut sum_e = [0.0f32; MAX_GQA];
    ao_token[q_start * hd..(q_start + gqa) * hd].fill(0.0);

    let mut base = start_t;
    while base < total_t {
        let end = (base + TILE).min(total_t);
        let n = end - base;
        let mut tile_max = [f32::NEG_INFINITY; MAX_GQA];
        for j in 0..n {
            let off = (base + j) * kv_dim + kh * hd;
            let ks = &k_cache[off..off + hd];
            for g in 0..gqa {
                let qh = q_start + g;
                let s = dot_f32_slice(&q_token[qh * hd..(qh + 1) * hd], ks) * attn_scale;
                tile_s[g][j] = s;
                if s > tile_max[g] {
                    tile_max[g] = s;
                }
            }
        }
        for g in 0..gqa {
            if tile_max[g] > max_s[g] {
                let corr = if max_s[g] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (max_s[g] - tile_max[g]).exp()
                };
                max_s[g] = tile_max[g];
                if corr != 0.0 {
                    sum_e[g] *= corr;
                    let qh = q_start + g;
                    scale_f32_slice(&mut ao_token[qh * hd..(qh + 1) * hd], corr);
                }
            }
        }
        for j in 0..n {
            let off = (base + j) * kv_dim + kh * hd;
            let vs = &v_cache[off..off + hd];
            for g in 0..gqa {
                let d = tile_s[g][j] - max_s[g];
                if d > -18.5 {
                    let w = d.exp();
                    sum_e[g] += w;
                    let qh = q_start + g;
                    axpy_f32_slice(&mut ao_token[qh * hd..(qh + 1) * hd], w, vs);
                }
            }
        }
        base = end;
    }
    for g in 0..gqa {
        if sum_e[g] > 0.0 {
            let qh = q_start + g;
            scale_f32_slice(&mut ao_token[qh * hd..(qh + 1) * hd], 1.0 / sum_e[g]);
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

    #[inline]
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
        matvec_q4_0_preq_rows(data, scales, 0, rows, cols, xq, xs, xb, out);
    }

    pub fn matvec_q4_0_preq_rows(
        data: &[u8],
        scales: &[f32],
        r_start: usize,
        r_end: usize,
        cols: usize,
        xq: &[i8],
        xs: &[f32],
        xb: &[f32],
        out: &mut [f32],
    ) {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        let rows = r_end;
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

            let mut r = r_start;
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

    #[inline]
    pub fn argmax_q4_0_preq(
        data: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        xq: &[i8],
        xs: &[f32],
        xb: &[f32],
    ) -> (u32, f32) {
        argmax_q4_0_preq_rows(data, scales, 0, rows, cols, xq, xs, xb)
    }

    pub fn argmax_q4_0_preq_rows(
        data: &[u8],
        scales: &[f32],
        r_start: usize,
        r_end: usize,
        cols: usize,
        xq: &[i8],
        xs: &[f32],
        xb: &[f32],
    ) -> (u32, f32) {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        let rows = r_end;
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

            let mut r = r_start;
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

    #[inline]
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
        matvec_q8_preq_rows(q, scales, 0, rows, cols, block, xq, xs, out);
    }

    pub fn matvec_q8_preq_rows(
        q: &[i8],
        scales: &[f32],
        r_start: usize,
        r_end: usize,
        cols: usize,
        block: usize,
        xq: &[i8],
        xs: &[f32],
        out: &mut [f32],
    ) {
        let bpr = cols / block;
        let sub_per_block = block / 32;
        let rows = r_end;
        unsafe {
            let qp = q.as_ptr();
            let sp = scales.as_ptr();
            let xq_p = xq.as_ptr();
            let xs_p = xs.as_ptr();
            let out_p = out.as_mut_ptr();

            let mut r = r_start;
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

    #[inline]
    pub fn argmax_q8_preq(
        q: &[i8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block: usize,
        xq: &[i8],
        xs: &[f32],
    ) -> (u32, f32) {
        argmax_q8_preq_rows(q, scales, 0, rows, cols, block, xq, xs)
    }

    pub fn argmax_q8_preq_rows(
        q: &[i8],
        scales: &[f32],
        r_start: usize,
        r_end: usize,
        cols: usize,
        block: usize,
        xq: &[i8],
        xs: &[f32],
    ) -> (u32, f32) {
        let bpr = cols / block;
        let sub_per_block = block / 32;
        let rows = r_end;
        let mut best_id = 0u32;
        let mut best_v = f32::NEG_INFINITY;
        unsafe {
            let qp = q.as_ptr();
            let sp = scales.as_ptr();
            let xq_p = xq.as_ptr();
            let xs_p = xs.as_ptr();

            let mut r = r_start;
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

    /// 4-token tiled Q4_0 matvec: reads each weight row block ONCE and computes 4 output columns.
    pub fn matvec4_q4_0_preq(
        data: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        xq: [&[i8]; 4],
        xs: [&[f32]; 4],
        xb: [&[f32]; 4],
        out: [&mut [f32]; 4],
    ) {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        let [out0, out1, out2, out3] = out;
        unsafe {
            let w_data = data.as_ptr();
            let w_scales = scales.as_ptr();
            let xq0 = xq[0].as_ptr();
            let xq1 = xq[1].as_ptr();
            let xq2 = xq[2].as_ptr();
            let xq3 = xq[3].as_ptr();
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
                    let off = b * 32;

                    #[cfg(not(target_feature = "relaxed-simd"))]
                    let (ql_l, ql_h, qh_l, qh_h) = (
                        i16x8_extend_low_u8x16(qlo),
                        i16x8_extend_high_u8x16(qlo),
                        i16x8_extend_low_u8x16(qhi),
                        i16x8_extend_high_u8x16(qhi),
                    );

                    macro_rules! acc_tok {
                        ($xqp:expr, $xs:expr, $xb:expr, $a:expr, $m:expr) => {{
                            let xv0 = v128_load($xqp.add(off) as *const v128);
                            let xv1 = v128_load($xqp.add(off + 16) as *const v128);
                            let s = ws * $xs[b];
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
                                let d0 = i32x4_dot_i16x8(ql_l, i16x8_extend_low_i8x16(xv0));
                                let d1 = i32x4_dot_i16x8(ql_h, i16x8_extend_high_i8x16(xv0));
                                let d2 = i32x4_dot_i16x8(qh_l, i16x8_extend_low_i8x16(xv1));
                                let d3 = i32x4_dot_i16x8(qh_h, i16x8_extend_high_i8x16(xv1));
                                let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                                $a = f32x4_add($a, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat(s)));
                            }
                            $m += $xb[b] * s;
                        }};
                    }
                    acc_tok!(xq0, xs[0], xb[0], a0, m0);
                    acc_tok!(xq1, xs[1], xb[1], a1, m1);
                    acc_tok!(xq2, xs[2], xb[2], a2, m2);
                    acc_tok!(xq3, xs[3], xb[3], a3, m3);
                }
                *out0.as_mut_ptr().add(r) = hsum_f32x4(a0) - 8.0 * m0;
                *out1.as_mut_ptr().add(r) = hsum_f32x4(a1) - 8.0 * m1;
                *out2.as_mut_ptr().add(r) = hsum_f32x4(a2) - 8.0 * m2;
                *out3.as_mut_ptr().add(r) = hsum_f32x4(a3) - 8.0 * m3;
            }
        }
    }

    /// 4-token tiled Q8 matvec: reads each weight row block ONCE and computes 4 output columns.
    pub fn matvec4_q8_preq(
        q: &[i8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block: usize,
        xq: [&[i8]; 4],
        xs: [&[f32]; 4],
        out: [&mut [f32]; 4],
    ) {
        let bpr = cols / 32;
        let sb_per_row = cols / block;
        let blk32 = block / 32;
        let [out0, out1, out2, out3] = out;
        unsafe {
            let w_data = q.as_ptr();
            let w_scales = scales.as_ptr();
            let xq0 = xq[0].as_ptr();
            let xq1 = xq[1].as_ptr();
            let xq2 = xq[2].as_ptr();
            let xq3 = xq[3].as_ptr();

            for r in 0..rows {
                let rb = w_data.add(r * cols);
                let rs = w_scales.add(r * sb_per_row);
                let mut a0 = f32x4_splat(0.0);
                let mut a1 = f32x4_splat(0.0);
                let mut a2 = f32x4_splat(0.0);
                let mut a3 = f32x4_splat(0.0);

                for b in 0..bpr {
                    let off = b * 32;
                    let w0 = v128_load(rb.add(off) as *const v128);
                    let w1 = v128_load(rb.add(off + 16) as *const v128);
                    let ws = *rs.add(b / blk32);
                    let (w0_l, w0_h, w1_l, w1_h) = (
                        i16x8_extend_low_i8x16(w0),
                        i16x8_extend_high_i8x16(w0),
                        i16x8_extend_low_i8x16(w1),
                        i16x8_extend_high_i8x16(w1),
                    );
                    macro_rules! acc_tok_q8 {
                        ($xqp:expr, $xs:expr, $a:expr) => {{
                            let xv0 = v128_load($xqp.add(off) as *const v128);
                            let xv1 = v128_load($xqp.add(off + 16) as *const v128);
                            let d0 = i32x4_dot_i16x8(w0_l, i16x8_extend_low_i8x16(xv0));
                            let d1 = i32x4_dot_i16x8(w0_h, i16x8_extend_high_i8x16(xv0));
                            let d2 = i32x4_dot_i16x8(w1_l, i16x8_extend_low_i8x16(xv1));
                            let d3 = i32x4_dot_i16x8(w1_h, i16x8_extend_high_i8x16(xv1));
                            let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                            let s = ws * $xs[b];
                            #[cfg(target_feature = "relaxed-simd")]
                            {
                                $a = f32x4_relaxed_madd(f32x4_convert_i32x4(sum_i), f32x4_splat(s), $a);
                            }
                            #[cfg(not(target_feature = "relaxed-simd"))]
                            {
                                $a = f32x4_add($a, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat(s)));
                            }
                        }};
                    }
                    acc_tok_q8!(xq0, xs[0], a0);
                    acc_tok_q8!(xq1, xs[1], a1);
                    acc_tok_q8!(xq2, xs[2], a2);
                    acc_tok_q8!(xq3, xs[3], a3);
                }
                *out0.as_mut_ptr().add(r) = hsum_f32x4(a0);
                *out1.as_mut_ptr().add(r) = hsum_f32x4(a1);
                *out2.as_mut_ptr().add(r) = hsum_f32x4(a2);
                *out3.as_mut_ptr().add(r) = hsum_f32x4(a3);
            }
        }
    }
    /// Batched Q4_0 matmul (arbitrary `t_len`): tiles rows and tokens in cache-friendly
    /// blocks (`TB = 32`, `4`-token register tiles) so weights and activations stay hot in L1/L2.
    #[inline]
    pub fn matmul_q4_0_batch(
        data: &[u8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        t_len: usize,
        xq: &[i8],
        xs: &[f32],
        xb: &[f32],
        xq_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        matmul_q4_0_batch_rows(data, scales, 0, rows, cols, t_len, xq, xs, xb, xq_stride, out, out_stride);
    }

    pub fn matmul_q4_0_batch_rows(
        data: &[u8],
        scales: &[f32],
        r_start: usize,
        r_end: usize,
        cols: usize,
        t_len: usize,
        xq: &[i8],
        xs: &[f32],
        xb: &[f32],
        xq_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        let bpr = cols / 32;
        let stride_d = bpr * 16;
        const TB: usize = 32;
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

            let mut t_blk = 0usize;
            while t_blk < t_len {
                let t_end = (t_blk + TB).min(t_len);
                for r in r_start..r_end {
                    let rb = w_data.add(r * stride_d);
                    let rs = w_scales.add(r * bpr);
                    let mut t0 = t_blk;
                    while t0 + 4 <= t_end {
                    let xq0 = xq_p.add(t0 * xq_stride);
                    let xq1 = xq_p.add((t0 + 1) * xq_stride);
                    let xq2 = xq_p.add((t0 + 2) * xq_stride);
                    let xq3 = xq_p.add((t0 + 3) * xq_stride);
                    let xs0 = xs_p.add(t0 * bpr);
                    let xs1 = xs_p.add((t0 + 1) * bpr);
                    let xs2 = xs_p.add((t0 + 2) * bpr);
                    let xs3 = xs_p.add((t0 + 3) * bpr);
                    let xb0 = xb_p.add(t0 * bpr);
                    let xb1 = xb_p.add((t0 + 1) * bpr);
                    let xb2 = xb_p.add((t0 + 2) * bpr);
                    let xb3 = xb_p.add((t0 + 3) * bpr);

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
                        let off = b * 32;
                        #[cfg(not(target_feature = "relaxed-simd"))]
                        let (ql_l, ql_h, qh_l, qh_h) = (
                            i16x8_extend_low_u8x16(qlo),
                            i16x8_extend_high_u8x16(qlo),
                            i16x8_extend_low_u8x16(qhi),
                            i16x8_extend_high_u8x16(qhi),
                        );

                        macro_rules! acc_t {
                            ($xqp:expr, $xsp:expr, $xbp:expr, $a:expr, $m:expr) => {{
                                let xv0 = v128_load($xqp.add(off) as *const v128);
                                let xv1 = v128_load($xqp.add(off + 16) as *const v128);
                                let s = ws * *$xsp.add(b);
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
                                    let d0 = i32x4_dot_i16x8(ql_l, i16x8_extend_low_i8x16(xv0));
                                    let d1 = i32x4_dot_i16x8(ql_h, i16x8_extend_high_i8x16(xv0));
                                    let d2 = i32x4_dot_i16x8(qh_l, i16x8_extend_low_i8x16(xv1));
                                    let d3 = i32x4_dot_i16x8(qh_h, i16x8_extend_high_i8x16(xv1));
                                    let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                                    $a = f32x4_add($a, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat(s)));
                                }
                                $m += *$xbp.add(b) * s;
                            }};
                        }
                        acc_t!(xq0, xs0, xb0, a0, m0);
                        acc_t!(xq1, xs1, xb1, a1, m1);
                        acc_t!(xq2, xs2, xb2, a2, m2);
                        acc_t!(xq3, xs3, xb3, a3, m3);
                    }
                    *out_p.add(t0 * out_stride + r) = hsum_f32x4(a0) - 8.0 * m0;
                    *out_p.add((t0 + 1) * out_stride + r) = hsum_f32x4(a1) - 8.0 * m1;
                    *out_p.add((t0 + 2) * out_stride + r) = hsum_f32x4(a2) - 8.0 * m2;
                    *out_p.add((t0 + 3) * out_stride + r) = hsum_f32x4(a3) - 8.0 * m3;
                    t0 += 4;
                }
                    while t0 < t_end {
                        *out_p.add(t0 * out_stride + r) = dot_row_q4(
                            rb,
                            rs,
                            xq_p.add(t0 * xq_stride),
                            xs_p.add(t0 * bpr),
                            xb_p.add(t0 * bpr),
                            bpr,
                        );
                        t0 += 1;
                    }
                }
                t_blk = t_end;
            }
        }
    }

    /// Batched Q8 matmul (arbitrary `t_len`): tiles rows and tokens in cache-friendly
    /// blocks (`TB = 32`, `4`-token register tiles) so weights and activations stay hot in L1/L2.
    #[inline]
    pub fn matmul_q8_batch(
        q: &[i8],
        scales: &[f32],
        rows: usize,
        cols: usize,
        block: usize,
        t_len: usize,
        xq: &[i8],
        xs: &[f32],
        xq_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        matmul_q8_batch_rows(q, scales, 0, rows, cols, block, t_len, xq, xs, xq_stride, out, out_stride);
    }

    pub fn matmul_q8_batch_rows(
        q: &[i8],
        scales: &[f32],
        r_start: usize,
        r_end: usize,
        cols: usize,
        block: usize,
        t_len: usize,
        xq: &[i8],
        xs: &[f32],
        xq_stride: usize,
        out: &mut [f32],
        out_stride: usize,
    ) {
        let bpr = cols / 32;
        let sb_per_row = cols / block;
        let blk32 = block / 32;
        const TB: usize = 32;
        unsafe {
            let w_data = q.as_ptr();
            let w_scales = scales.as_ptr();
            let xq_p = xq.as_ptr();
            let xs_p = xs.as_ptr();
            let out_p = out.as_mut_ptr();

            let mut t_blk = 0usize;
            while t_blk < t_len {
                let t_end = (t_blk + TB).min(t_len);
                for r in r_start..r_end {
                    let rb = w_data.add(r * cols);
                    let rs = w_scales.add(r * sb_per_row);
                    let mut t0 = t_blk;
                    while t0 + 4 <= t_end {
                    let xq0 = xq_p.add(t0 * xq_stride);
                    let xq1 = xq_p.add((t0 + 1) * xq_stride);
                    let xq2 = xq_p.add((t0 + 2) * xq_stride);
                    let xq3 = xq_p.add((t0 + 3) * xq_stride);
                    let xs0 = xs_p.add(t0 * bpr);
                    let xs1 = xs_p.add((t0 + 1) * bpr);
                    let xs2 = xs_p.add((t0 + 2) * bpr);
                    let xs3 = xs_p.add((t0 + 3) * bpr);

                    let mut a0 = f32x4_splat(0.0);
                    let mut a1 = f32x4_splat(0.0);
                    let mut a2 = f32x4_splat(0.0);
                    let mut a3 = f32x4_splat(0.0);

                    for b in 0..bpr {
                        let off = b * 32;
                        let w0 = v128_load(rb.add(off) as *const v128);
                        let w1 = v128_load(rb.add(off + 16) as *const v128);
                        let ws = *rs.add(b / blk32);
                        let (w0_l, w0_h, w1_l, w1_h) = (
                            i16x8_extend_low_i8x16(w0),
                            i16x8_extend_high_i8x16(w0),
                            i16x8_extend_low_i8x16(w1),
                            i16x8_extend_high_i8x16(w1),
                        );
                        macro_rules! acc_t_q8 {
                            ($xqp:expr, $xsp:expr, $a:expr) => {{
                                let xv0 = v128_load($xqp.add(off) as *const v128);
                                let xv1 = v128_load($xqp.add(off + 16) as *const v128);
                                let d0 = i32x4_dot_i16x8(w0_l, i16x8_extend_low_i8x16(xv0));
                                let d1 = i32x4_dot_i16x8(w0_h, i16x8_extend_high_i8x16(xv0));
                                let d2 = i32x4_dot_i16x8(w1_l, i16x8_extend_low_i8x16(xv1));
                                let d3 = i32x4_dot_i16x8(w1_h, i16x8_extend_high_i8x16(xv1));
                                let sum_i = i32x4_add(i32x4_add(d0, d1), i32x4_add(d2, d3));
                                let s = ws * *$xsp.add(b);
                                #[cfg(target_feature = "relaxed-simd")]
                                {
                                    $a = f32x4_relaxed_madd(f32x4_convert_i32x4(sum_i), f32x4_splat(s), $a);
                                }
                                #[cfg(not(target_feature = "relaxed-simd"))]
                                {
                                    $a = f32x4_add($a, f32x4_mul(f32x4_convert_i32x4(sum_i), f32x4_splat(s)));
                                }
                            }};
                        }
                        acc_t_q8!(xq0, xs0, a0);
                        acc_t_q8!(xq1, xs1, a1);
                        acc_t_q8!(xq2, xs2, a2);
                        acc_t_q8!(xq3, xs3, a3);
                    }
                    *out_p.add(t0 * out_stride + r) = hsum_f32x4(a0);
                    *out_p.add((t0 + 1) * out_stride + r) = hsum_f32x4(a1);
                    *out_p.add((t0 + 2) * out_stride + r) = hsum_f32x4(a2);
                    *out_p.add((t0 + 3) * out_stride + r) = hsum_f32x4(a3);
                    t0 += 4;
                }
                    while t0 < t_end {
                        *out_p.add(t0 * out_stride + r) = dot_row_q8(
                            rb,
                            rs,
                            xq_p.add(t0 * xq_stride),
                            xs_p.add(t0 * bpr),
                            cols,
                            block,
                        );
                        t0 += 1;
                    }
                }
                t_blk = t_end;
            }
        }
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
                #[cfg(target_feature = "atomics")]
                {
                    let nw = crate::mt::active_workers();
                    if nw > 0 && rows >= 64 {
                        mt_dispatch_matvec_q4(nw, data, scales, rows, cols, xq, xs, xb, out);
                        return;
                    }
                }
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
                    #[cfg(target_feature = "atomics")]
                    {
                        let nw = crate::mt::active_workers();
                        if nw > 0 && rows >= 64 {
                            mt_dispatch_matvec_q8(nw, q, scales, rows, cols, block, xq, xs, out);
                            return;
                        }
                    }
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

fn matvec4_preq(
    store: &Store,
    t: &TensorInfo,
    x: [&[f32]; 4],
    xq: [&[i8]; 4],
    xs: [&[f32]; 4],
    xb: [&[f32]; 4],
    out: [&mut [f32]; 4],
) {
    let rows = t.rows();
    let cols = t.cols();
    match t.dtype {
        DType::Q4_0 => {
            let (data, scales, _, _, _) = store.q4_0_view(t);
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let _ = x;
                q_simd::matvec4_q4_0_preq(data, scales, rows, cols, xq, xs, xb, out);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let _ = (xq, xs, xb);
                let [o0, o1, o2, o3] = out;
                for r in 0..rows {
                    o0[r] = dot_q4_0_row(data, scales, r, cols, x[0]);
                    o1[r] = dot_q4_0_row(data, scales, r, cols, x[1]);
                    o2[r] = dot_q4_0_row(data, scales, r, cols, x[2]);
                    o3[r] = dot_q4_0_row(data, scales, r, cols, x[3]);
                }
            }
        }
        DType::Q8 => {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if t.block % 32 == 0 {
                if let crate::kernels::Mat::Q8 { q, scales, block, .. } = store.mat(t) {
                    let _ = (x, xb);
                    q_simd::matvec4_q8_preq(q, scales, rows, cols, block, xq, xs, out);
                    return;
                }
            }
            let _ = (xq, xs, xb);
            let [o0, o1, o2, o3] = out;
            for r in 0..rows {
                o0[r] = dot_q8_row(store, t, r, x[0]);
                o1[r] = dot_q8_row(store, t, r, x[1]);
                o2[r] = dot_q8_row(store, t, r, x[2]);
                o3[r] = dot_q8_row(store, t, r, x[3]);
            }
        }
        _ => {
            let [o0, o1, o2, o3] = out;
            matvec_preq(store, t, x[0], xq[0], xs[0], xb[0], o0);
            matvec_preq(store, t, x[1], xq[1], xs[1], xb[1], o1);
            matvec_preq(store, t, x[2], xq[2], xs[2], xb[2], o2);
            matvec_preq(store, t, x[3], xq[3], xs[3], xb[3], o3);
        }
    }
}

fn matmul_batch_preq(
    store: &Store,
    t: &TensorInfo,
    t_len: usize,
    x: &[f32],
    xq: &[i8],
    xs: &[f32],
    xb: &[f32],
    out: &mut [f32],
) {
    let rows = t.rows();
    let cols = t.cols();
    let bpr = cols / 32;
    match t.dtype {
        DType::Q4_0 => {
            let (data, scales, _, _, _) = store.q4_0_view(t);
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            {
                let _ = x;
                #[cfg(target_feature = "atomics")]
                {
                    let nw = crate::mt::active_workers();
                    if nw > 0 && rows >= 64 {
                        mt_dispatch_batch_q4(nw, data, scales, rows, cols, t_len, xq, xs, xb, cols, out, rows);
                        return;
                    }
                }
                q_simd::matmul_q4_0_batch(data, scales, rows, cols, t_len, xq, xs, xb, cols, out, rows);
            }
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128")))]
            {
                let _ = (xq, xs, xb, bpr);
                for ti in 0..t_len {
                    let xi = &x[ti * cols..(ti + 1) * cols];
                    let oi = &mut out[ti * rows..(ti + 1) * rows];
                    for r in 0..rows {
                        oi[r] = dot_q4_0_row(data, scales, r, cols, xi);
                    }
                }
            }
        }
        DType::Q8 => {
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
            if t.block % 32 == 0 {
                if let crate::kernels::Mat::Q8 { q, scales, block, .. } = store.mat(t) {
                    let _ = (x, xb, bpr);
                    #[cfg(target_feature = "atomics")]
                    {
                        let nw = crate::mt::active_workers();
                        if nw > 0 && rows >= 64 {
                            mt_dispatch_batch_q8(nw, q, scales, rows, cols, block, t_len, xq, xs, cols, out, rows);
                            return;
                        }
                    }
                    q_simd::matmul_q8_batch(q, scales, rows, cols, block, t_len, xq, xs, cols, out, rows);
                    return;
                }
            }
            let _ = (xq, xs, xb, bpr);
            for ti in 0..t_len {
                let xi = &x[ti * cols..(ti + 1) * cols];
                let oi = &mut out[ti * rows..(ti + 1) * rows];
                for r in 0..rows {
                    oi[r] = dot_q8_row(store, t, r, xi);
                }
            }
        }
        _ => {
            for ti in 0..t_len {
                matvec_preq(
                    store,
                    t,
                    &x[ti * cols..(ti + 1) * cols],
                    &xq[ti * cols..(ti + 1) * cols],
                    &xs[ti * bpr..(ti + 1) * bpr],
                    &xb[ti * bpr..(ti + 1) * bpr],
                    &mut out[ti * rows..(ti + 1) * rows],
                );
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
        let kv_q8 = (0..cfg.num_hidden_layers)
            .map(|_| KvCacheQ8::new(cfg.num_key_value_heads, cfg.head_dim))
            .collect();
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
            kv_q8,
            pos: 0,
            cached_ids: Vec::new(),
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
        for c in &mut self.kv_q8 {
            c.clear();
        }
        self.cached_ids.clear();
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
            matvec_multi_preq(
                &self.store,
                &[&lw.q_proj, &lw.k_proj, &lw.v_proj],
                &sc.norm_buf,
                &sc.xq[..h],
                &sc.xs[..bpr_h],
                &sc.xb[..bpr_h],
                &mut [&mut sc.q, &mut sc.k, &mut sc.v],
            );

            let qn = self.store.f32s(&lw.q_norm);
            let kn = self.store.f32s(&lw.k_norm);
            let freqs = if self.cfg.is_sliding[l] {
                &self.inv_freq_local
            } else {
                &self.inv_freq_global
            };

            let half = hd / 2;
            let use_cached_rope = half <= 256;
            let mut rope_cos = [0.0f32; 256];
            let mut rope_sin = [0.0f32; 256];
            if use_cached_rope {
                let pf = pos as f32;
                for i in 0..half {
                    let (s, c) = (pf * freqs[i]).sin_cos();
                    rope_sin[i] = s;
                    rope_cos[i] = c;
                }
            }
            for qh in 0..n_qh {
                let s = &mut sc.q[qh * hd..(qh + 1) * hd];
                rms_norm_gemma(s, qn, eps, &mut sc.tmp_hd);
                s.copy_from_slice(&sc.tmp_hd);
                if use_cached_rope {
                    apply_rope_cached(s, hd, &rope_cos[..half], &rope_sin[..half]);
                } else {
                    apply_rope(s, hd, pos, freqs);
                }
            }
            for kh in 0..n_kh {
                let s = &mut sc.k[kh * hd..(kh + 1) * hd];
                rms_norm_gemma(s, kn, eps, &mut sc.tmp_hd);
                s.copy_from_slice(&sc.tmp_hd);
                if use_cached_rope {
                    apply_rope_cached(s, hd, &rope_cos[..half], &rope_sin[..half]);
                } else {
                    apply_rope(s, hd, pos, freqs);
                }
            }

            let is_sliding = self.cfg.is_sliding[l];
            let total_t = if is_sliding {
                push_kv(
                    &mut self.k_cache[l],
                    &mut self.v_cache[l],
                    &sc.k,
                    &sc.v,
                    true,
                    self.cfg.sliding_window,
                    kv_dim,
                );
                self.k_cache[l].len() / kv_dim
            } else {
                self.kv_q8[l].push_token(&sc.k, &sc.v);
                self.kv_q8[l].len_tokens()
            };
            let start_t = if is_sliding && total_t > self.cfg.sliding_window {
                total_t - self.cfg.sliding_window
            } else {
                0
            };

            sc.attn_out.fill(0.0);
            #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
            let use_mt_attn = {
                let nw = crate::mt::active_workers();
                nw > 0 && n_qh > 1 && (total_t - start_t) >= 64
            };
            #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics")))]
            let use_mt_attn = false;
            if use_mt_attn {
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
                {
                    use core::sync::atomic::Ordering;
                    let nw = crate::mt::active_workers();
                    let t = &crate::mt::TASK;
                    t.kind.store(crate::mt::JOB_ATTN, Ordering::Relaxed);
                    t.rows.store(n_qh, Ordering::Relaxed);
                    t.cols.store(hd, Ordering::Relaxed);
                    t.block.store(gqa, Ordering::Relaxed);
                    t.t_len.store(total_t, Ordering::Relaxed);
                    t.stride.store(start_t, Ordering::Relaxed);
                    t.out_stride.store(kv_dim, Ordering::Relaxed);
                    if is_sliding {
                        t.multi_is_q8.store(0, Ordering::Relaxed);
                        t.w_data.store(self.k_cache[l].as_ptr() as usize, Ordering::Relaxed);
                        t.w_scales.store(self.v_cache[l].as_ptr() as usize, Ordering::Relaxed);
                    } else {
                        let kv = &self.kv_q8[l];
                        t.multi_is_q8.store(1, Ordering::Relaxed);
                        t.w_data.store(kv.k_q.as_ptr() as usize, Ordering::Relaxed);
                        t.w_scales.store(kv.v_q.as_ptr() as usize, Ordering::Relaxed);
                        t.multi_w_data[0].store(kv.k_s.as_ptr() as usize, Ordering::Relaxed);
                        t.multi_w_data[1].store(kv.v_s.as_ptr() as usize, Ordering::Relaxed);
                    }
                    t.xq.store(sc.q.as_ptr() as usize, Ordering::Relaxed);
                    t.xs.store(attn_scale.to_bits() as usize, Ordering::Relaxed);
                    t.out.store(sc.attn_out.as_mut_ptr() as usize, Ordering::Relaxed);
                    crate::mt::dispatch_attn_and_wait(nw, &mut sc.scores);
                }
            } else {
                for qh in 0..n_qh {
                    let kh = qh / gqa;
                    let qs = &sc.q[qh * hd..(qh + 1) * hd];
                    let ao = &mut sc.attn_out[qh * hd..(qh + 1) * hd];
                    if is_sliding {
                        online_softmax_attn_f32(
                            qs,
                            &self.k_cache[l],
                            &self.v_cache[l],
                            start_t,
                            total_t,
                            kv_dim,
                            kh,
                            hd,
                            attn_scale,
                            ao,
                        );
                    } else {
                        let kv = &self.kv_q8[l];
                        online_softmax_attn_q8(
                            qs,
                            &kv.k_q,
                            &kv.k_s,
                            &kv.v_q,
                            &kv.v_s,
                            start_t,
                            total_t,
                            kv_dim,
                            n_kh,
                            kh,
                            hd,
                            attn_scale,
                            ao,
                        );
                    }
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
            matvec_multi_preq(
                &self.store,
                &[&lw.gate_proj, &lw.up_proj],
                &sc.norm_buf,
                &sc.xq[..h],
                &sc.xs[..bpr_h],
                &sc.xb[..bpr_h],
                &mut [&mut sc.gate, &mut sc.up],
            );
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
                    #[cfg(target_feature = "atomics")]
                    {
                        let nw = crate::mt::active_workers();
                        if nw > 0 && rows >= 64 {
                            return mt_dispatch_argmax_q4(nw, data, scales, rows, cols, &sc.xq[..cols], &sc.xs[..bpr], &sc.xb[..bpr]);
                        }
                    }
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
                        let rows = self.embed.rows();
                        #[cfg(target_feature = "atomics")]
                        {
                            let nw = crate::mt::active_workers();
                            if nw > 0 && rows >= 64 {
                                return mt_dispatch_argmax_q8(nw, q, scales, rows, cols, block, &sc.xq[..cols], &sc.xs[..bpr]);
                            }
                        }
                        return q_simd::argmax_q8_preq(q, scales, rows, cols, block, &sc.xq[..cols], &sc.xs[..bpr]);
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

    /// Prefills prompt token IDs using 4-token tiled matvec (1 weight load per 4 tokens).
    /// Leaves `self.scratch.out` holding the final normalized hidden state of the last token.
    pub fn prefill_batch4(&mut self, ids: &[u32]) {
        if ids.is_empty() {
            return;
        }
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
        let emb_scale = (h as f32).sqrt();
        let bpr_h = h / 32;
        let bpr_q = q_dim / 32;
        let bpr_inter = inter / 32;
        let max_bpr = bpr_h.max(bpr_inter).max(bpr_q);

        let n_chunks = ids.len() / 4;
        if n_chunks > 0 {
            let sc = &mut self.scratch;
            let ps = sc.prefill.get_or_insert_with(|| Box::new(PrefillScratch::new(h, inter, q_dim, kv_dim, max_bpr)));
            let x4 = &mut ps.x4;
            let n4 = &mut ps.n4;
            let q4 = &mut ps.q4;
            let k4 = &mut ps.k4;
            let v4 = &mut ps.v4;
            let ao4 = &mut ps.ao4;
            let p4 = &mut ps.p4;
            let g4 = &mut ps.g4;
            let u4 = &mut ps.u4;
            let xq4 = &mut ps.xq4;
            let xs4 = &mut ps.xs4;
            let xb4 = &mut ps.xb4;
            for c in 0..n_chunks {
                let base_pos = self.pos;
                for i in 0..4 {
                    embed_lookup(&self.store, &self.embed, ids[c * 4 + i] as usize, emb_scale, &mut x4[i]);
                }
                for l in 0..self.cfg.num_hidden_layers {
                    let lw = &self.layers[l];
                    let in_ln = self.store.f32s(&lw.input_ln);
                    for i in 0..4 {
                        rms_norm_gemma(&x4[i], in_ln, eps, &mut n4[i]);
                        prepare_x(&n4[i], &mut xq4[i][..h], &mut xs4[i][..bpr_h], &mut xb4[i][..bpr_h]);
                    }
                    let nr = [n4[0].as_slice(), n4[1].as_slice(), n4[2].as_slice(), n4[3].as_slice()];
                    let xqr = [&xq4[0][..h], &xq4[1][..h], &xq4[2][..h], &xq4[3][..h]];
                    let xsr = [&xs4[0][..bpr_h], &xs4[1][..bpr_h], &xs4[2][..bpr_h], &xs4[3][..bpr_h]];
                    let xbr = [&xb4[0][..bpr_h], &xb4[1][..bpr_h], &xb4[2][..bpr_h], &xb4[3][..bpr_h]];
                    {
                        let [a, b, c2, d] = &mut *q4;
                        matvec4_preq(&self.store, &lw.q_proj, nr, xqr, xsr, xbr, [a, b, c2, d]);
                    }
                    {
                        let [a, b, c2, d] = &mut *k4;
                        matvec4_preq(&self.store, &lw.k_proj, nr, xqr, xsr, xbr, [a, b, c2, d]);
                    }
                    {
                        let [a, b, c2, d] = &mut *v4;
                        matvec4_preq(&self.store, &lw.v_proj, nr, xqr, xsr, xbr, [a, b, c2, d]);
                    }

                    let qn = self.store.f32s(&lw.q_norm);
                    let kn = self.store.f32s(&lw.k_norm);
                    let freqs = if self.cfg.is_sliding[l] {
                        &self.inv_freq_local
                    } else {
                        &self.inv_freq_global
                    };

                    let half = hd / 2;
                    let use_cached_rope = half <= 256;
                    let mut rope_cos = [0.0f32; 256];
                    let mut rope_sin = [0.0f32; 256];
                    for i in 0..4 {
                        let pos = base_pos + i;
                        if use_cached_rope {
                            let pf = pos as f32;
                            for j in 0..half {
                                let (s, c) = (pf * freqs[j]).sin_cos();
                                rope_sin[j] = s;
                                rope_cos[j] = c;
                            }
                        }
                        for qh in 0..n_qh {
                            let s = &mut q4[i][qh * hd..(qh + 1) * hd];
                            rms_norm_gemma(s, qn, eps, &mut sc.tmp_hd);
                            s.copy_from_slice(&sc.tmp_hd);
                            if use_cached_rope {
                                apply_rope_cached(s, hd, &rope_cos[..half], &rope_sin[..half]);
                            } else {
                                apply_rope(s, hd, pos, freqs);
                            }
                        }
                        for kh in 0..n_kh {
                            let s = &mut k4[i][kh * hd..(kh + 1) * hd];
                            rms_norm_gemma(s, kn, eps, &mut sc.tmp_hd);
                            s.copy_from_slice(&sc.tmp_hd);
                            if use_cached_rope {
                                apply_rope_cached(s, hd, &rope_cos[..half], &rope_sin[..half]);
                            } else {
                                apply_rope(s, hd, pos, freqs);
                            }
                        }
                        let is_sliding = self.cfg.is_sliding[l];
                        let total_t = if is_sliding {
                            push_kv(
                                &mut self.k_cache[l],
                                &mut self.v_cache[l],
                                &k4[i],
                                &v4[i],
                                true,
                                self.cfg.sliding_window,
                                kv_dim,
                            );
                            self.k_cache[l].len() / kv_dim
                        } else {
                            self.kv_q8[l].push_token(&k4[i], &v4[i]);
                            self.kv_q8[l].len_tokens()
                        };

                        let start_t = if is_sliding && total_t > self.cfg.sliding_window {
                            total_t - self.cfg.sliding_window
                        } else {
                            0
                        };
                        ao4[i].fill(0.0);
                        for qh in 0..n_qh {
                            let kh = qh / gqa;
                            let qs = &q4[i][qh * hd..(qh + 1) * hd];
                            let ao = &mut ao4[i][qh * hd..(qh + 1) * hd];
                            if is_sliding {
                                online_softmax_attn_f32(
                                    qs,
                                    &self.k_cache[l],
                                    &self.v_cache[l],
                                    start_t,
                                    total_t,
                                    kv_dim,
                                    kh,
                                    hd,
                                    attn_scale,
                                    ao,
                                );
                            } else {
                                let kv = &self.kv_q8[l];
                                online_softmax_attn_q8(
                                    qs,
                                    &kv.k_q,
                                    &kv.k_s,
                                    &kv.v_q,
                                    &kv.v_s,
                                    start_t,
                                    total_t,
                                    kv_dim,
                                    n_kh,
                                    kh,
                                    hd,
                                    attn_scale,
                                    ao,
                                );
                            }
                        }
                        prepare_x(&ao4[i], &mut xq4[i][..q_dim], &mut xs4[i][..bpr_q], &mut xb4[i][..bpr_q]);
                    }
                    {
                        let aor = [ao4[0].as_slice(), ao4[1].as_slice(), ao4[2].as_slice(), ao4[3].as_slice()];
                        let xqr = [&xq4[0][..q_dim], &xq4[1][..q_dim], &xq4[2][..q_dim], &xq4[3][..q_dim]];
                        let xsr = [&xs4[0][..bpr_q], &xs4[1][..bpr_q], &xs4[2][..bpr_q], &xs4[3][..bpr_q]];
                        let xbr = [&xb4[0][..bpr_q], &xb4[1][..bpr_q], &xb4[2][..bpr_q], &xb4[3][..bpr_q]];
                        let [a, b, c2, d] = &mut *p4;
                        matvec4_preq(&self.store, &lw.o_proj, aor, xqr, xsr, xbr, [a, b, c2, d]);
                    }
                    let post_attn_ln = self.store.f32s(&lw.post_attn_ln);
                    let pre_ff_ln = self.store.f32s(&lw.pre_ff_ln);
                    for i in 0..4 {
                        rms_norm_gemma(&p4[i], post_attn_ln, eps, &mut n4[i]);
                        for j in 0..h {
                            x4[i][j] += n4[i][j];
                        }
                        rms_norm_gemma(&x4[i], pre_ff_ln, eps, &mut n4[i]);
                        prepare_x(&n4[i], &mut xq4[i][..h], &mut xs4[i][..bpr_h], &mut xb4[i][..bpr_h]);
                    }
                    {
                        let nr = [n4[0].as_slice(), n4[1].as_slice(), n4[2].as_slice(), n4[3].as_slice()];
                        let xqr = [&xq4[0][..h], &xq4[1][..h], &xq4[2][..h], &xq4[3][..h]];
                        let xsr = [&xs4[0][..bpr_h], &xs4[1][..bpr_h], &xs4[2][..bpr_h], &xs4[3][..bpr_h]];
                        let xbr = [&xb4[0][..bpr_h], &xb4[1][..bpr_h], &xb4[2][..bpr_h], &xb4[3][..bpr_h]];
                        {
                            let [a, b, c2, d] = &mut *g4;
                            matvec4_preq(&self.store, &lw.gate_proj, nr, xqr, xsr, xbr, [a, b, c2, d]);
                        }
                        {
                            let [a, b, c2, d] = &mut *u4;
                            matvec4_preq(&self.store, &lw.up_proj, nr, xqr, xsr, xbr, [a, b, c2, d]);
                        }
                    }
                    for i in 0..4 {
                        for j in 0..inter {
                            g4[i][j] = gelu_pytorch_tanh(g4[i][j]) * u4[i][j];
                        }
                        prepare_x(&g4[i], &mut xq4[i][..inter], &mut xs4[i][..bpr_inter], &mut xb4[i][..bpr_inter]);
                    }
                    {
                        let gr = [g4[0].as_slice(), g4[1].as_slice(), g4[2].as_slice(), g4[3].as_slice()];
                        let xqr = [&xq4[0][..inter], &xq4[1][..inter], &xq4[2][..inter], &xq4[3][..inter]];
                        let xsr = [&xs4[0][..bpr_inter], &xs4[1][..bpr_inter], &xs4[2][..bpr_inter], &xs4[3][..bpr_inter]];
                        let xbr = [&xb4[0][..bpr_inter], &xb4[1][..bpr_inter], &xb4[2][..bpr_inter], &xb4[3][..bpr_inter]];
                        let [a, b, c2, d] = &mut *p4;
                        matvec4_preq(&self.store, &lw.down_proj, gr, xqr, xsr, xbr, [a, b, c2, d]);
                    }
                    let post_ff_ln = self.store.f32s(&lw.post_ff_ln);
                    for i in 0..4 {
                        rms_norm_gemma(&p4[i], post_ff_ln, eps, &mut n4[i]);
                        for j in 0..h {
                            x4[i][j] += n4[i][j];
                        }
                    }
                }
                self.pos += 4;
            }
            if n_chunks * 4 == ids.len() {
                let ps = sc.prefill.as_ref().unwrap();
                rms_norm_gemma(&ps.x4[3], self.store.f32s(&self.final_norm), eps, &mut sc.out);
            }
        }
        for &id in &ids[n_chunks * 4..] {
            let _ = self.step_hidden_ref(id);
        }
    }

    /// Prefills prompt token IDs in contiguous chunks of up to 128 tokens per weight load.
    /// Leaves `self.scratch.out` holding the final normalized hidden state of the last token.
    pub fn prefill_batch32(&mut self, ids: &[u32]) {
        const CHUNK: usize = 128;
        if ids.is_empty() {
            return;
        }
        if ids.len() <= 1 {
            let _ = self.step_hidden_ref(ids[0]);
            return;
        }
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
        let emb_scale = (h as f32).sqrt();
        let bpr_h = h / 32;
        let bpr_q = q_dim / 32;
        let bpr_inter = inter / 32;
        let max_in = h.max(inter).max(q_dim);
        let max_bpr = max_in / 32;

        let cap_t = ids.len().min(CHUNK);
        let sc = &mut self.scratch;
        let bs = sc.batch.get_or_insert_with(|| Box::new(BatchScratch::new(cap_t, h, inter, q_dim, kv_dim, max_in, max_bpr)));
        bs.ensure(cap_t, h, inter, q_dim, kv_dim, max_in, max_bpr);
        let x = &mut bs.x;
        let nbuf = &mut bs.nbuf;
        let q = &mut bs.q;
        let k = &mut bs.k;
        let v = &mut bs.v;
        let ao = &mut bs.ao;
        let pbuf = &mut bs.pbuf;
        let gbuf = &mut bs.gbuf;
        let ubuf = &mut bs.ubuf;
        let xq = &mut bs.xq;
        let xs = &mut bs.xs;
        let xb = &mut bs.xb;
        let mut start = 0usize;
        while start < ids.len() {
            let t_len = (ids.len() - start).min(CHUNK);
            let base_pos = self.pos;
            for i in 0..t_len {
                embed_lookup(&self.store, &self.embed, ids[start + i] as usize, emb_scale, &mut x[i * h..(i + 1) * h]);
            }
            for l in 0..self.cfg.num_hidden_layers {
                let lw = &self.layers[l];
                let in_ln = self.store.f32s(&lw.input_ln);
                for i in 0..t_len {
                    rms_norm_gemma(&x[i * h..(i + 1) * h], in_ln, eps, &mut nbuf[i * h..(i + 1) * h]);
                    prepare_x(
                        &nbuf[i * h..(i + 1) * h],
                        &mut xq[i * h..(i + 1) * h],
                        &mut xs[i * bpr_h..(i + 1) * bpr_h],
                        &mut xb[i * bpr_h..(i + 1) * bpr_h],
                    );
                }
                let nr = &nbuf[..t_len * h];
                let xqr = &xq[..t_len * h];
                let xsr = &xs[..t_len * bpr_h];
                let xbr = &xb[..t_len * bpr_h];
                matmul_batch_multi_preq(
                    &self.store,
                    &[&lw.q_proj, &lw.k_proj, &lw.v_proj],
                    t_len,
                    nr,
                    xqr,
                    xsr,
                    xbr,
                    &mut [&mut q[..t_len * q_dim], &mut k[..t_len * kv_dim], &mut v[..t_len * kv_dim]],
                );

                let qn = self.store.f32s(&lw.q_norm);
                let kn = self.store.f32s(&lw.k_norm);
                let freqs = if self.cfg.is_sliding[l] {
                    &self.inv_freq_local
                } else {
                    &self.inv_freq_global
                };

                let half = hd / 2;
                let use_cached_rope = half <= 256;
                let mut rope_cos = [0.0f32; 256];
                let mut rope_sin = [0.0f32; 256];
                let is_sliding = self.cfg.is_sliding[l];
                // Compact sliding-window KV cache once before the chunk so all t_len
                // rows remain contiguous and immutable during parallel attention.
                if is_sliding && self.cfg.sliding_window > 0 {
                    let cap = self.cfg.sliding_window * kv_dim;
                    if self.k_cache[l].len() + t_len * kv_dim >= cap * 2 && self.k_cache[l].len() > cap {
                        let excess = self.k_cache[l].len() - cap;
                        self.k_cache[l].drain(0..excess);
                        self.v_cache[l].drain(0..excess);
                    }
                }
                let kv_before = if is_sliding {
                    self.k_cache[l].len() / kv_dim
                } else {
                    self.kv_q8[l].len_tokens()
                };
                for i in 0..t_len {
                    let pos = base_pos + i;
                    if use_cached_rope {
                        let pf = pos as f32;
                        for j in 0..half {
                            let (s, c) = (pf * freqs[j]).sin_cos();
                            rope_sin[j] = s;
                            rope_cos[j] = c;
                        }
                    }
                    let qi = &mut q[i * q_dim..(i + 1) * q_dim];
                    for qh in 0..n_qh {
                        let s = &mut qi[qh * hd..(qh + 1) * hd];
                        rms_norm_gemma(s, qn, eps, &mut sc.tmp_hd);
                        s.copy_from_slice(&sc.tmp_hd);
                        if use_cached_rope {
                            apply_rope_cached(s, hd, &rope_cos[..half], &rope_sin[..half]);
                        } else {
                            apply_rope(s, hd, pos, freqs);
                        }
                    }
                    let ki = &mut k[i * kv_dim..(i + 1) * kv_dim];
                    for kh in 0..n_kh {
                        let s = &mut ki[kh * hd..(kh + 1) * hd];
                        rms_norm_gemma(s, kn, eps, &mut sc.tmp_hd);
                        s.copy_from_slice(&sc.tmp_hd);
                        if use_cached_rope {
                            apply_rope_cached(s, hd, &rope_cos[..half], &rope_sin[..half]);
                        } else {
                            apply_rope(s, hd, pos, freqs);
                        }
                    }
                    if is_sliding {
                        self.k_cache[l].extend_from_slice(ki);
                        self.v_cache[l].extend_from_slice(&v[i * kv_dim..(i + 1) * kv_dim]);
                    } else {
                        self.kv_q8[l].push_token(ki, &v[i * kv_dim..(i + 1) * kv_dim]);
                    }
                }

                let window = if is_sliding { self.cfg.sliding_window } else { 0 };
                #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
                let use_mt_prefill_attn = {
                    let nw = crate::mt::active_workers();
                    nw > 0 && (t_len * n_kh) > 1 && (kv_before + t_len) >= 32
                };
                #[cfg(not(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics")))]
                let use_mt_prefill_attn = false;
                if use_mt_prefill_attn {
                    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
                    {
                        use core::sync::atomic::Ordering;
                        let nw = crate::mt::active_workers();
                        let t = &crate::mt::TASK;
                        t.kind.store(crate::mt::JOB_PREFILL_ATTN, Ordering::Relaxed);
                        t.rows.store(t_len, Ordering::Relaxed);
                        t.cols.store(hd, Ordering::Relaxed);
                        t.block.store(gqa, Ordering::Relaxed);
                        t.t_len.store(kv_before, Ordering::Relaxed);
                        t.stride.store(n_qh, Ordering::Relaxed);
                        t.out_stride.store(kv_dim, Ordering::Relaxed);
                        if is_sliding {
                            t.multi_is_q8.store(0, Ordering::Relaxed);
                            t.w_data.store(self.k_cache[l].as_ptr() as usize, Ordering::Relaxed);
                            t.w_scales.store(self.v_cache[l].as_ptr() as usize, Ordering::Relaxed);
                        } else {
                            let kv = &self.kv_q8[l];
                            t.multi_is_q8.store(1, Ordering::Relaxed);
                            t.w_data.store(kv.k_q.as_ptr() as usize, Ordering::Relaxed);
                            t.w_scales.store(kv.v_q.as_ptr() as usize, Ordering::Relaxed);
                            t.multi_w_data[0].store(kv.k_s.as_ptr() as usize, Ordering::Relaxed);
                            t.multi_w_data[1].store(kv.v_s.as_ptr() as usize, Ordering::Relaxed);
                        }
                        t.xq.store(q.as_ptr() as usize, Ordering::Relaxed);
                        t.xs.store(attn_scale.to_bits() as usize, Ordering::Relaxed);
                        t.xb.store(window, Ordering::Relaxed);
                        t.out.store(ao.as_mut_ptr() as usize, Ordering::Relaxed);
                        crate::mt::dispatch_prefill_attn_and_wait(nw);
                    }
                } else {
                    for i in 0..t_len {
                        let row_total_t = kv_before + i + 1;
                        let start_t = if window > 0 && row_total_t > window {
                            row_total_t - window
                        } else {
                            0
                        };
                        let qi = &q[i * q_dim..(i + 1) * q_dim];
                        let aoi = &mut ao[i * q_dim..(i + 1) * q_dim];
                        for kh in 0..n_kh {
                            if is_sliding {
                                online_softmax_gqa_f32(
                                    qi,
                                    &self.k_cache[l],
                                    &self.v_cache[l],
                                    start_t,
                                    row_total_t,
                                    kv_dim,
                                    kh,
                                    gqa,
                                    hd,
                                    attn_scale,
                                    aoi,
                                );
                            } else {
                                let kv = &self.kv_q8[l];
                                online_softmax_gqa_q8_slices(
                                    qi,
                                    &kv.k_q,
                                    &kv.k_s,
                                    &kv.v_q,
                                    &kv.v_s,
                                    start_t,
                                    row_total_t,
                                    kv_dim,
                                    n_kh,
                                    kh,
                                    gqa,
                                    hd,
                                    attn_scale,
                                    aoi,
                                );
                            }
                        }
                    }
                }
                for i in 0..t_len {
                    let aoi = &ao[i * q_dim..(i + 1) * q_dim];
                    prepare_x(
                        aoi,
                        &mut xq[i * q_dim..(i + 1) * q_dim],
                        &mut xs[i * bpr_q..(i + 1) * bpr_q],
                        &mut xb[i * bpr_q..(i + 1) * bpr_q],
                    );
                }
                matmul_batch_preq(
                    &self.store,
                    &lw.o_proj,
                    t_len,
                    &ao[..t_len * q_dim],
                    &xq[..t_len * q_dim],
                    &xs[..t_len * bpr_q],
                    &xb[..t_len * bpr_q],
                    &mut pbuf[..t_len * h],
                );
                let post_attn_ln = self.store.f32s(&lw.post_attn_ln);
                let pre_ff_ln = self.store.f32s(&lw.pre_ff_ln);
                for i in 0..t_len {
                    let xi = &mut x[i * h..(i + 1) * h];
                    let ni = &mut nbuf[i * h..(i + 1) * h];
                    rms_norm_gemma(&pbuf[i * h..(i + 1) * h], post_attn_ln, eps, ni);
                    for j in 0..h {
                        xi[j] += ni[j];
                    }
                    rms_norm_gemma(xi, pre_ff_ln, eps, ni);
                    prepare_x(
                        ni,
                        &mut xq[i * h..(i + 1) * h],
                        &mut xs[i * bpr_h..(i + 1) * bpr_h],
                        &mut xb[i * bpr_h..(i + 1) * bpr_h],
                    );
                }
                let nr = &nbuf[..t_len * h];
                let xqr = &xq[..t_len * h];
                let xsr = &xs[..t_len * bpr_h];
                let xbr = &xb[..t_len * bpr_h];
                matmul_batch_multi_preq(
                    &self.store,
                    &[&lw.gate_proj, &lw.up_proj],
                    t_len,
                    nr,
                    xqr,
                    xsr,
                    xbr,
                    &mut [&mut gbuf[..t_len * inter], &mut ubuf[..t_len * inter]],
                );
                for i in 0..t_len {
                    let gi = &mut gbuf[i * inter..(i + 1) * inter];
                    let ui = &ubuf[i * inter..(i + 1) * inter];
                    for j in 0..inter {
                        gi[j] = gelu_pytorch_tanh(gi[j]) * ui[j];
                    }
                    prepare_x(
                        gi,
                        &mut xq[i * inter..(i + 1) * inter],
                        &mut xs[i * bpr_inter..(i + 1) * bpr_inter],
                        &mut xb[i * bpr_inter..(i + 1) * bpr_inter],
                    );
                }
                matmul_batch_preq(
                    &self.store,
                    &lw.down_proj,
                    t_len,
                    &gbuf[..t_len * inter],
                    &xq[..t_len * inter],
                    &xs[..t_len * bpr_inter],
                    &xb[..t_len * bpr_inter],
                    &mut pbuf[..t_len * h],
                );
                let post_ff_ln = self.store.f32s(&lw.post_ff_ln);
                for i in 0..t_len {
                    let xi = &mut x[i * h..(i + 1) * h];
                    let ni = &mut nbuf[i * h..(i + 1) * h];
                    rms_norm_gemma(&pbuf[i * h..(i + 1) * h], post_ff_ln, eps, ni);
                    for j in 0..h {
                        xi[j] += ni[j];
                    }
                }
            }
            self.pos += t_len;
            start += t_len;
            if start == ids.len() {
                let last = &x[(t_len - 1) * h..t_len * h];
                rms_norm_gemma(last, self.store.f32s(&self.final_norm), eps, &mut sc.out);
            }
        }
    }

    pub fn generate(&mut self, prompt: &str, max_tokens: usize) -> Result<(String, usize, usize), String> {
        let mut ids = vec![self.cfg.bos_token_id];
        ids.extend(self.tok.encode(prompt));
        let prompt_len = ids.len();

        // Reuse existing KV cache when the new prompt strictly extends the cached token prefix
        // (avoids re-prefilling multi-KB notes/webpages on follow-up turns).
        let reuse = !self.cached_ids.is_empty()
            && ids.len() > self.cached_ids.len()
            && ids[..self.cached_ids.len()] == self.cached_ids[..];
        if reuse {
            let start = self.cached_ids.len();
            self.prefill_batch32(&ids[start..]);
            self.cached_ids.extend_from_slice(&ids[start..]);
        } else {
            self.reset_cache();
            self.prefill_batch32(&ids);
            self.cached_ids.extend_from_slice(&ids);
        }

        let mut gen_ids = Vec::with_capacity(max_tokens);
        for _ in 0..max_tokens {
            let (next_id, _) = self.argmax_lm_head_scratch();
            if next_id == self.cfg.eos_token_id {
                break;
            }
            gen_ids.push(next_id);
            let _ = self.step_hidden_ref(next_id);
            self.cached_ids.push(next_id);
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
            self.prefill_batch32(&ids);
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

/// Executes the currently published `crate::mt::TASK` via dynamic work-stealing row chunks.
#[allow(unused_variables)]
pub fn mt_exec_job(tid: usize, n_total: usize) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
    unsafe {
        use core::sync::atomic::Ordering;
        let t = &crate::mt::TASK;
        let kind = t.kind.load(Ordering::Relaxed);
        let rows = t.rows.load(Ordering::Relaxed);
        let cols = t.cols.load(Ordering::Relaxed);
        let bpr = cols / 32;
        let w_data = t.w_data.load(Ordering::Relaxed);
        let w_scales = t.w_scales.load(Ordering::Relaxed);
        let xq_p = t.xq.load(Ordering::Relaxed) as *const i8;
        let xs_p = t.xs.load(Ordering::Relaxed) as *const f32;
        let xb_p = t.xb.load(Ordering::Relaxed) as *const f32;
        let out_p = t.out.load(Ordering::Relaxed) as *mut f32;
        let chunk = crate::mt::pick_chunk_rows(rows, n_total);
        match kind {
            crate::mt::JOB_Q4_MATVEC => {
                let data = core::slice::from_raw_parts(w_data as *const u8, rows * bpr * 16);
                let scales = core::slice::from_raw_parts(w_scales as *const f32, rows * bpr);
                let xq = core::slice::from_raw_parts(xq_p, cols);
                let xs = core::slice::from_raw_parts(xs_p, bpr);
                let xb = core::slice::from_raw_parts(xb_p, bpr);
                let out = core::slice::from_raw_parts_mut(out_p, rows);
                while let Some((r0, r1)) = crate::mt::next_chunk(rows, chunk) {
                    q_simd::matvec_q4_0_preq_rows(data, scales, r0, r1, cols, xq, xs, xb, out);
                }
            }
            crate::mt::JOB_Q8_MATVEC => {
                let block = t.block.load(Ordering::Relaxed);
                let sb_per_row = cols / block;
                let q = core::slice::from_raw_parts(w_data as *const i8, rows * cols);
                let scales = core::slice::from_raw_parts(w_scales as *const f32, rows * sb_per_row);
                let xq = core::slice::from_raw_parts(xq_p, cols);
                let xs = core::slice::from_raw_parts(xs_p, bpr);
                let out = core::slice::from_raw_parts_mut(out_p, rows);
                while let Some((r0, r1)) = crate::mt::next_chunk(rows, chunk) {
                    q_simd::matvec_q8_preq_rows(q, scales, r0, r1, cols, block, xq, xs, out);
                }
            }
            crate::mt::JOB_Q4_BATCH => {
                let t_len = t.t_len.load(Ordering::Relaxed);
                let xq_stride = t.stride.load(Ordering::Relaxed);
                let out_stride = t.out_stride.load(Ordering::Relaxed);
                let data = core::slice::from_raw_parts(w_data as *const u8, rows * bpr * 16);
                let scales = core::slice::from_raw_parts(w_scales as *const f32, rows * bpr);
                let xq = core::slice::from_raw_parts(xq_p, t_len * xq_stride);
                let xs = core::slice::from_raw_parts(xs_p, t_len * bpr);
                let xb = core::slice::from_raw_parts(xb_p, t_len * bpr);
                let out = core::slice::from_raw_parts_mut(out_p, t_len * out_stride);
                while let Some((r0, r1)) = crate::mt::next_chunk(rows, chunk) {
                    q_simd::matmul_q4_0_batch_rows(data, scales, r0, r1, cols, t_len, xq, xs, xb, xq_stride, out, out_stride);
                }
            }
            crate::mt::JOB_Q8_BATCH => {
                let block = t.block.load(Ordering::Relaxed);
                let t_len = t.t_len.load(Ordering::Relaxed);
                let xq_stride = t.stride.load(Ordering::Relaxed);
                let out_stride = t.out_stride.load(Ordering::Relaxed);
                let sb_per_row = cols / block;
                let q = core::slice::from_raw_parts(w_data as *const i8, rows * cols);
                let scales = core::slice::from_raw_parts(w_scales as *const f32, rows * sb_per_row);
                let xq = core::slice::from_raw_parts(xq_p, t_len * xq_stride);
                let xs = core::slice::from_raw_parts(xs_p, t_len * bpr);
                let out = core::slice::from_raw_parts_mut(out_p, t_len * out_stride);
                while let Some((r0, r1)) = crate::mt::next_chunk(rows, chunk) {
                    q_simd::matmul_q8_batch_rows(q, scales, r0, r1, cols, block, t_len, xq, xs, xq_stride, out, out_stride);
                }
            }
            crate::mt::JOB_Q4_ARGMAX => {
                let data = core::slice::from_raw_parts(w_data as *const u8, rows * bpr * 16);
                let scales = core::slice::from_raw_parts(w_scales as *const f32, rows * bpr);
                let xq = core::slice::from_raw_parts(xq_p, cols);
                let xs = core::slice::from_raw_parts(xs_p, bpr);
                let xb = core::slice::from_raw_parts(xb_p, bpr);
                let mut best_id = 0u32;
                let mut best_val = f32::NEG_INFINITY;
                while let Some((r0, r1)) = crate::mt::next_chunk(rows, chunk) {
                    let (bid, bv) = q_simd::argmax_q4_0_preq_rows(data, scales, r0, r1, cols, xq, xs, xb);
                    if bv > best_val || (bv == best_val && bid < best_id) {
                        best_val = bv;
                        best_id = bid;
                    }
                }
                t.argmax_id[tid].store(best_id, Ordering::Relaxed);
                t.argmax_val[tid].store(best_val.to_bits(), Ordering::Relaxed);
            }
            crate::mt::JOB_Q8_ARGMAX => {
                let block = t.block.load(Ordering::Relaxed);
                let sb_per_row = cols / block;
                let q = core::slice::from_raw_parts(w_data as *const i8, rows * cols);
                let scales = core::slice::from_raw_parts(w_scales as *const f32, rows * sb_per_row);
                let xq = core::slice::from_raw_parts(xq_p, cols);
                let xs = core::slice::from_raw_parts(xs_p, bpr);
                let mut best_id = 0u32;
                let mut best_val = f32::NEG_INFINITY;
                while let Some((r0, r1)) = crate::mt::next_chunk(rows, chunk) {
                    let (bid, bv) = q_simd::argmax_q8_preq_rows(q, scales, r0, r1, cols, block, xq, xs);
                    if bv > best_val || (bv == best_val && bid < best_id) {
                        best_val = bv;
                        best_id = bid;
                    }
                }
                t.argmax_id[tid].store(best_id, Ordering::Relaxed);
                t.argmax_val[tid].store(best_val.to_bits(), Ordering::Relaxed);
            }
            crate::mt::JOB_MULTI_MATVEC | crate::mt::JOB_MULTI_BATCH => {
                let is_batch = kind == crate::mt::JOB_MULTI_BATCH;
                let is_q8 = t.multi_is_q8.load(Ordering::Relaxed) != 0;
                let count = t.multi_count.load(Ordering::Relaxed) as usize;
                let block = t.block.load(Ordering::Relaxed);
                let t_len = t.t_len.load(Ordering::Relaxed);
                let xq_stride = t.stride.load(Ordering::Relaxed);
                let mut mrows = [0usize; 3];
                let mut mchunks = [0usize; 3];
                let mut total_rows = 0usize;
                for p in 0..count {
                    mrows[p] = t.multi_rows[p].load(Ordering::Relaxed);
                    total_rows += mrows[p];
                }
                let chunk = crate::mt::pick_chunk_rows(total_rows, n_total);
                let mut total_chunks = 0usize;
                for p in 0..count {
                    mchunks[p] = (mrows[p] + chunk - 1) / chunk;
                    total_chunks += mchunks[p];
                }
                loop {
                    let gc = t.next_row.fetch_add(1, Ordering::Relaxed);
                    if gc >= total_chunks {
                        break;
                    }
                    let mut c = gc;
                    let mut p = 0usize;
                    while p < count && c >= mchunks[p] {
                        c -= mchunks[p];
                        p += 1;
                    }
                    if p >= count {
                        break;
                    }
                    let pr = mrows[p];
                    let r0 = c * chunk;
                    let r1 = (r0 + chunk).min(pr);
                    let wd = t.multi_w_data[p].load(Ordering::Relaxed);
                    let ws = t.multi_w_scales[p].load(Ordering::Relaxed);
                    let op = t.multi_out[p].load(Ordering::Relaxed) as *mut f32;
                    if is_q8 {
                        let sb_per_row = cols / block;
                        let q = core::slice::from_raw_parts(wd as *const i8, pr * cols);
                        let scales = core::slice::from_raw_parts(ws as *const f32, pr * sb_per_row);
                        if is_batch {
                            let xq = core::slice::from_raw_parts(xq_p, t_len * xq_stride);
                            let xs = core::slice::from_raw_parts(xs_p, t_len * bpr);
                            let out = core::slice::from_raw_parts_mut(op, t_len * pr);
                            q_simd::matmul_q8_batch_rows(q, scales, r0, r1, cols, block, t_len, xq, xs, xq_stride, out, pr);
                        } else {
                            let xq = core::slice::from_raw_parts(xq_p, cols);
                            let xs = core::slice::from_raw_parts(xs_p, bpr);
                            let out = core::slice::from_raw_parts_mut(op, pr);
                            q_simd::matvec_q8_preq_rows(q, scales, r0, r1, cols, block, xq, xs, out);
                        }
                    } else {
                        let data = core::slice::from_raw_parts(wd as *const u8, pr * bpr * 16);
                        let scales = core::slice::from_raw_parts(ws as *const f32, pr * bpr);
                        if is_batch {
                            let xq = core::slice::from_raw_parts(xq_p, t_len * xq_stride);
                            let xs = core::slice::from_raw_parts(xs_p, t_len * bpr);
                            let xb = core::slice::from_raw_parts(xb_p, t_len * bpr);
                            let out = core::slice::from_raw_parts_mut(op, t_len * pr);
                            q_simd::matmul_q4_0_batch_rows(data, scales, r0, r1, cols, t_len, xq, xs, xb, xq_stride, out, pr);
                        } else {
                            let xq = core::slice::from_raw_parts(xq_p, cols);
                            let xs = core::slice::from_raw_parts(xs_p, bpr);
                            let xb = core::slice::from_raw_parts(xb_p, bpr);
                            let out = core::slice::from_raw_parts_mut(op, pr);
                            q_simd::matvec_q4_0_preq_rows(data, scales, r0, r1, cols, xq, xs, xb, out);
                        }
                    }
                }
            }
            _ => {}
        }
    }
}

pub fn mt_exec_attn(scores: &mut Vec<f32>) {
    let _ = scores;
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
    unsafe {
        use core::sync::atomic::Ordering;
        let t = &crate::mt::TASK;
        let n_qh = t.rows.load(Ordering::Relaxed);
        let hd = t.cols.load(Ordering::Relaxed);
        let gqa = t.block.load(Ordering::Relaxed);
        let total_t = t.t_len.load(Ordering::Relaxed);
        let start_t = t.stride.load(Ordering::Relaxed);
        let kv_dim = t.out_stride.load(Ordering::Relaxed);
        let is_q8 = t.multi_is_q8.load(Ordering::Relaxed) != 0;
        let n_kh = n_qh / gqa;
        let q = core::slice::from_raw_parts(t.xq.load(Ordering::Relaxed) as *const f32, n_qh * hd);
        let attn_scale = f32::from_bits(t.xs.load(Ordering::Relaxed) as u32);
        let out_ptr = t.out.load(Ordering::Relaxed) as *mut f32;
        if is_q8 {
            let k_q = core::slice::from_raw_parts(t.w_data.load(Ordering::Relaxed) as *const i8, total_t * kv_dim);
            let v_q = core::slice::from_raw_parts(t.w_scales.load(Ordering::Relaxed) as *const i8, total_t * kv_dim);
            let k_s = core::slice::from_raw_parts(t.multi_w_data[0].load(Ordering::Relaxed) as *const f32, total_t * n_kh);
            let v_s = core::slice::from_raw_parts(t.multi_w_data[1].load(Ordering::Relaxed) as *const f32, total_t * n_kh);
            loop {
                let qh = t.next_row.fetch_add(1, Ordering::Relaxed);
                if qh >= n_qh {
                    break;
                }
                let kh = qh / gqa;
                let qs = &q[qh * hd..(qh + 1) * hd];
                let ao = core::slice::from_raw_parts_mut(out_ptr.add(qh * hd), hd);
                online_softmax_attn_q8(qs, k_q, k_s, v_q, v_s, start_t, total_t, kv_dim, n_kh, kh, hd, attn_scale, ao);
            }
        } else {
            let k_cache = core::slice::from_raw_parts(t.w_data.load(Ordering::Relaxed) as *const f32, total_t * kv_dim);
            let v_cache = core::slice::from_raw_parts(t.w_scales.load(Ordering::Relaxed) as *const f32, total_t * kv_dim);
            loop {
                let qh = t.next_row.fetch_add(1, Ordering::Relaxed);
                if qh >= n_qh {
                    break;
                }
                let kh = qh / gqa;
                let qs = &q[qh * hd..(qh + 1) * hd];
                let ao = core::slice::from_raw_parts_mut(out_ptr.add(qh * hd), hd);
                online_softmax_attn_f32(qs, k_cache, v_cache, start_t, total_t, kv_dim, kh, hd, attn_scale, ao);
            }
        }
    }
}

pub fn mt_exec_prefill_attn() {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
    unsafe {
        use core::sync::atomic::Ordering;
        let t = &crate::mt::TASK;
        let t_len = t.rows.load(Ordering::Relaxed);
        let hd = t.cols.load(Ordering::Relaxed);
        let gqa = t.block.load(Ordering::Relaxed);
        let kv_before = t.t_len.load(Ordering::Relaxed);
        let n_qh = t.stride.load(Ordering::Relaxed);
        let kv_dim = t.out_stride.load(Ordering::Relaxed);
        let is_q8 = t.multi_is_q8.load(Ordering::Relaxed) != 0;
        let max_t = kv_before + t_len;
        let q_dim = n_qh * hd;
        let q = core::slice::from_raw_parts(t.xq.load(Ordering::Relaxed) as *const f32, t_len * q_dim);
        let attn_scale = f32::from_bits(t.xs.load(Ordering::Relaxed) as u32);
        let window = t.xb.load(Ordering::Relaxed);
        let out_ptr = t.out.load(Ordering::Relaxed) as *mut f32;
        let n_kh = n_qh / gqa;
        let total_items = t_len * n_kh;
        if is_q8 {
            let k_q = core::slice::from_raw_parts(t.w_data.load(Ordering::Relaxed) as *const i8, max_t * kv_dim);
            let v_q = core::slice::from_raw_parts(t.w_scales.load(Ordering::Relaxed) as *const i8, max_t * kv_dim);
            let k_s = core::slice::from_raw_parts(t.multi_w_data[0].load(Ordering::Relaxed) as *const f32, max_t * n_kh);
            let v_s = core::slice::from_raw_parts(t.multi_w_data[1].load(Ordering::Relaxed) as *const f32, max_t * n_kh);
            if window == 0 && gqa == 4 && n_kh == 1 && t_len >= 2 {
                loop {
                    let i0 = t.next_row.fetch_add(2, Ordering::Relaxed);
                    if i0 >= t_len {
                        break;
                    }
                    if i0 + 2 <= t_len {
                        let q2 = &q[i0 * q_dim..(i0 + 2) * q_dim];
                        let ao2 = core::slice::from_raw_parts_mut(out_ptr.add(i0 * q_dim), 2 * q_dim);
                        online_softmax_gqa4_q8_2rows(q2, k_q, k_s, v_q, v_s, kv_before, i0, hd, attn_scale, ao2);
                    } else {
                        let row_total_t = kv_before + i0 + 1;
                        let qi = &q[i0 * q_dim..(i0 + 1) * q_dim];
                        let aoi = core::slice::from_raw_parts_mut(out_ptr.add(i0 * q_dim), q_dim);
                        online_softmax_gqa_q8_slices(qi, k_q, k_s, v_q, v_s, 0, row_total_t, kv_dim, 1, 0, 4, hd, attn_scale, aoi);
                    }
                }
            } else {
                loop {
                    let item = t.next_row.fetch_add(1, Ordering::Relaxed);
                    if item >= total_items {
                        break;
                    }
                    let i = item / n_kh;
                    let kh = item % n_kh;
                    let row_total_t = kv_before + i + 1;
                    let start_t = if window > 0 && row_total_t > window {
                        row_total_t - window
                    } else {
                        0
                    };
                    let qi = &q[i * q_dim..(i + 1) * q_dim];
                    let aoi = core::slice::from_raw_parts_mut(out_ptr.add(i * q_dim), q_dim);
                    online_softmax_gqa_q8_slices(qi, k_q, k_s, v_q, v_s, start_t, row_total_t, kv_dim, n_kh, kh, gqa, hd, attn_scale, aoi);
                }
            }
        } else {
            let k_cache = core::slice::from_raw_parts(t.w_data.load(Ordering::Relaxed) as *const f32, max_t * kv_dim);
            let v_cache = core::slice::from_raw_parts(t.w_scales.load(Ordering::Relaxed) as *const f32, max_t * kv_dim);
            loop {
                let item = t.next_row.fetch_add(1, Ordering::Relaxed);
                if item >= total_items {
                    break;
                }
                let i = item / n_kh;
                let kh = item % n_kh;
                let row_total_t = kv_before + i + 1;
                let start_t = if window > 0 && row_total_t > window {
                    row_total_t - window
                } else {
                    0
                };
                let qi = &q[i * q_dim..(i + 1) * q_dim];
                let aoi = core::slice::from_raw_parts_mut(out_ptr.add(i * q_dim), q_dim);
                online_softmax_gqa_f32(qi, k_cache, v_cache, start_t, row_total_t, kv_dim, kh, gqa, hd, attn_scale, aoi);
            }
        }
    }
}

fn matvec_multi_preq(
    store: &Store,
    ts: &[&TensorInfo],
    x: &[f32],
    xq: &[i8],
    xs: &[f32],
    xb: &[f32],
    outs: &mut [&mut [f32]],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
    {
        let nw = crate::mt::active_workers();
        if nw > 0 && ts.len() >= 2 && ts.len() <= 3 {
            let dt = ts[0].dtype;
            let cols = ts[0].cols();
            let same_dt = ts.iter().all(|t| t.dtype == dt && t.cols() == cols);
            if same_dt && (dt == DType::Q4_0 || (dt == DType::Q8 && ts.iter().all(|t| t.block == ts[0].block && t.block % 32 == 0))) {
                use core::sync::atomic::Ordering;
                let tk = &crate::mt::TASK;
                tk.kind.store(crate::mt::JOB_MULTI_MATVEC, Ordering::Relaxed);
                tk.multi_count.store(ts.len() as u32, Ordering::Relaxed);
                tk.multi_is_q8.store(if dt == DType::Q8 { 1 } else { 0 }, Ordering::Relaxed);
                tk.cols.store(cols, Ordering::Relaxed);
                tk.block.store(ts[0].block, Ordering::Relaxed);
                tk.xq.store(xq.as_ptr() as usize, Ordering::Relaxed);
                tk.xs.store(xs.as_ptr() as usize, Ordering::Relaxed);
                tk.xb.store(xb.as_ptr() as usize, Ordering::Relaxed);
                for i in 0..ts.len() {
                    tk.multi_rows[i].store(ts[i].rows(), Ordering::Relaxed);
                    if dt == DType::Q4_0 {
                        let (data, scales, _, _, _) = store.q4_0_view(ts[i]);
                        tk.multi_w_data[i].store(data.as_ptr() as usize, Ordering::Relaxed);
                        tk.multi_w_scales[i].store(scales.as_ptr() as usize, Ordering::Relaxed);
                    } else if let crate::kernels::Mat::Q8 { q, scales, .. } = store.mat(ts[i]) {
                        tk.multi_w_data[i].store(q.as_ptr() as usize, Ordering::Relaxed);
                        tk.multi_w_scales[i].store(scales.as_ptr() as usize, Ordering::Relaxed);
                    }
                    tk.multi_out[i].store(outs[i].as_mut_ptr() as usize, Ordering::Relaxed);
                }
                crate::mt::dispatch_and_wait(nw);
                return;
            }
        }
    }
    for i in 0..ts.len() {
        matvec_preq(store, ts[i], x, xq, xs, xb, outs[i]);
    }
}

fn matmul_batch_multi_preq(
    store: &Store,
    ts: &[&TensorInfo],
    t_len: usize,
    x: &[f32],
    xq: &[i8],
    xs: &[f32],
    xb: &[f32],
    outs: &mut [&mut [f32]],
) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
    {
        let nw = crate::mt::active_workers();
        if nw > 0 && ts.len() >= 2 && ts.len() <= 3 {
            let dt = ts[0].dtype;
            let cols = ts[0].cols();
            let same_dt = ts.iter().all(|t| t.dtype == dt && t.cols() == cols);
            if same_dt && (dt == DType::Q4_0 || (dt == DType::Q8 && ts.iter().all(|t| t.block == ts[0].block && t.block % 32 == 0))) {
                use core::sync::atomic::Ordering;
                let tk = &crate::mt::TASK;
                tk.kind.store(crate::mt::JOB_MULTI_BATCH, Ordering::Relaxed);
                tk.multi_count.store(ts.len() as u32, Ordering::Relaxed);
                tk.multi_is_q8.store(if dt == DType::Q8 { 1 } else { 0 }, Ordering::Relaxed);
                tk.cols.store(cols, Ordering::Relaxed);
                tk.block.store(ts[0].block, Ordering::Relaxed);
                tk.t_len.store(t_len, Ordering::Relaxed);
                tk.stride.store(cols, Ordering::Relaxed);
                tk.xq.store(xq.as_ptr() as usize, Ordering::Relaxed);
                tk.xs.store(xs.as_ptr() as usize, Ordering::Relaxed);
                tk.xb.store(xb.as_ptr() as usize, Ordering::Relaxed);
                for i in 0..ts.len() {
                    tk.multi_rows[i].store(ts[i].rows(), Ordering::Relaxed);
                    if dt == DType::Q4_0 {
                        let (data, scales, _, _, _) = store.q4_0_view(ts[i]);
                        tk.multi_w_data[i].store(data.as_ptr() as usize, Ordering::Relaxed);
                        tk.multi_w_scales[i].store(scales.as_ptr() as usize, Ordering::Relaxed);
                    } else if let crate::kernels::Mat::Q8 { q, scales, .. } = store.mat(ts[i]) {
                        tk.multi_w_data[i].store(q.as_ptr() as usize, Ordering::Relaxed);
                        tk.multi_w_scales[i].store(scales.as_ptr() as usize, Ordering::Relaxed);
                    }
                    tk.multi_out[i].store(outs[i].as_mut_ptr() as usize, Ordering::Relaxed);
                }
                crate::mt::dispatch_and_wait(nw);
                return;
            }
        }
    }
    for i in 0..ts.len() {
        matmul_batch_preq(store, ts[i], t_len, x, xq, xs, xb, outs[i]);
    }
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
fn mt_dispatch_matvec_q4(
    nw: u32,
    data: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xs: &[f32],
    xb: &[f32],
    out: &mut [f32],
) {
    use core::sync::atomic::Ordering;
    let t = &crate::mt::TASK;
    t.kind.store(crate::mt::JOB_Q4_MATVEC, Ordering::Relaxed);
    t.rows.store(rows, Ordering::Relaxed);
    t.cols.store(cols, Ordering::Relaxed);
    t.w_data.store(data.as_ptr() as usize, Ordering::Relaxed);
    t.w_scales.store(scales.as_ptr() as usize, Ordering::Relaxed);
    t.xq.store(xq.as_ptr() as usize, Ordering::Relaxed);
    t.xs.store(xs.as_ptr() as usize, Ordering::Relaxed);
    t.xb.store(xb.as_ptr() as usize, Ordering::Relaxed);
    t.out.store(out.as_mut_ptr() as usize, Ordering::Relaxed);
    crate::mt::dispatch_and_wait(nw);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
fn mt_dispatch_matvec_q8(
    nw: u32,
    q: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block: usize,
    xq: &[i8],
    xs: &[f32],
    out: &mut [f32],
) {
    use core::sync::atomic::Ordering;
    let t = &crate::mt::TASK;
    t.kind.store(crate::mt::JOB_Q8_MATVEC, Ordering::Relaxed);
    t.rows.store(rows, Ordering::Relaxed);
    t.cols.store(cols, Ordering::Relaxed);
    t.block.store(block, Ordering::Relaxed);
    t.w_data.store(q.as_ptr() as usize, Ordering::Relaxed);
    t.w_scales.store(scales.as_ptr() as usize, Ordering::Relaxed);
    t.xq.store(xq.as_ptr() as usize, Ordering::Relaxed);
    t.xs.store(xs.as_ptr() as usize, Ordering::Relaxed);
    t.out.store(out.as_mut_ptr() as usize, Ordering::Relaxed);
    crate::mt::dispatch_and_wait(nw);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
#[allow(clippy::too_many_arguments)]
fn mt_dispatch_batch_q4(
    nw: u32,
    data: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    t_len: usize,
    xq: &[i8],
    xs: &[f32],
    xb: &[f32],
    xq_stride: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    use core::sync::atomic::Ordering;
    let t = &crate::mt::TASK;
    t.kind.store(crate::mt::JOB_Q4_BATCH, Ordering::Relaxed);
    t.rows.store(rows, Ordering::Relaxed);
    t.cols.store(cols, Ordering::Relaxed);
    t.t_len.store(t_len, Ordering::Relaxed);
    t.stride.store(xq_stride, Ordering::Relaxed);
    t.out_stride.store(out_stride, Ordering::Relaxed);
    t.w_data.store(data.as_ptr() as usize, Ordering::Relaxed);
    t.w_scales.store(scales.as_ptr() as usize, Ordering::Relaxed);
    t.xq.store(xq.as_ptr() as usize, Ordering::Relaxed);
    t.xs.store(xs.as_ptr() as usize, Ordering::Relaxed);
    t.xb.store(xb.as_ptr() as usize, Ordering::Relaxed);
    t.out.store(out.as_mut_ptr() as usize, Ordering::Relaxed);
    crate::mt::dispatch_and_wait(nw);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
#[allow(clippy::too_many_arguments)]
fn mt_dispatch_batch_q8(
    nw: u32,
    q: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block: usize,
    t_len: usize,
    xq: &[i8],
    xs: &[f32],
    xq_stride: usize,
    out: &mut [f32],
    out_stride: usize,
) {
    use core::sync::atomic::Ordering;
    let t = &crate::mt::TASK;
    t.kind.store(crate::mt::JOB_Q8_BATCH, Ordering::Relaxed);
    t.rows.store(rows, Ordering::Relaxed);
    t.cols.store(cols, Ordering::Relaxed);
    t.block.store(block, Ordering::Relaxed);
    t.t_len.store(t_len, Ordering::Relaxed);
    t.stride.store(xq_stride, Ordering::Relaxed);
    t.out_stride.store(out_stride, Ordering::Relaxed);
    t.w_data.store(q.as_ptr() as usize, Ordering::Relaxed);
    t.w_scales.store(scales.as_ptr() as usize, Ordering::Relaxed);
    t.xq.store(xq.as_ptr() as usize, Ordering::Relaxed);
    t.xs.store(xs.as_ptr() as usize, Ordering::Relaxed);
    t.out.store(out.as_mut_ptr() as usize, Ordering::Relaxed);
    crate::mt::dispatch_and_wait(nw);
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
fn mt_dispatch_argmax_q4(
    nw: u32,
    data: &[u8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    xq: &[i8],
    xs: &[f32],
    xb: &[f32],
) -> (u32, f32) {
    use core::sync::atomic::Ordering;
    let t = &crate::mt::TASK;
    t.kind.store(crate::mt::JOB_Q4_ARGMAX, Ordering::Relaxed);
    t.rows.store(rows, Ordering::Relaxed);
    t.cols.store(cols, Ordering::Relaxed);
    t.w_data.store(data.as_ptr() as usize, Ordering::Relaxed);
    t.w_scales.store(scales.as_ptr() as usize, Ordering::Relaxed);
    t.xq.store(xq.as_ptr() as usize, Ordering::Relaxed);
    t.xs.store(xs.as_ptr() as usize, Ordering::Relaxed);
    t.xb.store(xb.as_ptr() as usize, Ordering::Relaxed);
    crate::mt::dispatch_and_wait(nw);
    let mut best_id = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for i in 0..=(nw as usize) {
        let v = f32::from_bits(t.argmax_val[i].load(Ordering::Relaxed));
        if v > best_v {
            best_v = v;
            best_id = t.argmax_id[i].load(Ordering::Relaxed);
        }
    }
    (best_id, best_v)
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128", target_feature = "atomics"))]
fn mt_dispatch_argmax_q8(
    nw: u32,
    q: &[i8],
    scales: &[f32],
    rows: usize,
    cols: usize,
    block: usize,
    xq: &[i8],
    xs: &[f32],
) -> (u32, f32) {
    use core::sync::atomic::Ordering;
    let t = &crate::mt::TASK;
    t.kind.store(crate::mt::JOB_Q8_ARGMAX, Ordering::Relaxed);
    t.rows.store(rows, Ordering::Relaxed);
    t.cols.store(cols, Ordering::Relaxed);
    t.block.store(block, Ordering::Relaxed);
    t.w_data.store(q.as_ptr() as usize, Ordering::Relaxed);
    t.w_scales.store(scales.as_ptr() as usize, Ordering::Relaxed);
    t.xq.store(xq.as_ptr() as usize, Ordering::Relaxed);
    t.xs.store(xs.as_ptr() as usize, Ordering::Relaxed);
    crate::mt::dispatch_and_wait(nw);
    let mut best_id = 0u32;
    let mut best_v = f32::NEG_INFINITY;
    for i in 0..=(nw as usize) {
        let v = f32::from_bits(t.argmax_val[i].load(Ordering::Relaxed));
        if v > best_v {
            best_v = v;
            best_id = t.argmax_id[i].load(Ordering::Relaxed);
        }
    }
    (best_id, best_v)
}
