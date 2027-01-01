//! Compiles both quantized models into 64-byte-aligned `.kevala` (KVLA) packs:
//!   1. `output/gemma3-270m-q4_0.kevala`  (from unsloth/gemma-3-270m-it BF16 safetensors)
//!   2. `output/lfm25-350m-q4km.kevala`   (from LiquidAI/LFM2.5-350M-Q4_K_M.gguf)
//! Then loads BOTH `.kevala` packs directly from disk (zero re-quantization / repacking)
//! and benchmarks `raft` and `lsm` with AVX2 kernels, batched prefill, and threads=1 / 2.

use kevala::json::Value;
use std::collections::HashMap;
use std::fs;
use std::time::Instant;

const ALIGN: usize = 64;
const BLOCK_Q8: usize = 32;
const QK_K: usize = 256;

fn align_up(n: usize) -> usize {
    (n + ALIGN - 1) & !(ALIGN - 1)
}

#[derive(Clone, Debug)]
struct KTensor {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    offset: usize,
    size: usize,
    block: usize,
    scales_offset: usize,
    scales_size: usize,
}

struct KvlaPack {
    bytes: Vec<u8>,
    tensors: HashMap<String, KTensor>,
}

impl KvlaPack {
    fn write(
        out_path: &str,
        arch: &str,
        quant_label: &str,
        config_json: &str,
        entries: Vec<(String, String, Vec<usize>, usize, Vec<u8>, Vec<u8>)>,
    ) -> usize {
        let mut cursor = 0usize;
        let mut metas = Vec::with_capacity(entries.len());
        let mut payloads = Vec::with_capacity(entries.len());
        for (name, dtype, shape, block, data, scales) in entries {
            let offset = cursor;
            let size = data.len();
            cursor = align_up(cursor + size);
            let (scales_offset, scales_size) = if !scales.is_empty() {
                let so = cursor;
                let ss = scales.len();
                cursor = align_up(cursor + ss);
                (so, ss)
            } else {
                (0, 0)
            };
            let shape_s: Vec<String> = shape.iter().map(|d| d.to_string()).collect();
            metas.push(format!(
                r#"{{"name":"{name}","dtype":"{dtype}","shape":[{}],"offset":{offset},"size":{size},"block":{block},"scales_offset":{scales_offset},"scales_size":{scales_size}}}"#,
                shape_s.join(",")
            ));
            payloads.push((offset, data, scales_offset, scales));
        }
        let header_json = format!(
            r#"{{"format":"kevala","version":1,"model":{{"arch":"{arch}","quant":"{quant_label}"}},"config":{config_json},"tensors":[{}]}}"#,
            metas.join(",")
        );
        let hbytes = header_json.as_bytes();
        let data_start = align_up(16 + hbytes.len());
        let total = data_start + cursor;
        let mut out = vec![0u8; total];
        out[0..4].copy_from_slice(b"KVLA");
        out[4..8].copy_from_slice(&1u32.to_le_bytes());
        out[8..12].copy_from_slice(&(hbytes.len() as u32).to_le_bytes());
        out[12..16].copy_from_slice(&0u32.to_le_bytes());
        out[16..16 + hbytes.len()].copy_from_slice(hbytes);
        for (off, data, soff, scales) in payloads {
            out[data_start + off..data_start + off + data.len()].copy_from_slice(&data);
            if !scales.is_empty() {
                out[data_start + soff..data_start + soff + scales.len()].copy_from_slice(&scales);
            }
        }
        fs::write(out_path, &out).expect("write .kevala");
        out.len()
    }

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
            let dtype = tv.get("dtype").and_then(Value::as_str).unwrap().to_string();
            let shape = tv
                .get("shape")
                .and_then(Value::as_array)
                .unwrap()
                .iter()
                .map(|x| x.as_usize().unwrap())
                .collect();
            let offset = data_start + tv.get("offset").and_then(Value::as_usize).unwrap();
            let size = tv.get("size").and_then(Value::as_usize).unwrap();
            let block = tv.get("block").and_then(Value::as_usize).unwrap();
            let so_raw = tv.get("scales_offset").and_then(Value::as_usize).unwrap();
            let ss = tv.get("scales_size").and_then(Value::as_usize).unwrap();
            let scales_offset = if ss > 0 { data_start + so_raw } else { 0 };
            tensors.insert(
                name.clone(),
                KTensor { name, dtype, shape, offset, size, block, scales_offset, scales_size: ss },
            );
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
        Q40Mat { rows, cols, bpr: cols / BLOCK_Q8, data, scales }
    }

    fn qk_mat(&self, name: &str) -> QKMat {
        let t = &self.tensors[name];
        let rows = t.shape[0];
        let cols = t.shape[1];
        let ty = match t.dtype.as_str() {
            "q4_k" => KType::Q4K,
            "q6_k" => KType::Q6K,
            other => panic!("unexpected dtype {other} for {name}"),
        };
        QKMat { rows, cols, ty, bytes: self.bytes[t.offset..t.offset + t.size].to_vec() }
    }
}

// ============================================================
// Compile step 1: Gemma 3 270M BF16 safetensors -> q4_0.kevala
// ============================================================
fn bf16_to_f32(b0: u8, b1: u8) -> f32 {
    f32::from_bits((u16::from_le_bytes([b0, b1]) as u32) << 16)
}

fn compile_gemma_q4_0(st_path: &str, out_path: &str) {
    let t0 = Instant::now();
    let bytes = fs::read(st_path).expect("read gemma safetensors");
    let hlen = u64::from_le_bytes(bytes[0..8].try_into().unwrap()) as usize;
    let hstr = std::str::from_utf8(&bytes[8..8 + hlen]).unwrap();
    let header = Value::parse(hstr).unwrap();
    let data_start = 8 + hlen;

    let mut keys: Vec<String> = match &header {
        Value::Object(es) => es.iter().filter(|(k, _)| k != "__metadata__").map(|(k, _)| k.clone()).collect(),
        _ => panic!("bad st header"),
    };
    keys.sort();

    let mut entries = Vec::with_capacity(keys.len());
    for k in keys {
        let tv = header.get(&k).unwrap();
        let dtype = tv.get("dtype").and_then(Value::as_str).unwrap();
        let shape: Vec<usize> = tv.get("shape").and_then(Value::as_array).unwrap().iter().map(|x| x.as_usize().unwrap()).collect();
        let offs = tv.get("data_offsets").and_then(Value::as_array).unwrap();
        let raw = &bytes[data_start + offs[0].as_usize().unwrap()..data_start + offs[1].as_usize().unwrap()];
        let vals: Vec<f32> = match dtype {
            "BF16" => raw.chunks_exact(2).map(|c| bf16_to_f32(c[0], c[1])).collect(),
            "F32" => raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect(),
            o => panic!("unexpected {o}"),
        };
        let force_f32 = k.contains("norm");
        if !force_f32 && shape.len() == 2 && shape[1] % BLOCK_Q8 == 0 {
            let (rows, cols) = (shape[0], shape[1]);
            let bpr = cols / BLOCK_Q8;
            let mut qbytes = vec![0u8; rows * bpr * 16];
            let mut sbytes = Vec::with_capacity(rows * bpr * 4);
            for r in 0..rows {
                let row = &vals[r * cols..(r + 1) * cols];
                for b in 0..bpr {
                    let blk = &row[b * BLOCK_Q8..(b + 1) * BLOCK_Q8];
                    let mut mx = 0.0f32;
                    for &v in blk {
                        let a = v.abs();
                        if a > mx { mx = a; }
                    }
                    let s = if mx == 0.0 { 0.0 } else { mx / 7.0 };
                    let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
                    sbytes.extend_from_slice(&s.to_le_bytes());
                    let dst = &mut qbytes[(r * bpr + b) * 16..(r * bpr + b + 1) * 16];
                    for i in 0..16 {
                        let q0 = (blk[i] * inv).round().clamp(-8.0, 7.0) as i8;
                        let q1 = (blk[i + 16] * inv).round().clamp(-8.0, 7.0) as i8;
                        dst[i] = ((q0 + 8) as u8) | (((q1 + 8) as u8) << 4);
                    }
                }
            }
            entries.push((k, "q4_0".into(), shape, BLOCK_Q8, qbytes, sbytes));
        } else {
            let mut fbytes = Vec::with_capacity(vals.len() * 4);
            for v in vals {
                fbytes.extend_from_slice(&v.to_le_bytes());
            }
            entries.push((k, "f32".into(), shape, 0, fbytes, Vec::new()));
        }
    }
    let n = entries.len();
    let sz = KvlaPack::write(out_path, "gemma3_text", "q4_0_split", r#"{"vocab_size":262144}"#, entries);
    println!("Compiled gemma3-270m-q4_0.kevala: {:.2} MiB ({n} tensors) in {:.1} ms", sz as f64 / 1048576.0, t0.elapsed().as_secs_f64() * 1000.0);
}

// ============================================================
// Compile step 2: LFM2.5-350M-Q4_K_M.gguf -> q4km.kevala
// ============================================================
fn compile_lfm_q4km(gguf_path: &str, out_path: &str) {
    let t0 = Instant::now();
    let data = fs::read(gguf_path).expect("read gguf");
    assert_eq!(&data[0..4], b"GGUF");
    let mut pos = 4usize;
    let ru32 = |d: &[u8], p: &mut usize| -> u32 { let v = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap()); *p += 4; v };
    let ru64 = |d: &[u8], p: &mut usize| -> u64 { let v = u64::from_le_bytes(d[*p..*p + 8].try_into().unwrap()); *p += 8; v };
    let rstr = |d: &[u8], p: &mut usize| -> String { let n = ru64(d, p) as usize; let s = std::str::from_utf8(&d[*p..*p + n]).unwrap().to_string(); *p += n; s };
    fn skip(d: &[u8], p: &mut usize, t: u32) {
        match t {
            0 | 1 | 7 => *p += 1,
            2 | 3 => *p += 2,
            4 | 5 | 6 => *p += 4,
            10 | 11 | 12 => *p += 8,
            8 => { let n = u64::from_le_bytes(d[*p..*p + 8].try_into().unwrap()) as usize; *p += 8 + n; }
            9 => {
                let et = u32::from_le_bytes(d[*p..*p + 4].try_into().unwrap());
                let ln = u64::from_le_bytes(d[*p + 4..*p + 12].try_into().unwrap()) as usize;
                *p += 12;
                for _ in 0..ln { skip(d, p, et); }
            }
            _ => panic!("unknown gguf val type {t}"),
        }
    }
    let _ver = ru32(&data, &mut pos);
    let n_tensors = ru64(&data, &mut pos) as usize;
    let n_kv = ru64(&data, &mut pos) as usize;
    let mut g_align = 32usize;
    for _ in 0..n_kv {
        let k = rstr(&data, &mut pos);
        let t = ru32(&data, &mut pos);
        if k == "general.alignment" && t == 4 { g_align = ru32(&data, &mut pos) as usize; } else { skip(&data, &mut pos, t); }
    }
    let mut metas = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = rstr(&data, &mut pos);
        let nd = ru32(&data, &mut pos) as usize;
        let mut dims = [1usize; 4];
        for i in 0..nd { dims[i] = ru64(&data, &mut pos) as usize; }
        let tt = ru32(&data, &mut pos);
        let off = ru64(&data, &mut pos) as usize;
        let cols = dims[0];
        let rows = if nd >= 2 { dims[1] } else { 1 };
        let (dt, block, nb) = match tt {
            0 => ("f32", 0usize, rows * cols * 4),
            12 => ("q4_k", QK_K, rows * (cols / QK_K) * 144),
            14 => ("q6_k", QK_K, rows * (cols / QK_K) * 210),
            _ => panic!("unsupported ggml type {tt}"),
        };
        let shape = if nd >= 2 { vec![rows, cols] } else { vec![cols] };
        metas.push((name, dt.to_string(), shape, block, off, nb));
    }
    let data_start = (pos + g_align - 1) & !(g_align - 1);
    let mut entries = Vec::with_capacity(metas.len());
    for (name, dt, shape, block, off, nb) in metas {
        let raw = data[data_start + off..data_start + off + nb].to_vec();
        entries.push((name, dt, shape, block, raw, Vec::new()));
    }
    let n = entries.len();
    let sz = KvlaPack::write(out_path, "lfm2", "q4_k_m", r#"{"vocab_size":65536}"#, entries);
    println!("Compiled lfm25-350m-q4km.kevala: {:.2} MiB ({n} tensors) in {:.1} ms", sz as f64 / 1048576.0, t0.elapsed().as_secs_f64() * 1000.0);
}

// ============================================================
// Shared helpers
// ============================================================
#[inline(always)]
fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h >> 15) as u32) << 31;
    let exp = ((h >> 10) & 0x1f) as u32;
    let mant = (h & 0x03ff) as u32;
    let bits = if exp == 0 {
        if mant == 0 { sign } else {
            let mut m = mant; let mut e = 1i32;
            while (m & 0x0400) == 0 { m <<= 1; e -= 1; }
            m &= 0x03ff;
            sign | (((127 - 15 + e) as u32) << 23) | (m << 13)
        }
    } else if exp == 31 { sign | (0xff << 23) | (mant << 13) }
    else { sign | ((exp + 127 - 15) << 23) | (mant << 13) };
    f32::from_bits(bits)
}

#[inline]
fn quantize_act_q8(x: &[f32], xq: &mut [i8], xs: &mut [f32], x_bsum: &mut [i32]) {
    let nb = x.len() / BLOCK_Q8;
    for b in 0..nb {
        let xb = &x[b * BLOCK_Q8..(b + 1) * BLOCK_Q8];
        let mut mx = 0.0f32;
        for &v in xb { let a = v.abs(); if a > mx { mx = a; } }
        let s = if mx == 0.0 { 0.0 } else { mx / 127.0 };
        let inv = if s == 0.0 { 0.0 } else { 1.0 / s };
        xs[b] = s;
        let xqb = &mut xq[b * BLOCK_Q8..(b + 1) * BLOCK_Q8];
        let mut bs = 0i32;
        for i in 0..BLOCK_Q8 {
            let q = (xb[i] * inv).round().clamp(-127.0, 127.0) as i8;
            xqb[i] = q;
            bs += q as i32;
        }
        x_bsum[b] = bs;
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
fn rms_norm(x: &[f32], w: &[f32], eps: f32, add_one: bool, out: &mut [f32]) {
    let n = w.len();
    let rows = x.len() / n;
    for r in 0..rows {
        let xr = &x[r * n..(r + 1) * n];
        let or = &mut out[r * n..(r + 1) * n];
        let mut ss = 0.0f32;
        for &v in xr { ss += v * v; }
        let inv = 1.0 / (ss / n as f32 + eps).sqrt();
        if add_one {
            for i in 0..n { or[i] = xr[i] * inv * (1.0 + w[i]); }
        } else {
            for i in 0..n { or[i] = xr[i] * inv * w[i]; }
        }
    }
}

#[inline] fn gelu_tanh(x: f32) -> f32 { 0.5 * x * (1.0 + (0.79788456 * (x + 0.044715 * x * x * x)).tanh()) }
#[inline] fn silu(x: f32) -> f32 { x / (1.0 + (-x).exp()) }

// ============================================================
// Gemma 3 270M Q4_0 AVX2 runner
// ============================================================
struct Q40Mat { rows: usize, cols: usize, bpr: usize, data: Vec<u8>, scales: Vec<f32> }
impl Q40Mat {
    fn row_dequant(&self, r: usize, out: &mut [f32]) {
        let rb = &self.data[r * self.bpr * 16..(r + 1) * self.bpr * 16];
        let rs = &self.scales[r * self.bpr..(r + 1) * self.bpr];
        for b in 0..self.bpr {
            let s = rs[b];
            let bd = &rb[b * 16..(b + 1) * 16];
            let dst = &mut out[b * BLOCK_Q8..(b + 1) * BLOCK_Q8];
            for i in 0..16 {
                dst[i] = ((bd[i] & 0x0f) as i32 - 8) as f32 * s;
                dst[i + 16] = ((bd[i] >> 4) as i32 - 8) as f32 * s;
            }
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    unsafe fn dot_row_avx2(&self, r: usize, xq: &[i8], xs: &[f32], xb: &[i32]) -> f32 {
        use std::arch::x86_64::*;
        let rb = self.data.as_ptr().add(r * self.bpr * 16);
        let rs = self.scales.as_ptr().add(r * self.bpr);
        let xp = xq.as_ptr() as *const __m256i;
        let xsp = xs.as_ptr();
        let xbp = xb.as_ptr();
        let mask_lo = _mm_set1_epi8(0x0f);
        let ones = _mm256_set1_epi16(1);
        let mut total = 0.0f32;
        for b in 0..self.bpr {
            let v = _mm_loadu_si128(rb.add(b * 16) as *const __m128i);
            let wq = _mm256_set_m128i(_mm_and_si128(_mm_srli_epi16(v, 4), mask_lo), _mm_and_si128(v, mask_lo));
            let xv = _mm256_loadu_si256(xp.add(b));
            let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(wq, xv), ones);
            let s4 = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
            let s2 = _mm_add_epi32(s4, _mm_srli_si128(s4, 8));
            let acc = _mm_cvtsi128_si32(_mm_add_epi32(s2, _mm_srli_si128(s2, 4)));
            total += (acc - 8 * *xbp.add(b)) as f32 * (*rs.add(b) * *xsp.add(b));
        }
        total
    }

    #[inline(always)]
    fn dot(&self, r: usize, xq: &[i8], xs: &[f32], xb: &[i32]) -> f32 {
        unsafe { self.dot_row_avx2(r, xq, xs, xb) }
    }

    fn matvec(&self, xq: &[i8], xs: &[f32], xb: &[i32], out: &mut [f32], nt: usize) {
        if nt <= 1 || self.rows < 512 {
            for r in 0..self.rows { out[r] = self.dot(r, xq, xs, xb); }
            return;
        }
        let ch = (self.rows + nt - 1) / nt;
        std::thread::scope(|s| {
            for (ti, os) in out.chunks_mut(ch).enumerate() {
                let r0 = ti * ch;
                s.spawn(move || for (i, ov) in os.iter_mut().enumerate() { *ov = self.dot(r0 + i, xq, xs, xb); });
            }
        });
    }

    fn matmul(&self, xq: &[i8], xs: &[f32], xb: &[i32], t: usize, out: &mut [f32], nt: usize) {
        let cols = self.cols; let bpr = self.bpr; let rows = self.rows;
        if nt <= 1 || t < 2 {
            for r in 0..rows {
                for ti in 0..t {
                    out[ti * rows + r] = self.dot(r, &xq[ti * cols..(ti + 1) * cols], &xs[ti * bpr..(ti + 1) * bpr], &xb[ti * bpr..(ti + 1) * bpr]);
                }
            }
            return;
        }
        let ch = (t + nt - 1) / nt;
        std::thread::scope(|s| {
            for (ci, os) in out.chunks_mut(ch * rows).enumerate() {
                let t0 = ci * ch; let tl = os.len() / rows;
                s.spawn(move || for ti in 0..tl {
                    let gt = t0 + ti;
                    let ot = &mut os[ti * rows..(ti + 1) * rows];
                    for r in 0..rows {
                        ot[r] = self.dot(r, &xq[gt * cols..(gt + 1) * cols], &xs[gt * bpr..(gt + 1) * bpr], &xb[gt * bpr..(gt + 1) * bpr]);
                    }
                });
            }
        });
    }
}

fn bench_gemma(path: &str) {
    let t0 = Instant::now();
    let pack = KvlaPack::load(path);
    let embed = pack.q4_0_mat("model.embed_tokens.weight");
    let final_norm = pack.f32_vec("model.norm.weight");
    struct GL { in_ln: Vec<f32>, q: Q40Mat, k: Q40Mat, v: Q40Mat, qn: Vec<f32>, kn: Vec<f32>, o: Q40Mat, post_a: Vec<f32>, pre_f: Vec<f32>, g: Q40Mat, u: Q40Mat, d: Q40Mat, post_f: Vec<f32> }
    let mut layers = Vec::with_capacity(18);
    for l in 0..18 {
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
    println!("\n=== kevala gemma3-270m-q4_0.kevala ({file_mib:.2} MiB, load={load_ms:.1} ms) ===");

    const GD: usize = 640; const GINTER: usize = 2048; const GNQ: usize = 4; const GNKV: usize = 1; const GHD: usize = 256; const GVAC: usize = 262144;
    let escale = (GD as f32).sqrt(); let ascale = 1.0 / (GHD as f32).sqrt();
    let rope_l = RopeTable::new(256, GHD, 10_000.0);
    let rope_g = RopeTable::new(256, GHD, 1_000_000.0);
    let mt = 128usize;
    let mut h = vec![0.0f32; mt * GD]; let mut xn = vec![0.0f32; mt * GD];
    let mut q = vec![0.0f32; mt * GNQ * GHD]; let mut k = vec![0.0f32; mt * GNKV * GHD]; let mut v = vec![0.0f32; mt * GNKV * GHD];
    let mut qn = vec![0.0f32; mt * GNQ * GHD]; let mut kn = vec![0.0f32; mt * GNKV * GHD]; let mut attn = vec![0.0f32; mt * GNQ * GHD];
    let mut proj = vec![0.0f32; mt * GD]; let mut gate = vec![0.0f32; mt * GINTER]; let mut up = vec![0.0f32; mt * GINTER]; let mut mlp = vec![0.0f32; mt * GD];
    let mut xq = vec![0i8; mt * GINTER]; let mut xs = vec![0.0f32; mt * (GINTER / BLOCK_Q8)]; let mut xb = vec![0i32; mt * (GINTER / BLOCK_Q8)];
    let mut logits = vec![0.0f32; GVAC];
    let mut kc: Vec<Vec<f32>> = (0..18).map(|_| Vec::with_capacity(256 * GHD)).collect();
    let mut vc: Vec<Vec<f32>> = (0..18).map(|_| Vec::with_capacity(256 * GHD)).collect();

    let g_raft: Vec<usize> = vec![2, 105, 2364, 107, 160773, 969, 672, 5433, 528, 886, 2822, 13315, 236761, 108, 236794, 16373, 4568, 187600, 236787, 799, 11141, 765, 236764, 506, 8575, 850, 2068, 496, 861, 4991, 531, 1061, 2263, 2212, 236764, 25017, 81806, 45671, 111433, 236751, 528, 10616, 531, 23073, 236764, 532, 71038, 506, 7234, 1186, 3622, 496, 8862, 99623, 62687, 625, 236761, 1637, 496, 84014, 99146, 653, 53528, 236764, 506, 8575, 2461, 2302, 68535, 532, 5161, 1230, 2148, 3532, 3097, 25716, 4241, 236761, 106, 107, 105, 4368, 107];
    let g_lsm: Vec<usize> = vec![2, 105, 2364, 107, 160773, 969, 672, 5433, 528, 886, 2822, 13315, 236761, 108, 236798, 13215, 236772, 99242, 7728, 603, 236862, 99242, 236787, 4568, 236772, 212169, 84039, 51697, 30726, 4903, 53350, 684, 173739, 28740, 528, 614, 528, 236772, 20624, 7065, 5010, 236764, 92550, 19372, 123448, 2639, 531, 13403, 236764, 532, 66486, 1091, 4323, 1695, 141023, 236761, 33438, 18774, 6439, 24837, 13403, 20838, 573, 9724, 13272, 236764, 3635, 1676, 50733, 7474, 3715, 1082, 603, 236862, 99242, 236761, 106, 107, 105, 4368, 107];

    for nt in [1usize, 2usize] {
        println!("  -- threads={nt} --");
        for (name, prompt) in [("raft", &g_raft), ("lsm", &g_lsm)] {
            for c in &mut kc { c.clear(); } for c in &mut vc { c.clear(); }
            let mut step = |toks: &[usize], pos0: usize| -> usize {
                let t = toks.len();
                for (ti, &tk) in toks.iter().enumerate() {
                    embed.row_dequant(tk, &mut h[ti * GD..(ti + 1) * GD]);
                    for val in &mut h[ti * GD..(ti + 1) * GD] { *val *= escale; }
                }
                let nb = GD / BLOCK_Q8; let an = GNQ * GHD; let anb = an / BLOCK_Q8; let inb = GINTER / BLOCK_Q8;
                for (l, lay) in layers.iter().enumerate() {
                    rms_norm(&h[..t * GD], &lay.in_ln, 1e-6, true, &mut xn[..t * GD]);
                    quantize_act_q8(&xn[..t * GD], &mut xq[..t * GD], &mut xs[..t * nb], &mut xb[..t * nb]);
                    if t == 1 {
                        lay.q.matvec(&xq[..GD], &xs[..nb], &xb[..nb], &mut q[..an], 1);
                        lay.k.matvec(&xq[..GD], &xs[..nb], &xb[..nb], &mut k[..GHD], 1);
                        lay.v.matvec(&xq[..GD], &xs[..nb], &xb[..nb], &mut v[..GHD], 1);
                    } else {
                        lay.q.matmul(&xq[..t * GD], &xs[..t * nb], &xb[..t * nb], t, &mut q[..t * an], nt);
                        lay.k.matmul(&xq[..t * GD], &xs[..t * nb], &xb[..t * nb], t, &mut k[..t * GHD], nt);
                        lay.v.matmul(&xq[..t * GD], &xs[..t * nb], &xb[..t * nb], t, &mut v[..t * GHD], nt);
                    }
                    let rp = if (l + 1) % 6 == 0 { &rope_g } else { &rope_l };
                    let mut sc = [0.0f32; 256];
                    for ti in 0..t {
                        rms_norm(&q[ti * an..(ti + 1) * an], &lay.qn, 1e-6, true, &mut qn[ti * an..(ti + 1) * an]);
                        rms_norm(&k[ti * GHD..(ti + 1) * GHD], &lay.kn, 1e-6, true, &mut kn[ti * GHD..(ti + 1) * GHD]);
                        let p = pos0 + ti;
                        for hh in 0..GNQ { rp.apply(&mut qn[ti * an + hh * GHD..ti * an + (hh + 1) * GHD], p); }
                        rp.apply(&mut kn[ti * GHD..(ti + 1) * GHD], p);
                        kc[l].extend_from_slice(&kn[ti * GHD..(ti + 1) * GHD]);
                        vc[l].extend_from_slice(&v[ti * GHD..(ti + 1) * GHD]);
                        let sl = p + 1;
                        for hh in 0..GNQ {
                            let qh = &qn[ti * an + hh * GHD..ti * an + (hh + 1) * GHD];
                            let mut mx = f32::NEG_INFINITY;
                            for tt in 0..sl {
                                let kh = &kc[l][tt * GHD..(tt + 1) * GHD];
                                let mut dot = 0.0f32;
                                for i in 0..GHD { dot += qh[i] * kh[i]; }
                                let sv = dot * ascale; sc[tt] = sv; if sv > mx { mx = sv; }
                            }
                            let mut den = 0.0f32;
                            for tt in 0..sl { let e = (sc[tt] - mx).exp(); sc[tt] = e; den += e; }
                            let inv = 1.0 / den;
                            let oh = &mut attn[ti * an + hh * GHD..ti * an + (hh + 1) * GHD];
                            oh.fill(0.0);
                            for tt in 0..sl {
                                let w = sc[tt] * inv;
                                let vh = &vc[l][tt * GHD..(tt + 1) * GHD];
                                for i in 0..GHD { oh[i] += w * vh[i]; }
                            }
                        }
                    }
                    quantize_act_q8(&attn[..t * an], &mut xq[..t * an], &mut xs[..t * anb], &mut xb[..t * anb]);
                    if t == 1 { lay.o.matvec(&xq[..an], &xs[..anb], &xb[..anb], &mut proj[..GD], 1); }
                    else { lay.o.matmul(&xq[..t * an], &xs[..t * anb], &xb[..t * anb], t, &mut proj[..t * GD], nt); }
                    rms_norm(&proj[..t * GD], &lay.post_a, 1e-6, true, &mut xn[..t * GD]);
                    for i in 0..t * GD { h[i] += xn[i]; }
                    rms_norm(&h[..t * GD], &lay.pre_f, 1e-6, true, &mut xn[..t * GD]);
                    quantize_act_q8(&xn[..t * GD], &mut xq[..t * GD], &mut xs[..t * nb], &mut xb[..t * nb]);
                    if t == 1 {
                        lay.g.matvec(&xq[..GD], &xs[..nb], &xb[..nb], &mut gate[..GINTER], 1);
                        lay.u.matvec(&xq[..GD], &xs[..nb], &xb[..nb], &mut up[..GINTER], 1);
                    } else {
                        lay.g.matmul(&xq[..t * GD], &xs[..t * nb], &xb[..t * nb], t, &mut gate[..t * GINTER], nt);
                        lay.u.matmul(&xq[..t * GD], &xs[..t * nb], &xb[..t * nb], t, &mut up[..t * GINTER], nt);
                    }
                    for i in 0..t * GINTER { gate[i] = gelu_tanh(gate[i]) * up[i]; }
                    quantize_act_q8(&gate[..t * GINTER], &mut xq[..t * GINTER], &mut xs[..t * inb], &mut xb[..t * inb]);
                    if t == 1 { lay.d.matvec(&xq[..GINTER], &xs[..inb], &xb[..inb], &mut mlp[..GD], 1); }
                    else { lay.d.matmul(&xq[..t * GINTER], &xs[..t * inb], &xb[..t * inb], t, &mut mlp[..t * GD], nt); }
                    rms_norm(&mlp[..t * GD], &lay.post_f, 1e-6, true, &mut xn[..t * GD]);
                    for i in 0..t * GD { h[i] += xn[i]; }
                }
                rms_norm(&h[(t - 1) * GD..t * GD], &final_norm, 1e-6, true, &mut xn[..GD]);
                quantize_act_q8(&xn[..GD], &mut xq[..GD], &mut xs[..nb], &mut xb[..nb]);
                embed.matvec(&xq[..GD], &xs[..nb], &xb[..nb], &mut logits, nt);
                let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                for (i, &val) in logits.iter().enumerate() { if val > bv { bv = val; bi = i; } }
                bi
            };
            let tp = Instant::now();
            let mut next = step(prompt, 0);
            let p_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let mut gen = vec![next];
            let td = Instant::now();
            let mut pos = prompt.len();
            while gen.len() < 36 && next != 1 && next != 106 {
                next = step(&[next], pos);
                gen.push(next); pos += 1;
            }
            let d_ms = td.elapsed().as_secs_f64() * 1000.0;
            let dt = (gen.len() - 1).max(1) as f64;
            println!("  [{name:4}] in={}t out={}t | prefill={p_ms:.0}ms | decode={d_ms:.0}ms ({:.1} tok/s) | total={:.0}ms | ids={gen:?}", prompt.len(), gen.len(), dt / (d_ms / 1000.0), p_ms + d_ms);
        }
    }
}

// ============================================================
// LFM2.5-350M Q4_K_M AVX2 runner
// ============================================================
#[derive(Clone, Copy)] enum KType { Q4K, Q6K }
struct QKMat { rows: usize, cols: usize, ty: KType, bytes: Vec<u8> }

#[inline(always)]
fn get_scale_min_k4(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 { (q[j] & 63, q[j + 4] & 63) }
    else { ((q[j + 4] & 0x0f) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4)) }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q4k_avx2(row: &[u8], xq: &[i8], xs: &[f32], xb: &[i32]) -> f32 {
    use std::arch::x86_64::*;
    let n_sb = row.len() / 144;
    let mask_lo = _mm256_set1_epi8(0x0f);
    let ones = _mm256_set1_epi16(1);
    let mut total = 0.0f32;
    for sb in 0..n_sb {
        let blk = &row[sb * 144..(sb + 1) * 144];
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let dmin = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let sc = &blk[4..16];
        let qs = blk.as_ptr().add(16);
        let xp = xq.as_ptr().add(sb * QK_K) as *const __m256i;
        let bb = sb * 8;
        let (mut ss, mut sm) = (0.0f32, 0.0f32);
        for c in 0..4 {
            let (sc0, m0) = get_scale_min_k4(c * 2, sc);
            let (sc1, m1) = get_scale_min_k4(c * 2 + 1, sc);
            let qv = _mm256_loadu_si256(qs.add(c * 32) as *const __m256i);
            let w0 = _mm256_and_si256(qv, mask_lo);
            let w1 = _mm256_and_si256(_mm256_srli_epi16(qv, 4), mask_lo);
            let p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(w0, _mm256_loadu_si256(xp.add(c * 2))), ones);
            let s40 = _mm_add_epi32(_mm256_castsi256_si128(p0), _mm256_extracti128_si256(p0, 1));
            let s20 = _mm_add_epi32(s40, _mm_srli_si128(s40, 8));
            let a0 = _mm_cvtsi128_si32(_mm_add_epi32(s20, _mm_srli_si128(s20, 4)));
            let p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(w1, _mm256_loadu_si256(xp.add(c * 2 + 1))), ones);
            let s41 = _mm_add_epi32(_mm256_castsi256_si128(p1), _mm256_extracti128_si256(p1, 1));
            let s21 = _mm_add_epi32(s41, _mm_srli_si128(s41, 8));
            let a1 = _mm_cvtsi128_si32(_mm_add_epi32(s21, _mm_srli_si128(s21, 4)));
            ss += (sc0 as f32 * a0 as f32) * xs[bb + c * 2] + (sc1 as f32 * a1 as f32) * xs[bb + c * 2 + 1];
            sm += (m0 as f32 * xb[bb + c * 2] as f32) * xs[bb + c * 2] + (m1 as f32 * xb[bb + c * 2 + 1] as f32) * xs[bb + c * 2 + 1];
        }
        total += d * ss - dmin * sm;
    }
    total
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn dot_q6k_avx2(row: &[u8], xq: &[i8], xs: &[f32]) -> f32 {
    use std::arch::x86_64::*;
    let n_sb = row.len() / 210;
    let mask_lo = _mm256_set1_epi8(0x0f);
    let mask_3 = _mm256_set1_epi8(0x03);
    let ones = _mm256_set1_epi16(1);
    let mut total = 0.0f32;
    for sb in 0..n_sb {
        let blk = &row[sb * 210..(sb + 1) * 210];
        let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
        let ql = blk.as_ptr(); let qh = blk.as_ptr().add(128); let sc = &blk[192..208];
        let xp = xq.as_ptr().add(sb * QK_K) as *const __m256i;
        let bb = sb * 8;
        let mut sba = 0.0f32;
        for half in 0..2 {
            let ql0 = _mm256_loadu_si256(ql.add(half * 64) as *const __m256i);
            let ql1 = _mm256_loadu_si256(ql.add(half * 64 + 32) as *const __m256i);
            let qhv = _mm256_loadu_si256(qh.add(half * 32) as *const __m256i);
            let qs = [
                _mm256_or_si256(_mm256_and_si256(ql0, mask_lo), _mm256_slli_epi16(_mm256_and_si256(qhv, mask_3), 4)),
                _mm256_or_si256(_mm256_and_si256(ql1, mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 2), mask_3), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql0, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 4), mask_3), 4)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(ql1, 4), mask_lo), _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(qhv, 6), mask_3), 4)),
            ];
            let sbase = half * 8;
            for j in 0..4 {
                let p32 = _mm256_madd_epi16(_mm256_maddubs_epi16(qs[j], _mm256_loadu_si256(xp.add(half * 4 + j))), ones);
                let lo = _mm256_castsi256_si128(p32); let hi = _mm256_extracti128_si256(p32, 1);
                let lo2 = _mm_add_epi32(lo, _mm_srli_si128(lo, 8));
                let a0 = _mm_cvtsi128_si32(_mm_add_epi32(lo2, _mm_srli_si128(lo2, 4)));
                let hi2 = _mm_add_epi32(hi, _mm_srli_si128(hi, 8));
                let a1 = _mm_cvtsi128_si32(_mm_add_epi32(hi2, _mm_srli_si128(hi2, 4)));
                let xs_ptr = xq.as_ptr().add(sb * QK_K + (half * 4 + j) * 32);
                let (mut x0, mut x1) = (0i32, 0i32);
                for k in 0..16 { x0 += *xs_ptr.add(k) as i32; x1 += *xs_ptr.add(k + 16) as i32; }
                sba += xs[bb + half * 4 + j] * ((sc[sbase + j * 2] as i8 as f32) * (a0 - 32 * x0) as f32 + (sc[sbase + j * 2 + 1] as i8 as f32) * (a1 - 32 * x1) as f32);
            }
        }
        total += d * sba;
    }
    total
}

impl QKMat {
    fn row_dequant_q6k(&self, r: usize, out: &mut [f32]) {
        let n_sb = self.cols / QK_K;
        let row = &self.bytes[r * n_sb * 210..(r + 1) * n_sb * 210];
        for sb in 0..n_sb {
            let blk = &row[sb * 210..(sb + 1) * 210];
            let d = f16_to_f32(u16::from_le_bytes([blk[208], blk[209]]));
            let (ql, qh, sc) = (&blk[0..128], &blk[128..192], &blk[192..208]);
            let dst = &mut out[sb * QK_K..(sb + 1) * QK_K];
            for half in 0..2 {
                let (qlh, qhh, sch, yh) = (&ql[half * 64..], &qh[half * 32..], &sc[half * 8..], &mut dst[half * 128..]);
                for l in 0..32 {
                    let is = l / 16;
                    yh[l] = d * (sch[is] as i8 as f32) * (((qlh[l] & 0x0f) | (((qhh[l] >> 0) & 3) << 4)) as i8 - 32) as f32;
                    yh[l + 32] = d * (sch[is + 2] as i8 as f32) * (((qlh[l + 32] & 0x0f) | (((qhh[l] >> 2) & 3) << 4)) as i8 - 32) as f32;
                    yh[l + 64] = d * (sch[is + 4] as i8 as f32) * (((qlh[l] >> 4) | (((qhh[l] >> 4) & 3) << 4)) as i8 - 32) as f32;
                    yh[l + 96] = d * (sch[is + 6] as i8 as f32) * (((qlh[l + 32] >> 4) | (((qhh[l] >> 6) & 3) << 4)) as i8 - 32) as f32;
                }
            }
        }
    }

    #[inline(always)]
    fn dot(&self, r: usize, xq: &[i8], xs: &[f32], xb: &[i32]) -> f32 {
        match self.ty {
            KType::Q4K => { let rb = (self.cols / QK_K) * 144; unsafe { dot_q4k_avx2(&self.bytes[r * rb..(r + 1) * rb], xq, xs, xb) } }
            KType::Q6K => { let rb = (self.cols / QK_K) * 210; unsafe { dot_q6k_avx2(&self.bytes[r * rb..(r + 1) * rb], xq, xs) } }
        }
    }

    fn matvec(&self, xq: &[i8], xs: &[f32], xb: &[i32], out: &mut [f32], nt: usize) {
        if nt <= 1 || self.rows < 512 {
            for r in 0..self.rows { out[r] = self.dot(r, xq, xs, xb); }
            return;
        }
        let ch = (self.rows + nt - 1) / nt;
        std::thread::scope(|s| {
            for (ti, os) in out.chunks_mut(ch).enumerate() {
                let r0 = ti * ch;
                s.spawn(move || for (i, ov) in os.iter_mut().enumerate() { *ov = self.dot(r0 + i, xq, xs, xb); });
            }
        });
    }

    fn matmul(&self, xq: &[i8], xs: &[f32], xb: &[i32], t: usize, out: &mut [f32], nt: usize) {
        let cols = self.cols; let bpr = cols / BLOCK_Q8; let rows = self.rows;
        if nt <= 1 || t < 2 {
            for r in 0..rows {
                for ti in 0..t {
                    out[ti * rows + r] = self.dot(r, &xq[ti * cols..(ti + 1) * cols], &xs[ti * bpr..(ti + 1) * bpr], &xb[ti * bpr..(ti + 1) * bpr]);
                }
            }
            return;
        }
        let ch = (t + nt - 1) / nt;
        std::thread::scope(|s| {
            for (ci, os) in out.chunks_mut(ch * rows).enumerate() {
                let t0 = ci * ch; let tl = os.len() / rows;
                s.spawn(move || for ti in 0..tl {
                    let gt = t0 + ti;
                    let ot = &mut os[ti * rows..(ti + 1) * rows];
                    for r in 0..rows {
                        ot[r] = self.dot(r, &xq[gt * cols..(gt + 1) * cols], &xs[gt * bpr..(gt + 1) * bpr], &xb[gt * bpr..(gt + 1) * bpr]);
                    }
                });
            }
        });
    }
}

fn bench_lfm(path: &str) {
    let t0 = Instant::now();
    let pack = KvlaPack::load(path);
    let embed = pack.qk_mat("token_embd.weight");
    let final_norm = pack.f32_vec("token_embd_norm.weight");
    const IS_ATTN: [bool; 16] = [false, false, true, false, false, true, false, false, true, false, true, false, true, false, true, false];
    enum Op { Conv { inp: QKMat, cw: Vec<f32>, outp: QKMat }, Attn { q: QKMat, k: QKMat, v: QKMat, qn: Vec<f32>, kn: Vec<f32>, outp: QKMat } }
    struct LL { op_n: Vec<f32>, op: Op, ff_n: Vec<f32>, w1: QKMat, w3: QKMat, w2: QKMat }
    let mut layers = Vec::with_capacity(16);
    for l in 0..16 {
        let p = format!("blk.{l}");
        let op = if !IS_ATTN[l] {
            Op::Conv { inp: pack.qk_mat(&format!("{p}.shortconv.in_proj.weight")), cw: pack.f32_vec(&format!("{p}.shortconv.conv.weight")), outp: pack.qk_mat(&format!("{p}.shortconv.out_proj.weight")) }
        } else {
            Op::Attn { q: pack.qk_mat(&format!("{p}.attn_q.weight")), k: pack.qk_mat(&format!("{p}.attn_k.weight")), v: pack.qk_mat(&format!("{p}.attn_v.weight")), qn: pack.f32_vec(&format!("{p}.attn_q_norm.weight")), kn: pack.f32_vec(&format!("{p}.attn_k_norm.weight")), outp: pack.qk_mat(&format!("{p}.attn_output.weight")) }
        };
        layers.push(LL { op_n: pack.f32_vec(&format!("{p}.attn_norm.weight")), op, ff_n: pack.f32_vec(&format!("{p}.ffn_norm.weight")), w1: pack.qk_mat(&format!("{p}.ffn_gate.weight")), w3: pack.qk_mat(&format!("{p}.ffn_up.weight")), w2: pack.qk_mat(&format!("{p}.ffn_down.weight")) });
    }
    let file_mib = pack.bytes.len() as f64 / 1048576.0;
    drop(pack);
    let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!("\n=== kevala lfm25-350m-q4km.kevala ({file_mib:.2} MiB, load={load_ms:.1} ms) ===");

    const LD: usize = 1024; const LINTER: usize = 4608; const LNQ: usize = 16; const LNKV: usize = 8; const LHD: usize = 64; const LVAC: usize = 65536;
    let ascale = 1.0 / (LHD as f32).sqrt();
    let rope = RopeTable::new(256, LHD, 1_000_000.0);
    let mt = 128usize;
    let mut h = vec![0.0f32; mt * LD]; let mut xn = vec![0.0f32; mt * LD];
    let mut bcx = vec![0.0f32; mt * 3 * LD]; let mut cy = vec![0.0f32; mt * LD];
    let mut q = vec![0.0f32; mt * LNQ * LHD]; let mut k = vec![0.0f32; mt * LNKV * LHD]; let mut v = vec![0.0f32; mt * LNKV * LHD];
    let mut qn = vec![0.0f32; mt * LNQ * LHD]; let mut kn = vec![0.0f32; mt * LNKV * LHD]; let mut attn = vec![0.0f32; mt * LNQ * LHD];
    let mut proj = vec![0.0f32; mt * LD]; let mut w1 = vec![0.0f32; mt * LINTER]; let mut w3 = vec![0.0f32; mt * LINTER]; let mut ffn = vec![0.0f32; mt * LD];
    let mut xq = vec![0i8; mt * LINTER]; let mut xs = vec![0.0f32; mt * (LINTER / BLOCK_Q8)]; let mut xb = vec![0i32; mt * (LINTER / BLOCK_Q8)];
    let mut logits = vec![0.0f32; LVAC];
    let mut kc: Vec<Vec<f32>> = (0..16).map(|_| Vec::with_capacity(256 * LNKV * LHD)).collect();
    let mut vc: Vec<Vec<f32>> = (0..16).map(|_| Vec::with_capacity(256 * LNKV * LHD)).collect();
    let mut cs: Vec<Vec<f32>> = (0..16).map(|_| vec![0.0f32; LD * 3]).collect();

    let l_raft: Vec<usize> = vec![1, 6, 6423, 708, 560, 3174, 64016, 1033, 6634, 797, 1235, 3290, 13184, 523, 509, 559, 2901, 9237, 1416, 6507, 535, 1030, 909, 2901, 521, 779, 8924, 1495, 2786, 768, 1361, 6059, 811, 1352, 2666, 3446, 521, 28523, 5135, 959, 61103, 909, 9345, 592, 797, 12626, 811, 26809, 521, 810, 1290, 1512, 779, 9544, 1550, 4081, 768, 7604, 967, 24339, 53671, 936, 523, 2182, 768, 58026, 1594, 809, 5534, 933, 49085, 521, 779, 8924, 1485, 2494, 2935, 50197, 810, 5191, 1667, 3280, 7997, 3032, 35577, 5533, 523, 7, 708, 6, 64015, 708];
    let l_lsm: Vec<usize> = vec![1, 6, 6423, 708, 560, 3174, 64016, 1033, 6634, 797, 1235, 3290, 13184, 523, 509, 14575, 554, 5826, 7752, 8199, 879, 520, 561, 7752, 535, 9237, 11663, 1785, 3107, 7244, 977, 45553, 37430, 5773, 63688, 968, 10142, 2644, 17758, 797, 902, 797, 2618, 19636, 9386, 6112, 521, 1434, 15138, 38577, 826, 3183, 3037, 811, 14324, 521, 810, 61590, 1377, 4492, 6925, 1077, 3409, 523, 31563, 22283, 4859, 27759, 14324, 20578, 875, 10144, 17096, 521, 2453, 2062, 47525, 6728, 3585, 1399, 879, 520, 561, 7752, 523, 7, 708, 6, 64015, 708];

    for nt in [1usize, 2usize] {
        println!("  -- threads={nt} --");
        for (name, prompt) in [("raft", &l_raft), ("lsm", &l_lsm)] {
            for c in &mut kc { c.clear(); } for c in &mut vc { c.clear(); } for c in &mut cs { c.fill(0.0); }
            let mut step = |toks: &[usize], pos0: usize| -> usize {
                let t = toks.len();
                for (ti, &tk) in toks.iter().enumerate() { embed.row_dequant_q6k(tk, &mut h[ti * LD..(ti + 1) * LD]); }
                let nb = LD / BLOCK_Q8; let inb = LINTER / BLOCK_Q8; let qd = LNQ * LHD; let kvd = LNKV * LHD; let grp = LNQ / LNKV;
                for (l, lay) in layers.iter().enumerate() {
                    rms_norm(&h[..t * LD], &lay.op_n, 1e-5, false, &mut xn[..t * LD]);
                    quantize_act_q8(&xn[..t * LD], &mut xq[..t * LD], &mut xs[..t * nb], &mut xb[..t * nb]);
                    match &lay.op {
                        Op::Conv { inp, cw, outp } => {
                            if t == 1 { inp.matvec(&xq[..LD], &xs[..nb], &xb[..nb], &mut bcx[..3 * LD], 1); }
                            else { inp.matmul(&xq[..t * LD], &xs[..t * nb], &xb[..t * nb], t, &mut bcx[..t * 3 * LD], nt); }
                            let st = &mut cs[l];
                            for ti in 0..t {
                                let b = &bcx[ti * 3 * LD..(ti + 1) * 3 * LD];
                                let y = &mut cy[ti * LD..(ti + 1) * LD];
                                for c in 0..LD {
                                    let bx = b[c] * b[2 * LD + c]; let base = c * 3;
                                    st[base] = st[base + 1]; st[base + 1] = st[base + 2]; st[base + 2] = bx;
                                    y[c] = b[LD + c] * (cw[base] * st[base] + cw[base + 1] * st[base + 1] + cw[base + 2] * st[base + 2]);
                                }
                            }
                            quantize_act_q8(&cy[..t * LD], &mut xq[..t * LD], &mut xs[..t * nb], &mut xb[..t * nb]);
                            if t == 1 { outp.matvec(&xq[..LD], &xs[..nb], &xb[..nb], &mut proj[..LD], 1); }
                            else { outp.matmul(&xq[..t * LD], &xs[..t * nb], &xb[..t * nb], t, &mut proj[..t * LD], nt); }
                        }
                        Op::Attn { q: qm, k: km, v: vm, qn: qnw, kn: knw, outp } => {
                            if t == 1 {
                                qm.matvec(&xq[..LD], &xs[..nb], &xb[..nb], &mut q[..qd], 1);
                                km.matvec(&xq[..LD], &xs[..nb], &xb[..nb], &mut k[..kvd], 1);
                                vm.matvec(&xq[..LD], &xs[..nb], &xb[..nb], &mut v[..kvd], 1);
                            } else {
                                qm.matmul(&xq[..t * LD], &xs[..t * nb], &xb[..t * nb], t, &mut q[..t * qd], nt);
                                km.matmul(&xq[..t * LD], &xs[..t * nb], &xb[..t * nb], t, &mut k[..t * kvd], nt);
                                vm.matmul(&xq[..t * LD], &xs[..t * nb], &xb[..t * nb], t, &mut v[..t * kvd], nt);
                            }
                            let mut sc = [0.0f32; 256];
                            for ti in 0..t {
                                rms_norm(&q[ti * qd..(ti + 1) * qd], qnw, 1e-5, false, &mut qn[ti * qd..(ti + 1) * qd]);
                                rms_norm(&k[ti * kvd..(ti + 1) * kvd], knw, 1e-5, false, &mut kn[ti * kvd..(ti + 1) * kvd]);
                                let p = pos0 + ti;
                                for hh in 0..LNQ { rope.apply(&mut qn[ti * qd + hh * LHD..ti * qd + (hh + 1) * LHD], p); }
                                for hh in 0..LNKV { rope.apply(&mut kn[ti * kvd + hh * LHD..ti * kvd + (hh + 1) * LHD], p); }
                                kc[l].extend_from_slice(&kn[ti * kvd..(ti + 1) * kvd]);
                                vc[l].extend_from_slice(&v[ti * kvd..(ti + 1) * kvd]);
                                let sl = p + 1;
                                for hh in 0..LNQ {
                                    let kvh = hh / grp;
                                    let qh = &qn[ti * qd + hh * LHD..ti * qd + (hh + 1) * LHD];
                                    let mut mx = f32::NEG_INFINITY;
                                    for tt in 0..sl {
                                        let kh = &kc[l][tt * kvd + kvh * LHD..tt * kvd + (kvh + 1) * LHD];
                                        let mut dot = 0.0f32;
                                        for i in 0..LHD { dot += qh[i] * kh[i]; }
                                        let sv = dot * ascale; sc[tt] = sv; if sv > mx { mx = sv; }
                                    }
                                    let mut den = 0.0f32;
                                    for tt in 0..sl { let e = (sc[tt] - mx).exp(); sc[tt] = e; den += e; }
                                    let inv = 1.0 / den;
                                    let oh = &mut attn[ti * qd + hh * LHD..ti * qd + (hh + 1) * LHD];
                                    oh.fill(0.0);
                                    for tt in 0..sl {
                                        let w = sc[tt] * inv;
                                        let vh = &vc[l][tt * kvd + kvh * LHD..tt * kvd + (kvh + 1) * LHD];
                                        for i in 0..LHD { oh[i] += w * vh[i]; }
                                    }
                                }
                            }
                            quantize_act_q8(&attn[..t * qd], &mut xq[..t * qd], &mut xs[..t * nb], &mut xb[..t * nb]);
                            if t == 1 { outp.matvec(&xq[..qd], &xs[..nb], &xb[..nb], &mut proj[..LD], 1); }
                            else { outp.matmul(&xq[..t * qd], &xs[..t * nb], &xb[..t * nb], t, &mut proj[..t * LD], nt); }
                        }
                    }
                    for i in 0..t * LD { h[i] += proj[i]; }
                    rms_norm(&h[..t * LD], &lay.ff_n, 1e-5, false, &mut xn[..t * LD]);
                    quantize_act_q8(&xn[..t * LD], &mut xq[..t * LD], &mut xs[..t * nb], &mut xb[..t * nb]);
                    if t == 1 {
                        lay.w1.matvec(&xq[..LD], &xs[..nb], &xb[..nb], &mut w1[..LINTER], 1);
                        lay.w3.matvec(&xq[..LD], &xs[..nb], &xb[..nb], &mut w3[..LINTER], 1);
                    } else {
                        lay.w1.matmul(&xq[..t * LD], &xs[..t * nb], &xb[..t * nb], t, &mut w1[..t * LINTER], nt);
                        lay.w3.matmul(&xq[..t * LD], &xs[..t * nb], &xb[..t * nb], t, &mut w3[..t * LINTER], nt);
                    }
                    for i in 0..t * LINTER { w1[i] = silu(w1[i]) * w3[i]; }
                    quantize_act_q8(&w1[..t * LINTER], &mut xq[..t * LINTER], &mut xs[..t * inb], &mut xb[..t * inb]);
                    if t == 1 { lay.w2.matvec(&xq[..LINTER], &xs[..inb], &xb[..inb], &mut ffn[..LD], 1); }
                    else { lay.w2.matmul(&xq[..t * LINTER], &xs[..t * inb], &xb[..t * inb], t, &mut ffn[..t * LD], nt); }
                    for i in 0..t * LD { h[i] += ffn[i]; }
                }
                rms_norm(&h[(t - 1) * LD..t * LD], &final_norm, 1e-5, false, &mut xn[..LD]);
                quantize_act_q8(&xn[..LD], &mut xq[..LD], &mut xs[..nb], &mut xb[..nb]);
                embed.matvec(&xq[..LD], &xs[..nb], &xb[..nb], &mut logits, nt);
                let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
                for (i, &val) in logits.iter().enumerate() { if val > bv { bv = val; bi = i; } }
                bi
            };
            let tp = Instant::now();
            let mut next = step(prompt, 0);
            let p_ms = tp.elapsed().as_secs_f64() * 1000.0;
            let mut gen = vec![next];
            let td = Instant::now();
            let mut pos = prompt.len();
            while gen.len() < 36 && next != 7 && next != 2 {
                next = step(&[next], pos);
                gen.push(next); pos += 1;
            }
            let d_ms = td.elapsed().as_secs_f64() * 1000.0;
            let dt = (gen.len() - 1).max(1) as f64;
            println!("  [{name:4}] in={}t out={}t | prefill={p_ms:.0}ms | decode={d_ms:.0}ms ({:.1} tok/s) | total={:.0}ms | ids={gen:?}", prompt.len(), gen.len(), dt / (d_ms / 1000.0), p_ms + d_ms);
        }
    }
}

fn main() {
    let gemma_kevala = "../../../output/gemma3-270m-q4_0.kevala";
    let lfm_kevala = "../../../output/lfm25-350m-q4km.kevala";

    compile_gemma_q4_0("../../kevala_gen/gemma3_270m/model.safetensors", gemma_kevala);
    compile_lfm_q4km("../../kevala_gen/lfm25_350m_gguf/LFM2.5-350M-Q4_K_M.gguf", lfm_kevala);

    bench_gemma(gemma_kevala);
    bench_lfm(lfm_kevala);
}
