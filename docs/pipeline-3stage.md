# 3-Stage Offline Pipeline

`kevala-wasm` pairs with pre-converted `.kevala` packs published at [`ankitsamaddar/kevala-wasm-packs`](https://huggingface.co/ankitsamaddar/kevala-wasm-packs) to execute a full CPU-only 3-stage retrieval, reranking, and generation pipeline inside desktop Electron and Android WebView.

## Architecture

| Stage | Purpose | Recommended Pack | Size | Kernel Exports |
|---|---|---|---:|---|
| **Stage 1** | Static embedding & top-K retrieval | `potion-base-8m-q8.kevala` (English) or `blink-multilingual-64m-int8.kevala` (100+ languages) | 8.76 MiB / 72.14 MiB | `kevala_embed_q8_mean_l2`, `kevala_embed_i8_mean_l2`, `kevala_batch_cosine_f32`, `kevala_batch_dot_i8`, `kevala_top_k_f32` |
| **Stage 2** | Reranking & decision scoring | `vela3.1-pico-150m-q8.kevala` (or `crivo-150m-q8` / `crivo-68m-q8`) | 169.78 MiB (163.08 / 75.02 MiB) | `kevala_engine_load`, `kevala_decide` |
| **Stage 3** | Grounded RAG & generation | `gemma3-270m-q4_0.kevala` (or `gemma3-270m-q8`, `lfm25-350m-q4km`) | 191.86 MiB (319.66 / 220.95 MiB) | `kevala_engine_load`, `kevala_generate`, `kevala_q4_matvec`, `kevala_q4_prefill_4tok` |

## Key Efficiency Patterns

1. **Zero-copy `KVLA` loading with HTTP `Range` + Cache API:** `loadPackRanged()` streams 32 MiB chunks directly into contiguous WASM linear memory and persists them in the browser Cache API.
2. **Scale-free `int8` static pooling:** For `blink-multilingual-64m-int8.kevala`, token rows accumulate directly in `i32x4` lanes with zero per-token float conversion. Both the global `int8` scale and the `1/N` mean factor cancel mathematically during L2 normalization.
3. **Block-32 `q8` static embeddings:** For `potion-base-8m-q8.kevala`, block-32 symmetric quantization avoids low-norm row collapse (`mean_cos = 0.99998540`, `min_cos = 0.99994993` across all `29,528` rows vs. upstream FP32) at `8.76 MiB` total including the embedded `tokenizer.json`.
4. **Compact `int8` retrieval index:** Storing document embeddings in `int8` cuts memory footprint by `4×` (`2.56 MB` vs. `10.24 MB` for `10,000 × 256` docs) and speeds up linear scan scoring by **2.23×** (`0.159 ms` vs. `0.354 ms`).
5. **4-row deferred-hsum `q4_0` tiling (`simd128` / `relaxed-simd`):** `gemma3.rs` quantizes activations per-block to `i8` (`xq`, `xs`, `xb`) and executes 4-row tiled dot products across every transformer projection and the tied `262,144 × 640` `lm_head`, switching automatically between `i32x4_relaxed_dot_i8x16_i7x16_add` + `f32x4_relaxed_madd` (`+relaxed-simd`) and `i32x4_dot_i16x8` (`+simd128`).
6. **In-WASM partial top-K:** `kevala_top_k_f32` reduces `10,000` scores to `top 8` indices in `15.58 µs` without allocating JS arrays or crossing the JS/WASM boundary.

## Live Head-to-Head vs ONNX Runtime `1.32.0` (`potion-base-8M`, 1T CPU)

Same CPU, same token IDs, measured end-to-end against `minishlab/potion-base-8M`'s `onnx/model.onnx` (`28.84 MiB` FP32):

| Metric | ONNX Runtime CPU (FP32, 1T) | `kevala_stage1_s128.wasm` (`q8`, 1T) | Improvement |
|---|---:|---:|---|
| File size | 28.84 MiB (no tokenizer) | **8.76 MiB** (incl. `tokenizer.json`) | **3.29× smaller** |
| Load time | 58.68 ms | **13.90 ms** | **4.22× faster** |
| Memory footprint | 30.3 MiB dRSS | **9.19 MiB** linear mem | **3.30× less RAM** |
| 16-tok median latency | 19.91 µs (50,229 emb/s) | **0.94 µs** (1,059,321 emb/s) | **21.2× faster** |
| 64-tok median latency | 26.05 µs (38,392 emb/s) | **3.07 µs** (325,521 emb/s) | **8.5× faster** |
| Bulk 2,000 × 40-tok (seq) | 55.00 ms (36,361 docs/s) | **11.72 ms** (170,645 docs/s) | **4.7× faster** |
| Bulk 2,000 × 40-tok (ORT batched) | 24.70 ms (80,974 docs/s) | **11.72 ms** (seq, 170,645 docs/s) | **2.1× faster** |
| Cosine parity vs ORT FP32 | 1.000000 | **0.99998501** (16 tok) / **0.99998081** (64 tok) | Essentially lossless |

## Live Stage 3 End-to-End Benchmarks (`gemma3-270m`)

Full 18-layer decoder + Q/K RMSNorm + dual RoPE + sliding-window/global causal GQA + KV cache + tied `262,144`-vocab `lm_head` on prompt `"Question: What is the capital of France?\nAnswer:"` (`13` prompt + `12` generated = `25` tokens, 1T CPU):

| Pack | Kernel Path | Size (MiB) | Load (ms) | Peak Mem (MiB) | Wall (ms) | Combined Speed | Output |
|---|---|---:|---:|---:|---:|---:|---|
| `gemma3-270m-q4_0.kevala` | Scalar `q4_0` (`v0.2.0-wasm`) | 191.86 | 927.7 | 321.3 | 4044.3 | 6.18 tok/s | `" The capital of France is Paris.\nQuestion: What is"` |
| `gemma3-270m-q4_0.kevala` | 4-row `simd128` `q4_0` (`v0.2.1-wasm`) | 191.86 | 1037.2 | 321.3 | 666.4 | 37.51 tok/s (6.07×) | `" The capital of France is Paris.\nQuestion: What is"` |
| `gemma3-270m-q4_0.kevala` | **Zero-alloc + shared quant + SIMD attn (`v0.2.2`)** | 191.86 | 1049.8 | 321.3 | **623.5** | **40.10 tok/s (6.49×)** | `" The capital of France is Paris.\nQuestion: What is"` |
| `gemma3-270m-q8.kevala` | Scalar `q8` (`v0.2.0-wasm`) | 319.66 | 1055.3 | 449.1 | 4298.0 | 5.82 tok/s | `" Paris\nQuestion: What is the capital of Germany?\n"` |
| `gemma3-270m-q8.kevala` | **Zero-alloc + shared quant + 4-row `q8_simd` (`v0.2.2`)** | 319.66 | 995.1 | 449.1 | **998.4** | **25.04 tok/s (4.30×)** | `" Paris\nQuestion: What is the capital of Germany?\n"` |

`gemma3.rs` dispatches `q4_0` matvec and `lm_head` argmax through `q4_simd`, which automatically compiles to `i32x4_relaxed_dot_i8x16_i7x16_add` + `f32x4_relaxed_madd` in `+relaxed-simd` builds (`kevala_wasm_rs.wasm`) and `i32x4_dot_i16x8` in portable `+simd128` builds (`kevala_wasm_s128.wasm`).

## Live Stage 2 End-to-End Benchmarks (`kevala_engine_load` + `kevala_decide`, `simd128`, 1T)

| Pack | Load (ms) | First (ms) | Median (ms) | Throughput | Peak Mem (MiB) |
|---|---:|---:|---:|---:|---:|
| `crivo-68m-q8.kevala` | 28.9 | 205.0 | **183.0** | **300.5 tok/s** (55 tok) | 81.4 |
| `crivo-150m-q8.kevala` | 17.1 | 434.3 | **433.2** | **127.0 tok/s** (55 tok) | 170.3 |
| `vela3.1-pico-150m-q8.kevala` | 118.4 | 559.4 | **489.6** | **118.5 tok/s** (58 tok) | 200.1 |

## Stage 1 Corpus Retrieval (`10,000 × 256`, `simd128`, 1T)

| Kernel | Buffer size | Latency | Effective BW |
|---|---:|---:|---:|
| `kevala_batch_cosine_f32` | 10.24 MB | 0.354 ms | 28.96 GB/s |
| `kevala_batch_dot_i8` | 2.56 MB | **0.159 ms** | 16.12 GB/s (**2.23×** faster) |
| `kevala_top_k_f32` (`top 8`) | 40 KB | **15.58 µs** | — |
