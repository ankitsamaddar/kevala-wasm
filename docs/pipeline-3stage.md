# 3-Stage Offline Pipeline

`kevala-wasm` pairs with pre-converted `.kevala` packs published at [`ankitsamaddar/kevala-wasm-packs`](https://huggingface.co/ankitsamaddar/kevala-wasm-packs) to execute a full CPU-only 3-stage retrieval, reranking, and generation pipeline inside desktop Electron and Android WebView.

## Architecture

| Stage | Purpose | Recommended Pack | Size | Kernel Exports |
|---|---|---|---:|---|
| **Stage 1** | Static embedding & top-K retrieval | `potion-base-8m-q8.kevala` (English) or `blink-multilingual-64m-int8.kevala` (100+ languages) | 8.76 MiB / 72.14 MiB | `kevala_embed_q8_mean_l2`, `kevala_embed_i8_mean_l2`, `kevala_batch_cosine_f32`, `kevala_batch_dot_i8`, `kevala_top_k_f32` |
| **Stage 2** | Reranking & decision scoring | `vela3.1-pico-150m-q8.kevala` (or `crivo-150m-q8` / `crivo-68m-q8`) | 169.78 MiB (163.08 / 75.02 MiB) | `kevala_q4_classify_rows`, standard `kevala` engine exports |
| **Stage 3** | Grounded RAG & generation | `gemma3-270m-q4_0.kevala` (or `lfm25-350m-q4km`) | 160.02 MiB (216.43 MiB) | `kevala_norm_quantize_i8`, `kevala_q4_matvec`, `kevala_q4_prefill_4tok` |

## Key Efficiency Patterns

1. **Zero-copy `KVLA` loading with HTTP `Range` + Cache API:** `loadPackRanged()` streams 32 MiB chunks directly into contiguous WASM linear memory and persists them in the browser Cache API.
2. **Scale-free `int8` static pooling:** For `blink-multilingual-64m-int8.kevala`, token rows accumulate directly in `i32x4` lanes with zero per-token float conversion. Both the global `int8` scale and the `1/N` mean factor cancel mathematically during L2 normalization.
3. **Block-32 `q8` static embeddings:** For `potion-base-8m-q8.kevala`, block-32 symmetric quantization avoids low-norm row collapse (achieving `mean_cos = 0.99998540` and `min_cos = 0.99994993` across all `29,528` rows vs. upstream FP32) at `8.76 MiB` total including the embedded `tokenizer.json`.
4. **Compact `int8` retrieval index:** Storing document embeddings in `int8` cuts memory footprint by `4×` (`2.56 MB` vs. `10.24 MB` for `10,000 × 256` docs) and speeds up linear scan scoring by **2.23×** (`0.159 ms` vs. `0.354 ms`).
5. **Fused RMSNorm + `int8` activation quantization:** `kevala_norm_quantize_i8` fuses RMSNorm, block absmax, quantization, and block-sum `xb` into a single pass before `kevala_q4_matvec`.
6. **4-row deferred-hsum tiling & `relaxed-simd`:** Keeps weights hot across 4 rows in `kevala_q4_matvec` and 4 tokens in `kevala_q4_prefill_4tok`, switching automatically between `+simd128,+relaxed-simd` and portable `+simd128`.
7. **In-WASM partial top-K:** `kevala_top_k_f32` reduces `10,000` scores to `top 8` indices in `15.58 µs` without allocating JS arrays or crossing the JS/WASM boundary.

## Measured Benchmarks (`simd128`, Node `v18.20.4`)

### Stage 1: Real `.kevala` Embedding Packs

| Pack | Sequence | Latency | Throughput | L2 norm |
|---|---:|---:|---:|---:|
| `potion-base-8m-q8.kevala` | 16 tok | 2.23 µs | 449,158 emb/s | `1.000000` |
| `potion-base-8m-q8.kevala` | 64 tok | 3.47 µs | 288,569 emb/s | `1.000000` |
| `blink-multilingual-64m-int8.kevala` | 16 tok | 1.11 µs | 899,577 emb/s | `1.000000` |
| `blink-multilingual-64m-int8.kevala` | 64 tok | 2.14 µs | 467,815 emb/s | `1.000000` |

### Stage 1: Corpus Retrieval (`10,000 × 256`)

| Kernel | Buffer size | Latency | Effective BW |
|---|---:|---:|---:|
| `kevala_batch_cosine_f32` | 10.24 MB | 0.354 ms | 28.96 GB/s |
| `kevala_batch_dot_i8` | 2.56 MB | **0.159 ms** | 16.12 GB/s (**2.23×** faster) |
| `kevala_top_k_f32` (`top 8`) | 40 KB | **15.58 µs** | — |

### Fused RMSNorm + `int8` Quantization

| Model | Hidden dim | Latency |
|---|---:|---:|
| `gemma3-270m` | 640 | 4.85 µs |
| `vela3.1-pico-150m` | 768 | 5.33 µs |
| `lfm25-350m` | 1024 | 7.32 µs |

### Stage 2 & 3 Representative `q4_0` Shapes (`kevala_wasm_s128.wasm`)

| Model shape | `matvec` | BW | `prefill4` | `classify4` |
|---|---:|---:|---:|---:|
| `gemma3-270m` MLP (`2048×640`) | 0.104 ms | 7.90 GB/s | 0.405 ms | 0.40 µs |
| `vela3.1-pico-150m` FFN (`1024×768`) | 0.067 ms | 7.34 GB/s | 0.263 ms | 0.33 µs |
| `crivo-150m` attn (`768×768`) | 0.047 ms | 7.80 GB/s | 0.184 ms | 0.29 µs |
| `crivo-68m` attn (`512×512`) | 0.021 ms | 7.78 GB/s | 0.087 ms | 0.20 µs |
| `lfm25-350m` MLP (`2048×1024`) | 0.163 ms | 8.03 GB/s | 0.685 ms | 0.41 µs |

End-to-end Stage 1 query latency (embed + score 10,000 docs + top-8 selection) is **~0.18 ms** (`int8` index) or **~0.37 ms** (`f32` index). On Android 15 WebView, `+relaxed-simd` further accelerates `q4_0` matvec by **2.01×** and 4-token tiled prefill by **2.60×** (see [Q4_0 Kernels](q4-kernels.md)).
