<h1 align="center">kevala-wasm</h1>

<p align="center"><b>Offline CPU-only WebView/WASM fork of <a href="https://github.com/bvolpato/kevala">bvolpato/kevala</a> with <code>relaxed-simd</code> Q4_0 kernels, Stage 1 static-embedding retrieval, and multi-threading by default (<code>COOP</code>/<code>COEP</code>).</b></p>

<p align="center">
  <a href="https://huggingface.co/ankitsamaddar/kevala-wasm-packs">Model Packs (HF)</a> ·
  <a href="docs/pipeline-3stage.md">3-Stage Pipeline</a> ·
  <a href="docs/q4-kernels.md">Q4_0 Kernels</a> ·
  <a href="docs/multithreading-runtime.md">Multi-Threading Runtime</a> ·
  <a href="AGENTS.md">AGENTS.md</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

`kevala-wasm` compiles the dependency-free Rust `kevala` engine directly to `wasm32-unknown-unknown` for **CPU-only desktop Electron and Android WebView** runtimes — no WebGPU, no Emscripten, and no native Android NDK `.so` required.

## Fork Highlights

- **Default branch:** `custom/offline-wasm` (minimal diff surface over upstream `bvolpato/kevala`).
- **Dual WASM builds:**
  - `kevala_wasm_rs.wasm` (`+simd128,+relaxed-simd`) — uses `i32x4_relaxed_dot_i8x16_i7x16_add` and `f32x4_relaxed_madd`.
  - `kevala_wasm_s128.wasm` (`+simd128`) — portable fallback using `i32x4_dot_i16x8`.
- **Multi-threading by default:** `js/sw.js` injects `COOP`/`COEP`/`CORP` headers for `SharedArrayBuffer` with a one-time reload, paired with `js/thread.js` (persistent worker pool) and `js/kevala-llmos-runtime.js`. Falls back automatically to single-threaded `relaxed-simd` when `crossOriginIsolated === false`.
- **Stage 1 static-embedding & retrieval kernels (`crates/kevala-wasm/src/static_embed.rs`):**
  - `kevala_embed_q8_mean_l2` — block-32 symmetric `q8` lookup + mean-pool + L2 norm (`potion-base-8m-q8.kevala`).
  - `kevala_embed_i8_mean_l2` — lossless `int8` lookup + exact `i32` accumulation + L2 norm (`blink-multilingual-64m-int8.kevala`).
  - `kevala_batch_cosine_f32` / `kevala_batch_dot_i8` — 4-row unrolled corpus scorers (`10,000 × 256` in `0.159 ms` `int8` / `0.354 ms` `f32`).
  - `kevala_top_k_f32` — zero-allocation in-WASM partial top-K selection.
  - `kevala_norm_quantize_i8` — fused RMSNorm + block-32 `int8` activation quantization with block-sum `xb`.
- **Q4_0 kernels (`crates/kevala-wasm/src/q4_relaxed.rs`):**
  - `kevala_q4_matvec` — 4-row deferred-hsum decode matvec.
  - `kevala_q4_prefill_4tok` — 4-token tiled prefill kernel.
  - `kevala_q4_classify_rows` — partial `lm_head` scoring for 2–16 target rows.
  - `kevala_q4_has_relaxed_simd` — compile-time feature flag query (`1` or `0`).

## Model Packs

Pre-converted `.kevala` packs (with `.manifest.json` metadata and `SHA256SUMS.txt`) are hosted on Hugging Face at [`ankitsamaddar/kevala-wasm-packs`](https://huggingface.co/ankitsamaddar/kevala-wasm-packs):

| Stage | Primary Pack | Size | Role |
|---|---|---:|---|
| **Stage 1** | `potion-base-8m-q8.kevala` | 8.76 MiB | English static embeddings (`29,528 × 256`, block-32 `q8`) |
| **Stage 1** | `blink-multilingual-64m-int8.kevala` | 72.14 MiB | Multilingual static embeddings (`250,000 × 256`, lossless `int8`) |
| **Stage 2** | `vela3.1-pico-150m-q8.kevala` | 169.78 MiB | Reranker / decision model (`crivo-150m-q8` & `crivo-68m-q8` also available) |
| **Stage 3** | `gemma3-270m-q4_0.kevala` | 191.86 MiB | Generative / RAG model (`lfm25-350m-q4km` & Q8 baselines also available) |

## Android 15 WebView Benchmarks (`gemma3-270m-q4_0`, 160 MiB cold DRAM, 1T)

Measured on Android 15 WebView (8-core CPU, `crossOriginIsolated: false`, `relaxed-simd: true`):

| Kernel build | Matvec | E2E decode | Prefill (4 tok) | `q4_classify_rows` (4 labels) |
|---|---:|---:|---:|---:|
| `simd128` fallback | 77.50 ms (12.9 tok/s) | 82.05 ms (12.2 tok/s) | 38.9 tok/s | — |
| `relaxed-simd` | **38.56 ms (25.9 tok/s)** | **42.50 ms (23.5 tok/s)** | **101.1 tok/s** | **1.2 µs** |
| `relaxed-simd` (fused loop) | 14.37 ms layers + 20.70 ms `lm_head` | **35.07 ms (28.5 tok/s)** | — | **1.00 µs** |

Parity delta between `simd128` and `relaxed-simd`: `1.16e-6`. Full Stage 1, 2, and 3 benchmarks are in [docs/pipeline-3stage.md](docs/pipeline-3stage.md).

## 32K Long-Context Benchmarks (`v0.2.12-wasm`, `gemma3-270m-q4_0.kevala`, `4T`)

`v0.2.12-wasm` unlocks full **32K (`32,645+4` tok)** context on CPU-only WebAssembly using `CHUNK = 128` blocked GEMM prefill, default per-head symmetric **INT8 global KV cache** (sliding layers stay `f32` capped at `512` tok), branchless SIMD **`fast_exp_gqa4`**, and multi-turn **`cached_ids` KV prefix reuse**. Peak memory grows by only **`+90.3 MiB`** above the loaded model (`223.3 MiB` → `313.6 MiB` at `32K`).

| Context | Android Chrome (`4T`, USB) | Windows Node 24 (`4T`) | Linux WSL2 Debian (`4T`, Node `22`) | Peak RAM |
|---|---:|---:|---:|---:|
| **`2K` (`2,045+8` tok)** | **21.3 s (96.60 tok/s)** | 24.5 s (83.95 tok/s) | 28.2 s (72.71 tok/s, `PARITY OK`) | 263.8 MiB |
| **`8K` (`8,165+4` tok)** | **101.7 s (80.36 tok/s)** | 113.9 s (71.73 tok/s) | 116.4 s (70.19 tok/s) | 272.0 MiB |
| **`8K Turn 2` (`8,177` tok)** | **602 ms** | — | 629 ms | 272.0 MiB |
| **`16K` (`16,325+4` tok)** | **261.8 s (62.36 tok/s)** | 265.1 s (61.59 tok/s) | 278.1 s (58.71 tok/s) | 284.2–288.4 MiB |
| **`16K Turn 2` (`16,337` tok)** | 847 ms | — | **778 ms** | 284.2–288.4 MiB |
| **`32K` (`32,645+4` tok)** | 1,003.9 s (32.52 tok/s) | **682.6 s (47.83 tok/s)** | — | **313.6 MiB** |
| **`32K Turn 2` (`32,657` tok)** | 1,607 ms (625× vs cold) | **770 ms (886× vs cold)** | — | **313.6 MiB** |

Windows Node 24 and Linux WSL2 ran on an `Intel Core i3-7020U` (`2C/4T`); Android Chrome (`159`) ran on an `8`-core `2+6 big.LITTLE` phone (`5.5 GiB` RAM). Full optimization progression (`e8c552f` → `0ffca61`) is in [docs/pipeline-3stage.md](docs/pipeline-3stage.md).

## Repository Layout

| Path | Description |
|---|---|
| `crates/kevala/` | Core dependency-free Rust inference engine |
| `crates/kevala-wasm/` | WebAssembly cdylib exports including `src/q4_relaxed.rs` and `src/static_embed.rs` |
| `crates/kevala-cli/` | Native CLI crate |
| `js/` | Browser ES modules, `sw.js`, `thread.js`, and `kevala-llmos-runtime.js` |
| `docs/` | Fork documentation (`pipeline-3stage.md`, `q4-kernels.md`, `multithreading-runtime.md`) |
| `scripts/`, `tools/`, `tests/` | Build helpers, validation scripts, and tests |
| `.github/workflows/build-wasm.yml` | Tag-triggered (`v*`) WASM build and changelog workflow |

## Building from Source

```sh
# Portable simd128 fallback
RUSTFLAGS="-C target-feature=+simd128" \
  cargo build --release --target wasm32-unknown-unknown -p kevala-wasm

# Relaxed-SIMD build
RUSTFLAGS="-C target-feature=+simd128,+relaxed-simd" \
  cargo build --release --target wasm32-unknown-unknown -p kevala-wasm
```

## Documentation

- [3-Stage Offline Pipeline & Benchmarks](docs/pipeline-3stage.md)
- [Q4_0 WASM Kernels & Benchmarks](docs/q4-kernels.md)
- [Multi-Threading Runtime & Fallback](docs/multithreading-runtime.md)
- [Repository Agent Guide (`AGENTS.md`)](AGENTS.md)
- [Changelog (`CHANGELOG.md`)](CHANGELOG.md)

## License

Apache-2.0 — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES). Forked from [`bvolpato/kevala`](https://github.com/bvolpato/kevala).
