# Q4_0 WebAssembly Kernels

Source: `crates/kevala-wasm/src/q4_relaxed.rs`

`kevala-wasm` adds four `#![no_std]`-compatible `q4_0` WebAssembly exports tailored for CPU-only WebView and Electron execution. Every function compiles cleanly under both `wasm32` `+simd128` and `+simd128,+relaxed-simd`.

## Feature Dispatch

| Build flag | Inner dot-product path | Output binary |
|---|---|---|
| `+simd128,+relaxed-simd` | `i32x4_relaxed_dot_i8x16_i7x16_add` + `f32x4_relaxed_madd` | `kevala_wasm_rs.wasm` |
| `+simd128` | `i32x4_dot_i16x8` + standard `f32x4_add` / `f32x4_mul` | `kevala_wasm_s128.wasm` |

Check the active feature set at runtime with `kevala_q4_has_relaxed_simd()` (returns `1` for relaxed-SIMD, `0` otherwise).

## Exported Functions

| Export | Purpose |
|---|---|
| `kevala_q4_matvec(w_data, w_scales, xq, xs, xb, out, rows, cols)` | 4-row deferred horizontal-sum `q4_0` matrix-vector multiply for single-token decode. |
| `kevala_q4_prefill_4tok(...)` | 4-token tiled prefill kernel that reuses each weight row across 4 prompt tokens. |
| `kevala_q4_classify_rows(...)` | Partial `lm_head` scoring over 2–16 target rows to avoid streaming the full vocabulary matrix. |
| `kevala_q4_has_relaxed_simd()` | Returns `1` when compiled with `+relaxed-simd`, `0` for plain `+simd128`. |

## Weight & Activation Layout

- Weights use `q4_0` blocks of 32 elements (`16` packed bytes per block + `1` `f32` block scale).
- Activations are quantized to `i8` (`xq`) with per-block scale (`xs`) and precomputed zero-point bias term (`xb`), subtracting `8.0 * sum(xb * rs * xs)` once per row.

## Android 15 WebView Benchmarks (`gemma3-270m-q4_0`, 160 MiB cold DRAM, 1T)

Measured with `crossOriginIsolated: false` and `relaxed-simd: true`:

| Metric | `simd128` (1T) | `relaxed-simd` (1T) | Speedup |
|---|---:|---:|---:|
| Matvec decode | 77.50 ms (12.9 tok/s, 2.16 GB/s) | 38.56 ms (25.9 tok/s, 4.34 GB/s) | 2.01× |
| End-to-end decode (`norm+q` + `attn256`) | 82.05 ms (12.2 tok/s) | 42.50 ms (23.5 tok/s) | 1.93× |
| 4-token tiled prefill | 38.9 tok/s | 101.1 tok/s | 2.60× |
| Warm L2 peak | 13.5 tok/s | 32.8 tok/s | 2.43× |
| `q4_classify_rows` (2 / 4 / 8 / 16 labels) | — | 1.0 / 1.2 / 1.6 / 2.2 µs | — |

Numerical parity delta between `simd128` and `relaxed-simd`: `1.16e-6`.
