<h1 align="center">kevala-wasm</h1>

<p align="center"><b>Offline CPU-only WebView/WASM fork of <a href="https://github.com/bvolpato/kevala">bvolpato/kevala</a> with <code>relaxed-simd</code> Q4_0 kernels and multi-threading by default (<code>COOP</code>/<code>COEP</code>).</b></p>

<p align="center">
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
- **Q4_0 kernels (`crates/kevala-wasm/src/q4_relaxed.rs`):**
  - `kevala_q4_matvec` — 4-row deferred-hsum decode matvec.
  - `kevala_q4_prefill_4tok` — 4-token tiled prefill kernel.
  - `kevala_q4_classify_rows` — partial `lm_head` scoring for 2–16 target rows.
  - `kevala_q4_has_relaxed_simd` — compile-time feature flag query (`1` or `0`).

## Android 15 WebView Benchmarks (`gemma3-270m-q4_0`, 160 MiB cold DRAM, 1T)

Measured on Android 15 WebView (8-core CPU, `crossOriginIsolated: false`, `relaxed-simd: true`):

| Kernel build | Matvec | E2E decode | Prefill (4 tok) | `q4_classify_rows` (4 labels) |
|---|---:|---:|---:|---:|
| `simd128` fallback | 77.50 ms (12.9 tok/s) | 82.05 ms (12.2 tok/s) | 38.9 tok/s | — |
| `relaxed-simd` | **38.56 ms (25.9 tok/s)** | **42.50 ms (23.5 tok/s)** | **101.1 tok/s** | **1.2 µs** |
| `relaxed-simd` (fused loop) | 14.37 ms layers + 20.70 ms `lm_head` | **35.07 ms (28.5 tok/s)** | — | **1.00 µs** |

Parity delta between `simd128` and `relaxed-simd`: `1.16e-6`.

## Repository Layout

| Path | Description |
|---|---|
| `crates/kevala/` | Core dependency-free Rust inference engine |
| `crates/kevala-wasm/` | WebAssembly cdylib exports including `src/q4_relaxed.rs` |
| `crates/kevala-cli/` | Native CLI crate |
| `js/` | Browser ES modules, `sw.js`, `thread.js`, and `kevala-llmos-runtime.js` |
| `docs/` | Fork documentation (`q4-kernels.md`, `multithreading-runtime.md`) |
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

- [Q4_0 WASM Kernels & Benchmarks](docs/q4-kernels.md)
- [Multi-Threading Runtime & Fallback](docs/multithreading-runtime.md)
- [Repository Agent Guide (`AGENTS.md`)](AGENTS.md)
- [Changelog (`CHANGELOG.md`)](CHANGELOG.md)

## License

Apache-2.0 — see [`LICENSE`](LICENSE) and [`THIRD_PARTY_NOTICES`](THIRD_PARTY_NOTICES). Forked from [`bvolpato/kevala`](https://github.com/bvolpato/kevala).
