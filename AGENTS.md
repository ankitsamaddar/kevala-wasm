# AGENTS.md — `kevala-wasm`

Repository guide for AI coding agents working in `ankitsamaddar/kevala-wasm` (fork of `bvolpato/kevala`, base commit `8dade93`).

## Core Decisions & Constraints
- **Default branch:** `custom/offline-wasm` (keep all fork edits on this branch to simplify `git rebase upstream/main`).
- **Runtime target:** Pure **WebView/WASM CPU-only** (`wasm32-unknown-unknown`, zero Emscripten, zero native Android NDK `.so`, no WebGPU requirement).
- **Unified engine:** Rust `kevala` / `kevala-wasm` — do not port to Zig or introduce `model2vec-rs` / `wllama`.
- **Stage 3 winner:** `gemma3-270m-q4_0.kevala` (`160.02 MiB`), preferred over `LFM2.5-350M-Q4_K_M` (`216.43 MiB`).
- **Multi-threading by default:** Enable `SharedArrayBuffer` via `sw.js` (`COOP: same-origin`, `COEP: require-corp`, `CORP: same-origin`) and `thread.js` (`__stack_pointer` + `worker_loop()`), with automatic graceful fallback to 1T `relaxed-simd` when `crossOriginIsolated === false`.

## Key Fork Additions
- `crates/kevala-wasm/src/q4_relaxed.rs`:
  - `kevala_q4_matvec` — 4-row deferred-hsum `q4_0` matvec using `i32x4_relaxed_dot_i8x16_i7x16_add` + `f32x4_relaxed_madd` under `+relaxed-simd`, falling back to `i32x4_dot_i16x8` under plain `+simd128`.
  - `kevala_q4_prefill_4tok` — 4-token tiled prefill kernel (reuses each weight row across 4 prompt tokens).
  - `kevala_q4_classify_rows` — partial `lm_head` scoring for 2–16 target rows (avoids streaming all 262K vocab rows).
  - `kevala_q4_has_relaxed_simd` — compile-time feature flag query (`1` or `0`).
- `js/kevala-llmos-runtime.js`: `ensureIsolation()`, `compileBest()`, `sharedMemory()` step-down (`65535 -> 49152 -> 32768 -> need`), `createKevalaMT()`, `createTick()` (`MessageChannel`), and `loadPackRanged()` (parallel 32 MiB HTTP `Range` streaming + Cache API).
- `js/sw.js` & `js/thread.js`: COOP/COEP Service Worker and persistent helper thread Worker.
- `crates/kevala/src/vela3/` & `crates/kevala/src/crivo/`: Additional model arch support.

## Verified On-Device Benchmarks (Android 15 WebView, 1T, `crossOriginIsolated: false`)
| Metric | `simd128` (1T) | `relaxed-simd` (1T) | Speedup |
| :--- | :---: | :---: | :---: |
| Matvec decode (`159.8 MiB`) | `77.50 ms` (`12.9 tok/s`, `2.16 GB/s`) | `38.56 ms` (`25.9 tok/s`, `4.34 GB/s`) | `2.01x` |
| End-to-End decode (`norm+q` + `attn256`) | `82.05 ms` (`12.2 tok/s`) | `42.50 ms` (`23.5 tok/s`) | `1.93x` |
| 4-tok tiled prefill (18 layers) | `38.9 tok/s` | `101.1 tok/s` | `2.60x` |
| Warm L2 peak | `13.5 tok/s` | `32.8 tok/s` | `2.43x` |
| `q4_classify_rows` (`2 / 4 / 8 / 16` labels) | — | `1.0 / 1.2 / 1.6 / 2.2 µs` | — |

Parity delta between `simd128` and `relaxed-simd`: `1.16e-6`.

## Build & Release Rules
- **CI triggers ONLY on `v*` tag pushes and manual `workflow_dispatch`** (`.github/workflows/build-wasm.yml`) to avoid burning GitHub Actions minutes on routine branch pushes.
- Upstream npm `release.yml` is intentionally disabled/removed in this fork.
- Release workflow builds both `kevala_wasm_s128.wasm` and `kevala_wasm_rs.wasm`, runs Node 22 export validation, packages `.zip` / `.tar.gz` / `.wasm.gz` + `SHA256SUMS.txt`, updates `CHANGELOG.md` from git commit history, and publishes a GitHub Release.
- To release:
  ```sh
  git tag v0.x.y-wasm
  git push origin v0.x.y-wasm
  ```
- Note: Building `kevala-wasm` locally on Windows requires MSVC Build Tools (`link.exe`) for `crates/kevala/build.rs`. Use GitHub Actions (`ubuntu-latest`) for release builds.

## Maintenance
Keep upstream diff surface minimal (`crates/kevala-wasm/src/lib.rs`, `crates/kevala/src/lib.rs`, `crates/kevala/src/runtime.rs`, `js/src/archs/index.js`) and commit using Conventional Commits (`feat:`, `perf:`, `fix:`, `docs:`, `chore:`, `ci:`) so auto-generated `CHANGELOG.md` sections stay clean.
