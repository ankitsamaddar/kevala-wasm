# Changelog

All notable changes to `kevala-wasm` are documented in this file.

## v0.1.0-wasm (2027-01-01)

### Features
- feat: add relaxed-simd q4_0 WASM kernels, MT runtime, and release workflow (`0580215`, ankit samaddar)
  - Added `crates/kevala-wasm/src/q4_relaxed.rs` (`kevala_q4_matvec`, `kevala_q4_prefill_4tok`, `kevala_q4_classify_rows`, `kevala_q4_has_relaxed_simd`)
  - Added `js/kevala-llmos-runtime.js`, `js/sw.js`, and `js/thread.js` for multi-threading by default (`COOP`/`COEP` Service Worker, `compileBest()`, `sharedMemory()` step-down, parallel Range loader)
  - Added `vela3` and `crivo` support plus native `gemma3_q4_fast_v2` / `pack_and_run_q4` examples
  - Added tag-driven GitHub Actions workflow `.github/workflows/build-wasm.yml` and `.github/release.yml`
