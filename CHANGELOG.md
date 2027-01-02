# Changelog

All notable changes to `kevala-wasm` are documented in this file.

## v0.2.12-wasm (2027-01-02)

### Performance
- perf(gemma3): blocked GEMM (remove 32-tok cap) and SIMD fast_exp_gqa4 (`0ffca61`, ankit)
- perf(gemma3): batch=128 tiled prefill and default INT8 global KV cache (`3baf54d`, ankit)
- perf(gemma3): fused simd128 dot_f32_gqa4/axpy_f32_gqa4 with TILE=128 for 8K+ prefill (`e1948ff`, ankit)
- perf(gemma3): MT query-tiled GQA prefill attention and multi-turn KV prefix reuse (`5f703b2`, ankit)
- perf(gemma3): cap sliding-window KV cache and dedup RoPE sin_cos in prefill (`e8c552f`, ankit)

### Documentation
- docs: update CHANGELOG.md for v0.2.11-wasm (`6a41330`, github-actions[bot])

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.11-wasm...v0.2.12-wasm

## v0.2.11-wasm (2027-01-02)

### Performance
- perf(gemma3): dedup RoPE sin_cos, simd128 rms_norm_gemma, and MT decode attention (`abced75`, ankit)

### Documentation
- docs: update CHANGELOG.md for v0.2.10-wasm (`b32a752`, github-actions[bot])

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.10-wasm...v0.2.11-wasm

## v0.2.10-wasm (2027-01-02)

### Performance
- perf(mt): tune WORKER_SPIN_ITERS to 1024 to reduce SMT contention (`d85eaef`, ankit)
- perf(mt): adaptive worker spin-wait, 16-row chunks, and Chrome MT loader fix (`b8dc03e`, ankit)

### Documentation
- docs: update CHANGELOG.md for v0.2.9-wasm (`5926fac`, github-actions[bot])

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.9-wasm...v0.2.10-wasm

## v0.2.9-wasm (2027-01-02)

### Features
- feat(mt): direct int8 Q8 kernel for Class 2, fix JS MT loader, publish MT in releases (`eb268b4`, ankit)

### Performance
- perf(mt): fuse QKV and gate+up barriers in Gemma 3 decode and prefill (`0acd680`, ankit)
- perf(mt): keep faster dequant_panel + micro_4x4 path for Class 2 Mat::Q8 (`335a358`, ankit)

### Documentation
- docs: update CHANGELOG.md for v0.2.8-wasm (`a7875a2`, github-actions[bot])

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.8-wasm...v0.2.9-wasm

## v0.2.8-wasm (2027-01-02)

### Features
- feat(mt): dynamic atomic work-stealing chunks for big.LITTLE scaling (`45dee57`, ankit)
- feat(js): default Android/mobile clients to 2T via recommendedThreads() (`db34fad`, ankit)

### Documentation
- docs: update CHANGELOG.md for v0.2.7-wasm (`3550715`, github-actions[bot])

### Maintenance & CI
- ci: add Node MT smoke test and thread-safe mt::tests lock (`5ac8653`, ankit)
- ci: run kevala Rust unit tests on Linux (`a7d3ceb`, ankit)

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.7-wasm...v0.2.8-wasm

## v0.2.7-wasm (2027-01-01)

### Features
- feat(mt): wire atomic pool into Class 2 kernels::linear Mat::Q8 and add mt unit tests (`3fd87b0`, ankit)
- feat(mt): atomic row-range parallel matvec/batch/argmax pool + worker_loop + relaxed-simd MT build (`077283d`, ankit)

### Performance
- perf(gemma3): register-tiled 4-wide batched matmul (no stack spill) + reusable BatchScratch (`7d8d337`, ankit)

### Bug Fixes
- fix(mt): gate stdarch_wasm_atomic_wait under cfg_attr(atomics) and enable -Zunstable-target-features (`262147a`, ankit)

### Documentation
- docs: update CHANGELOG.md for v0.2.6-wasm (`c97e81d`, github-actions[bot])
- docs: update CHANGELOG.md for v0.2.5-wasm (`83c406a`, github-actions[bot])

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.6-wasm...v0.2.7-wasm

## v0.2.6-wasm (2027-01-01)

### Performance
- perf(gemma3): register-tiled 4-wide batched matmul (no stack spill) + reusable BatchScratch (`8cff008`, ankit)

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.5-wasm...v0.2.6-wasm

## v0.2.4-wasm (2027-01-01)

### Performance
- perf(gemma3,wasm): reuse PrefillScratch across calls and export kevala_compile_tokenizer_v2 (`9388abb`, ankit)
- perf(gemma3): 4-token tiled prefill matvec and KVLATOK v2 tokenizer repacker (`3361489`, ankit)

### Documentation
- docs: update CHANGELOG.md for v0.2.2-wasm (`f3c9c88`, github-actions[bot])

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.3-wasm...v0.2.4-wasm

## v0.2.2-wasm (2027-01-01)

### Performance
- perf(gemma3): zero-alloc scratch, shared quant, 4-row q8_simd, SIMD attention (`401b4ee`, ankit)
- perf(runtime): add 2ms simd128 vs relaxed-simd startup probe; update v0.2.2 benchmarks (`eb668e2`, ankit)

### Documentation
- docs: update CHANGELOG.md for v0.2.1-wasm (`e372e93`, github-actions[bot])

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.1-wasm...v0.2.2-wasm

## v0.2.1-wasm (2027-01-01)

### Performance
- perf(gemma3): wire 4-row simd128/relaxed-simd q4_0 kernel; update pipeline docs (`fddc50a`, ankit)

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.2.0-wasm...v0.2.1-wasm

## v0.2.0-wasm (2027-01-01)

### Features
- feat(gemma3): add q4_0 dtype, gemma3_text causal decoder, and kevala_generate export (`ce80c5d`, ankit)
- feat(wasm): add Stage 1 static-embedding, retrieval, and fused norm-quantize kernels (`bb61541`, ankit)

### Bug Fixes
- fix(gemma3): use Tokenizer::from_bytes, propagate decode Result, Value::Float (`69206d1`, ankit)

### Documentation
- docs: rewrite README, add fork docs, and update repository metadata (`a82aab3`, ankit)
- docs: add AGENTS.md, CHANGELOG.md, fork README, and tag-only release workflow (`44cf12d`, ankit)

### Maintenance & CI
- chore: remove upstream docs, benchmarks, demos, and site bloat (`1f553ae`, ankit)
- ci: remove unused upstream workflows and harden changelog push step (`b02db63`, ankit)

**Full Changelog:** https://github.com/ankitsamaddar/kevala-wasm/compare/v0.1.0-wasm...v0.2.0-wasm

## v0.1.0-wasm (2027-01-01)

### Features
- feat: add relaxed-simd q4_0 WASM kernels, MT runtime, and release workflow (`0580215`, ankit samaddar)
  - Added `crates/kevala-wasm/src/q4_relaxed.rs` (`kevala_q4_matvec`, `kevala_q4_prefill_4tok`, `kevala_q4_classify_rows`, `kevala_q4_has_relaxed_simd`)
  - Added `js/kevala-llmos-runtime.js`, `js/sw.js`, and `js/thread.js` for multi-threading by default (`COOP`/`COEP` Service Worker, `compileBest()`, `sharedMemory()` step-down, parallel Range loader)
  - Added `vela3` and `crivo` support plus native `gemma3_q4_fast_v2` / `pack_and_run_q4` examples
  - Added tag-driven GitHub Actions workflow `.github/workflows/build-wasm.yml` and `.github/release.yml`
