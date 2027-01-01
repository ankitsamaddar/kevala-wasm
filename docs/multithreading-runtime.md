# Multi-Threading Runtime

Sources: `js/kevala-llmos-runtime.js`, `js/sw.js`, `js/thread.js`

The JavaScript loader enables multi-threaded WebAssembly (`SharedArrayBuffer`) by default where supported and degrades cleanly to single-threaded `relaxed-simd` when cross-origin isolation is unavailable.

## Startup Sequence

1. **`ensureIsolation(swUrl = 'sw.js')`**
   - Returns immediately if `self.crossOriginIsolated` is already `true`.
   - Registers `js/sw.js` to inject `Cross-Origin-Opener-Policy: same-origin`, `Cross-Origin-Embedder-Policy: require-corp`, and `Cross-Origin-Resource-Policy: same-origin`.
   - Performs at most **one** reload per session (guarded by `sessionStorage['kevala-coi-reload']`). Passing `?nosw` bypasses the service worker.
2. **`compileBest(baseUrl)`**
   - Attempts `WebAssembly.compileStreaming` on `${baseUrl}_rs.wasm` (`+relaxed-simd`) first.
   - Falls back automatically to `${baseUrl}_s128.wasm` (`+simd128`) if compilation fails.
3. **`sharedMemory(modelBytes, headroomBytes = 32 MiB)`**
   - Steps down maximum memory reservation across `[65535, 49152, 32768, need]` WASM pages (64 KiB each) so mobile WebViews do not fail outright on a 4 GiB virtual reservation.
4. **`createKevalaMT(options)`**
   - When `crossOriginIsolated === true` and `SharedArrayBuffer` exists, spawns `threads - 1` persistent `thread.js` workers (default capped at `min(hardwareConcurrency, 8)`), each with its own `256 KiB` stack (`stackBytes = 1 << 18`).
   - When isolation is unavailable, falls back transparently to single-threaded execution using the best available SIMD module.

## Supporting Utilities

- **`createTick()`:** Uses `MessageChannel` to yield cleanly back to the event loop without `setTimeout` clamping.
- **`js/sw.js`:** Minimal service worker that adds `COOP`/`COEP`/`CORP` response headers on same-origin navigations and subresources.
- **`js/thread.js`:** Persistent helper worker that binds its assigned linear memory and stack pointer, then enters the WASM worker loop.
