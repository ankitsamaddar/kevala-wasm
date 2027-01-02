// kevala-llmos-runtime.js — Multi-threading-by-default WebView/WASM loader for kevala.
// 1. ensureIsolation() registers sw.js and reloads once to enable SharedArrayBuffer.
// 2. compileBest() picks +relaxed-simd first, falling back to +simd128.
// 3. sharedMemory() steps down from 4 GiB -> 3 -> 2 -> need for mobile WebView safety.
// 4. createKevalaMT() spawns hardwareConcurrency-1 persistent thread.js workers by default
//    and falls back cleanly to 1T relaxed-simd only if isolation is unavailable.

export const createTick = () => {
  const mc = new MessageChannel();
  let res = null;
  mc.port1.onmessage = () => { const r = res; res = null; r && r(); };
  return () => new Promise((r) => { res = r; mc.port2.postMessage(0); });
};

/**
 * Ensures crossOriginIsolated === true so SharedArrayBuffer works by default.
 * Returns true if a one-time reload is in progress; false otherwise.
 */
export async function ensureIsolation(swUrl = 'sw.js') {
  if (self.crossOriginIsolated) {
    try { sessionStorage.removeItem('kevala-coi-reload'); } catch {}
    return false;
  }
  if (!('serviceWorker' in navigator) || !self.isSecureContext) return false;
  if (new URLSearchParams(location.search).has('nosw')) return false;
  try {
    if (sessionStorage.getItem('kevala-coi-reload') === '1') return false;
    await navigator.serviceWorker.register(swUrl);
    await Promise.race([
      navigator.serviceWorker.ready,
      new Promise((_, rej) => setTimeout(() => rej(new Error('sw timeout')), 4000)),
    ]);
    sessionStorage.setItem('kevala-coi-reload', '1');
    location.reload();
    return true;
  } catch {
    return false;
  }
}

/**
 * Runs a ~2 ms micro-probe comparing +simd128 vs +relaxed-simd `kevala_q4_matvec`
 * so non-VNNI x86-64 CPUs automatically pick `simd128` while ARMv8.2+ dotprod CPUs
 * keep `relaxed-simd`.
 */
async function probeFastest(rsMod, s128Mod, { shared = false } = {}) {
  const bench = async (mod) => {
    const imports = shared
      ? { env: { memory: new WebAssembly.Memory({ initial: 64, maximum: 32768, shared: true }) } }
      : {};
    const { exports: ex } = await WebAssembly.instantiate(mod, imports);
    if (!ex.kevala_q4_matvec || !ex.kevala_alloc || !ex.kevala_free) return Infinity;
    const rows = 256, cols = 640, bpr = cols / 32;
    const dBytes = rows * bpr * 16, sBytes = rows * bpr * 4;
    const wPtr = ex.kevala_alloc(dBytes);
    const scPtr = ex.kevala_alloc(sBytes);
    const xqPtr = ex.kevala_alloc(cols);
    const xsPtr = ex.kevala_alloc(bpr * 4);
    const xbPtr = ex.kevala_alloc(bpr * 4);
    const outPtr = ex.kevala_alloc(rows * 4);
    ex.kevala_q4_matvec(wPtr, scPtr, xqPtr, xsPtr, xbPtr, outPtr, rows, cols);
    const t0 = performance.now();
    for (let i = 0; i < 8; i++) ex.kevala_q4_matvec(wPtr, scPtr, xqPtr, xsPtr, xbPtr, outPtr, rows, cols);
    const dt = performance.now() - t0;
    ex.kevala_free(outPtr, rows * 4);
    ex.kevala_free(xbPtr, bpr * 4);
    ex.kevala_free(xsPtr, bpr * 4);
    ex.kevala_free(xqPtr, cols);
    ex.kevala_free(scPtr, sBytes);
    ex.kevala_free(wPtr, dBytes);
    return dt;
  };
  try {
    const [tRs, tS128] = await Promise.all([bench(rsMod), bench(s128Mod)]);
    return tS128 <= tRs ? { module: s128Mod, simd: 'simd128' } : { module: rsMod, simd: 'relaxed-simd' };
  } catch {
    return { module: s128Mod, simd: 'simd128' };
  }
}

/** Compile both +relaxed-simd and +simd128 when available and pick the faster one at runtime. */
export async function compileBest(baseUrl, { autoProbe = true, shared = false } = {}) {
  const s128P = WebAssembly.compileStreaming(fetch(`${baseUrl}_s128.wasm`));
  const rsP = WebAssembly.compileStreaming(fetch(`${baseUrl}_rs.wasm`)).catch(() => null);
  const [s128Mod, rsMod] = await Promise.all([s128P, rsP]);
  if (!rsMod) return { module: s128Mod, simd: 'simd128' };
  if (!autoProbe) return { module: rsMod, simd: 'relaxed-simd' };
  return probeFastest(rsMod, s128Mod, { shared });
}

/** Mobile-safe shared WebAssembly.Memory reservation step-down (2 GiB module max -> 1.5 -> 1 -> need). */
export function sharedMemory(modelBytes, headroomBytes = 32 << 20) {
  const need = Math.ceil((modelBytes + headroomBytes) / 65536);
  let lastErr;
  for (const max of [32768, 24576, 16384, need]) {
    if (max < need) continue;
    try {
      return new WebAssembly.Memory({ initial: 64, maximum: max, shared: true });
    } catch (e) {
      lastErr = e;
    }
  }
  throw lastErr || new Error('Shared WebAssembly.Memory allocation failed');
}

/**
 * Recommends total MT thread count (main thread + workers).
 * Defaults Android/mobile clients to 2T (1 worker) because big.LITTLE ARM CPUs
 * peak at 2T and regress at 4T+ due to efficiency-core barrier stalls.
 */
export function recommendedThreads() {
  const cores = (typeof navigator !== 'undefined' && navigator.hardwareConcurrency) || 4;
  const ua = (typeof navigator !== 'undefined' && navigator.userAgent) || '';
  const isMobile = /Android|iPhone|iPad|iPod|Mobile/i.test(ua);
  return isMobile ? Math.min(2, Math.max(1, cores)) : Math.max(1, Math.min(cores, 8));
}

/**
 * Instantiates kevala WASM with multi-threading enabled by default.
 * Uses `thread.js` persistent workers when crossOriginIsolated === true.
 */
export async function createKevalaMT({
  baseUrl = 'kevala_wasm',
  modelBytes = 160 * 1024 * 1024,
  threads = recommendedThreads(),
  threadUrl = 'thread.js',
  stackBytes = 256 * 1024,
} = {}) {
  const canMT = !!(threads > 1 && self.crossOriginIsolated && typeof SharedArrayBuffer !== 'undefined');
  if (canMT) {
    try {
      const mem = sharedMemory(modelBytes);
      const { module, simd } = await compileBest(`${baseUrl}_mt`, { shared: true });
      const { exports } = await WebAssembly.instantiate(module, { env: { memory: mem } });
      if (!exports.kevala_mt_set_workers || !exports.worker_loop || !exports.kevala_alloc) {
        throw new Error('MT WASM binary missing required exports');
      }

      const maxWorkers = threads - 1;
      const helpers = [];
      await Promise.all(Array.from({ length: maxWorkers }, () => new Promise((res, rej) => {
        const base = exports.kevala_alloc(stackBytes);
        const sp = (base + stackBytes) & ~15;
        const worker = new Worker(threadUrl);
        helpers.push(worker);
        worker.onmessage = (e) => (e.data === 'ready' ? res() : rej(new Error(`unexpected worker msg: ${e.data}`)));
        worker.onerror = (e) => rej(new Error(`thread failed: ${e.message}`));
        worker.postMessage({ module, memory: mem, sp });
      })));

      const t0 = performance.now();
      while (exports.kevala_mt_worker_count() < maxWorkers) {
        if (performance.now() - t0 > 5000) {
          throw new Error(`Timed out waiting for ${maxWorkers} parked workers`);
        }
        await new Promise((r) => setTimeout(r, 10));
      }

      exports.kevala_mt_set_workers(maxWorkers);
      return {
        exports,
        memory: mem,
        threads,
        simd,
        isolated: true,
        setWorkers(n) {
          exports.kevala_mt_set_workers(Math.max(0, Math.min(n, maxWorkers)));
        },
        shutdown() {
          if (exports.kevala_mt_shutdown) exports.kevala_mt_shutdown();
          helpers.forEach((w) => w.terminate());
        },
      };
    } catch (e) {
      console.warn('MT init failed, falling back to 1T:', e);
    }
  }

  const { module, simd } = await compileBest(baseUrl);
  const { exports } = await WebAssembly.instantiate(module, {});
  return {
    exports,
    memory: exports.memory,
    threads: 1,
    simd,
    isolated: false,
    setWorkers() {},
    shutdown() {},
  };
}

/** Parallel 32 MiB HTTP Range loader writing straight into contiguous WASM memory + Cache API. */
export async function loadPackRanged({
  url,
  bytes,
  partBytes = 0,
  targetMem,
  dstPtr,
  cacheName = 'kevala-pack-v1',
  concurrency = 8,
  chunkBytes = 32 << 20,
  onProgress,
}) {
  const urls = partBytes
    ? Array.from({ length: Math.ceil(bytes / partBytes) }, (_, i) => `${url}.${String(i).padStart(2, '0')}`)
    : [url];
  let cache = null;
  let cached = true;
  try { cache = await caches.open(cacheName); } catch {}

  const tasks = [];
  urls.forEach((u, i) => {
    if (!partBytes) {
      tasks.push({ u, key: u, at: 0, start: 0, end: bytes, whole: true });
      return;
    }
    const base = i * partBytes;
    const len = Math.min(bytes, base + partBytes) - base;
    for (let st = 0; st < len; st += chunkBytes) {
      const en = Math.min(len, st + chunkBytes);
      tasks.push({ u, key: `${u}?r=${st}-${en - 1}`, at: base + st, start: st, end: en, full: st === 0 && en === len });
    }
  });

  let loaded = 0;
  let lastReport = 0;
  const runTask = async (t) => {
    let resp = cache ? await cache.match(t.key).catch(() => null) : null;
    if (!resp) {
      cached = false;
      resp = await fetch(t.u, t.whole ? {} : { headers: { Range: `bytes=${t.start}-${t.end - 1}` } });
      if (!resp.ok) throw new Error(`Pack fetch failed: HTTP ${resp.status} for ${t.u}`);
      if (!t.whole && !t.full && resp.status !== 206) throw new Error(`Server ignored Range request for ${t.u}`);
      if (cache) {
        cache.put(t.key, new Response(resp.clone().body, {
          headers: { 'content-type': 'application/octet-stream', 'content-length': String(t.end - t.start) },
        })).catch(() => {});
      }
    }
    const reader = resp.body.getReader();
    let at = t.at;
    const limit = t.at + (t.end - t.start);
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      new Uint8Array(targetMem.buffer, dstPtr + at, value.length).set(value);
      at += value.length;
      loaded += value.length;
      if (onProgress && loaded - lastReport > 4e6) {
        lastReport = loaded;
        onProgress({ loaded, total: bytes, cached });
      }
    }
    if (at !== limit) throw new Error(`Pack download truncated: ${t.u}`);
  };

  let next = 0;
  await Promise.all(Array.from({ length: Math.min(concurrency, tasks.length) }, async () => {
    while (next < tasks.length) await runTask(tasks[next++]);
  }));
  if (cache && !cached) cache.put(`${url}?complete`, new Response('ok')).catch(() => {});
  return { bytes, cached };
}
