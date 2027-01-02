const assert = require("assert");
const fs = require("fs");
const path = require("path");
const { performance } = require("perf_hooks");
const { Worker } = require("worker_threads");

const mtDir = process.argv[2] || "dist-mt";
const files = ["kevala_wasm_mt_s128.wasm", "kevala_wasm_mt_rs.wasm"];

const WORKER_CODE = `
const { workerData, parentPort } = require("worker_threads");
(async () => {
  const { exports } = await WebAssembly.instantiate(workerData.module, {
    env: { memory: workerData.memory },
  });
  exports.__stack_pointer.value = workerData.sp;
  parentPort.postMessage("ready");
  exports.worker_loop();
})();
`;

async function waitParked(ex, target, timeoutMs = 5000) {
  const t0 = performance.now();
  while (ex.kevala_mt_worker_count() < target) {
    if (performance.now() - t0 > timeoutMs) {
      throw new Error(`Timed out waiting for ${target} parked workers (got ${ex.kevala_mt_worker_count()})`);
    }
    await new Promise((r) => setTimeout(r, 10));
  }
}

async function smokeTest(fileName) {
  const fullPath = path.join(mtDir, fileName);
  const bytes = fs.readFileSync(fullPath);
  assert.ok(WebAssembly.validate(bytes), `Invalid WASM: ${fullPath}`);

  const mod = await WebAssembly.compile(bytes);
  const memory = new WebAssembly.Memory({ initial: 256, maximum: 32768, shared: true });
  const { exports: ex } = await WebAssembly.instantiate(mod, { env: { memory } });

  for (const fn of [
    "__stack_pointer",
    "worker_loop",
    "kevala_alloc",
    "kevala_free",
    "kevala_mt_set_workers",
    "kevala_mt_worker_count",
    "kevala_mt_shutdown",
  ]) {
    assert.ok(ex[fn] !== undefined, `Missing export ${fn} in ${fileName}`);
  }
  assert.strictEqual(ex.kevala_mt_worker_count(), 0, `${fileName}: expected 0 workers before spawn`);

  const STACK_SIZE = 256 * 1024;
  const maxWorkers = 3;
  const workers = [];
  for (let i = 0; i < maxWorkers; i++) {
    const base = ex.kevala_alloc(STACK_SIZE);
    const sp = (base + STACK_SIZE) & ~15;
    workers.push(new Worker(WORKER_CODE, { eval: true, workerData: { module: mod, memory, sp } }));
  }

  await waitParked(ex, maxWorkers);
  assert.strictEqual(ex.kevala_mt_worker_count(), maxWorkers, `${fileName}: expected ${maxWorkers} parked workers`);

  // Dynamic clamping & switching smoke check
  for (const nw of [999, 0, 3, 1, 0]) {
    ex.kevala_mt_set_workers(nw);
  }

  // Clean shutdown & worker termination
  ex.kevala_mt_shutdown();
  await Promise.all(workers.map((w) => w.terminate()));
  console.log(`OK: ${fileName} (${bytes.length} bytes) — pool spawn, dynamic switching, shutdown passed`);
}

(async () => {
  for (const f of files) {
    await smokeTest(f);
  }
  console.log("ALL NODE MT SMOKE TESTS PASSED");
})().catch((err) => {
  console.error(err);
  process.exit(1);
});
