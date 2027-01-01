// thread.js — Persistent helper Worker for kevala WASM multi-threading.
// Instantiates the shared WebAssembly.Module on shared memory, assigns its own
// 256 KiB stack via __stack_pointer, signals ready, and parks in worker_loop().

onmessage = async ({ data }) => {
  const { exports } = await WebAssembly.instantiate(data.module, {
    env: { memory: data.memory },
  });
  exports.__stack_pointer.value = data.sp;
  postMessage('ready');
  setTimeout(() => exports.worker_loop(), 0);
};
