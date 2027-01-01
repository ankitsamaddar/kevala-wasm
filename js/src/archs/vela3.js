// Vela 3.1 (UltraBERT bidirectional encoder + cosine/tau & MLP readout) architecture plugin.
// Runs on the CPU in one WebAssembly instance via kevala_decide.

export default {
  arch: "vela3",
  about: "Vela 3.1 UltraBERT bidirectional encoder with cosine/tau + MLP decision readout (up to 32K tokens)",
  maxShards: () => 1,
};
