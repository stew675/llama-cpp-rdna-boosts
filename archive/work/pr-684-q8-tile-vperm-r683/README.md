Thanks for the quick turnaround on #679 and #681, and for adding the tight-threshold gate for the short-prompt case. While rebasing we noticed that our tree still carries a small change to the Q8_0 tile loader that we never sent you, so here it is.

This is one patch, only in `ggml/src/ggml-cuda/fattn-tile.cuh`. It makes the Q8_0 K/V load of the tile attention kernel a little cheaper on RDNA3 and RDNA4, and the output is bit-identical.

**What it does:** the loader converts each int8 to f16 on its own. With the patch, `v_perm_b32` puts `byte ^ 0x80` under the constant byte `0x64`, which is exactly 1024 + (q + 128) in f16, and one packed subtract of 1152 gives two values of q at once. Every int8 is exact in f16, so the multiply by the block scale has the same operands as before.

**Speed**, measured on r681, R9700, Q8_0 KV (Qwen3 file from unsloth, Qwen3.6 file from lmstudio-community). Each row compares one build with `GGML_CUDA_FA_TILE_PERM=0` and with the default:

| | off | on | |
|---|---|---|---|
| Qwen3-30B-A3B Q4_K_M, 1 GPU, tg128 at 32K, 3 pairs | 103.15 t/s | 106.42 t/s | +3.2 % |
| same, at 4K, 2 pairs | 153.52 | 154.58 | +0.7 %, within the run-to-run spread |
| Qwen3.6-35B-A3B Q4_K_M, 1 GPU, at 32K, 2 pairs | 136.75 | 136.72 | no change |
| NemoChonk Nano, 2 GPUs, MTP, reply after 31K / 130K / 253K, 1 run | 128.8 / 116.6 / 112.9 | 129.6 / 117.1 / 113.1 | +0.2 to +0.6 %, too small to tell from noise |

Our reading is that it shows up where the dense tile kernel is a larger share of the decode step, though we haven't profiled that split. In a harness that runs only the sparse kernel from #679, 4-token batches take 2 to 3 % less time (2.8 % against off, 2.0 % against stock), and 1-token batches are unchanged within noise.

**Checks**
- Greedy text is the same for stock r681, on and off: both Qwen models at 3.7K, 7.4K, 15K and 30K tokens. On Nano, the 100K greedy text is the same on and off.
- The sparse kernel's output hashes are the same for stock, on and off at 6 depths (8K to 245K cells), with 1 and 4 tokens.
- `test-backend-ops -o FLASH_ATTN_EXT`: 8167/8167, on and off.

**Worth knowing**
- `GGML_CUDA_FA_TILE_PERM=0` turns it off, for the dense and the sparse launches. The switch means the Q8_0 tile kernels are compiled twice on HIP. If you'd rather keep the build smaller, I'm happy to drop the switch.
- Other GPUs keep your conversion as it is.
- The RDNA3 GQA-6 fold kernel (`fattn-tile-gqa6-fold.cuh`) is not changed.
- It was run on gfx1201 only; gfx1100 was compiled but not run. An older version of the patch gave +2.0 % on a 7900 XTX in the same Qwen3-30B 32K test in November.

Diff: 1 file, +63 / -20. It applies to r683 (tree `e9c1bce7`) and gives tree `54bfe24a`. The measurements are on r681 (tree `aade4e40`, `ba107dce` with the patch); r683 differs from it only in `llama-graph.cpp`. Logs are in `logs/`. Nothing urgent on our side.
