# RDNA3: opt-in repack of dense Q4_K weights to 16-row strips (Glimmer + DFlash-2: 7-8 % less time per writing pass on gfx1100)

Thanks for writing up `wip/q4kw-rdna4-general` and the I8 notes in such detail. We had been working on the same idea for the 7900 XTX, so here is our version in case it is useful for I8, either as it is or as a source of parts.

**The change.** With `GGML_CUDA_Q4K_STRIPS=1` (off by default), large dense Q4_K matrices are repacked in place after loading, into strips of 16 rows. This only works when all 8 scales and all 8 mins of each super-block are equal. Glimmer's file has that in all 339 large matrices (313 in the model, 26 in the drafter). A matrix that doesn't is left as it is, and one log line says how many were repacked.

| tokens | kernel |
|---|---|
| 1 to 8 | `sudot4`, one row per lane |
| 9 to 127 | `v_wmma_i32_16x16x16_iu8`, 16 tokens at a time |
| 128 and up | the tile your code picks for Q4_K; the exact INT8 tile gets a loader for the new layout |

**It needs the arena fix in #688.** The repack uses more of the Q8_1 arena. With this patch but without that fix, the width probe fails at 8 tokens on Glimmer.

**Results.** r694, 7900 XTX (303 W limit), Linux, ROCm 10.1, Muse-Glimmer-1.5-30B UD-Q4_K_XL, q8_0 KV. Order: stock, patch, patch, stock.

Time per writing pass with the DFlash-2 drafter (Q4_K_M), n-max 7, probabilistic drafting:

| | r694 | + patch | |
|---|---|---|---|
| 1 slot, greedy | 33.7 / 34.1 ms | 31.5 / 31.8 ms | -7 % |
| 1 slot, sampled | 34.0 / 34.4 ms | 31.3 / 31.4 ms | -8 % |
| 2 slots, sampled | 38.4 / 38.7 ms | 35.3 / 35.3 ms | -8 % |

A writing pass is one draft-and-verify step: generation time / (generated tokens - accepted draft tokens), per slot. I compare this because the text differs from stock, so tokens per second also depends on how many drafts happen to be accepted. In these runs that went both ways: 134.4 -> 127.9 t/s for the greedy row, 106.4 -> 114.7 and 98.3 -> 105.9 t/s per slot for the other two (means of the two runs).

`llama-bench`, `-ub 2048`, no drafter, t/s:

| | r694 | + patch | |
|---|---|---|---|
| pp64 | 690 / 694 | 758 / 760 | +10 % |
| pp512 | 1078 / 1096 | 1119 / 1125 | +3 % |
| pp2048 | 1175 / 1203 | 1227 / 1234 | +3 % |
| pp4096 | 1158 / 1181 | 1205 / 1213 | +3 % |
| tg128 | 47.7 / 47.7 | 48.2 / 48.2 | +1 % |

VRAM is the same.

**Checks**
- KLD, with stock at `-ub 1024` as the reference: the patch at `-ub 1024` gives 0.000000. At `-ub 256`, stock and patch both give 0.000394. At `-ub 8`, stock gives 0.000414 and the patch 0.000436 (± 0.00002).
- `test-logits-width-probe`: PASS at 256 and 4096 tokens.
- `test-backend-ops -o MUL_MAT`: 4126/4126. This covers the existing paths only: the new type is created while a model loads, so the op test can't reach it.
- In a kernel trace of one 900-token reply, the 1-8 token kernel ran 48,854 times and the INT8 tile 2,477 times. That reply had no batch of 9 to 127 tokens; the pp64 row is the measurement for that kernel.
- No GPU faults.

**Worth knowing**
- Not bit-identical to stock below 128 tokens. Widths 1 to 8 are identical to each other, but 9 to 127 tokens use another kernel with a different rounding order.
- It is active only when there is a single RDNA3_0 GPU, and only for matrices with K >= 4096 and at least 16M weights. Only `MUL_MAT` can read a repacked matrix; other access to it stops with an assert.
- It adds an in-memory type to `ggml.h` (`GGML_TYPE_Q4_K_STRIPS`). GGUF files with that type number are refused.
- Differences from Q4KW: this one needs the equal scales, and I haven't tried it on RDNA4 or gfx1151.
- The layout follows kazuho's [citri-museglimmer15-rx7900xtx](https://github.com/kazuho/citri-museglimmer15-rx7900xtx) (MIT). The kernels are our own, but credit for the layout belongs there.

One commit on r694 plus the arena fix (tree `35b556206c97` -> `a40d988323a9`). Logs are in `logs/`. Nothing urgent on our side, and I'm happy to test other models, change the switch, or help port parts of it to Q4KW.
