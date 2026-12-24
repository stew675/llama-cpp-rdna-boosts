Thank you for folding #607 into r601, and for the verify-width launch and host check in that fold, which kept this follow-up small.

Our original #607 had a gfx1100 arm that we left out, because it depended on gfx1100 launcher tuning that stock does not have. This is that arm and its launcher tuning, offered in case it's useful: two small commits for the 7900 XTX (RDNA3_0), bit-identical in every check below.

| | commit | files, +/- | switch |
|---|---|---|---|
| 0001 | gfx1100 Q8_0 rows per block at the MTP verify width: 2 rows for 8-warp blocks, 1 for one-warp (small_m) blocks, one-row fallback from 256 blocks instead of 512 | 2, +18/-1 | build-time `GGML_MMVQ_RDNA3_Q8_0_RPB_WIDE` / `_RPB_NARROW` / `_MIN_BLOCKS` |
| 0002 | the verify-width dense row concat also takes RDNA3_0 Q8_0 (Qwen4-35B-A3B: shared-expert gate + up, attention K + V; about 50 fewer launches per verify step) | 1, +38/-3 | `GGML_CUDA_MMVQ_ROW_CONCAT_VERIFY` (default on, `=0` off) |

Net diff: 2 files, +56/-4. 0002 builds on 0001 (its matcher mirrors 0001's launcher rule), so they go in order. Each commit message gives the exact conditions; anything outside them launches as before. T = 1, RDNA4 and NVIDIA paths are unchanged.

**Measured on stock r612** (`6323788bf1`, release `v20-6a72ead81-r612`), 7900 XTX, ROCm 10.1. Qwen4-35B-A3B UD-Q4_K_XL, `llama-server -fa on -np 1 -c 4096`, MTP n-max 2, greedy, 256-token replies (2 warm-up + 6 per prompt, median per load), CPU clock fixed. 12 loads interleaved S C Q Q C S S C Q Q C S:

| MTP-2 t/s | S = r612 | C = + 0001 | Q = + 0001 + 0002 |
|---|---|---|---|
| "sky" prompt | 186.9 | 191.7 (+2.5 %) | 192.8 (**+3.2 %**) |
| "hash table" prompt | 184.9 | 188.6 (+2.0 %) | 190.2 (**+2.9 %**) |

S is a binary equivalent to stock: r612 + 0002 alone with its switch at 0, which leaves every verify-width launch as in r612. C is r612 + 0001 + 0002 with the switch at 0 (0001 only). Q is the same binary with the switch at 1. In these 12 loads, every C and Q load measured above every S load (logs in `logs/`). 0002 by itself on r612, with the stock launcher rule, gave only +0.3 %, so we are offering them as a pair.

**Exactness.** Every check below gives the same result for stock, C and Q (0001 + 0002 with 0002's switch at 0 and at 1), with 0 GPU faults:
- `test-logits-width-probe` (P 2048, ub 512, W 1..8) on UD-Q4_K_XL and Q4_K_M: the same hash table.
- Server greedy, 1,024 tokens, MTP-2: sky prompt `a73ba20d92e3` (draft acceptance 381/568), hash-table prompt `abe86d7d5261` (397/554). MTP-3 gives the same two texts (414/753, 441/699).
- A 2,761-token prompt with MTP-2: `9d59723a3e9f`.
- Plain decode, no MTP, the same two prompts: Q4_K_M `c594d89f5538` / `50199255d051`, Qwen3.6-35B-A3B Q4_K_M `e366f37311f4` / `efcfe82f7969`.

GPU kernel census (rocprofv3, MTP-2) for r612 + 0002 alone, switch on vs off: 119,205 -> 113,606 launches, kernel time -0.9 %.

**Base.** Both commits apply cleanly with `git am` on stock r618 (tree `ec98f22db0c6`; applied tree `2fb097a824d3`); `mmvq.cu` and `mmvq-rdna-params.cuh` are unchanged from r612 to r618, so the diff is the same as the one measured. Logs in `logs/`.

Nothing urgent on our side. Happy to rerun on r618 or on other models, or to reshape it to fit your block layout.
