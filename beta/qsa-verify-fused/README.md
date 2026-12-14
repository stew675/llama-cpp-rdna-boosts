# `beta/qsa-verify-fused` — the fused QSA indexer score and its derived key cache serve MTP verify batches

**One sentence:** qwen4exp's fused `INDEXER_SCORE` op and its incremental derived key cache only ran at
`n_tokens == 1`, so every MTP verify batch (2-4 tokens) on the QSA sparse decode arm fell back to the per-op
chain that re-gathers, pools, norms and ropes **every indexer key of the context on every step**; this patch
runs the fused op and the cache for the whole decode/verify band (`n_tps <= QSA_DECODE_BAND`, 8, one stream) and
scores the cached rows with one warp per row instead of one 256-thread block per row.

> **Status (2026-12-13): beta candidate, RE-CUT against r513** (`v19-8e821c729-r513`, tree `ba30d475`; r513 smoke 2026-12-13 vs the r509 cut: identical decode text, draft acceptance and image fingerprint, same speed; r509 checks 2026-12-13, all seven candidates stacked, QFN: KLD gate vs the r473 cut 0 at widths 1/4/256/512 (placement and doorbell-only arms, explicit and companion defaults; run on `752d4ccb9`, before the guard-only audit fixups), then on the final tree: decode text md5 `b315f659`, wide-read fingerprint `bc428b8b` and image fingerprint `e4590df507bd` all equal to the r473 cut; no agentic pass on r509; **this candidate's path did not run** in those checks (it needs the sparse decode arm, e.g. the attendance pool, which was off)).  Earlier: re-cut against r473 on 2026-12-10 (`v19-8e821c729-r473`; first cut 2026-12-06 on r437).
> The r462 port had one hand merge in `llama-memory-hybrid-idx.cpp` (r456 added a per-step `pool_incremental`; kept
> upstream's guard, `pool_blk_end` recorded only when it holds); r462 -> r473 picked cleanly.  **Not re-measured
> since r437**: the KLD, rollback and speed checks below are r437 numbers, and a multi-sequence check of the `<= 8`
> advance under r456's guard is owed.  Default path when the sparse
> decode arm runs (`--kv-attendance-pool on`, or `LLAMA_MTP_SPARSE_DECODE=1`); the dense arm is untouched.
> Applies alone; shares `llama-context.cpp` and `qwen4exp.cpp` with `../host-moe-doorbell/` and
> `../graph-width-slots/` (different hunks).  Contributed by Andrew Ward (GitHub `ioctlLR`), who is the patch's author.
> Nothing here is part of `patches/`, `release.json` or `rdna-boosts-all.patch`.  On promotion it belongs to the
> block(s) that own the indexer op, the qwen4exp graph and the hybrid-idx memory; that is the maintainer's decision.

## Files

| file | what | sha256 |
|---|---|---|
| `qsa-verify-fused.patch` | 7 files: `ggml.h`, `ggml.c`, `ggml-cuda/indexer-score.cu`, `src/models/qwen4exp.cpp`, `src/llama-memory-hybrid-idx.{h,cpp}`, `src/llama-context.cpp` | `90f1fb90bb70b6eb104c931342d7338c50b4ae539f31ebdfc0ffebaae0707b5f` |

`git am` on the r513 tip (`4dcf295bd`) gives tree **`d29ce2bb5eed381660d9b65da056c53999006bc7`**; `apply-all.sh
--include-beta` on a fresh checkout (all seven candidates) gives **`30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b`** (verified 2026-12-14).

## Why (1x R9700, Qwen3.8-Flash-Next UD-IQ4_XS, MTP n-max 3, pool on, 96K depth; rocprofv3 kernel times in the
## CPU-expert config described under "Measured", i.e. with local patches that are not part of this candidate)

A rocprofv3 trace of decode at 96K showed the pool's own kernels are cheap (~0.6 ms per verify step); what the
pool costs is the **decode arm** it selects.  With a plain device KV, decode is dense FA (6.0 ms/step at 96K).
With the pool, the cache "streams" (`qwen4exp_kv_streams()`), so decode takes the QSA sparse arm, and at verify
width the indexer ran the per-op chain: `k_get_rows` 2.16 + `cpy_2d` 2.21 + `k_bin_bcast` 1.23 + `rope_multi`
1.06 + `mul_mat_vec_f` 0.86 + `rms_rows` 0.40 + `scale` 0.31 = **~8.2 ms/step, linear in depth** (kernel times
under the profiler).  This is probably also why `LLAMA_MTP_SPARSE_DECODE` was measured as losing at every depth.

Once the fused op ran at verify width, the trace showed the fused kernel itself at 5.9 ms/step: one 256-thread
block per 4-cell row (~24K rows per layer at 96K), 64 threads in the dot, one thread in the epilogue, ~25x above
its memory floor.

## The change

1. `ggml_indexer_score(..., bias, n_tps, r, ...)`: `n_tps` query tokens per stream (op param 15, `<= 8`);
   `bias` may be NULL (the derived-bias band, where the top-k adds the per-block bias).
2. `indexer-score.cu`: each block row is pooled/normed/roped once and scored against every query token.
   **Derived rows** (below the cache's limit) run a new kernel, one WARP per row, 8 rows per block, the band's
   queries staged in shared memory.  Lane `l` owns float pairs `l` and `l+32`, the same pairs mmvf's warp 0 and
   warp 1 own, so every partial, xor-tree reduce and `w0 + w1` is the same operation in the same order:
   **byte-identical** to the 256-thread kernel.  Only the raw tail rows (the partial/spare block) still go
   through the 256-thread kernel, walked from the end.  `GGML_CUDA_QSA_SCORE_WARP=0` restores the single kernel.
3. `qwen4exp.cpp`: the fused path's guard is `n_tps <= QSA_DECODE_BAND && n_stream == 1` instead of
   `n_tokens == 1` (a multi-stream batch keeps the per-op chain, as before; the derived cache exists only for one
   stream).  `llama-context.cpp`: the input-tensor census steps over a NULL src instead of stopping (the score op
   leaves `src[5]` NULL without a bias and still has `src[6..7]`; the census only feeds a log line).
4. `llama-memory-hybrid-idx`: the derived cache advances on the whole band (`n_tokens <= 8`).  **Rollback:** a
   rejected draft is a `seq_rm` from the first rejected position, which used to drop the whole pool (and would
   now force a full re-fill every step).  Rows are full positional blocks `[pb*r, pb*r + r)` numbered in block
   order, so `seq_rm(p0)` now keeps the rows that end before `p0` (`pool_invalidate_from`; the end position of
   each row is recorded per ratio when `set_input_qsa` groups a single, unranked stream).  A ranked (M-RoPE
   image) or multi-sequence grouping, `p0 <= pos_min`, and every other cache edit still drop the whole pool.

## A/B (2026-12-13, all candidates stacked, r509 cut; the r513 cut gives the same text and speed)

1 x R9700 (gfx1201, 32 GiB), Ryzen 9 9950X3D, 60 GB RAM, ROCm 10.1.0.  Fresh server per arm per round, medians of the
warm rounds (first dropped), `ROCBLAS_USE_HIPBLASLT=0` on every arm, fixed expert map with `GGML_CUDA_HOST_MOE_ADAPT=0`
where placement is on.  QFN = Qwen3.8-Flash-Next UD-IQ4_XS (`-c 131072`, shared Q4_K_M MTP head); Qwen4 =
Qwen4-35B-A3B (unsloth Q8_0 / UD-Q4_K_XL, Q8_0 MTP head).

| model | baseline | result |
|---|---|---|
| QFN | the stack without this patch, `--kv-attendance-pool on`, 768-token decode after a 57K-token prompt | **37.6 vs 39.3 ms/step (−4.3%)**, 64.6 vs 61.8 t/s, identical text |
| Qwen4 Q8_0 | same (both builds placed 184 experts per layer) | **23.4 vs 26.3 ms/step (−11%)**, 109 vs 97 t/s (round 2; 2 rounds), identical text |


## Measured

**Exactness** (`BETA-TESTING.md` §2, `-c 8192`, width 4, pool on, fork default config `-ncmoe 32`):

| arm vs base | mean KLD | max | same top |
|---|---|---|---|
| (a) warp-row kernel vs 256-thread kernel | **0.000000** | 0.000059 | 100 % |
| (b) derived cache on vs off | **0.000000** | 0.000059 | 100 % |
| (c) this patch vs the per-op chain | 0.000015 | 0.0074 | 100 % |

The max of ~6e-5 is the run-to-run floor of `llama-perplexity`'s KL mode on this box (a rerun of the same arm
against its own base reads 0.000050).  (c) is expected not to be 0: the per-op chain scores the band with one
multi-column `mul_mat` (`mul_mat_vec_f_vb` in the trace), the fused kernel with the single-column mmvf order.
In the CPU-expert config (below, another corpus) the same comparison read 0.0018 (99.5 % same top), with the
derived cache on and off giving identical numbers; the difference between 0.000015 and
0.0018 is the corpus, not the config: this build in the fork default config on the CPU-expert run's corpus reads
0.0020 (max 0.69, 99.39 % same top).

**Rollback** (llama-server, MTP on, greedy, 512 tokens at 32K, 4 fresh servers): the server's text flips between
two outcomes run to run with or without the cache (first difference at the same character); each cache-on run
equals a cache-off run byte for byte.

**Decode speed**, CPU-expert config (`MOE_EXPERT_CACHE_MIB=0 MOE_HOST_POOL_MIB=0 LLAMA_TENSOR_HOST_BUFT=0` plus a
local host-MoE patch set that is not part of this candidate, `-ncmoe 48` with ~159 experts per layer placed in
VRAM), 2048 tokens, `ignore_eos`, greedy:

| | 32K | 96K |
|---|---|---|
| pool, per-op chain | 54.6 t/s | 51.7 t/s |
| pool, this patch | 55.3 t/s | 56.3 t/s |
| plain device KV (dense arm) | 57.1 t/s | 57.5 t/s |

One run per cell; the per-op-chain row is from an earlier session than the other two (the plain-KV arm read
56.8 / 56.5 t/s in that session, so cross-session drift is ~1 t/s).

At `-c 262144` and 192K depth (same config): **pool + this patch 51.9 t/s vs plain device KV 48.3 t/s** (the
pool's freed VRAM keeps 158 experts per layer resident vs 131).

**Decode speed, fork default config** (`BETA-TESTING.md` §3, `-ncmoe 32`, expert arena, 96K): per-op chain
21.3 / 21.6 t/s, this patch 20.8 / 21.5 t/s (two runs each, order reversed in the second): no difference
beyond noise.  Why the saving does not show at ~170 ms per verify step in this config is not established (the
fused op does launch there: `GGML_CUDA_QSA_SCORE_LOG=1` on llama-server at 35K depth logs `fused-score ...
dst=[8832,4,1] ... derived-cache warp-rows`, i.e. verify width 4).

**Not run:** CUDA, other GPUs, `-sm layer` multi-GPU, `n_stream > 1`, images in context (the ranked grouping takes
the full-drop fallback), prefill (unchanged: `n_tps >= 9` never takes the fused path), the dense arm with
`LLAMA_MTP_SPARSE_DECODE=1` on a resident KV (where the fork measured the sparse arm losing before this fix).
