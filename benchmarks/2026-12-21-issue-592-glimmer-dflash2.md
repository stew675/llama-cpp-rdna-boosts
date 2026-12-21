# Issue #592 — Glimmer 1.5 30B + DFlash2 on gfx1201 (r584)

Date: 2026-12-21. Box: R9700 gfx1201, ROCm 10.2, 1 GPU, q8_0 K/V, FA on.
Model files: `/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` +
`dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf` (the reporter's exact pair).

## Findings

1. **Derived kq-mask reuse rejected iSWA wrappers** (`llama-graph.cpp/.h`, block 0012): Glimmer target and
   DFlash draft are both iSWA, so every verify/draft step rebuilt the graph (`graphs reused = 1` on r583,
   8/8 short and 150/160 long after the fix; `LLAMA_KQ_MASK_DERIVED=0` equal text).
2. **Few-row WMMA removed at r531** (`mmq-few.cu`/`quantize.{cu,cuh}`, block 0007): restored from upstream
   for the **9..16-column class only** (`min_ncols = max(9, range.x)`); W=1..8 stays the single MMVQ arm.
   `test-backend-ops perf` Q4_K `m=4096,n=16,k=14336` gfx1201: base 97.8 us, r583 145.3 us, r584 83.95 us.
3. **Dense pair fusion bypassed the restored few-row arm at W=16** (`mmq.cu`, block 0003):
   `ggml_cuda_mul_mat_q_pair_try_fuse()` merged Q/K/V and ffn gate/up pairs sharing src1 and called
   `ggml_cuda_mul_mat_q` twice, so the 19968-row and 256/1024-row Q4_K weights ran plain MMQ. It now
   declines when either node is claimed by `ggml_cuda_should_use_mmq_few()`, matching the gate+up fusion guard.

## Measurements (interleaved, 1 GPU)

| arm | target pp16 (llama-bench -r20) | target pp16 @ d4096 | reporter quick n=128 decode |
|---|---:|---:|---:|
| upstream base `6a72ead81` | 368.0-368.4 t/s | 342.8-346.6 t/s | 68.67-68.77 t/s |
| r583 (pre-fix) | 342.8-343.1 t/s | — | 41-52 t/s (handover) |
| r584 (`fix-592` + pair guard) | 360.7-363.2 t/s | 334.2-337.8 t/s | 67.79-68.21 t/s |

Op/behaviour checks: Glimmer Q4_K_XL width probe P=256 flat+boundary PASS maxdiff 0 (W=1..8); Qwen3.8-27B
Q4_K_M P=512 flat+boundary PASS maxdiff 0; `test-backend-ops test -o MUL_MAT -p 'type_a=(q4_K|q5_K|q6_K|iq4_nl)'`
484/484; same-seed greedy text base vs r584 identical on Glimmer target (plain and `draft-dflash2 n_max 15`,
235 chars sha256 `14b7cfe8...`) and Qwen3.8-27B Q4_K_M (sha256 `59ae16a5...`); canonical
`gate-prefill-logits.sh` 0.000000 / 100.000 %.

The ~1-2 % target-only residual (pp16 and pp16@d4096) is within this box's run spread; the reporter's total
decode arm is at parity with base (67.8-68.2 vs 68.7 t/s) after being 41-52 t/s before the fixes.
