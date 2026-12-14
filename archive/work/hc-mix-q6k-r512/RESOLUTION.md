# `hc-mix-q6k-r512` — promotion record (r514)

The submitter's campaign is `README.md` and `logs/` in this directory (PR #516, `@briansp2020`).  This file is the
delivery's record of what was promoted, what changed in the fold, and what was re-measured here.

## What landed (r514, base `8e821c729`)

**Both commits, in the default set**, re-cut into the blocks that own the lines:

| block | what |
|---|---|
| `0003` | RDNA3_0 dense Q6_K with `K <= 512` takes the 1-warp `small_m` mmvq block (`mmvq_rdna3_0_q6k_short_k`, kill switch `GGML_CUDA_MMVQ_RDNA3_Q6K_SHORT_K=0`).  Bit-identical. |
| `0010` | `hc_mix_up_collapse_q8_rows8` gains the `Q6K` template arm (`vec_dot_q6_K_q8_1_vdr2`, 1-warp mmvq butterfly), the shared constructor / `supports_op` / CPU reference / combine+mix matcher / `test-backend-ops` Q6_K-up cases. |
| `0012` | `build_hc_mix` admits the Q8_0-down / Q6_K-up op at low rank 256 (both hc weights in a non-host buffer, `w_up` contiguous, `ne[1] == hc_dim`); `LLAMA_HC_MIX_Q6K=0` keeps the chain. |

## Corrections the delivery made at the fold

* **CPU Q6_K-up reference** (`ggml/src/ggml-cpu/ops.cpp`): the PR relaxed the shared `ggml_hc_mix` constructor
  without teaching the CPU reference the pair, so any backend falling back to the CPU asserted/aborted.  The branch
  dequantizes each Q6_K block with `ggml_get_type_traits(Q6_K)->to_float` and dots the chain's way.
* **`test-backend-ops` Q6_K-up cases** for `HC_MIX` and `HC_COMBINE_MIX` (the op oracle a hc-mix change owes):
  `wup_type` on `test_hc_mix` / `test_hc_combine_mix`, nt = 1,2,3,5,8, inject 1 and 2.  **62/62** `HC_MIX` and
  **23/23** `HC_COMBINE_MIX`, with and without `GGML_CUDA_HC_MIX_PIPE=0`.
* **Shape predicates tightened**: `supports_op` and `ggml_cuda_hc_combine_mix_fusable` now require the rank-256 form
  the kernel asserts (`ne[0] == QK_K`, `src[2]->ne[1] == QK_K`, `hc == 4`, `w_up->ne[1] == 4*n_embd`), and
  `build_hc_mix` checks `nb[1] == ggml_row_size(Q6_K, 256)`.
* Docs/credit: `DIAGNOSTIC.md` §59, `ENVIRONMENT.md` §59, `GREEDY-PURITY.md` §123, `INVARIANTS.md` r514,
  `CONTRIBUTORS.md` PR #516 row, `patches/README.md` blocks `0003`/`0010`/`0012`.

## Re-measured here (base r513 vs PR default, Qwen4-35B-A3B `UD-IQ4_XS`)

| arch | KLD (ub = 8) / same-top-p | PPL stock -> fused | width probe W=1..8 | tg128 stock -> fused (0001-only) |
|---|---|---|---|---|
| gfx1201 | 0.022543 / 93.817 % | 7.1738 -> 7.2054 | PASS 0 | 94.17 -> 119.13 (+27 %) (94.10) |
| gfx1100 | 0.023572 / 93.836 % | 7.2054 -> 7.1888 | PASS 0 | 102.94 -> 146.31 (+42 %) (112.84) |
| gfx1151 | 0.023945 / 93.824 % | 7.1932 -> 7.1863 | PASS 0 with `GGML_CUDA_MMQ_FEW_WMMA=0` | 55.26 -> 60.99 (+10 %) (55.25) |

`LLAMA_HC_MIX_Q6K=0` (0001 only) reads `-0.000000 / 100.000 %` and is byte-identical to stock in the width probe and
the 256-token greedy text on all three arches.  gfx1151's unpinned width probe fails on the stock r513 build too — the
documented D112 RDNA3_5-only few-row MMQ WMMA exception (`DIAGNOSTIC.md` §34) — so the pin is part of that arm.

The Q6_K-hc class is a documented **numeric arm** (same arithmetic class as the shipped Q8_0 fused mixer, 0.0226 /
93.9 % against its chain): the ub <= 8 point is re-baselined from r513, the canonical prefill point and prefill at
ub > 8 are unchanged.  Record: `benchmarks/2026-12-14-hc-mix-q6k-up.md`, `DIAGNOSTIC.md` §59, `GREEDY-PURITY.md` §123.
