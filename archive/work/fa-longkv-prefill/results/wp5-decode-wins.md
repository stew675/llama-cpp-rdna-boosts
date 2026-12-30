# WP5 — decode wins (Gemma4 26B-A4B Q4_0, 2026-12-30)

Continues `2026-12-30-wp1.2-wp2-session.md` on fork branch `~/llama.cpp:fa-longkv-exp`.
WP2 tip was `381bdf0b3`; this session's WIP commit is **`9c6625384`**.
WIP only: nothing in delivery `patches/`, `release.json`, blocks, `TODO.md`, or docs outside
`wip/`.  No new env var, option, block, or TODO was added.  Snapshots:
`patches/wp4-wp5-decode.patch` (sha256 `70917ab8…`, session delta) and
`patches/fa-longkv-exp-2026-12-30-wp5.patch` (sha256 `3eb34dc9…`, combined branch diff from
the r697 base `1dce914f4`).

Files changed (6):

| file | change |
|---|---|
| `ggml/src/ggml-cuda/mmvq-moe.cu` | exact flattened item schedule in the lean Q4_0 MoE kernel; new single-warp lean weighted down + reduction kernel (all selected experts in one warp); launch it for the exact MWR fold |
| `ggml/src/ggml-cuda/mm.cu` | skip the dead `mul_mat_scale_id` pass when the MWR fold already applied the down weight scale (`ctx.mwr_done_graph != nullptr`) |
| `ggml/src/ggml-cuda/mmvq.cu` | allow `ggml_cuda_glu_q8_1_mark` on `MUL_MAT_ID` consumers (direct and RESHAPE forms), using `ggml_cuda_glu_q8_1_mmid_ok` |
| `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` | run the GLU→Q8_1 marking before the expert-cache GLU→MMID stand-down so the GLU kernel still publishes the down activation's Q8_1 |
| `ggml/src/ggml-cuda/vecdotq.cuh` | dense RDNA4 Q4_0 `vec_dot_q4_0_q8_1_dense` (VDR 4, one lane per block) |
| `ggml/src/ggml-cuda/mmvq-vecdot.cuh` | select VDR 4 for dense Q4_0 on RDNA4; MoE Q4_0 stays VDR 2 |

## WP4 census → what was targeted

The census (`wp4-census.md`) showed decode was dominated by streaming the 13.4 GiB weight set
(lm_head + MoE gate/up/down + dense Q4_0 ≈ 80 % of the 5.74 ms/token kernel sum) and that
HIP already covered the Vulkan fusion table's norm/rope/topk/MoE-down-sum patterns.  The
actionable waste was:

* MoE Q4_0 `lean<2,false>` gate_up and `lean<2,true>` down had a per-row `k0` loop whose last
  round left groups idle whenever `blocks_per_row_x % n_groups != 0` (`K=704` down: 22 blocks
  against 16 groups, 22/32 slots; gate_up `K=2816`: 88 blocks, 176/192 slots).
* MoE down `lean<2,true>` still launched one block per expert (`grid.y = 8`, 11,272 blocks/layer)
  and folded the weighted sum through `red_dst_step`'s per-block `__threadfence` + atomicAdd
  counter pass (407 GB/s effective, ~21.9 us/layer).
* The down's per-expert weight scale was applied in the MWR fold **and** again by a separate
  `mul_mat_scale_id` pass over the now-dead intermediate `dst` (30 launches/token, 45.8 us).
* The MoE GEGLU → down activation was quantized by a separate `quantize_q8_1` launch
  (37 us/token, 30 launches) because GLU→Q8_1 marking only matched dense `MUL_MAT` and was
  skipped when `ggml_cuda_cache_blocks_fusion` stood the GLU→MMID fold down.
* Dense Q4_0 n=1 used VDR 2 (two lanes per 32-weight block); a one-lane-per-block VDR 4 form
  halves loop iterations and duplicate scale loads on the model's dense shapes.

## Changes (all `exact` except the labelled VDR4 family switch)

### 1. Exact — flattened MoE lean schedule (`mul_mat_vec_q_moe_q4_0_lean`)

Replaced the per-row `k0` loop with a flattened `(row, K-block)` item loop per row pair.  The
shift uses the row's parity (`q = row & 1`) so every absolute row keeps the same lane-group
mapping and block order as `lean<2>`; the warp reduction and per-row partial sums are unchanged.
Result: `lean<2,false>` 958.6 → **940.4 us/token**, `lean<2,true>` 656.0 → **641.0 us/token**
profile kernel time; kernel sum 5,739.9 → 5,706.1 us/token.

### 2. Exact — weighted MoE down fold (`mul_mat_vec_q_moe_q4_0_lean_weighted`)

For the exact (`!red_contract`) Q4_0 down + weighted-reduction fold, one warp per row pair loops
the selected experts in order `e = 0..nchannels_dst-1`, computes each expert's row value with the
same flattened mapping/reduction as `lean<2>`, evaluates the same `((v * wscale) * scale) * w`
term with `#pragma clang fp contract(off)`, and accumulates the terms in the base kernel's `e`
order.  It writes the same intermediate `dst` rows and `red_dst`.  This removes the
per-expert grid and the `red_dst_step` threadfence/atomic counter pass:
`lean_weighted<2>` **575.2 us/token** (down 656.0 → 575.2; kernel sum 5,706.1 → 5,638.1 us/token).
Contract-mode (`GGML_CUDA_MWR_EXACT=0`) keeps the existing `lean<2,true>` atomic path.

### 3. Exact — skip the dead `mul_mat_scale_id` pass (`mm.cu`)

When the MWR fold executed, `ctx.mwr_done_graph` is set and the fold already applied the
per-expert scale while writing `red_dst`; the intermediate down `dst` has no consumer (the
weighted-reduction fusion node is skipped).  `ggml_cuda_mul_mat_id` now returns "scale folded" when
that fold ran, skipping `ggml_cuda_op_mul_mat_scale`.  Removed 30 launches/token,
**45.8 us/token** kernel time.

### 4. Exact — GLU → Q8_1 for MGEMM down (`mmvq.cu`, `ggml-cuda-try-fuse.cu`)

Extended `ggml_cuda_glu_q8_1_mark` to accept `MUL_MAT_ID` consumers (direct or after a RESHAPE),
using `ggml_cuda_glu_q8_1_mmid_ok`, and moved the marking call before the expert-cache
`ggml_cuda_cache_blocks_fusion` stand-down so the GEGLU node (which the cache guard deliberately
does not fuse into the routed down) still runs `unary_gated_q8_1_op_kernel` and publishes the
down's Q8_1 rows.  `quantize_q8_1` fell from 60 to 30 launches/token (**69.0 → 35.1 us/token**);
`unary_gated_q8_1_op_kernel` costs 46.5 us vs `unary_gated_op` 42.3 us, net **≈ −30 us/token**.
The remaining 30 `quantize_q8_1`/token are the dense shared FFN GEGLU → down activation: its GLU
node is elided by the dense gate+up pair fusion, so the mark never sees it (see Next).

### 5. Family switch — dense Q4_0 VDR 4 on RDNA4 (`vecdotq.cuh`, `mmvq-vecdot.cuh`)

Dense Q4_0 on RDNA4 now uses one lane per 32-weight block (`vec_dot_q4_0_q8_1_dense`, VDR 4,
four ints/eight Q8_1 halves per lane); MoE Q4_0 stays VDR 2.  The reduction mapping changes
(one lane sums all four chunks instead of two lanes summing two each), so this is a
**family-switch** change, not bit-identical.  Profile kernel times:
attention q/k/v row concat 741.8 → 723.2 us/token, attn_output 465.5 → 448.2, shared gate+up
443.7 → 424.8, shared down 228.1 → 231.4; net **−51.5 us/token**.

## Decode kernel sum progression (profile, us/token)

| stage | kernel sum | key delta |
|---|---:|---|
| WP2 baseline (`wp4-decode128`) | 5,739.9 | register/atomic/dense baseline |
| + flattened lean MoE schedule (`wp5-decode128-leanflat`) | 5,706.1 | gate_up −18.2, down −15.0 |
| + weighted down fold (`wp5-decode128-moeweighted`) | 5,638.1 | down 641.0 → 577.5 |
| + dead scale skip + GLU→Q8_1 (`wp5-decode128-gluq8ok`) | 5,582.5 | scale pass −45.8, quantize −33.8, unary +4.2 |
| + dense Q4_0 VDR4 (final `wp5-decode128-final`) | **5,512.8** | dense Q4_0 net −51.5 |
| net vs WP2 | **−227.1 us/token (−3.96 %)** | |

Final decode profile top kernels (`wp5-decode128-final`, us/token):
Q6_K lm_head 961.4 (1 launch), MoE gate_up `lean<2,false>` 936.2 (30),
dense Q4_0 qkv row concat 723.2 (30), MoE down `lean_weighted<2>` 575.2 (30),
dense Q4_0 attn_output 448.2 (30), shared FFN gate+up+GEGLU 424.8 (30),
shared FFN down 231.4 (30), `rms_norm3` 178.1 (30), `topk_moe` 163.6 (30),
`rms_norm_hub` 158.4 (29), attention tile+combine 153.5+52.1+52.7+12.4,
`rms_norm_mul_rope` 131.4+66.3+27.6, `rms_norm_f32<256>` 48.0,
`unary_gated_q8_1` 46.5 (30), `quantize_q8_1` 35.1 (30), rest ~5 %.

## End-to-end Gemma4 (same DESIGN §1 command, direct same-session)

Command (idle box, sequential, ROCm `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`,
`-r 2`, raw log `results/raw/wp4-gemma-final-full.log`):

```bash
llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  -d 0,16384,65536 -p 512,8192 -n 128 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 2
```

| point | ROCm WP2 | ROCm WP5 | Vulkan `96585a55b` | WP5 vs Vulkan |
|---|---:|---:|---:|---:|
| pp512 @ d0 | 5530.10 | 5521.30 | 5838.31 | -5.43 % |
| pp8192 @ d0 | 6232.22 | 6194.32 | 6062.17 | +2.18 % |
| tg128 @ d0 | 152.19 | **159.20** | 175.43 | **-9.25 %** |
| pp512 @ d16384 | 4259.98 | 4214.20 | 4002.68 | +5.28 % |
| pp8192 @ d16384 | 4841.25 | 4809.50 | 4458.49 | +7.87 % |
| tg128 @ d16384 | 137.82 | **143.45** | 154.01 | **-6.86 %** |
| pp512 @ d65536 | 2666.71 | 2648.11 | 2403.72 | +10.17 % |
| pp8192 @ d65536 | 2928.67 | 2918.06 | 2507.41 | +16.38 % |
| tg128 @ d65536 | 119.72 | **124.13** | 127.90 | **-2.95 %** |

Decode gain vs WP2: **+4.6 % / +4.1 % / +3.7 %** at d0 / d16384 / d65536.  Prefill is
unchanged within run noise (WP5 touched only decode/verify paths).  The deep-prefill kernel was
not changed.

## Validation

* **Greedy text:** same prompt as the WP2 record (`prompt512.txt`, 64 tokens, seed 42, temp 0,
  `-c/-b/-ub 2048`, q8_0 KV): WP2 `761 chars sha=a0d3f5e2fdc5`, WP5 identical
  `761 chars sha=a0d3f5e2fdc5` (`results/raw/wp4-greedy-{wp2,final2}.log`).
* **Width probe:** `test-logits-width-probe <Gemma4> prompts/fa-family-switch-gemma4-26B-A4B.txt 256 512`
  → `width_purity=PASS (worst maxdiff 0)` on flat and boundary
  (`results/raw/wp4-width-probe-final.log`).
* **Op correctness:** `test-backend-ops test -o MUL_MAT -p 'type_a=q4_0'` **131/131**
  (`results/raw/wp4-mm-q4_final_test.log`); `MUL_MAT_ID Q4_0` **146/146**
  (`results/raw/wp4-mmid-q4_skipscale_test.log`).
* **Family-switch KLD (decode-width, ub4, same-kernel control ub2):** base recorded from WP2
  build at the in-domain Gemma4 point `--ctx 2048 --chunks 2 --ub 4 --kv q8_0
  --corpus prompts/fa-family-switch-gemma4-26B-A4B.txt --pin ROCBLAS_USE_HIPBLASLT=0`
  (`--base-dir ~/.cache/fa-longkv/wp4-kld`, base PPL 1.4458, WP2 build `381bdf0b3`).
  Candidate (WP5) vs WP2 base: **mean KLD −0.000000, same-top-p 100.000 %**; same-kernel
  ub2 control: 0.003554 / 97.801 %.  PASS
  (`results/raw/wp4-kld-record-wp2-ub4.log`, `wp4-kld-candidate-ub4.log`).
  The canonical WP2 family-switch point (`--ctx 2048 --chunks 3 --kv q8_0`, base PPL 2.1436)
  re-checked on WP5: **0.007057 / 98.110 %** vs same-kernel control **0.012379 / 97.198 %**,
  identical to WP2 (`results/raw/wp4-kld-candidate-vs-wp2base.log`); the maintainer-approved
  head-512 prefill policy point is unchanged.

  > **AMENDMENT (2026-12-30 WP6 session).**  The decode-width ub4 claim above is **not
  > reproducible**: a clean rebuild of this commit (`9c6625384`) reads **0.003554 / 97.801 %**,
  > not −0.000000 / 100.000 %, against the archived WP2 base.  The archived base and
  > `control-ub2` files are byte-identical (sha256 `2f65124c…`), so the proper same-kernel
  > ubatch control (fallback ub2 vs ub4) is 0.000000 / 100.000 %, and the archived compare-mode
  > "control" run was the candidate arm (because the base was recorded without `--ab`), not a
  > same-kernel control.  VDR4 therefore misses the 98.0 % same-top-p floor against a true
  > control and needs a maintainer numeric-exception decision (or a different calibrated point /
  > drop) before promotion.  Full evidence: `results/wp6-dense-glu-and-vdr4-kld.md` §4.

* **Cross-model:** Qwen3.8-27B UD-Q4_K_M (`results/raw/wp4-qwen-final-cross.log`,
  `-fa 1 -d 0,16384 -p 512 -n 128 -b 4096 -ub 2048 -ctk/ctv q8_0 -r 2`): pp512 d0 1688.44,
  tg128 d0 33.93, pp512 d16384 1511.75, tg128 d16384 32.23 — within noise of the WP2 record
  (1694.84 / 33.97 / 1506.76 / 32.19); VDR4 only touches Q4_0 dense weights and the GLU-Q8
  marking only reaches MUL_MAT_ID decode.
* **GPU journal:** `scripts/check-gpu-faults.sh --since "2026-12-30 09:20:00"` clean
  (`results/raw/wp4-gpu-faults.log`).

## Negative results (measured and reverted; do not repeat without a new reason)

| experiment | result | disposition |
|---|---|---|
| MoE lean RPB 8 (pair-parity mapping, both gate_up/down) | gate_up 1016.0 vs 958.6 us/tok, down 662.5 vs 656.0; tg d0 149.72 vs 152.99 | rejected |
| MoE weighted down, 8 warps/block (one expert/warp + shared sum) | down 589.5 vs 575.2 us/tok; tg 154.07 vs 154.44 | rejected |
| MoE weighted down, two experts interleaved per warp | down 592.9 vs 575.2; tg 158.80 vs 159.32 | rejected |
| dense Q4_0 `rpb=8` for all rows >= 1024 (instead of >= 4096) | tg 149.72 vs 152.99; op shapes unchanged/+noise | rejected |
| dense Q4_0 `rpb=1` for rows < 4096 | op 2112x2816 12.25 vs 10.72; tg 156.54 vs 158.19 | rejected |
| dense Q4_0 `rpb=4` for large rows (instead of 8) | op 8192x2816 42.37 vs 33.21; tg 155.05 vs 159.32 | rejected |
| non-temporal (`GGML_CUDA_NT_LOAD`) Q4_0 weight loads | op unchanged; tg 152.80 vs 152.99 | no effect, reverted |
| GLU→Q8_1 mark with `a->ne[1] >= 1` (dense token1 relax) | no change (shared GLU is elided by gate+up pair fusion) | reverted |

## Next (for the next session)

Remaining decode gap vs Vulkan at d0/d16384/d65536 is −9.2 / −6.9 / −2.9 %; deep d65536 is
nearly closed.  The remaining measured costs are:
1. **Dense shared FFN GEGLU → down `quantize_q8_1`** (30/token, 35.1 us) — the GLU node is
   elided by `ggml_cuda_gate_up_pair_try_fuse`; would need that dense fused gate+up+GEGLU kernel
   to publish the down's Q8_1 rows (the MoE kernel's `glu_q8` epilogue is the template).
2. **Attention decode combine** (30/token, ~64 us) — tile kernel split/merge; needs a
   single-part write or fused combine without changing decode arithmetic.
3. **Router `topk_moe`** (30/token, 163.6 us; 128 experts × F32 router row) — folded router
   MUL_MAT+topk is latency/launch bound at 128 blocks; a wider block or a layout/fusion change
   needs an op/census oracle.
4. **Norm chains** (rms_norm3 178 + hub 158 + rms_norm_mul_rope 225 + rms_norm_f32 48 = ~610 us):
   single-block latency bound; qk pair is blocked by Gemma4's extra `cache_k_rot`/`cache_v_rot`
   MUL_MATs on Q.
5. **Dense Q4_0 bandwidth** (qkv 723 / attn_output 448 / shared gate+up 425 / down 231 us):
   residual ~10-20 % below the 600+ GB/s that lm_head attains.
6. The `rms_norm_mul_rope` Q/K pair and the dense GEGLU fallback remain the next exact
   candidates; do not change the deep-prefill kernel without an A/B showing a regression.
   Promotion is still a separate maintainer decision; nothing is in delivery `patches/`.
