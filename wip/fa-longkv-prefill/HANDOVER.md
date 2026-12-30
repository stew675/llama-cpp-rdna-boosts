# Next-session prompt — FA long-KV prefill (prefill done; WP4/WP5 decode wins landed)

Status: **ACTIVE (2026-12-30, end of WP4/WP5 session).**  Read [`README.md`](README.md),
[`DESIGN.md`](DESIGN.md), [`IMPLEMENTATION-PLAN.md`](IMPLEMENTATION-PLAN.md),
[`results/wp4-census.md`](results/wp4-census.md),
[`results/wp5-decode-wins.md`](results/wp5-decode-wins.md),
[`results/2026-12-30-wp0-wp1.1-session.md`](results/2026-12-30-wp0-wp1.1-session.md) and
[`results/2026-12-30-wp1.2-wp2-session.md`](results/2026-12-30-wp1.2-wp2-session.md) before changing
anything.

Repo: `/home/stew675/llama-cpp-rdna-boosts` (branch `fa-longkv-prefill`).  Fork worktree:
`/home/stew675/llama.cpp` on WIP branch **`fa-longkv-exp`**, commit **`9c6625384`** (WP4/WP5 on
WP2 `381bdf0b3`, on WP0/WP1.1 `4635fe3fb`, r697 base `1dce914f4`); `build-rocm` is built from it.
Snapshots: `patches/fa-longkv-exp-2026-12-30-wp5.patch` (combined from r697 base),
`patches/wp4-wp5-decode.patch` (this session delta) and the earlier WP0/WP1.1/WP2 patches.
Vulkan reference `~/vanilla/llama.cpp/build-vulkan` is clean again (upstream `96585a55b`; its
temporary WP0 harness patch is saved in `patches/`).
Box: `radix`, one R9700 / gfx1201, ROCm 10.2, local work only (no `ssh`).
Target model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`.
Cross-model (head-256): `/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf`.

## Current standing vs Vulkan (Gemma4, post-WP2, direct same-session -r 2)

Command: `llama-bench -fa 1 -m <Gemma4> -d 0,16384,65536 -p 512,8192 -n 128 -b 4096 -ub 2048
-ctk q8_0 -ctv q8_0 -r 2`, ROCm `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`, Vulkan
`GGML_VK_VISIBLE_DEVICES=1` (WP2 = commit `381bdf0b3`; raw logs under `results/raw/wp2-*`):

| point | ROCm WP1.1 | ROCm WP2 | Vulkan | WP2 vs Vulkan |
|---|---:|---:|---:|---:|
| pp512 @ d0 | 5335.49 | 5530.10 | 5838.31 | -5.28 % |
| pp8192 @ d0 | 5841.41 | 6232.22 | 6062.17 | **+2.80 %** |
| tg128 @ d0 | 151.25 | 152.19 | 175.43 | -13.24 % |
| pp512 @ d16384 | 3107.39 | 4259.98 | 4002.68 | **+6.43 %** |
| pp8192 @ d16384 | 3449.10 | 4841.25 | 4458.49 | **+8.58 %** |
| tg128 @ d16384 | 137.60 | 137.82 | 154.01 | -10.51 % |
| pp512 @ d65536 | 1402.08 | 2666.71 | 2403.72 | **+10.94 %** |
| pp8192 @ d65536 | 1515.35 | 2928.67 | 2507.41 | **+16.80 %** |
| tg128 @ d65536 | 120.01 | 119.72 | 127.90 | -6.39 % |

**Deep prefill is now ahead of Vulkan** (pp8192 @ d65536 +16.4 %, target exceeded).  WP4/WP5
then closed part of the decode gap: `tg128` is now **159.20 / 143.45 / 124.13 t/s** at
d0/d16384/d65536 vs Vulkan 175.43 / 154.01 / 127.90 (**-9.25 % / -6.86 % / -2.95 %**; WP2 was
152.19 / 137.82 / 119.72).  Prefill is unchanged (pp512 d0 5521.30, pp8192 d0 6194.32, d16384
4214.20/4809.50, d65536 2648.11/2918.06 vs Vulkan 5838.31/6062.17, 4002.68/4458.49,
2403.72/2507.41).  WP2's dedicated `pp_attn_q512` op is 53.6-61.8 TF at kv16K-65K vs r697
native ~19.5-21.7 TF and Vulkan ~50 TF; resources 57,856 B LDS / 256 VGPR / 0 B scratch.

## State left by WP0 + WP1.1 + WP1.2 + WP2 + WP4 + WP5

- **WP0 done:** model-shaped `test-backend-ops` cases, op baselines, kernel census/VGPR, calibrated
  base (`~/.cache/rdna-boosts/gates/fa-longkv/prefill-logit-gfx1201-gemma-4-26B_q4_0-it-kvq8_0-ch3-rocm-10.2.0-gfx120X.kld`).
- **WP1.1 done:** `ggml_cuda_fa_prefill_stages` (RDNA4 head > 256 reads q8_0 natively; exact).
- **WP1.2 done:** best Q-in-LDS family-switch generic row `(256,1,64,64,64,64,1,false)` ~35.9/35.1 TF
  kv16K and 26.9/34.5 TF kv65K, still below Vulkan and capped at K2=V2=64 by 64 KiB LDS; recorded
  in `results/wp1.2-head512-config-rows.md` (temporary hook removed; not in snapshot).
- **WP2 done (WIP only):** `fattn-prefill-rdna4.cu` `pp_attn_q512` (warp-pair D-split, BQ=8, 8 warps,
  57,856 B LDS, 256 VGPR, 0 B scratch), behind existing `GGML_CUDA_PP_ATTN` kill switch; no new
  env/option/block/TODO.  Op 53.6-61.8 TF; Gemma4 end-to-end ahead of Vulkan at all deep prefill
  points; FA head-512 13/13, head-256 GQA-6 105/105; width probe PASS maxdiff 0; greedy default ==
  fallback `586 chars sha=0330134e3821`; Qwen3.8-27B within noise; journal clean.
- **WP4 done:** fusion/launch census (`results/wp4-census.md`): WP2 baseline decode kernel
  sum 5,739.9 us/token (~582 launches/token); fusion diff vs Vulkan table isolated dead MoE
  scale pass, MoE GEGLU→down quantize, down atomic/fence pass, lean slot underfill and dense
  Q4_0 VDR.
- **WP5 done (WIP commit `9c6625384`):** exact flattened MoE lean schedule, single-warp lean
  weighted down fold (all experts in one warp), skip of dead `mul_mat_scale_id` when the MWR
  fold applied the scale, GLU→Q8_1 for MUL_MAT_ID (MoE GEGLU→down), and dense RDNA4 Q4_0
  VDR4 (family switch, KLD −0.000000 / 100.000 % at the ub4 point vs WP2 base, control ub2
  0.003554 / 97.801 %).  Final decode kernel sum **5,512.8 us/token** (−227.1 us, −3.96 %);
  Gemma4 decode **+4.6 % / +4.1 % / +3.7 %** vs WP2; greedy text identical WP2==WP5
  (`761 chars sha=a0d3f5e2fdc5`); width probe PASS; `MUL_MAT` Q4_0 131/131, `MUL_MAT_ID` Q4_0
  146/146; Qwen3.8-27B within noise; GPU journal clean.  Full record:
  `results/wp5-decode-wins.md`.  Nothing in delivery `patches/`, `release.json`, blocks, TODO;
  no new env/option/block/TODO.
- **Policy decision approved (maintainer, 2026-12-30):** the family-switch point recorded at
  `~/.cache/rdna-boosts/gates/fa-longkv/…-familyswitch-kvq8_0-pROCBLAS-USE-HIPBLASLT-0-ch3-rocm-10.2.0-gfx120X.kld`
  (base PPL 2.1436 arm `GGML_CUDA_PP_ATTN=0`; control ub256 PPL 2.1458; candidate
  **0.007057 / 98.110 %** vs control **0.012379 / 97.198 %**) is accepted for future promotion of
  the prefill changes for this model despite the 0.005 absolute mean-KLD limit.  This is **not**
  promotion: nothing is in delivery `patches/`/`release.json`/blocks/`TODO.md`, and promotion waits
  until the campaign is ready.

## First actions next session

1. Read `AGENTS.md`, `DESIGN.md`, `IMPLEMENTATION-PLAN.md`,
   `results/2026-12-30-wp1.2-wp2-session.md`, `results/wp2-pp-attn-head512.md`, and the relevant
   `INVARIANTS.md`/`GREEDY-PURITY.md` numeric/FA sections.  Do **not** modify delivery `patches/`,
   `release.json`, blocks or `TODO.md`; nothing here is promoted.
2. Continue on `~/llama.cpp` branch `fa-longkv-exp` (or a new WIP branch off `381bdf0b3`).  Keep one
   source path for ccache; never pass `EXTRA_CMAKE_FLAGS`.
3. **Next work: the decode gap (and the residual shallow pp512 gap).**  Current standing on
   Gemma4: prefill is ahead of Vulkan at pp8192 d0/d16384/d65536 (+2.8 % / +8.6 % / +16.8 %), but
   `tg128` is still **-13.2 % / -10.5 % / -6.4 %** vs Vulkan and `pp512 @ d0` is -5.3 %.  Start
   with the **WP4 fusion/launch census** on Gemma4 prefill-512 and decode-128:
   `GGML_CUDA_FUSE_TRACE=1`, `GGML_SCHED_DEBUG=2`, and `rocprofv3 --kernel-trace` launch counts
   per class, diffed against Vulkan's `test-fusion` table in DESIGN §2.3.  Known decode profile
   (WP0, 6.43 ms/token): dense Q4_0 `mul_mat_vec_q_ksplit` ~2.05 ms (31.9 %), MoE Q4_0 gate_up
   `lean<2,false>` 1.089 ms (16.9 %), Q6_K lm_head 0.968 ms (15.0 %), MoE down
   `lean<2,true>` 0.723 ms (11.2 %), norm chains ~0.697 ms (10.8 %), attention tile+combine
   ~0.304 ms (4.7 %), router `topk_moe` ~0.183 ms (2.8 %), other ~0.411 ms.  WP0 op baseline:
   ROCm decode shapes are already 24-46 % slower than Vulkan for dense Q4_0 n=1 (`2816×2816`
   12.93 vs 10.36 µs; `8192×2816` 33.20 vs 25.96; `2048×2816` 10.50 vs 7.73; `2112×2816` 10.72 vs
   8.34; `2816×2112` 10.83 vs 7.44), MoE n=1/8 4.7-28 % slower, lm_head Q6_K at parity
   (965.79 vs 963.41 µs); prefill GEMM is already ahead.  WP5 direction: the model-shaped op harness
   in `tests/test-backend-ops/gemm.cpp` (WP0 patch) is the first measurement; identify exact
   fusions/launch reductions (`softcap_f32` into lm_head, norm/residual chains, separate
   `mul_mat_scale_id`/`moe_weighted_reduction` passes, `set_rows`/`k_bin_bcast`, tile+combine
   attention) and the dense short-K / MoE n=1/8 kernel gap, exact-first or family-switch-gated with
   op/census/width-probe/KLD/greedy evidence.  Do not port Vulkan epilogue fusions blindly
   (DESIGN §2.4: Vulkan's fusions move logits).
4. Do not change the deep-prefill kernel unless an A/B shows a regression; WP2 already beats
   Vulkan deeply.  Promotion of WP1.1 + WP2 + the approved prefill policy is still a separate
   maintainer decision once the campaign is ready; report findings before any delivery change.
5. Record every result under `wip/fa-longkv-prefill/results/` with model, command, kernel/row and raw
   numbers; report findings to the maintainer before any delivery-affecting change, and ask before
   any new env var / option / block / TODO / default-policy change.

## Rules / gotchas (carry these into the next session)

- **No parallel benchmarks**; idle box; `llama-bench` `-r 2` for anything quoted; timing arms
  exclusive.  Pin `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0` for ROCm and
  `GGML_VK_VISIBLE_DEVICES=1` for Vulkan; `GGML_CUDA_FA_STAGE_MAX_MB=1` was only the pre-WP1.1
  diagnostic to force native reads (the new default is shape-aware).
- **Fullmask / model-layout op oracle:** head-512 GQA-8 q8_0 = 2 KV heads / 16 Q heads,
  `permute={0,2,1,3}`, `kv_view=0`; fullmask packed all-zero mask is the non-vacuous op baseline
  (causal/random masks hide long-KV behavior; derived is a separate path).  r697 exact fullmask
  head-512 is ~18.3 TF staged / ~21.7 TF native at kv16K; Vulkan ~50 TF; do not compare against
  the archived 44.5 TF prototype number as if it were r697.
- **L2/L2-working-set hypothesis:** head-512 q8_0 K+V for 2 heads is ~36 MB at 16K and ~142 MB at
  65K; the r697 row is at 256 VGPR / 1312 B scratch, occupancy 1, synchronous q8_0 loader.  Test
  block ordering/swizzle and cache modifiers (WP1.3) and a Q-in-LDS/dedicated kernel (WP2) with
  VGPR/scratch measurement from `rocprofv3 --kernel-trace` CSV (`VGPR_Count`, `Scratch_Size`,
  `LDS_Block_Size`).
- **Numeric policy:** WP1.1 is exact (`0.000000 / 100 %`).  Any head-512 config-row / PP-kernel
  family switch is non-exact and must run `gate-prefill-logits.sh --family-switch` at the in-domain
  Gemma4 prompt (`prompts/fa-family-switch-gemma4-26B-A4B.txt`, `--ctx 2048 --chunks 3 --kv q8_0`)
  plus a same-kernel ubatch control; width probe PASS; greedy text; FA op matrix.  Do not enable a
  lossy/numeric-exception default without maintainer direction.
- **Scope:** WIP only.  Nothing goes into delivery `patches/`, `release.json`, blocks, or `TODO.md`
  without explicit maintainer approval.  No new env var/option/block/renumber/TODO without asking.
  Never push to upstream `ggml-org/llama.cpp`; only personal fork/delivery repo pushes if asked.
