# Next-session prompt — FA long-KV prefill (WP0 + WP1.1 + WP1.2 + WP2 done; start WP4)

Status: **ACTIVE (2026-12-30, end of WP1.2/WP2 session).**  Read [`README.md`](README.md),
[`DESIGN.md`](DESIGN.md), [`IMPLEMENTATION-PLAN.md`](IMPLEMENTATION-PLAN.md),
[`results/2026-12-30-wp0-wp1.1-session.md`](results/2026-12-30-wp0-wp1.1-session.md) and
[`results/2026-12-30-wp1.2-wp2-session.md`](results/2026-12-30-wp1.2-wp2-session.md) before changing
anything.

Repo: `/home/stew675/llama-cpp-rdna-boosts` (branch `fa-longkv-prefill`).  Fork worktree:
`/home/stew675/llama.cpp` on WIP branch **`fa-longkv-exp`**, commit **`381bdf0b3`** (on WP0/WP1.1
`4635fe3fb`, r697 base `1dce914f4`); `build-rocm` is built from it.  Snapshots:
`patches/fa-longkv-exp-2026-12-30-wp2.patch` (combined) and separate `wp0-test-cases-{rocm,vulkan}.patch`,
`wp1.1-native-prefill-head512.patch`, `wp2-pp-attn-head512.patch`.  Vulkan reference `~/vanilla/llama.cpp/build-vulkan` is
clean again (upstream `96585a55b`; its temporary WP0 harness patch is saved in `patches/`).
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

**Deep prefill is now ahead of Vulkan** (pp8192 @ d65536 +16.8 %, target exceeded).  The remaining
gaps are shallow d0 prefill (pp512 -5.3 %, pp8192 +2.8 %) and decode (-6..-13 %) — WP4's census.
WP2's dedicated `pp_attn_q512` op is 53.6-61.8 TF at kv16K-65K vs r697 native ~19.5-21.7 TF and
Vulkan ~50 TF; resources 57,856 B LDS / 256 VGPR / 0 B scratch.

## State left by WP0 + WP1.1 + WP1.2 + WP2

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
- **Numeric caveat for any promotion:** family-switch point recorded at
  `~/.cache/rdna-boosts/gates/fa-longkv/…-familyswitch-kvq8_0-pROCBLAS-USE-HIPBLASLT-0-ch3-rocm-10.2.0-gfx120X.kld`
  (base PPL 2.1436 arm `GGML_CUDA_PP_ATTN=0`; control ub256 PPL 2.1458).  Final candidate
  **0.007057 / 98.110 %** vs control **0.012379 / 97.198 %** — control-pass with
  `--allow-control-pass`, but **over the 0.005 absolute mean-KLD limit**, so a delivery default
  needs the maintainer's policy decision.  Nothing is promoted.

## First actions next session

1. Read `AGENTS.md`, `DESIGN.md`, `IMPLEMENTATION-PLAN.md`,
   `results/2026-12-30-wp1.2-wp2-session.md`, `results/wp2-pp-attn-head512.md`, and the relevant
   `INVARIANTS.md`/`GREEDY-PURITY.md` numeric/FA sections.  Do **not** modify delivery `patches/`,
   `release.json`, blocks or `TODO.md`; nothing here is promoted.
2. Continue on `~/llama.cpp` branch `fa-longkv-exp` (or a new WIP branch off `381bdf0b3`).  Keep one
   source path for ccache; never pass `EXTRA_CMAKE_FLAGS`.
3. **Next work: WP4 fusion/launch census** for the remaining shallow/decode gap (DESIGN §2.3/§2.5,
   IMPLEMENTATION-PLAN WP4).  On Gemma4 d0/decode, run `GGML_CUDA_FUSE_TRACE=1` /
   `GGML_SCHED_DEBUG` / `graph_optimize` census against the recorded Vulkan `test-fusion` table;
   identify unfused HIP chains (`softcap_f32`, norm/residual chains, `mul_mat_scale_id` /
   `moe_weighted_reduction` passes, set_rows/k_bin_bcast) and implement only exact or
   family-switch-gated wins with op or census oracles.  Do not port Vulkan epilogue fusions blindly.
4. Do not start another deep-prefill kernel change unless WP4 shows the deep set regressed; WP2
   already beats Vulkan at deep prefill.  Promotion of WP1.1 + WP2 (including the KLD-policy
   question above) is a separate maintainer decision; report findings before any delivery change.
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
