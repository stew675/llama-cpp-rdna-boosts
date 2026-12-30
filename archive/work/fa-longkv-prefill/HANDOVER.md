# Next-session prompt — FA long-KV prefill (prefill + decode done; VDR4 calibrated; rebased on r700)

Status: **ACTIVE (2026-12-30, end of WP7 session) — VDR4 promotion blocker resolved by a passing
calibrated point; campaign rebased onto delivery r700; awaiting maintainer decisions.**  Read
[`README.md`](README.md), [`DESIGN.md`](DESIGN.md), [`IMPLEMENTATION-PLAN.md`](IMPLEMENTATION-PLAN.md),
[`results/wp4-census.md`](results/wp4-census.md),
[`results/wp5-decode-wins.md`](results/wp5-decode-wins.md),
[`results/wp6-dense-glu-and-vdr4-kld.md`](results/wp6-dense-glu-and-vdr4-kld.md),
[`results/wp7-vdr4-calibration-and-r700-rebase.md`](results/wp7-vdr4-calibration-and-r700-rebase.md),
[`results/2026-12-30-wp0-wp1.1-session.md`](results/2026-12-30-wp0-wp1.1-session.md) and
[`results/2026-12-30-wp1.2-wp2-session.md`](results/2026-12-30-wp1.2-wp2-session.md) before changing
anything.

Repo: `/home/stew675/llama-cpp-rdna-boosts` (branch `fa-longkv-prefill`, rebased onto
`origin/main` r700 `6bfdaaa8e`).  Fork worktree: `/home/stew675/llama.cpp` on WIP branch
**`fa-longkv-exp`**, tip **`715220af5`** = four campaign commits (`6a993fe22` WP0/WP1.1,
`26674a972` WP2, `cb2ba07f9` WP4/WP5, `715220af5` WP6) on the **r700** delivery tip `d3d092784`
(upstream base `96585a55b`, delivery tree `f2f159bce894043d547a86c224d77160bc9eef59`); `build-rocm`
is built from it.  The old r697 campaign tip `9010d8251` is preserved on local branch
`fa-longkv-exp-wp6-r697`; old snapshots remain under `patches/`.  New snapshot
`patches/fa-longkv-exp-2026-12-30-wp7-r700.patch` = diff `d3d092784..715220af5`, sha256
`a076655c9843155397c6f3a151f2835dfc82323646e0ff5b1fe97f0790452e1c` (campaign diff byte-identical
to the r697 snapshot; r698-r700 touch no campaign file).
Vulkan reference `~/vanilla/llama.cpp/build-vulkan` is clean (upstream `96585a55b`).
Box: `radix`, one R9700 / gfx1201, ROCm 10.2, local work only (no `ssh`).
Target model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`.
Cross-model (head-256): `/llm/models/Qwen3.8/27B/Q4_K_M/Qwen3.8-27B-UD-Q4_K_M.gguf`.

## Current standing vs Vulkan (Gemma4, post-WP2, direct same-session -r 2)

Command: `llama-bench -fa 1 -m <Gemma4> -d 0,16384,65536 -p 512,8192 -n 128 -b 4096 -ub 2048
-ctk q8_0 -ctv q8_0 -r 2`, ROCm `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`, Vulkan
`GGML_VK_VISIBLE_DEVICES=1` (r697 campaign-tree records; raw logs under `results/raw/wp2-*`):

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

**Deep prefill is now ahead of Vulkan** (pp8192 @ d65536 +16.4 %, target exceeded).  WP4/WP5/WP6
decode: `tg128` 159.20 / 143.45 / 124.13 t/s at d0/d16384/d65536 on the r697 campaign tree vs
Vulkan 175.43 / 154.01 / 127.90 (-9.25 % / -6.86 % / -2.95 %).  WP7 profile on the same campaign
diff: total kernel 5510.04 us/token with VDR4 vs 5565.46 off (VDR4 share ≈ −55 us/token); bench
160.62 / 141.59 / 122.29 vs 159.09 / 140.09 / 121.17.  WP2's dedicated `pp_attn_q512` op is
53.6-61.8 TF at kv16K-65K vs r697 native ~19.5-21.7 TF and Vulkan ~50 TF; resources 57,856 B LDS /
256 VGPR / 0 B scratch.  Full folded-tree bench is owed at promotion.

## State left by WP0 + WP1.1 + WP1.2 + WP2 + WP4 + WP5 + WP6 + WP7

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
- **WP5 done (WIP commit, now `cb2ba07f9` on r700):** exact flattened MoE lean schedule,
  single-warp lean weighted down fold (all experts in one warp), skip of dead `mul_mat_scale_id`
  when the MWR fold applied the scale, GLU→Q8_1 for MUL_MAT_ID (MoE GEGLU→down), and dense RDNA4
  Q4_0 VDR4 (family switch).  Final decode kernel sum **5,512.8 us/token** (−227.1 us, −3.96 %) on
  the r697 campaign tree; Gemma4 decode **+4.6 % / +4.1 % / +3.7 %** vs WP2; greedy text identical
  WP2==WP5 (`761 chars sha=a0d3f5e2fdc5`); width probe PASS; `MUL_MAT` Q4_0 131/131, `MUL_MAT_ID`
  Q4_0 146/146; Qwen3.8-27B within noise; GPU journal clean.  Full record:
  `results/wp5-decode-wins.md`.
- **WP6 done (WIP commit, now `715220af5` on r700):** exact dense shared-FFN gate+up+GEGLU → down
  Q8_1 publish (existing `GGML_CUDA_FUSE_GLU_Q8_1` kill switch, no new env/option/block/TODO).
  Dense kernel net **≈ −11.4 us/token**; KLD **−0.000000 / 100.000 %** at ub1 vs
  `GGML_CUDA_FUSE_GLU_Q8_1=0`; greedy identical `761 chars sha=a0d3f5e2fdc5`; width probe PASS.
  Record: `results/wp6-dense-glu-and-vdr4-kld.md`.
- **WP7 done (this session, `results/wp7-vdr4-calibration-and-r700-rebase.md`):**
  1. Clean two-tree setup: archived WP2 base/control are byte-identical (true same-kernel control
     0.000000 / 100.000 %; WP2 ub 2/4/8 identical).  VDR2-off current build reads -0.000000 /
     100.000 % vs the archived WP2 base, isolating the 0.003554 / 97.801 % divergence to VDR4.
     Compare-mode control trap documented (compare control runs the candidate binary with
     `base_arm`; record base/control with the fallback binary via `--ppl`).
  2. **VDR4 promotion blocker resolved (Option A):** in-domain sweep found passing primary point P1
     `--ctx 4096 --chunks 1 --ub 4 --kv q8_0`: base PPL 1.5824, control 0.000000 / 100.000 %
     (control base PPL 1.5824, files byte-identical), candidate **0.001863 / 98.730 %** PASS,
     candidate PPL 1.5802; `--ub 2`/`8` same; VDR2-off reads 0.000000 / 100.000 %.  Secondary
     passing point `--ctx 2048 --chunks 2 --ub 4 --kv f16` 0.002582 / 98.289 %.  Archived
     `--ctx 2048 --chunks 2 --ub 4 --kv q8_0` remains 0.003554 / 97.801 % (FAIL; do not record).
     On r700 the same P1 point re-recorded from fallback `26674a972` (base/control sha `5ee74cb7…`,
     base PPL 1.5824) reads 0.001863 / 98.730 % on `715220af5`.
  3. Option B (exact VDR4 with one-lane-per-block mapping) not achievable: the mapping defines the
     VDR2 reduction tree (2 lanes/block, stride-16 fold, parity trees at the butterfly root); no
     implementation proposed.
  4. **Rebased onto delivery r700** (`origin/main` `6bfdaaa8e`, r698 PR #689, r699 PR #692, r700
     PR #688): applied r700 21 default blocks to clean `96585a55b` → tip `d3d092784`, tree
     `f2f159bce…`; cherry-picked campaign commits cleanly → `6a993fe22`/`26674a972`/`cb2ba07f9`/
     `715220af5`; fold plan on r700 gives the same 14-path owner map into blocks
     `0003`/`0004`/`0006`/`0007`/`0012`/`0014`/`0016`, new tree `a0b43c0c7c27a`.
  5. **Qwen3.8-27B `3333…` fixed by r700:** the old `82 chars sha=a753000294c9` was the r697
     few-row WMMA Q8_1 cache-key layout bug (mixed Q4_K DS4 / Q6_K D4), fixed by PR #689 at r698.
     On r700 campaign tree Qwen3.8-27B UD-Q4_K_M reads coherent **139 chars sha=ad1333a99867**;
     UD-Q5_K_M and Qwen3.6-35B-A3B UD-Q4_K_M coherent; Gemma4 unchanged 761 chars
     sha=a0d3f5e2fdc5.  r700 validation: width probe PASS maxdiff 0, `MUL_MAT` Q4_0 131/131,
     `MUL_MAT_ID` Q4_0 146/146, P1 KLD 0.001863/98.730 % PASS, GPU journal clean.
- **Policy decision approved (maintainer, 2026-12-30):** the family-switch point recorded at
  `~/.cache/rdna-boosts/gates/fa-longkv/…-familyswitch-kvq8_0-pROCBLAS-USE-HIPBLASLT-0-ch3-rocm-10.2.0-gfx120X.kld`
  (base PPL 2.1436 arm `GGML_CUDA_PP_ATTN=0`; control ub256 PPL 2.1458; candidate
  **0.007057 / 98.110 %** vs control **0.012379 / 97.198 %**) is accepted for future promotion of
  the prefill changes for this model despite the 0.005 absolute mean-KLD limit.  This is **not**
  promotion: nothing is in delivery `patches/`/`release.json`/blocks/`TODO.md`, and promotion waits
  until the campaign is ready and the maintainer approves the fold.

## First actions next session

1. **Wait for the maintainer's decisions in [`PROMOTION-PROPOSAL.md`](PROMOTION-PROPOSAL.md) §1**:
   promote/subset, VDR4 P1 family-switch acceptance or drop, VDR4 kill switch env approval, WP1.1
   switch policy, WP0 test cases.  Do **not** touch delivery `patches/`, `release.json`, blocks or
   `TODO.md` before those answers; nothing here is promoted.
2. If approved: follow `PROMOTION-PROPOSAL.md` §3–§6 against the **r700** delivery chain — preserving
   last-touch fold via `scripts/fold-into-blocks.py --old-tip d3d092784 --new-tip 715220af5` (owner
   map: 14 paths into blocks `0003`/`0004`/`0006`/`0007`/`0012`/`0014`/`0016`, no new block/renumber),
   fix the stale WP2 comments, add the approved switch/numeric rows/docs (VDR4 row = `family-switch`
   at P1, not exception), then run the full ladder in §5.  Radix is one GPU, so 3-device tensor /
   cross-arch gfx1100+gfx1151 arms remain owed unless run elsewhere.  Do not tag/push/refresh
   `rdna-boosts`/build containers without the explicit release instruction.
3. If the maintainer wants more decode work first: remaining measured costs are attention decode
   combine (~64 us), router `topk_moe` (~164 us), norm single-block chains (~610 us), dense Q4_0
   bandwidth residual; see `results/wp6-dense-glu-and-vdr4-kld.md` §1.  Any further change still
   needs op/census, width probe, greedy and exact KLD/control evidence; no new env/option/block/TODO
   without asking.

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
  65K; the r697 row is at 256 VGPR / 1312 B scratch, occupancy 1, synchronous q8_0 loader.
- **Numeric policy:** WP1.1 is exact (`0.000000 / 100 %`).  PP head-512 is the approved
  family-switch exception at the ch3 point.  VDR4 is a family-switch **PASS** at P1
  (`--ctx 4096 --chunks 1 --ub 4 --kv q8_0`: base/control PPL 1.5824, KLD 0.001863, top-p
  98.730 %); the archived `--ctx 2048 --chunks 2 --ub 4 --kv q8_0` point still FAILS
  (0.003554 / 97.801 % vs a true 0.000000 / 100.000 % control) and must not be recorded.
  A proper two-tree base/control must be recorded with the **fallback binary** (`--ppl`), not the
  candidate compare-mode control.
- **Qwen3.8-27B text oracle:** use the r700 campaign tree result **139 chars sha=ad1333a99867**;
  the r697 `82 chars sha=a753000294c9` (`[Start thinking]\n\n` + 64 `3`s) was the r697 few-row
  WMMA Q8_1 cache-key bug fixed by PR #689 at r698, not a valid model answer.
- **Scope:** WIP only.  Nothing goes into delivery `patches/`, `release.json`, blocks, or `TODO.md`
  without explicit maintainer approval.  No new env var/option/block/renumber/TODO without asking.
  Never push to upstream `ggml-org/llama.cpp`; only personal fork/delivery repo pushes if asked.
  The local fork backup of the pre-r700 campaign tip is branch `fa-longkv-exp-wp6-r697` (`9010d8251`).
