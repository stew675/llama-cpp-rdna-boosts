# PR #651 -- RDNA4 router + shared-expert-down co-launch extension (r646, 2026-12-25)

Contributor: `@zhq445078388` (`yikuaier <445078388@qq.com>`), PR #651 (base `v20-9c6a37dab-r635`).
Delivery tree: `6cc48f23d5198bdef67a78c743e401f9415978cf`, derived tip `980a905a3`, release
`v20-9c6a37dab-r646`.  Blocks amended: `0007` (`mmvq-ksplit-body.inc`), `0011`
(`ggml-cuda-try-fuse.cu`, `mmvq.cu`, new host test), `0013` (`tests/CMakeLists.txt`); no block added,
renumbered or retired.

## What changed

`GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` (default ON on RDNA4) now admits, behind the new default-ON kill
switch `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0`:

- `Q5_0` and `IQ4_NL` shared-expert down weights (in addition to `Q8_0`);
- `BF16` routers (in addition to `F32`);
- `T = 1..4` token columns (in addition to `T == 4`), still strictly on `n_experts == 512` (inert on
  256-expert models; gate 76's Qwen3.6 arm is unchanged).

When the down launch uses one-warp blocks (`Q5_0`, `IQ4_NL`, long-K `Q8_0`) the co-launch packs 8
logical down blocks into each 256-thread block (one per warp, with a barrier-free `if constexpr
(nwarps > 1)` body and a per-warp `down_blk_x >= down_blocks` bounds guard) and pads the combined grid
off the gfx1201 stall signature when `ggml_cuda_grid_stall_pad()` fires.  `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0`
and `GGML_CUDA_ROUTER_TOPK=0` still disable the co-launch entirely.

## Exactness (gfx1201 smokes)

- Host plan UT `test-router-shexp-plan`: PASS (`admission matrix: checked=5760 failures=0`,
  `block partitioning: checked=120 failures=0`), `--falsify` RC=1.
- Hardware shadow comparator `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1 GGML_CUDA_DISABLE_GRAPHS=1`,
  2x R9700 `-sm tensor`:
  - Flash-Next GSQ-RCO-IQ3_S (47 IQ4_NL + 2 Q8_0 shexp down; 47 BF16 + 1 F32 router) MTP-3
    T=1..4 and No-MTP T=1: `down 0, router 0` mismatched words on dev 0 and dev 1; 1000+ co-launches.
  - Flash-Next Q4_K_XL (49 Q8_0 shexp down, F32 router) MTP-3 T=1..4: `down 0, router 0` on both
    devices; 1000 co-launched / 0 declined.
  - `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0` on Q4_K_XL: legacy T=4 co-launch only, `down 0,
    router 0`; on GSQ-RCO-IQ3_S: no co-launch line, all arms one greedy text.
- Greedy text parity (MTP-3, `The capital of France is`, n=24, seed 42, temp 0, pinned
  `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`, graphs on):
  - Q4_K_XL 2 GPU `-sm tensor -ncmoe 42`: default == `SHEXP_DOWN_EXT=0` == `SHEXP_DOWN=0` ==
    `ROUTER_TOPK=0`, `128 chars sha=f737928faaaa`.
  - GSQ-RCO-IQ3_S 2 GPU `-sm tensor -ncmoe 24`: default == `SHEXP_DOWN_EXT=0` == `SHEXP_DOWN=0` ==
    `ROUTER_TOPK=0`, `125 chars sha=6f4198bf28fe`.
  - Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU 256-expert inert: default == `ROUTER_TOPK=0`,
    `99 chars sha=80343937fde1` (the r603 anchor); no `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN:` line.
- Prefill-logit:
  - Canonical (Qwen3.8-27B Q8_0): **0.000000 / 100.000 %**.
  - Qwen3.6 UD-Q4_K_M `--ub 4 --ab "GGML_CUDA_ROUTER_TOPK=0"` ctx 512 / chunks 4: **0.000000 /
    100.000 %** (base PPL 5.1495).
  - Extension reaching point: GSQ-RCO-IQ3_S 2 GPUs `-sm tensor -ncmoe 24`, ctx 128 / chunks 4 /
    ub 4, `--ab "GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0"`, pin `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load`:
    **0.000000 / 100.000 %** (base PPL 4.2916, register row `r646-router-shexp-ext`).
- `gate-spec-purity.sh --no-probe --no-four-axis`: PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`,
  3-device tensor).  MTP Protocol A on Qwen3.6 UD-Q4_K_M 1 GPU (bf16 KV, `-n 3000`, `draft-mtp n3`):
  `none == draft-mtp` on every axis -- R `9274 87870767ff66` (113.4 vs 212.3 t/s), P `6827
  10f14bdc5bbc` (110.8 vs 202.0), C `12881 46a0796cda57` (113.7 vs 234.6), K `2173 b99f18798b64`
  (114.5 vs 253.7), identical to the r603 anchors.  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
  rc 0 (S_TG 91.24 / 307.02 / 432.45 t/s).
- Coherence: Qwen3.5-4B Q8_0 1 GPU and 3-GPU tensor `111 chars sha=7e6229b260f6`; Qwen3.6 Q8_0
  3-GPU layer `399 chars sha=d589ad909b67` (unchanged from r644/r645).
- `gate-grid-stall-pad.sh` PASS (120 `router_topk_moe` pads; dense `b065f37593b3`, MoE
  `4ac3a523160f`, pad == pad0; GPU journal clean).

## Performance (2x R9700, gfx1201, ROCm 10.2, pinned `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`)

- GSQ-RCO-IQ3_S 2 GPU `-sm tensor -ncmoe 24`, `llama-cli` MTP-3 n=128, 3 interleaved reps:
  default 61.5 / 63.6 / 63.1 t/s (mean **62.73**) vs `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0`
  62.0 / 61.6 / 62.7 t/s (mean **62.10**) = **+1.0 %**.
- GSQ-RCO-IQ3_S `llama-bench -p 0 -n 128 -r 3` tg128, two A/B pairs: default 56.41 / 56.34 t/s vs
  off 55.76 / 56.29 t/s (noisy, direction positive ~+0.6 %).
- Q4_K_XL 2 GPU `-ncmoe 42` MTP-3 n=128, two interleaved pairs: default 31.7 / 31.8 vs `EXT=0`
  31.9 / 32.0 t/s -- flat within run-to-run noise (the extended T=1..3/one-warp path is neutral here;
  the legacy T=4 co-launch is unchanged).
- The contributor's Windows 2x R9700 arms reported +0.21 % No-MTP T=1 and +0.67 % MTP-4 on IQ3_S;
  their Q5_0 shared-expert-down model has no local equivalent file and remains theirs.

## Records

`WORKLOG.md` 261225.036/.037; `patches/README.md` 261225.036; `INVARIANTS.md` r646;
`CONTRIBUTORS.md` (PR #651, `register`); `DIAGNOSTIC.md` §7.4; `scripts/gate-router-topk.sh` (gate 76
extended); `scripts/README.md`; `MANIFESTS.md`; `scripts/numeric-defaults.tsv`;
`archive/work/pr-651-router-shexp-ext-r635/` (+ `RESOLUTION.md`).
