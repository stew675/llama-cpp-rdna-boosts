# PR #651 resolution -- extended RDNA4 router + shared-expert-down co-launch (r646, 2026-12-25)

**Outcome:** integrated into existing blocks `0007`, `0011` and `0013` (no block added, renumbered
or retired).  Default ON on RDNA4 with the new kill switch `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0`
(restoring the legacy `{Q8_0 down, F32 router, T == 4, 512 experts}` admission); the parent
`GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN=0` and `GGML_CUDA_ROUTER_TOPK=0` still stand the whole co-launch down.

## What shipped

- `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` (block `0011`): the shexp-down matcher admits `Q5_0` and
  `IQ4_NL` down weights, `BF16` routers (with `F32`) and `T = 1..4` token columns behind
  `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT` (default ON, `=0` legacy only); strictly `n_experts == 512`
  so 256-expert models stay inert (gate 76).
- `ggml/src/ggml-cuda/mmvq.cu` (block `0011`): the co-launch kernel is templated on the router weight
  type (`float`/`nv_bfloat16`) and on the extended down types; one-warp down launches (`Q5_0`,
  `IQ4_NL`, long-K `Q8_0`) pack 8 logical down blocks into each 256-thread block (one per warp,
  each warp calls the barrier-free `nwarps == 1` body with its own logical block index and a
  per-warp `down_blk_x >= down_blocks` bounds guard).  The combined grid takes one returning pad
  block when `ggml_cuda_grid_stall_pad()` fires instead of declining the co-launch.  The exactness
  check (`GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1`) compares the standalone down and router launches for
  every admitted type/T.
- `ggml/src/ggml-cuda/mmvq-ksplit-body.inc` (block `0007`): `tid` and the cross-warp shared-memory
  barrier are now `nwarps == 1` safe (`if constexpr (nwarps > 1)` barrier; `tid = threadIdx.x` for a
  one-warp block).
- `tests/test-router-shexp-plan.cpp` + `tests/CMakeLists.txt` (blocks `0011` + `0013`): CPU-only host
  plan UT (5760 admission checks + 120 block-partition checks, `--falsify` exits 1).
- `DIAGNOSTIC.md` §7.4 documents `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT` and the expanded
  `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` admission; `scripts/gate-router-topk.sh` (gate 76) is extended
  with the legacy F32/Q8_0 arm on Flash-Next Q4_K_XL and the new BF16/IQ4_NL/T=1..4 arm on
  Flash-Next GSQ-RCO-IQ3_S; numeric register row `r646-router-shexp-ext` (exact).

## Validation on Linux / ROCm 10.2 (gfx1201, tree 6cc48f23d5198bdef67a78c743e401f9415978cf)

- Host plan UT `test-router-shexp-plan`: PASS (5760 admission + 120 block-partition checks);
  `--falsify` RC=1.
- Hardware shadow comparator `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1 GGML_CUDA_DISABLE_GRAPHS=1`:
  `down 0, router 0` mismatched words on both devices for Flash-Next GSQ-RCO-IQ3_S (BF16 router,
  IQ4_NL/Q8_0 down; MTP-3 T=1..4 and No-MTP T=1) and Flash-Next Q4_K_XL (F32 router, Q8_0 down;
  MTP-3 T=1..4); 1000 co-launched / 0 declined.
- Extended gate 76 PASS: Qwen3.6 256-expert inert (`80343937fde1`); Q4_K_XL legacy arm
  (`f737928faaaa` across default/`EXT=0`/`SHEXP_DOWN=0`/`ROUTER_TOPK=0`); GSQ-RCO-IQ3_S extended arm
  (`6f4198bf28fe` across the four arms, T=4 BF16 + T=1 BF16 folds, co-launch fires by default,
  `EXT=0` and `SHEXP_DOWN=0` each stand it down, check 0 mismatched words on both devices);
  GPU journal clean.
- Prefill-logit: canonical **0.000000 / 100.000 %**; `--ub 4` A/B on Qwen3.6 UD-Q4_K_M against
  `GGML_CUDA_ROUTER_TOPK=0` **0.000000 / 100.000 %** (base PPL 5.1495); extension reaching point
  GSQ-RCO-IQ3_S 2 devices `-sm tensor -ncmoe 24`, ctx 128 / chunks 4 / ub 4, against
  `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0` **0.000000 / 100.000 %** (base PPL 4.2916).
- `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7`, bf16 `9fde951db8b9`,
  3-device tensor).  MTP Protocol A on Qwen3.6 UD-Q4_K_M 1 GPU (`-n 3000`, bf16 KV, `draft-mtp n3`)
  `none == draft-mtp` all four axes: R `9274 87870767ff66`, P `6827 10f14bdc5bbc`,
  C `12881 46a0796cda57`, K `2173 b99f18798b64` (identical to the r603 anchors); `llama-batched-bench
  -npl 1,4,8` rc 0.
- Coherence: Qwen3.5-4B Q8_0 111 chars `7e6229b260f6` (1 GPU and 3-GPU tensor); Qwen3.6 Q8_0
  3-GPU layer 399 chars `d589ad909b67` (unchanged from r644/r645).
- `gate-grid-stall-pad.sh` PASS (120 `router_topk_moe` pads, pad == pad0, GPU journal clean);
  `check-offline-tests.sh` PASS (4 environment-exempt, new CTest included); `check-shlib-symbols.sh`
  16/16; `check-gen-docs.sh` PASS; `validate-set.sh` PASS (strict 21/21, tree match, closure 9 within
  ratchet 32, block syntax 74 within 76, rung 0 unexplained / 1 new env, hub churn 0).
- Performance on 2x R9700 `-sm tensor -ncmoe 24`, GSQ-RCO-IQ3_S: `llama-cli` MTP-3 n=128 default
  61.5/63.6/63.1 (mean 62.73 t/s) vs `SHEXP_DOWN=0` 62.0/61.6/62.7 (mean 62.10 t/s) = **+1.0 %**;
  `llama-bench` tg128 default 56.41/56.34 vs off 55.76/56.29 t/s (noisy, ~+0.6 %).  Q4_K_XL MTP-3
  is flat within noise (31.7/31.8 vs `EXT=0` 31.9/32.0 t/s).  The contributor's Windows 2x R9700
  arms (including the Q5_0 shared-expert-down model, which has no local equivalent file) remain
  theirs.
- Cross-arch: gfx1100 (`fingon`) and gfx1151 (`halo`) whole-set `all` builds rc 0 on tree
  `6cc48f23...`; host plan UT PASS/falsify on both; coherence 9B `116 chars sha=0fcee4c7c9cb` and
  4B `111 chars sha=7e6229b260f6`, identical default vs `EXT=0` (RDNA4-only path, inert).

## Notes

- The local reaching models cover `IQ4_NL`/`BF16` (GSQ-RCO-IQ3_S), `Q8_0`/`F32` (Q4_K_XL) and the
  long-K `Q8_0` one-warp packing; the local corpus has no Q5_0 shared-expert-down GGUF, so the Q5_0
  admission is covered by the host plan UT and the contributor's shadow-comparator arm (the code path
  shares the generic one-warp body and block partition with IQ4_NL).
- The `test-router-shexp-plan.cpp` host test mirrors the admission/partition predicates rather than
  including production headers; it is a plan UT with `--falsify`, documented as such in its header.
- Qwen3.8 Flash-Next Q4_K_M (24 Q5_0 + 24 Q8_0) named in the PR is not local; local Q4_K_XL/GSQ-RCO-IQ3_S
  cover the same router/down type classes except Q5_0.
