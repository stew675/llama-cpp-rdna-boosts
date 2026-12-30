# r696 — I6 MoE plumbing on RDNA3_0/RDNA3_5 (session 7, experimental)

Date: 2026-12-30.  Delivery tree: `v20-96585a55b-r696` (tree
`481d50543e0e91e83045d4ad649e5815958977f1`, derived tip `a44257902`, base `96585a55b`); patched
experimental build on `fingon` (gfx1100, RX 7900 XTX) and `halo` (gfx1151, Radeon 8060S, ROCm 10.2).
**Experimental only:** nothing folded/committed/pushed/released; both boxes restored to clean r696 and
rebuilt afterwards.

Patch source diff:
[`../patches/2026-12-30-i6-moe-plumbing-rdna3.diff`](../patches/2026-12-30-i6-moe-plumbing-rdna3.diff)
(sha256 `c1c87def4d60009c22fd504b7f1b756628a263112ad78186e24b94d96ca99e6f`, 5 files, +28/-17).  No new env,
option, block or TODO handle; existing kill switches are the A/B arms.

## What was ported/adapted (I6)

1. **Routed-compact MoE MMQ on RDNA3_0** (`ggml/src/ggml-cuda/mmq.cuh`, `mmq.cu`):
   `mmq_routed_compact_arch_ok` now admits `GGML_CUDA_CC_IS_RDNA3` (was `RDNA3_5 || RDNA4`).  The compact
   J selection / `use_compact` predicate takes the wide IQ bands (`IQ2_XS/IQ3_XXS/IQ2_XXS/IQ2_S/Q2_0`) for
   **RDNA4 and RDNA3_0** via `mmq_rdna3_id_iq_bands()`; RDNA3_5 keeps its measured plain path for those types
   (`rdna4=false`).  Bit-identical to the plain `mul_mat_q` path (same `mul_mat_q_process_tile`, only tile
   enumeration differs).  Kill switch: `GGML_CUDA_DISABLE_MMQ_ROUTED=1`.
2. **`mm_ids_helper_512_10` on RDNA3_0** (`ggml/src/ggml-cuda/mmid.cu`): the one-1024-thread-block
   bucket-sort fast path for 512 experts / 10 used now admits `GGML_CUDA_CC_IS_RDNA3` (was
   `RDNA3_5 || RDNA4`); it is called by both the MMB routed path (prefill T>=512) and the MMQ/MUL_MAT_ID
   path (T<512).  Shapes: NemoChonk (512/10), Flash-Next (512/10).  Kill switch:
   `GGML_CUDA_DISABLE_MMID_512=1`.
3. **BF16-router / 512-expert topk-moe verify fold on RDNA3** (`ggml/src/ggml-cuda/topk-moe.cu`): the
   `rdna3_verify` admission (`GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY`, default on) now admits `GGML_TYPE_BF16`
   routers as well as F32, up to 512 experts / 1..4 token columns, on RDNA3_0 and RDNA3_5 (was RDNA4-only
   for BF16; F32 <=512 was admitted by the r696 I4 fold).  The router mode uses the same generic
   `ggml_cuda_mmvf_dot`/reduce helpers, and the gate still requires the unfused router to route through
   `mul_mat_vec_f` with the 256-thread block.  Kill switches: `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0`
   (pre-fold gate) and `GGML_CUDA_ROUTER_TOPK=0`.

## Oracles and results

### Op matrix (exactness)

`test-backend-ops -o MUL_MAT_ID` on the final patched tree, both boxes:
**1805/1805 tests passed** on gfx1100 and gfx1151 (`r696-i6-opmatrix-mulmatid-{fingon,halo}.txt`).

### Greedy text (same-seed, fresh process, no `-lv`, q8_0 KV)

`prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0 --single-turn --no-display-prompt`:

| model / box | arms | hash |
|---|---|---|
| Qwen4 GSQ-RCO-IQ3_S fingon | ub512 default / `DISABLE_MMQ_ROUTED=1`; ub256 default / `DISABLE_MMQ_ROUTED=1` / `DISABLE_MMID_512=1`; ub256 final-IQ default / off | `97 chars sha=01bd36d716b0` (all) |
| NemoChonk MXFP4 fingon | ub512 / ub256: default / `DISABLE_MMQ_ROUTED=1` / `DISABLE_MMID_512=1` | `86 chars sha=03538c6bf922` (all) |
| NemoChonk GSQ-RCO-IQ3_S fingon | ub512 / ub256: default / `DISABLE_MMQ_ROUTED=1` / `DISABLE_MMID_512=1`; ub256 final-IQ default / off | `86 chars sha=03538c6bf922` (all) |
| Flash-Next GSQ-IQ3_XXS halo | plain default / `VERIFY=0` / `ROUTER_TOPK=0`; MTP-3 default / `VERIFY=0`; final-build plain default | `82 chars sha=7a8734a9f1a6` (all) |

Glimmer is dense and never reaches `mul_mat_id`/router topk; the dense MMQ selection path is unchanged.

### Mechanism census

* **BF16 router fold** (`GGML_CUDA_ROUTER_TOPK_LOG=1`, Flash-Next GSQ-IQ3_XXS on `halo`, MTP-3,
  `GGML_CUDA_DISABLE_GRAPHS=1`): default logs
  `router_topk_moe census: device 0 n_experts 512 T 1/2/3/4 bf16: folded` (plus `T 11 -: plain topk` for
  prefill columns beyond the 4-token gate); both `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0` and
  `GGML_CUDA_ROUTER_TOPK=0` log `T 1..4 -: plain topk` instead.  Logs:
  `r696-i6-flashnext-census-{default,verifyoff,topkoff}.log`.
* **Routed-compact MMQ + 512/10 helper on gfx1100** — proven with a temporary printf in the scratch build
  (prints removed from the backed-up patch; capture logs kept as `r696-i6-dbg-*.log`):
  * Qwen4 GSQ ub256: `I6_CENSUS compact_routed type=iq3_s J=16 n_experts=256 ncols_dst=104` fires
    (7 logged before the print cap), and is completely absent with `GGML_CUDA_DISABLE_MMQ_ROUTED=1`.
    (This debug capture was taken before the IQ-band extension; the latter widens the same
    `use_compact_routed` dispatch to IQ3_XXS/IQ2_*/Q2_0 on RDNA3_0.)
  * NemoChonk MXFP4 fingon ub512: `I6_CENSUS mmid_512_10 fired n_tokens=512`, absent with
    `GGML_CUDA_DISABLE_MMID_512=1`.

### Timing (one job at a time, interleaved fresh processes, `-r 1`, `ROCBLAS_USE_HIPBLASLT=0`, pins)

* **Qwen4 GSQ-RCO-IQ3_S — fingon gfx1100, `-ctk/-ctv q8_0 -b 2048 -ub 256`** (forces the routed MMQ path;
  at ub 512 the routed prefill is served by the MMB exact path and is not touched):
  3 interleaved rounds, `-p 512,2048 -n 0`:

  | test | default (t/s) | `DISABLE_MMQ_ROUTED=1` (t/s) | delta |
  |---|---:|---:|---:|
  | pp512 | 2307.93 (2307.0/2315.5/2301.2) | 2297.57 (2295.0/2301.9/2295.9) | **+0.45 %** |
  | pp2048 | 2828.97 (2824.1/2828.2/2834.6) | 2809.96 (2817.3/2806.1/2806.5) | **+0.68 %** |

  An earlier arm with only the IQ3_S band admitted (before the IQ-band extension) read pp512 flat/noise
  (2302.09 vs 2307.70) and pp2048 +0.68 % (2828.57 vs 2809.37); the IQ-band extension measured no
  regression and covers the IQ3_XXS/IQ2_*/Q2_0 routed types.  Logs:
  `r696-i6-qwen4-ub256-rted-iq-ab.txt`, `...-rted-ab.txt`.

* **`mm_ids_helper_512_10` — helper cost isolation on `halo` gfx1151 GPU-resident** (already admitted on
  RDNA3_5 before this patch; 3 interleaved rounds, default vs `DISABLE_MMID_512=1`, `-p 512,2048 -n 0`):

  | model | test | default (t/s) | `DISABLE_MMID_512=1` (t/s) | delta |
  |---|---|---:|---:|---:|
  | NemoChonk MXFP4 | pp512 | 1089.64 | 1085.93 | +0.34 % |
  | | pp2048 | 1102.48 | 1093.38 | +0.83 % |
  | NemoChonk GSQ | pp512 | 984.65 | 980.24 | +0.45 % |
  | | pp2048 | 990.74 | 987.93 | +0.28 % |

  On `fingon` the NemoChonk host-expert stream is cold-load/I/O-bound and the same A/B is noise
  (MXFP4 pp512 519.2 vs 564.4 across two runs; GSQ pp512 817.1 vs 816.7, pp2048 857.2 vs 860.0) — not a
  kernel verdict; gfx1100 gets the same helper path by the admission change (census above).  Logs:
  `r696-i6-halo-nemo-{mxfp4,gsq}-mmid-ab.txt`, `r696-i6-nemo-{mxfp4,gsq}-pp-mmid-ab.txt`.

* **BF16 router fold — Flash-Next GSQ-IQ3_XXS `halo` gfx1151, `-p 512 -n 128`, 3 interleaved rounds**
  (default vs `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY=0`, which also drops the RDNA3 verify fold):

  | test | default (t/s) | verify-off (t/s) | delta |
  |---|---:|---:|---:|
  | tg128 | 33.16 (33.14/33.17/33.18) | 33.01 (33.02/33.03/32.99) | **+0.45 %** |
  | pp512 | 515.07 | 516.69 | flat/noise (prefill T > 4 not folded) |

  Log: `r696-i6-flashnext-decode-ab.txt`.

### Builds / hygiene

Whole-set builds on both boxes after the final patch: rc 0.  `scripts/check-shlib-symbols.sh` 16/16 both
boxes (all symbols resolved); `scripts/check-gpu-faults.sh` clean on both boxes.  Both `~/llama.cpp`
checkouts restored to clean r696 tree `481d50543e0e91e83045d4ad649e5815958977f1` and rebuilt (rc 0).

## Residuals / open questions for promotion

* **Router + shared-expert co-launch reach** (I6 item 4): unchanged.  NemoChonk's shared down is not
  adjacent to the router node in the graph (the r696 I4 session-2 reach finding stands); the matcher/arch
  gates are already RDNA3/RDNA4, so reaching it needs a graph reorder and is not a simple gate port.  On
  Flash-Next GSQ-IQ3_XXS `halo` the co-launch census also did not fire (no `SHEXP_DOWN` line in the census
  runs); the gfx1151 Q8_0 down `nwarps=2` packing question therefore remains conditional on co-launch
  arming on that config.
* **RDNA4 unaffected but not re-built here**: the three changes are arch admission supersets; RDNA4's
  predicates evaluate true before and after, and the only code that changed for RDNA4 is comment-only
  (`mmq_rdna3_id_iq_bands` is true on RDNA4 as `GGML_CUDA_CC_IS_RDNA4` was).  Both boxes are gfx11, so no
  gfx12 build ran this session; a promotion release would still run the whole-set build/gates as usual.
* **gfx1100 Flash-Next arm** (I9) remains owed (70.62 GiB > fingon host RAM); the 512/10 helper admission
  itself was measured indirectly via the RDNA3_5 helper-cost isolation and proven to fire on gfx1100 with
  NemoChonk.
* **Not promoted**: no delivery patch, release.json, WORKLOG.md, TODO.md, tag or fork refresh was touched;
  session 7 work awaits maintainer review / fold decision.
