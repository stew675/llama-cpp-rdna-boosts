# `beta/graph-width-slots`: one kept graph per MTP verify width

**In one sentence:** an MTP verify's width (1-4 tokens) follows draft acceptance, so with one graph slot most decode
steps rebuild, re-split and re-allocate their graph.  This patch gives a target context one scheduler and graph
result per width 1-4 and swaps the right one in while a decode runs, the same way a draft context's second
scheduler (`sched_alt`) works.

> **Status (2026-12-13): beta candidate, RE-CUT against r513** (`v19-8e821c729-r513`, tree `ba30d475`; r513 smoke 2026-12-13 vs the r509 cut: identical decode text, draft acceptance and image fingerprint, same speed; r509 checks 2026-12-13, all seven candidates stacked, QFN: KLD gate vs the r473 cut 0 at widths 1/4/256/512 (placement and doorbell-only arms, explicit and companion defaults; run on `752d4ccb9`, before the guard-only audit fixups), then on the final tree: decode text md5 `b315f659`, wide-read fingerprint `bc428b8b` and image fingerprint `e4590df507bd` all equal to the r473 cut; no agentic pass on r509; this candidate is on in every decode of those checks).  Earlier: cut against r473 on 2026-12-10 (`v19-8e821c729-r473`).  **Default on**;
> `LLAMA_GRAPH_WIDTH_SLOTS=0` turns it off.  It was default **off** in the dev commit the numbers come from
> (`000c97fd8`, r462); default on is new in this cut.  The r473 KLD gate and decode A/B (2026-12-11, with the
> include-beta tree) ran with it on; the agentic pass on r473 is still owed.  Engages only for a target
> context (no `ctx_other`), on one device, without pipeline parallelism.  Applies alone; shares
> `llama-context.cpp` with `../host-moe-doorbell/` and `../qsa-verify-fused/` (different hunks).  Contributed by
> Andrew Ward (GitHub `ioctlLR`), the patch's author.  Nothing here is part of `patches/`, `release.json` or
> `rdna-boosts-all.patch`.  Where it lands on promotion is the maintainer's decision.

## Files

| file | what | sha256 |
|---|---|---|
| `graph-width-slots.patch` | `llama_context::wslot_for/wslot_select` and the decode hook; 3 files (`llama-context.{h,cpp}`, `llama-context-seams.cpp`), +112/−3 | `f576baec53f1271b7c4be84046af4fbb313cded30271ae4520f65366751e8c6e` |

`git am` on the r513 tip (`4dcf295bd`) -> tree **`209477bb9ba264d2f53f8ef8d29a65174dc19773`**.  `apply-all.sh
--include-beta` (all seven candidates) -> **`cdbacd92c5c02d85fb8801de40c218d109317389`** (verified 2026-12-13).

## A/B (2026-12-13, all candidates stacked, r509 cut; the r513 cut gives the same text and speed)

1 x R9700 (gfx1201, 32 GiB), Ryzen 9 9950X3D, 60 GB RAM, ROCm 10.1.0.  Fresh server per arm per round, medians of the
warm rounds (first dropped), `ROCBLAS_USE_HIPBLASLT=0` on every arm, fixed expert map with `GGML_CUDA_HOST_MOE_ADAPT=0`
where placement is on.  QFN = Qwen3.8-Flash-Next UD-IQ4_XS (`-c 131072`, shared Q4_K_M MTP head); Qwen4 =
Qwen4-35B-A3B (unsloth Q8_0 / UD-Q4_K_XL, Q8_0 MTP head).

| model | baseline | result |
|---|---|---|
| QFN | the stack without this patch, `GGML_CUDA_HOST_MOE_RESIDENT_K=179` on both | decode **73.7 vs 70.2 t/s (+5%)** (rounds 2-4), identical text and draft acceptance (92.37%) in all 4 rounds |
| Qwen4 Q8_0 | same, k = 186 | decode **134.6 vs 126.9 t/s (+6%)** (rounds 2-3), identical text and acceptance in all 3 rounds |

Unpinned, the two builds placed 178 and 179 experts per layer (free VRAM sat on a k boundary) and their texts and
acceptance differed; pinning k, or turning the doorbell off, makes them identical.  That was placement, not this patch.

## Measured (1 x R9700, Qwen3.8-Flash-Next UD-IQ4_XS, host-moe doorbell + placement, MTP n-max 4; dev commit `000c97fd8` on r462, 2026-12-09)

* Losing graph reuse costs ~2.7 ms of host work per rebuild, with the GPU idle.  Reuse off vs on: +1.22 ms per step.
* Slots on: graphs reused 1,141 of ~1,148 decode steps (was 519); reallocations 667 -> 45; **38.35 -> 36.89 ms per
  verify step (−3.8%, 65.7 -> 68.3 t/s)**.  Text identical in all 6 runs; KLD 0 at widths 1 and 4; VRAM +22 MiB.
* Agentic pass (one coding agent, 36 min): decode 70.2 t/s vs 66.3 the same morning without slots.

**Not run:** other models, `-np` > 1 (widths 2-4 can then also come from batching several sequences), CUDA, and any
setup without the doorbell (the saving is host time per rebuild, so it should carry over, but that's unmeasured).
The extra VRAM is one compute buffer per width at that width; on a dense model with a large vocabulary, check it.

## Variables

| variable | default | class | what it does |
|---|---|---|---|
| `LLAMA_GRAPH_WIDTH_SLOTS` | on | kill switch | `0` = one graph slot, as in r513 |
