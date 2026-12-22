# Handover — PRs #580 + #585 + #587 review/stack (forced checkpoint, context guard)

Date: 2026-12-22.  This handover exists because the context guard hit 75% before the promotion
could be folded into the delivery blocks and gated.  No delivery patch, `release.json` or tag
was changed.

## Assessment so far

- **Verdict: accept with minor integration polish.  Do not reject.**  The three PRs apply cleanly
  on r598 (`162b273e9` stack in `/home/stew675/promo-chain`, branch `promo-r599`) and build.
- `.5`? no — applied stack order: #580 -> #585 (patches 0001+0002) -> #587.
- Stack head in `/home/stew675/promo-chain` on `promo-r599`: `162b273e9` (includes one review fix:
  restore `ensure_ordered()` before the hybrid zero-copy L1 head-zero/record path, and validate the
  arena slot range in #587's `has_disk_expert` scan).
- `/home/stew675/llama.cpp` has branch `review-580-587` @ `76c610d34` (the four PR commits on r598,
  without the review fix) and `build-rocm` currently built from that tree.  `rdna-boosts` branch is
  restored and clean at `68863f0af`.

## What was verified on the primary box (gfx1201 / ROCm 10.2)

- Whole-set stack built with `~/bin/build-llama-rocm` (rc 0).
- Text identity on Qwen3.6-35B-A3B Q8_0, 2 GPU `-sm layer`, `-ncmoe 24 -lme 8`,
  `MOE_EXPERT_CACHE_MIB=2048`, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`,
  prompt `prompts/prose-rdna-boosts.txt`:
  - default vs `MOE_PREFILL_ZERO_COPY_L1=0`: identical `139 chars sha=e2dde701fc04`.
  - with `GGML_SCHED_PIPELINE_BUFS=2` (forces the staging pipeline active: `pipeline staging:
    69 host-weight split(s), 2 buffer(s)`): default vs `ZC=0` also identical
    `139 chars sha=e2dde701fc04`.
  - `-lv 4` census confirms all paths fire:
    - `prefill_stage_used: calls=207 (delegated_from_gather=207) used_experts=44742 arena=10292
      l2=19490 disk=14960 ...`
    - `prefill_zero_copy_l1=on: arena_copies_skipped=207 ... zc_hits=207, materialized=0`
    - `coalesced prefill reads (buffered pread, parallel=on qd=8 ring=32)`.
- No GPU faults seen in these short runs; `check-gpu-faults.sh` not yet run as a gate.

## Remaining work (next session, exact next command)

1. Recreate the fold replay in `/home/stew675/promo-chain` from the saved script
   `wip/pr-580-585-587-stack/fold-replay-planned.sh` (also at `/tmp/fold2.sh` in this session).
   The first replay attempt stopped at block 0006 because the manual header edit was not staged
   before `git commit -C`: **add `git add -A` before the commit in the loop** (or `git commit -a`).
   Planned block placement:
   - `0006`: `moe-expert-cache.h` (insert `moe_cache_l1_src` + three declarations after
     `moe_cache_upload_pageable`), `mmq-moe-kq-f16.cu`, `mmq-moe-kq.cu`, `mmq-moe-kq.cuh`,
     `mmq-config.cuh`, `mmb.cuh`.
   - `0012`: `moe-expert-cache.cu`, `ggml-cuda-moe-cache-hooks.cu`, `mm.cu`, `mmb.cu`,
     `mmq.cu`, `mmq.cuh`, `ggml-cuda-try-fuse.cu` (if a 3-way apply conflicts, move that file to
     its last-toucher block 0016, then record why).
   - Generate per-file diffs with
     `git -C /home/stew675/promo-chain diff --binary promo-r598..promo-r599 -- <path>`.
   - After the chain, check `git diff --stat promo-r599 HEAD` is empty (tree must equal stack
     `162b273e9`), then `make-patches.sh`, `make-release.sh --release v20-6a72ead81-r599`,
     `validate-set.sh`.
2. Docs/records for promotion: add DIAGNOSTIC §1.2 rows for the four kill switches
   (`MOE_HOST_POOL_STAGE_SPAN_PARALLEL`, `MOE_PREFILL_STAGE_USED`,
   `MOE_PREFILL_ZERO_COPY_L1`, `MOE_PREFILL_GATHER_STAGE_USED`), `patches/README.md` block
   0006/0012 notes, `CONTRIBUTORS.md` register row(s) for `@zhq445078388`, archive the three PR
   campaigns under `archive/work/` with `RESOLUTION.md`, update `INVARIANTS.md` and `WORKLOG.md`.
   No new block, no renumbering.
3. Gates owed before tag/push/fork refresh/container publish (release grade; not yet run):
   `validate-set.sh`; whole-set `all` build; `check-shlib-symbols.sh`; `check-gen-docs.sh`;
   `check-offline-tests.sh`; `gate-prefill-logits.sh` (canonical + host-expert point);
   `gate-host-pool.sh`; `gate-moe-residency-repro.sh`; `gate-gather-mask.sh`;
   `gate-fusion-alias-copy.sh`; `gate-moe-promise.sh`; `gate-mwr-exact.sh` (if routed fold
   touched); `test-backend-ops -o MUL_MAT_ID` and `MUL_MAT` for affected quant types;
   coherence on dense (4B) and host-expert (1/3 GPU); MTP four-axis Protocol A +
   `llama-batched-bench -npl 1,4,8`; cross-arch carrier builds + coherence on
   `fingon` (gfx1100) and `halo` (gfx1151); `check-gpu-faults.sh`; then
   `fork-refresh.sh --build --gates --push`, tag/release, and verify containers on radiance.

## Open review nits / notes

- #585-2 `mmq.cuh` fused gate/up L1 fallback uses one `expert_stride` for both
  operands; currently safe because fused gate/up pairs share geometry/type, but worth checking.
- #585-2 adds `#include "mmb.cuh"` into `moe-expert-cache.cu` and `#include
  "moe-expert-cache.h"` into `mmq-config.cuh`/`mmq-moe-kq.cuh`; watch `check-shlib-symbols.sh`
  on the other configuration (`GGML_HIP_NO_VMM=ON`, `GGML_HIP_RCCL=OFF`).
- #585-2's `moe_cache_stage_table` hybrid branch now calls `ensure_ordered()` before
  `guard_zc_l1_heads()`; keep this fix when folding (it is already in `promo-r599`).
- Contributor evidence is Windows 11 / ROCm 10.0; Linux gfx1201 / ROCm 10.2 validation above is
  ours.  Do not quote contributor numbers as Linux measurements; use our measured arms.
