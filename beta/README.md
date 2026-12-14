# `beta/` — promotion-candidate patches (NOT part of the delivery)

> **One candidate, `host-moe-doorbell`, cut against r513 (2026-12-13), contributed by Andrew Ward (`ioctlLR`); listed below.**
> r513 smoke 2026-12-13 vs the r509 cut: identical decode text, draft acceptance and image fingerprint, same speed.
> R509 checks 2026-12-13, all seven candidates stacked, QFN: KLD gate vs the r473 cut 0 at widths 1/4/256/512 (placement and doorbell-only arms, explicit and companion defaults; run on `752d4ccb9`, before the guard-only audit fixups), then on the final tree: decode text md5 `b315f659`, wide-read fingerprint `bc428b8b` and image fingerprint `e4590df507bd` all equal to the r473 cut; no agentic pass on r509.  Which candidate's own path those checks reach is in each README.  Each README names the release or dev commit its numbers come from.   A/B (QFN and Qwen4-35B-A3B) in its README.
> History: **EMPTY at r420 (2026-12-03)**: the last candidate, `qwen4-pr33626`, was **promoted to the temporary
> delivery block `0301` at r420** -- cut against that release's tree, authored by upstream PR #33626's own author with
> the PR's `Co-authored-by:` trailers, and deleted at the next re-base, which carries all of it (`TODO` #426).  Before
> it, the two-arm server was archived, FROZEN, to
> [`../archive/work/prefill-decode-arms/artifact-r382/`](../archive/work/prefill-decode-arms/artifact-r382/README.md)
> by the maintainer's decision (2026-12-13): that artifact was frozen on 2026-11-23, its r382 cut no longer applies
> to the r383 layer tree (six files conflict) and `wip/prefill-decode-arms-v2/` is the design that replaces it and
> the campaign's only live entry.  The conventions below stand for every candidate.

This directory holds **self-contained patches that are candidates for folding into the delivery block
set**, staged for a validation window before the maintainer decides.  Nothing here is part of
`patches/`, `release.json` or `rdna-boosts-all.patch`, and a fresh `scripts/apply-all.sh` checkout
never contains it.

**Why it exists.**  A candidate that changes a file a delivery block owns cannot be shipped as a
separate `wip/` item (it would conflict with the release flow) and cannot be committed straight into
the blocks (it has not been validated on the reporter's platform yet).  `beta/` is the holding area
for exactly that: the patch is cut against the current delivery tree, handed to the reporter for a
beta test, and only folded into the owning block once the result comes back.  This is the same area
that carried `beta/mmb-general` and `beta/tensor-fit-fix` (both promoted; see `archive/work/`).

## Conventions

* One sub-directory per candidate: `beta/<name>/`.  A numeric prefix orders it relative to the block
  set (`0014-...` applies after block 13).
* `README.md` — what the candidate is, why, the patch, and the status (dated entries, newest first).
* `BETA-TESTING.md` — the apply + build + gate checklist handed to the tester.
* `<name>.patch` — the patch itself, cut against the current `release.json` tree.  It must `git apply`
  and `git am` cleanly on a fresh `apply-all.sh` checkout; record its **sha256** and the applied tree
  in `README.md`.
* **Nothing here is applied by default.**  `scripts/apply-all.sh` ignores `beta/` unless the tester asks
  for it explicitly with `--include-beta`, which applies every `beta/*/*.patch` (sorted) on top of the
  verified release tree, one commit each, and then reports the resulting tree (which is *not*
  `release.json`'s tree -- that is the point).  Without the flag the script behaves exactly as before.

## Promotion

When the tester confirms the candidate, it is folded into the block that owns the code it changes (or
another block, at the maintainer's discretion), the block set is regenerated and re-validated, and the
candidate moves to `archive/work/<name>/` and is recorded in `WORKLOG.md`.  If it is refuted, the same
move happens with a "refuted" status.  A finished candidate leaves `beta/`; no stubs.

## Current candidates

`host-moe-doorbell` (two patch files, in filename order) applies on the r513 tip (`4dcf295bd`) and gives tree **`5db3626ce6c9791994d9405a72452b6db8fef0df`** (verified 2026-12-14).  It is
one of seven candidates sent as separate PRs; applied together with `apply-all.sh --include-beta` they give tree
`30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b`.

* **`host-moe-doorbell`**: CPU-expert decode without the per-layer round trip (`GGML_CUDA_HOST_MOE=1`, default
  off), with expert placement in VRAM (static and dynamic, `GGML_CUDA_HOST_MOE_RESIDENT`), a RAM tier and an MWAITX
  dispatcher wait.  The switch sets its companion variables.  Decode vs the plain CPU-expert split:
  QFN +62%, Qwen4-35B-A3B Q8_0 +37%, UD-Q4_K_XL at 1M context +22% (the 2048+-token prompt-read loss first
  reported here was cold-start page faults, fixed 2026-12-14 for placement; warm 2048-token reads are level with
  plain, 8192 within 2-8% from the all-host layout).  Two patch files (the candidate, then a carried loader fix).
  [`README`](host-moe-doorbell/README.md), [`BETA-TESTING`](host-moe-doorbell/BETA-TESTING.md).


### Pointers kept for old links (not candidates)

* **`prefill-decode-arms`** — **NOT a candidate here any more.** — **the two-arm server (the withdrawn delivery block 17), REBUILT as v2** (2026-11-24).
  **ONE `llama_memory_i`, TWO `llama_context`s**: the prefill arm owns the memory and the decode arm borrows it
  through `llama_context_params::ctx_memory`; nothing is copied between them.  This **replaces the earlier
  artifact in its entirety** (the maintainer's decision of 2026-11-24 — the old design's second context that
  *viewed* and *co-owned* the first's memory, and the recurrent state copied between two modules, are gone at
  the root); on promotion it is **delivery block 17 as ONE self-contained patch**, a modification to the
  lower-numbered blocks.  Applied on the **r355** default tree (`4244d077e`) it produces tree
  **`dc9c657e60`** (no re-cut was needed: the patch files are unchanged, and every produced tree moved with
  the default tree).  Files: [`prefill-decode-arms/README.md`](prefill-decode-arms/README.md) (what it is, the
  measured numbers, the residuals, the shapes it refuses),
  [`prefill-decode-arms/BETA-TESTING.md`](prefill-decode-arms/BETA-TESTING.md) (the apply, build and arm ladder)
  and [`prefill-decode-arms/prefill-decode-arms.patch`](prefill-decode-arms/prefill-decode-arms.patch)
  (**THREE** patch files, applied in filename order, one commit each: `prefill-decode-arms.patch` — block 17,
  sha256 `a2badad1…e366fe3c`, 42 files, +3073/−741 — then two delivery-level fixes the candidate carries for
  now, `state-split-2d-read.patch` (STEP 15, sha256 `b3f0645a…c2a7336b`, 1 file, +85/−46) and
  `two-arm-drop-boundary.patch` (STEP 16, sha256 `fd50d736…d31030963`, 4 files, +97/−4)).
  Campaign record:
  [`../wip/prefill-decode-arms-v2/`](../wip/prefill-decode-arms-v2/README.md); its own gate set is
  `wip/prefill-decode-arms-v2/gates/gate-arms-*.sh` (beta-only, never delivery gates).

The `arena-steady-sizing` v2 candidate was **promoted into block 09 at r292** (2026-11-15);
see *Recently promoted* below and `archive/work/arena-steady-sizing/`.
`0016-host-experts-window` was **withdrawn 2026-11-02**: the mode is unimplementable on a
no-XNACK GPU (a kernel read of a reclaimable registered page is a fatal fault, and holding it is pinning —
the RAM saving disappears).  It is archived with a resolution at
[`../archive/work/host-experts-window-beta/`](../archive/work/host-experts-window-beta/README.md) and
[`../archive/work/host-expert-pinned-window/RESOLUTION.md`](../archive/work/host-expert-pinned-window/RESOLUTION.md);
the two mechanisms worth keeping moved to
[`../archive/work/host-pool-speed/`](../archive/work/host-pool-speed/HANDOVER-2026-11-02.md) (the campaign has
since retired there).

(Empty before this: both earlier candidates were promoted in `v12-097cf33d9-r86`, 2026-10-19.)_

## Recently promoted

* **`qwen4-pr33626`** — promoted to **temporary delivery block `0301`** at **r420** (2026-12-03): the Qwen4 model
  family from upstream PR #33626 (`tokenizer.ggml.pre = "qwen4"`, the arch's 40-layer `35B.A3B` type and dense FFN
  path, the chat template, the compact `<think>...</think>` parser, `reasoning_effort: "off"`).  Cut against r419's
  tree, re-cut onto r420's; 9 files, +462/−17, applied tree `687f847924a6`.  It is a `03xx` block rather than a
  folded amendment because upstream carries all of it at the next re-base, where it is deleted (`TODO` #426).
  Record: `patches/README.md` `0301`; `WORKLOG.md` 261203.016.

* **`arena-steady-sizing` v2** — promoted into **block 09** at **r292** (2026-11-15), no new block.  The
  expert arena is now settled against the capacity a prefill -> decode drop returns, demand-gated at the
  first drop on the marginal decode-band prior mass (`MOE_EXPERT_CACHE_STEADY_MIN_GAIN_PP`, default 1.0 pp)
  and sticky per layer with the capacity it was achieved at (two-slot transitions stable).  Measured: 1 x
  R9700 +8.2 % at `-ub 16384`, +31.9 % at 32768, partial pool +36.8 %; 24 GiB `gfx1100` +19.5 %; the
  saturated 2-device splits and a small `-ub 2048` are byte-identical to base.  Record:
  `archive/work/arena-steady-sizing/`; `WORKLOG.md` 261115.005/.006 and the r292 release entry.

* **`0012-slab-transient-absorption`** — promoted into **r86**, folded per owning block: **block 09**
  (derived draft reserve, draft model loaded before the target context, slab-served common/all-reduce
  transients), **block 10** (wide-phase auxiliary region, workspace-pool redirect, capture safety,
  per-device diagnostics, headroom `640 + 128 x n_gpu`) and **block 11** (loaded-draft ownership handoff).
  Record: `archive/work/slab-transient-absorption/RESOLUTION.md`; `WORKLOG.md` 261019.001.

* **`0013-meta-hot-dispatcher`** — promoted into **r86**, folded into **block 00** (issue #184).  The
  split-state dispatcher is the exact pre-#170 shape; the #170 alias/host resolution is a `noinline, cold`
  helper.  Record: `archive/work/issue-184-meta-r80r82/0013-meta-hot-dispatcher/RESOLUTION.md`;
  `WORKLOG.md` 261019.001.

* **`slab-narrow-floor`** — promoted into **r85**, blocks 09/10 (the slab narrow band is learned from the
  real decode graph).  Record: `archive/work/slab-narrow-floor/`; `WORKLOG.md` 261018.007.

* **`fa-stage-prealloc`** (issue #138) — promoted into **r53**, blocks 09/10: the FA prefill staging arena
  is allocated once at its eventual size; default-on with `GGML_CUDA_FA_STAGE_PREALLOC=0` as the kill
  switch.  Record: `archive/work/fa-stage-prealloc/`; `WORKLOG.md` 261013.003.

* **`rdna2`** (issue #158) — folded into **r70**, blocks 06/10; record `archive/work/rdna2/`.
