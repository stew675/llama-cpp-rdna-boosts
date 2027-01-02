# HANDOVER — expert-bundles

**Current state (2027-01-01, PARKED): the campaign record has been merged into `main` and PARKED by the
maintainer — it is NOT promoted/folded into the delivery (no block, patch, env, option or release change;
`wip/expert-bundles/patches/` is a campaign backup only, and the concept needs a rethink before any
promotion attempt).**  Stages 0–5 are complete and **Stage 6 is complete and
CLOSED as a negative result** (neutral/vacuous temporal predictor, regressive heat predictor on the spill
arms).  Code is on `wip/expert-bundles` in `~/llama.cpp` at **`d4ea115b7`** (tree
`6e9e6740d129a60daf711012b29180dedae0a7d0`), still based on the current delivery/fork release
**`v20-2836c22f3-r731`** (`rdna-boosts` @ `7ce444991`, tree `0015cd45800e8d654cc7e7110953f2c743310b8f`;
upstream base `2836c22f3`).  Delivery campaign branch `wip/expert-bundles` is synced at the
`session-07-stage6` backup commit (see `patches/MANIFEST.md` / `SNAPSHOTS.tsv`).  No delivery block or
`patches/` artifact was touched.  The campaign bundle path is **default ON** with `MOE_EXPERT_BUNDLE=0` as
the kill switch; `MOE_CPU_MISS_POOL` remains **opt-in default OFF** and non-exact (`r662`/`r728`,
`GREEDY-PURITY.md` §130); `MOE_EXPERT_CACHE_DEDUP` remains default OFF.  Stage 6's
`MOE_EXPERT_PREDICT*` switches are **default OFF, campaign-docs-only diagnostics**; the Stage 6 code is a
**drop/no-fold candidate** for Stage 7 (keep only if the maintainer wants the diagnostic on the branch).

## Stage 6 result (what landed and why it is closed)

* **Code (commit `d4ea115b7`, `ggml/src/ggml-cuda/moe-expert-cache.cu` only):** a default-OFF diagnostic
  (`MOE_EXPERT_PREDICT=1`) that prefetches predicted next-layer routed experts into a bounded private pinned
  lookahead ring of Stage-3 `[up|down|gate]` records (or per-table records under `MOE_EXPERT_BUNDLE=0`).
  The ring is never an arena or host-pool slot, so no hotter resident is evicted; candidates already
  arena/pool-resident are skipped.  A ready lookahead record serves a pageable decode demand miss directly
  (`expert_host_src`, same GGUF slice bytes; routing/arithmetic untouched), with demand-copy event tracking
  through `expert_src_done`.  One dedicated low-priority worker thread reads predicted slices (buffered
  `pread` or O_DIRECT as the active pool transport), yielding while a synchronous decode I/O wave is active.
  Prediction bookkeeping/events are freed on model teardown and retired on stream destroy; `forget_all` waits
  for the worker to drain.  Switches (campaign docs only, default OFF): `MOE_EXPERT_PREDICT`,
  `MOE_EXPERT_PREDICT_MODE=temporal|heat` (default `temporal`), `MOE_EXPERT_PREDICT_RING` (32, 2..256),
  `MOE_EXPERT_PREDICT_MAX` (4 per layer trigger, 1..64).  `-lv 4` exit census reports layers/ids,
  issued/ready/failed/used/evicted, hits/demand_misses, precision/recall, read-ahead bytes, read time,
  saved-I/O time, alloc bytes and skip breakdown (arena/pool/present/geom/noslot).
* **Predictors:** `temporal` captures each layer owner's previous decode token routed ids via an async
  pinned D2H copy on the compute stream (no main-stream sync) and uses the previous layer's hook to prefetch
  the next layer's predicted experts; `heat` uses the layer's persisted decode heat prior (historical router
  frequency).  Both are safe/non-synchronizing and never change the router's decision.
* **Why closed (numbers in `MEASUREMENTS.md` §3f):**
  * `temporal` is **vacuous for prefetch on this cache**: its predicted ids are the previous token's routed
    experts, which the decode path already admitted into the arena/pool (`skip[arena/pool]` ≈ 99.7 % of
    checks; **0–1 entries issued over 256 tokens** on `-lme 8`/`-lme 32`).  Only the prediction overhead
    shows: plain −1.3…−1.4 %, MTP −1.0…−1.3 %.
  * `heat` is non-vacuous but predicts the historical hot set, overwhelmingly already resident; the few
    cold candidates are false positives: **precision 0.001–0.002 / recall 0.001–0.002**, **13–14 GiB read
    ahead for 256 tokens** against **3–6 ms ideal saved I/O**, and a measured **−3…−6 % decode regression**
    on both `-lme 32` and `-lme 8` (prefill within noise; `MOE_EXPERT_BUNDLE=0` single-table arm exits clean
    and serves real hits with identical text).
  * **Exactness holds everywhere:** NemoChonk plain/MTP-3 anchor **`4423 chars sha=8bfdf91d3633`** in every
    OFF/temporal/heat arm on mirror/`-lme 32`/`-lme 8`; prefill-logit KLD **`-0.000000 / 100.000 %`** both
    switch OFF and `MOE_EXPERT_PREDICT=1 MOE_EXPERT_PREDICT_MODE=heat` on the mirror point.
  * **Gates on final tree `6e9e6740d129…`:** `gate-prefill-logits.sh` PASS (OFF and heat ON),
    `gate-host-pool.sh` **PASS 64/64**, `gate-moe-cpu-pool.sh` **PASS (gate 87)** (hashes unchanged from
    Stage 5: default/off `e378db26a5fb`, opt-in `8924643df1ea`), `gate-moe-residency-repro.sh --quick`
    **PASS**, `check-shlib-symbols.sh` **PASS 16/16**.  `gate-uma-experts.sh` remains **OWED on gfx1151**
    (same 1-usable-R9700 box limit as Stages 2–5).

## Stage 7 preparation — validation matrix, promotion ask, archive (DEFERRED — PARKED)

**Parked:** do not run Stage 7 or fold/archive before the maintainer explicitly re-opens the campaign.  The
steps below are kept as the resume checklist for when/if the concept is re-opened and approved.

**Nothing in Stage 7 may create/modify delivery blocks or `patches/` without the maintainer's explicit
approval** (`AGENTS.md` — *Report findings before shipping*, *ALWAYS ask before creating a new delivery patch
block*, *TODO items need approval*).  In particular: do not fold, renumber, archive the campaign, or delete
the `wip/` entry before the maintainer decides on promotion and the block mapping.

1. **State/rebase check first.**  Confirm `release.json`/`origin/main` still name the same release and fork
   tree (`v20-2836c22f3-r731`, `7ce444991`, tree `0015cd4580…`) and that code branch `d4ea115b7` is on that
   base.  If the delivery has advanced, rebase code `wip/expert-bundles` onto the new `rdna-boosts` fork tip
   and the delivery campaign branch onto the new `origin/main`; re-run the Stage 7 matrix below on the new
   tree.
2. **Maintainer decision on what (if anything) to promote.**  Present the Stage 2–5 result (bundle path
   default ON with `MOE_EXPERT_BUNDLE=0`; CPU-miss whole-expert partitioning opt-in and non-exact, stays
   opt-in default OFF; dedup default OFF; GTT/pinned-master per-table fallback; the campaign adds no
   numeric default change) and the Stage 6 negative result (recommend dropping the Stage 6
   `MOE_EXPERT_PREDICT*` code entirely before folding, or keeping it only as a campaign-branch diagnostic
   if the maintainer wants the record).  Ask for the block/ownership mapping and approval before any fold.
3. **If approved: fold with `scripts/fold-into-blocks.py --fix-whitespace`** (NOT `recut-chain.py`; use
   `--owner PATH=NNNN` only where needed), then:
   * `scripts/check-patch-whitespace.sh`, `scripts/check-block-syntax.py`, `scripts/check-block-closure.py`,
     `scripts/check-rung-file-sets.py`, `scripts/make-patches.sh`, `scripts/make-release.sh`,
     `scripts/validate-set.sh`; update `ENVIRONMENT.md`/`DIAGNOSTIC.md` for any promoted env switch
     (`MOE_EXPERT_BUNDLE`), `INVARIANTS.md`, `patches/README.md`, `WORKLOG.md`, and numeric/default
     classification in `scripts/numeric-defaults.tsv` if any default-on numeric mechanism moves (the bundle
     path is layout/scheduling only and must stay text/KLD exact; `MOE_CPU_MISS_POOL` stays opt-in).
   * run the full Stage 7 delivery ladder on the folded tree: `validate-set.sh`,
     `check-shlib-symbols.sh`, `gate-host-pool.sh`, `gate-host-read-transport.sh`, `gate-moe-promise.sh`,
     `gate-moe-residency-repro.sh`, `gate-moe-cache-cli.sh`, `gate-uma-experts.sh` (gfx1151 if available,
     else record owed), `gate-prefill-logits.sh`, `gate-spec-purity.sh`, MTP four-axis,
     `llama-batched-bench -npl 1,4,8`, coherence/text anchors, `scripts/check-gpu-faults.sh`; record evidence
     with `scripts/gate-evidence.sh` where applicable.
4. **Close-out (after the maintainer's decision/approval):** merge to `main` if promoted; move the whole
   campaign record to `archive/work/expert-bundles/` with a `RESOLUTION.md` (promotion decision, blocks
   changed, measured numbers, Stage 6 negative result, any deferred GTT/gfx1151 items); **delete the
   `wip/expert-bundles/` entry with no stub** and update `wip/CAMPAIGNS.md`; back up/push the delivery
   branch via `wip/expert-bundles/backup-session.sh` before deleting it (copy the script/patches to the
   archive first), and verify both remotes.

## Cold-start prompt for the next session

> Continue the `expert-bundles` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo, branch
> `wip/expert-bundles`) and `/home/stew675/llama.cpp` (code repo, branch `wip/expert-bundles`). Read
> `wip/expert-bundles/README.md`, `wip/expert-bundles/PLAN.md`, `wip/expert-bundles/MEASUREMENTS.md` and
> `wip/expert-bundles/HANDOVER.md` first, then follow `AGENTS.md` (including the `-lv`, timeout,
> `llama-cli --single-turn`, device-pin, idle-box and no-parallel timing rules). Stages 0–5 are complete;
> Stage 6 (default-OFF `MOE_EXPERT_PREDICT` next-layer prediction lookahead, temporal/heat predictors) is
> complete and **CLOSED as neutral/vacuous to regressive** (`MEASUREMENTS.md` §3f): temporal issued 0–1
> entries/256 tokens, heat read 13–14 GiB ahead for 3–6 ms saved and regressed decode −3…−6 %; text/KLD
> exact everywhere, gates green. Code is `~/llama.cpp` `wip/expert-bundles` @ `d4ea115b7` (tree
> `6e9e6740d129a60daf711012b29180dedae0a7d0`), based on delivery/fork r731 (`7ce444991`). This session's
> task is **Stage 7: validation matrix, rebase if the release moved, promotion ask, and archive** per
> `PLAN.md` §7. First check the current release tree; then present the Stage 2–5 result and Stage 6 negative
> result to the maintainer and **ask before any block/`patches/` change or fold** (recommend dropping the
> Stage 6 `MOE_EXPERT_PREDICT*` code at fold unless the maintainer wants the diagnostic kept). Only after
> approval: fold with `scripts/fold-into-blocks.py --fix-whitespace` (never `recut-chain.py`), regenerate
> patches/release, run the full delivery ladder (`validate-set.sh`, `check-shlib-symbols.sh`,
> `gate-host-pool.sh`, `gate-host-read-transport.sh`, `gate-moe-promise.sh`, `gate-moe-residency-repro.sh`,
> `gate-moe-cache-cli.sh`, `gate-uma-experts.sh` or record owed, `gate-prefill-logits.sh`,
> `gate-spec-purity.sh`, MTP four-axis, `llama-batched-bench -npl 1,4,8`, coherence, `check-gpu-faults.sh`),
> update docs/records, then archive the whole campaign to `archive/work/expert-bundles/` with `RESOLUTION.md`
> and delete the `wip/expert-bundles/` entry (no stub). Do not create/modify delivery blocks or `patches/`
> without the maintainer's explicit approval. Commit code/docs first, then back up/push both branches and
> verify both pushes.
