# archive/work/moe-host-pool-shared-bounce-span-ring-r588

**Status: PROMOTED in r589 (2026-12-21), folded into block `0012`, register @zhq445078388.**  This directory is the
archived submission record (the contributor's patch and PR diff) for PR #588; the shipped code is in
`patches/0012-rdna-boosts-block-0012-the-model-loader-graph-contex.patch` (its last-toucher rung) and the
measurement record is `benchmarks/2026-12-21-pr588-shared-bounce-span-ring.md`.

## What was submitted

PR #588 (`zhq445078388`, branch `wip/moe-host-pool-shared-bounce-and-span-ring-r578`, base `v20-c4b6890f8-r578`,
rebased in the PR README to r583) proposed three changes to `ggml/src/ggml-cuda/moe-expert-cache.cu`:

1. **Shared per-device pinned bounce ring** (`MOE_HOST_POOL_SHARED_BOUNCE=1`, cap `MOE_HOST_POOL_BOUNCE_SLOTS=32`):
   one bounded ring per device shared across every table on it, replacing the one grow-only ring per table;
   `table_t::bounce` becomes `bounce_ring_t`, bound by `bounce_acquire`; entries sized to the device's largest
   pageable stride.
2. **Portable cross-device coalesced span ring** (`MOE_HOST_POOL_SHARED_SPAN_RING=1`): one
   `cudaHostAllocPortable` ring shared across devices, with per-device events, cross-device hand-over draining the
   old owner's event on its own device, and entries pre-sized to the largest eligible table chunk (`+ 2 * align`).
3. **Pinned-tier census as live held bytes** (`pinned_tier_release`): subtract freed bounce/span entries on
   regrowth/teardown, always-on exit census lines for both rings, report wording `pinned tier: X MiB held`.

The contributor's Windows 11 WDDM / 2x R9700 arms and stress smokes are recorded in `pr-588.diff` (their own
numbers); Linux ROCm gates were not run by them.

## Delivery corrections at the fold

* **The `g_pinned_tier_bytes` "subtraction leak" claim was wrong.**  The pre-change counter was deliberately
  **monotone** (`allocated in total`: "how big did the tier get").  It is now deliberately **live held**
  (`pinned_tier_release` on regrow/free; `pinned tier: X MiB held`); that is a census-semantics change, documented
  in the code comment, `DIAGNOSTIC.md`, `ENVIRONMENT.md` and `INVARIANTS.md` r589, and `scripts/gate-host-read-transport.sh`
  was updated for the new field name.
* **The per-table uncapped-ring comment was retained for the `=0` arm**, whose historical cap 8/4/2 measurements
  still apply; the default shared bounded ring is documented beside it with the Linux measurements.
* **Block placement is `0012`, not the PR's `0008`**: at the block `0008` rung the patch does not apply (later
  blocks, chiefly `0012`, rewrite those lines); block `0012` is the last toucher of the host-pool ring lines and
  the patch applies cleanly there, then blocks `0013`-`0300` replay with no conflicts.  No block added or renumbered.
* **Env catalogue split:** `MOE_HOST_POOL_SHARED_BOUNCE` and `MOE_HOST_POOL_SHARED_SPAN_RING` are kill-switches
  (`DIAGNOSTIC.md` §1.2.1); `MOE_HOST_POOL_BOUNCE_SLOTS` is a tuning value and lives in `ENVIRONMENT.md` §1.2.1.
* **`gate-host-pool.sh` `pinlate` non-vacuity:** with the shared bounce ring default, the pre-latch shared entries
  serve every table after `MOE_HOST_POOL_PIN_FAULT=late`, so the latch refuses growth with **0 FAILED fills**
  (against the per-table ring's mixture).  The gate now accepts that when the latch line, pre-latch pool fills and
  shared-ring reuse are present.

## Linux verification (r589 tree `02583055faddabba762c6cfd6025ef18a80206bc`, gfx1201 / ROCm 10.2)

Bit-identical greedy text across ON/OFF and all stress arms.  Key numbers (details in the benchmark record):
Qwen3.6-35B-A3B `-lme 4`: bounce `192.3 -> 7.4 MiB`, pinned tier `4702.6 -> 4515.8 MiB`, prompt `+2.5 %`,
generation `+7 %`, text `588 chars sha=03dbf8ec17b8`; Qwen3.5-122B `-ncmoe 48 -lme 4`: bounce
`1322.6 -> 22.1 MiB`, pinned tier `6515.3 -> 5217.3 MiB` (`-1.27 GiB`), text `558 chars sha=fe50cb709b03`,
decode `6.2 -> 8.5 t/s`.  The single-GPU span ring is unchanged (multi-device hand-over is the contributor's
Windows 2x arm; Linux multi-device is owed on a 2+ GPU box).  Gates: `validate-set.sh`, whole-set `all` build,
`check-shlib-symbols` 16/16, `check-gen-docs`, `check-offline-tests`, coherence, `gate-prefill-logits`
`0.000017 / 99.922 %`, `gate-host-expert-text --quick` 2/2 `bd6b7b26eac9`, `gate-host-pool` **60/60**.

## Credit

@zhq445078388 (`yikuaier <445078388@qq.com>`) — shared per-device bounce ring, portable span ring, live pinned-tier
census.  Register row in `CONTRIBUTORS.md`.
