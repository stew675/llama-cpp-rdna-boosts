# HANDOVER — expert-bundles

**Current state (2027-01-01, session-04-stage3):** Stage 0 baseline, Stage 1 knob A/Bs + trace analysis,
Stage 2 logical expert bundles and **Stage 3 runtime host-tier bundle layout** are complete and recorded in
[`MEASUREMENTS.md`](MEASUREMENTS.md) (§2, §3, §3b, §3c).  Code is on `wip/expert-bundles` in `~/llama.cpp`
at **`87eb0e81c`** (tree `16973dd5237ef49f00b204a0198ed7e7ab201fe0`); `patches/` holds the campaign backup
only (no delivery block work).  The campaign branch's bundle path is **default ON** with
`MOE_EXPERT_BUNDLE=0` as the kill switch.

## What landed in Stage 3 (`moe-expert-cache.cu` only)

* Host-layout geometry on the Stage 2 registry: `table_t.bundle_off` / `bundle_stride`, `bundle_t.host_stride` /
  `pool_eligible` / `pool_key`.  Sibling slices are ordered `[up | down | gate]` and 256-byte aligned
  (`host_stride=3342336`, zero padding on NemoChonk).
* **Pageable host-pool tier**: one `host_pool_t` per `(layer, device)` bundle with slot stride
  `bundle_stride`; one logical expert record holds all sibling slices.  Fills read the sibling slices from the
  GGUF mapping/file into one contiguous pinned record (two distinct source offsets for `[up|down]`); batch
  placement and rerank fill whole records; ranking uses summed sibling heat and the union of sibling arena
  complements; the mirror stage path copies a table's slice with a strided 2-D DMA out of the packed record.
* Updated `expert_host_src`, `moe_cache_get_cold`, span/read paths, `moe_cache_stage_table` /
  `stage_used_table` / `gather_host` / `upload_pageable` pool-device offsets, pool budget/overflow sizing,
  repair lookups and the stage census.  `-lv 4` now prints per-bundle `host_stride`/`host_layout` plus
  `pools/slots/fill_requests/slice_reads/src_offsets/file_slices/map_slices/span_requests/span_slices/
  span_MiB`, explicitly reporting the two underlying source offsets of a mapped/pool `[up|down]` record.
* `MOE_EXPERT_BUNDLE=0` restores the old per-table host layout and zeroes the Stage 3 counters; text hash
  `8bfdf91d3633` unchanged and the mirror census regresses to the Stage 0/1 numbers (56 pool tensors,
  28672 slots, 45696 MiB, cache `h=0.9570`).
* **Scope/fallbacks (honest limits):** physical `[up|down|gate]` records are active on the pageable host-pool
  tier (`-lme mirror`, `-lme 32`/`8`, `--host-experts pool`, all `--load-mode` arms).  Explicit pinned master
  (`--host-experts pinned` / `MOE_HOST_TIER=tensor`) and the UMA GTT store (not available on this discrete
  box) compute descriptor geometry but keep the per-table layout and census-report `host_layout=per-table
  fallback`.  The pool->arena **sink exchange is disabled for bundle pools** because a shared record needs the
  paired-slot exchange planned for Stage 4; the spill-arm MTP delta below is caused by this.

## Stage 3 numbers of record (radix, 1×R9700 gfx1201, NemoChonk MXFP4)

Text anchors: hash **`4423 chars sha=8bfdf91d3633`** in every arm/rep and every load mode tested
(`-lme mirror` plain+MTP-3 with `dio`; `mirror` plain with `buffered`/`mmap`; `--host-experts pool -lme 32
--load-mode buffered` plain; `-lme 32` plain+MTP-3; `-lme 8` plain+MTP-3; `MOE_EXPERT_BUNDLE=0` plain).
Prefill-logit compare against `~/.cache/rdna-boosts/gates/prefill-logit-gfx1201-NemoChonk-MXFP4-campaign-baseline-r726.kld`:
**mean KLD `-0.000000` / same-top-p `100.000 %`** (GPU journal clean).

* Census mirror: 27 bundles / 54 tables; `host_layout=pool([up|down|gate] record)`; host layout
  `pools=27 slots=13824 fill_requests=13824 slice_reads=27648 src_offsets=27648 file_slices=27648 map_slices=0`;
  pool L2 `29 tensors / 14848 slots / 45696.0 MiB` (same bytes as Stage 2, layer 37 per-table fallback);
  cache `h=0.9571`, fills `40678`, evictions `10422`, draft acceptance `0.68594` (same as Stage 2).
* Census `-lme 32`: `pools=27 slots=9924 fill_requests=17666 slice_reads=35332 src_offsets=35332`,
  `span_requests=3888 span_slices=3888 span_MiB=8293.9`, pool `32767.5 MiB` pinned, cache `h=0.9577`,
  fills `43362`, evictions `13106`; coalesced prefill 4129 reads / 8948.9 MiB; parallel decode 1625 waves /
  6137 experts / 9780.8 MiB; draft acceptance `0.68594`.
* Census `-lme 8`: `pools=27 slots=2481 fill_requests=7443 slice_reads=14886 src_offsets=14886`,
  `span_requests=3408 span_slices=3408 span_MiB=27775.9`, pool `8191.9 MiB` pinned, cache `h=0.9613`,
  fills `50609`, evictions `20353`; coalesced prefill 3558 reads / 29133.8 MiB; parallel decode 4374 waves /
  20998 experts / 33465.6 MiB; draft acceptance `0.68594`.
* Timing (3 fresh reps, no `-lv`):
  * mirror: prefill pp8192 `4412.8 / 4126.1 / 4080.2` t/s, plain `62.4`, MTP-3 `104.6–104.7` (Stage 2
    `4113.5 / 3962.2 / 4015.0`, `62.4`, `104.7–104.8`) — neutral/slightly better prefill.
  * `-lme 32`: prefill `3248.2 / 2884.5 / 2902.7`, plain `59.7–59.8`, MTP-3 `92.6–92.8` (Stage 2
    `3102.6 / 2819.3 / 2856.5`, `60.3`, `96.8–96.9`) — prefill +4–5 %, plain −0.8 %, MTP −4.2 % (disabled
    bundle sink exchange).
  * `-lme 8`: prefill `2715.2 / 2375.0 / 2368.5`, plain `54.5–54.6`, MTP-3 `72.6–72.7` (Stage 2
    `2720.4 / 2437.0 / 2432.9`, `55.3–55.4`, `73.0–73.8`) — ~−1–2 % across the board, same cause.
* Gates (`PLAN.md` §3.2):
  * **PASS**: `gate-prefill-logits.sh`, `gate-host-pool.sh` (64/64), `gate-host-read-transport.sh` (33/33),
    `check-shlib-symbols.sh` (16/16 libs).
  * **Environmental / owed**: `gate-moe-promise.sh` seq PASS (`broken=0 repaired=0`, `stale=2598`); fault arm
    still needs `FAULT_DEVS=0,1,2` identity arena and this box exposes only one usable R9700 (iGPU filtered),
    text still identical `c16ca3874bc2` (same limit as Stage 2).  `gate-uma-experts.sh` **recorded owed**
    (requires gfx1151/UMA).

## Next step

**Stage 4 — paired VRAM arena slots and shared residency** per [`PLAN.md`](PLAN.md) §4: extend the bundle
record identity into VRAM slots (`slots * bundle_stride`, per-table slice offsets in `slot_stride`/`slot_off`),
shared admission/eviction/LRU/devremap, pair-aware pool sink exchange (the Stage 3 spill MTP delta is the
target), and audit all `expert_slot`/`slot_expert` consumers (sizing, heat/prefill seed, demote/sink, slab
eviction, CPU-miss pool partition, devremap sub-mirror repair, representability floors).  Keep the per-table
fallback for declined/fused/split tables and `MOE_EXPERT_BUNDLE=0` killing the whole bundle path.  Oracles:
`gate-moe-sizing.sh`, `gate-moe-promise.sh`, `gate-moe-residency-repro.sh`, `gate-host-pool.sh`,
`gate-moe-cache-cli.sh`, `gate-prefill-logits.sh` (0.000000 / 100.000 %), `gate-spec-purity.sh`, MTP
four-axis, `llama-batched-bench -npl 1,4,8`, plus B1/B2/B3 on mirror/`-lme 32`/`-lme 8`.  Stage 3 left
pinned-master/GTT-store physical layout as per-table fallback (GTT gate owed on gfx1151) if later stages need
to revisit it.

## Cold-start prompt for the next session

Paste this to start a new session:

> Continue the `expert-bundles` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo, branch
> `wip/expert-bundles`) and `/home/stew675/llama.cpp` (code repo, branch `wip/expert-bundles`). Read
> `wip/expert-bundles/README.md`, `wip/expert-bundles/PLAN.md`, `wip/expert-bundles/MEASUREMENTS.md` and
> `wip/expert-bundles/HANDOVER.md` first, then follow `AGENTS.md` (including the `-lv`, timeout,
> `llama-cli --single-turn`, device-pin and benchmark rules). Stage 0 baseline, Stage 1 knob/trace analysis,
> Stage 2 logical expert bundles and **Stage 3 runtime host-tier bundle layout** are complete and committed
> in `~/llama.cpp` at `87eb0e81c` (tree `16973dd5237ef49f00b204a0198ed7e7ab201fe0`; host pool bundle records,
> `MOE_EXPERT_BUNDLE=0` kill switch, Stage 3 `-lv 4` census, text/KLD exact; see `MEASUREMENTS.md` §3c).
> This session's task is **Stage 4: paired VRAM arena slots and shared residency** — extend the bundle record
> into VRAM slots (`slots * bundle_stride`, per-table slice offsets, shared `expert_slot`/logical map, shared
> admission/eviction/LRU/devremap and paired pool sink exchange), audit all `expert_slot`/`slot_expert`
> consumers, keep the per-table fallback for declined/fused/split tables, and keep `MOE_EXPERT_BUNDLE=0`
> restoring baseline behaviour. Verify text hash `8bfdf91d3633` (plain and MTP-3), prefill-logit
> `0.000000 / 100.000 %` against the recorded base, the Stage 4 gates in `PLAN.md` §4.2, and B1/B2/B3 on
> mirror + `-lme 32` + `-lme 8`; keep prefills 8192 tokens and generations 1024 tokens (`prompt-8192.txt`,
> `--ignore-eos`), pin `HIP_VISIBLE_DEVICES`, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`, and keep
> text arms free of `-lv`. Do not create/modify delivery blocks or `patches/`; record in `MEASUREMENTS.md`
> and `HANDOVER.md`, then run `wip/expert-bundles/backup-session.sh session-05-stage4`.
