# RESOLUTION — `nemochonk-prefill` closed and archived (2026-12-27)

**Status: CLOSED and ARCHIVED (2026-12-27).**  The maintainer directed the close/archive of the
NemoChonk prefill + decode campaign after both validated WIP items were promoted and released in
`v20-9c6a37dab-r667`.  The remaining work (STEP 6 leftovers, STEP 7, the unmeasured FP4/decode leads and
the r667 follow-ups) is carried forward in a NEW campaign: [`wip/nemochonk-step6-step7/`](../../../wip/nemochonk-step6-step7/README.md).
No stub is left in `wip/`; this directory is the preserved record (measurements, profiles, logs, prompts,
tools, plan and handover).

**What shipped from this campaign.**

- **r656 (2026-12-26, `v20-9c6a37dab-r656`) — prefill subset** in blocks `0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`:
  sparse top-k attention, filtered/streamed indexer + exact top-k, STEP 3 staging fixes, RDNA4 exact MXFP4
  grouped routed experts + tail tiling, STEP 5 bits 0+2, STEP 6 bits 0-12, derived causal kq mask + 2 % host
  compute-buffer margin.  Default ON behind named kill switches (`DIAGNOSTIC.md`/`ENVIRONMENT.md` §70,
  `numeric-defaults.tsv` rows `r656-nemochonk-*`; the sparse/filtered-indexer family is the `family-switch`
  row `r656-nemochonk-sparse-attn`, `GREEDY-PURITY.md` §132).  Refuted and excluded: STEP 4 bits 2/3 and
  STEP 5 bit 1.  Records: `WORKLOG.md` 261226.024/.025, `benchmarks/2026-12-26-nemochonk-prefill-promotion.md`,
  `INVARIANTS.md` r656, `patches/README.md` 261226.024, `MEASUREMENTS.md` §§1-24.
- **r657 (block `0012`)** — decode-width filtered-indexer collapse fixed (fused indexer only at `tokens >= 64`;
  dense top-k mask fallback at `n_tokens <= 8` at that time).  Record: `MEASUREMENTS.md` §25, `INVARIANTS.md` r657.
- **r667 (2026-12-27, `v20-9c6a37dab-r667`) — decode promotion** in existing blocks:
  - covering host-pool partial repair (`0008` + `0012`, `MOE_HOST_POOL_PARTIAL_REPAIR`, `exact` row
    `r667-host-pool-partial-repair`, gate 88 `pool-*` arms);
  - decode-width fused lightning indexer (`0010` + `0012`, `LLAMA_NEMOCHONK_DECODE_INDEXER`, `exact` row
    `r667-nemochonk-decode-indexer`, CPU reference decode-ordering fix, census under capture fix);
  - decode/verify-width `kv_rows` sparse attention (`0012`, `LLAMA_NEMOCHONK_DECODE_SPARSE`, `family-switch` row
    `r667-nemochonk-decode-sparse`, `GREEDY-PURITY.md` §133, gate 91 `scripts/gate-nemochonk-decode.sh`).
  Records: `WORKLOG.md` 261227.020/.021, `benchmarks/2026-12-27-nemochonk-decode-promotion.md`, `INVARIANTS.md`
  r667, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §71, `MEASUREMENTS.md` §§30-§33.

**What was not finished (carried to `wip/nemochonk-step6-step7/`).**  STEP 6 leftovers (shipping-default 32K
profile ~7.16 s kernel: indexer side kernels, `ffn_act_f32` BF16-only path, MoE output add `k_bin_bcast`, routed
MXFP4/down geometry and tails, FA, hc norm, plus PLAN STEP 6's dense/shared-expert/HC/router items), STEP 7
(long-context residency/prefetch/large-context benchmark/closeout), FP4/decode leads L2-L6 (`FP4-L1` refuted), and
the r667 deep-context MTP/adaptive follow-up.  The full list, profile table, oracles/anchors, hygiene and
do-not-redo rules are in the new campaign's `README.md` / `HANDOVER.md` / `PLAN.md` / `FP4-LEADS.md` and are
sourced from this directory's `MEASUREMENTS.md` (§§21-§33), `HANDOVER.md`, `PLAN.md` and `FP4-LEADS.md`.

**Decision.**  The maintainer's instruction, 2026-12-27: close and archive this campaign, rebase/merge the
campaign branch into `main`, and open a fresh `wip/` campaign for the remaining NemoChonk work.

**Records.**  `WORKLOG.md` (archive entry on 2026-12-27), `wip/CAMPAIGNS.md` archive banner + new campaign row,
`INVARIANTS.md` r667, `patches/README.md` 261227.020, `scripts/numeric-defaults.tsv` rows `r656-*`/`r667-*`.
Dated records keep their historical `wip/nemochonk-prefill/` paths per the move rule; active references
(`scripts/gate-nemochonk-decode.sh`, `scripts/numeric-defaults.tsv`, `DIAGNOSTIC.md`, `patches/README.md`,
`GREEDY-PURITY.md`, `benchmarks/README.md`, `.gitignore`) were repointed.
