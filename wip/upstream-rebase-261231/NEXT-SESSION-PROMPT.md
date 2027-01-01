# Prompt for next session — campaign `upstream-rebase-261231` (COMPLETE; r725 release)

State (2027-01-01): campaign complete, 139/139 upstream commits carried, final re-cut at `2836c22f3`,
release `v20-2836c22f3-r725` (tree `4c27995eb666de006e3956bfe732075322ccb84c`, derived tip `2331f310a`,
base_tree `a553bb5e775933583361db8f88d8ce9431acfbb2`).

- `~/llama.cpp`: `master`/`up` `2836c22f3`; `rebase-261231/carry` `4feffe3b0`; `rebase-261231/set`
  `2331f310a` — both tree `4c27995e`; `rdna-boosts` refreshed at release tip.
- Release-gate fixes folded in the r725 re-cut: block 0019 graph-arena `sched_owner` = active top-level
  scheduler (`test-llama-context` comp_padding); block 0016 `mm.cu` restored AMD MMVF call in `MUL_MAT_ID`
  dispatch + `needs_sync` mirror (`test-backend-ops -o MUL_MAT_ID`).
- Validation on tree `4c27995e`: validate-set PASS, offline tests PASS, KLD 0.000000/100 %, coherence
  `7e6229b260f6`, op oracles (FA 8271, MUL_MAT 4223, MUL_MAT_ID 1847, GDN 126, QSA 59, TOP_K_MODEL 42,
  HC 62/20/23), spec-purity PASS, graph-replay-width PASS, shlib 16/16, gen-docs OK, cross-arch
  fingon `0fcee4c7c9cb` / halo `7e6229b260f6`, module 11/11.  `mtp-four-axis`, batched-bench and gfx1100
  gqa6-fold on parent tree `4188f82c`.  Evidence on `4c27995e` / `4188f82c`.
- Open: TODO #513 (three Q2-deferred upstream capability A/Bs).  TODO #514 closed (270101.005).

Next: watch the release workflow / container worker for `v20-2836c22f3-r725`, then run
`scripts/build-containers.sh --verify-only` once the radiance worker reports the tag pushed (if not already
verified in WORKLOG 270101.008).  Never push upstream `ggml-org/llama.cpp`.
