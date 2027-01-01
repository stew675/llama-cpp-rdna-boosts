# Prompt for next session — campaign `upstream-rebase-261231` (COMPLETE; release promotion awaits approval)

State (2027-01-01, campaign complete: 139/139 carried, final re-cut at `2836c22f3`, r724 rung):
- Read `wip/upstream-rebase-261231/{HANDOFF.md,LEDGER.md,PROCEDURE.md,TRAPS.md,HOP-PLAN.tsv,CONFLICT-MAP.tsv,DECISIONS.md}`
  plus binding method/traps in `archive/work/upstream-rebase-261227/` and `archive/work/upstream-rebase-261206/TRAPS.md`.
- `~/llama.cpp` clean: `master` = `2836c22f3`; `rebase-261231/up` = `2836c22f3`;
  `rebase-261231/carry` = `88a870312` tree `08ba6133f4450d810ec0e6a0f680e43e4d66a09e`;
  `rebase-261231/set` = `53044d0bc` same tree (21 blocks on pristine `2836c22f3`); `rdna-boosts` untouched
  `42ffd8504`.  Remote `fingon`/`halo` at tree `08ba6133...` (branch `rebase-261231-carry-r724`).
- Delivery repo `rebase-270101`: r724 rung committed/pushed — `release.json` `v20-2836c22f3-r724`, base
  `2836c22f3`, base_tree `a553bb5e...`, derived tip `53044d0bc`, tree `08ba6133...`.
  `validate-set.sh` PASS (strict 21/21, rung 0 unexplained, closure 22/32, syntax 73/76, credit 0 debt,
  numeric policy OK); `check-rung-file-sets.py` OK; `check-credit.sh` OK.
- Validation on tree `08ba6133...`: local build rc 0; coherence `7e6229b260f6`; KLD `0.000000 / 100.000 %`;
  FA 8271/8271; shlib 16/16; gen-docs OK; cross-arch fingon (gfx1100) 9B `0fcee4c7c9cb`, halo (gfx1151)
  4B `7e6229b260f6`; gfx1100 `gate-gqa6-fold` PASS.  Evidence recorded on tree `08ba6133...`.
- TODO #513 OPEN (three upstream capability A/Bs owed); TODO #514 CLOSED (WORKLOG 270101.005).

## Next — ONLY with explicit maintainer approval (release promotion)
1. Merge `rebase-270101` to `main`.
2. `scripts/fork-refresh.sh` (personal fork `rdna-boosts` ONLY, never upstream `ggml-org/llama.cpp`).
3. Tag `v20-2836c22f3-r724`; publish the GitHub Release.
4. Verify containers with `scripts/build-containers.sh --verify-only` after the radiance worker reports
   the tag pushed.

Critical rules: ADD upstream, never replace delivery; text arms no `-lv`, census `-lv 4`, pin
`HIP_VISIBLE_DEVICES`, `ROCBLAS_USE_HIPBLASLT=0` on fresh-process comparisons; no new TODO without maintainer
confirmation; leave `~/llama.cpp` clean; never push upstream `ggml-org/llama.cpp`; never create/renumber/close
blocks or cut a tag/release/push the fork without maintainer approval; WORKLOG header uses today's real local
date `YYMMDD.VVV` with day roll-over.
