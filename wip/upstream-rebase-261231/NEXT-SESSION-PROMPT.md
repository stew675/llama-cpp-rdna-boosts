# Prompt for next session — continue campaign `upstream-rebase-261231`

State (2027-01-01, HOP-7 done + HOP-8 structural stop/re-cut at `9965d267d`):
- Read `wip/upstream-rebase-261231/{HANDOFF.md,LEDGER.md,PROCEDURE.md,TRAPS.md,HOP-PLAN.tsv,CONFLICT-MAP.tsv,DECISIONS.md}`
  plus binding method/traps in `archive/work/upstream-rebase-261227/` and `archive/work/upstream-rebase-261206/TRAPS.md`.
- `~/llama.cpp`: `master` = `2836c22f3`; `rebase-261231/up` = `9965d267d`;
  `rebase-261231/carry` = `940f92319` tree `8b48e4962655eed3c601c1048078712b5f563f32`;
  `rebase-261231/set` = `ad12934e7` same tree (21 blocks on pristine `9965d267d`); clean.
  `rdna-boosts` untouched `42ffd8504`.
- Delivery repo `rebase-270101`: r723 rung committed/pushed — `release.json` `v20-9965d267d-r723`, base `9965d267d`,
  base_tree `a7041a60632d4e572d3881394ff257e3dddaa49a`, derived tip `bc628a98e`, tree `8b48e496...`.
  `validate-set.sh` PASS (closure 22/32, syntax 73/76, rung 0 unexplained); local build/coherence/KLD 0.000000/100 %/
  FA 8271/8271/shlib/gen-docs green; evidence recorded on tree `8b48e496...` and `26e752...`.
- TODO #514 (FA #36325 overflow rescale) fix is in the tree: accumulator-driven trigger (row sum scan > 8.0,
  VKQ > 8192 rescale) restored canonical KLD **0.000000 / 100.000 %**; width probe + gfx1100 gate-gqa6-fold PASS.
  TODO #514 is left OPEN only for the maintainer's confirmation to close (AGENTS rule 16).

## Next
1. Carry the last upstream commit `2836c22f3` (`87e4d57f6..2836c22f3` remaining after structural stop at `9965d267d`):
   `cd ~/llama.cpp && git checkout rebase-261231/carry && git branch -f rebase-261231/up 2836c22f3 &&`
   `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261231/tools/hop.sh 9965d267d..2836c22f3`
   (opencl Adreno fix, ovl 0; expected clean).  Then per-hop ritual: preserve.py, build, coherence each arch,
   gate-prefill-logits, FLASH_ATTN_EXT, shlib, gen-docs, record evidence; update LEDGER/HANDOFF/WORKLOG.
2. If the tree moves (final re-cut at 2836), regenerate patches + release.json and re-run validate-set/check-rung/credit.
3. Ask the maintainer to confirm closing TODO #514.
4. At the tip only with explicit maintainer approval: merge to `main`, `scripts/fork-refresh.sh` (personal fork
   `rdna-boosts` ONLY), tag next revision (`v20-2836c22f3-r724`), publish GitHub Release, verify containers with
   `scripts/build-containers.sh --verify-only` after the radiance worker reports the tag pushed.

Critical rules: ADD upstream, never replace delivery; text arms no -lv, census -lv 4, pin HIP_VISIBLE_DEVICES,
ROCBLAS_USE_HIPBLASLT=0 on fresh-process comparisons; no new TODO without maintainer confirmation; leave
`~/llama.cpp` clean; never push upstream `ggml-org/llama.cpp`; never create/renumber/close blocks or release without
maintainer approval; WORKLOG header uses today's real local date `YYMMDD.VVV` with day roll-over.
