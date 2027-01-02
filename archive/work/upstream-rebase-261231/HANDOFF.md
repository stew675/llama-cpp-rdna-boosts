# HANDOFF — campaign `upstream-rebase-261231`

**Updated 2027-01-01 (campaign complete; release revision `v20-2836c22f3-r725`, tree `4c27995e`).**

`~/llama.cpp` clean: `master`/`rebase-261231/up` `2836c22f3`; `rebase-261231/carry` `4feffe3b0`
tree `4c27995eb666de006e3956bfe732075322ccb84c`; `rebase-261231/set` `2331f310a` **same tree**
(21 blocks on pristine `2836c22f3`); `rdna-boosts` refreshed at release.
Delivery repo `rebase-270101` merged to `main`: `release.json` `v20-2836c22f3-r725`, base `2836c22f3`,
base_tree `a553bb5e775933583361db8f88d8ce9431acfbb2`, derived tip `2331f310a`,
tree `4c27995eb666de006e3956bfe732075322ccb84c`, 20 official + `0300` = 21 default, 0 optional.

**Carried: 139 of 139 upstream commits** (HOP-1..HOP-8, last `2836c22f3` opencl Adreno fix).

## Release-gate fixes folded into the r725 re-cut
- **block 0019** `src/llama-context.{cpp,h}`: graph-arena `sched_owner` is the active top-level scheduler
  (`sched.get()`), not `sched_ub` (the per-arena child scheduler) — restores upstream graph-arena reuse on
  non-main arenas and fixes `test-llama-context` `comp_padding` (deepseek4/deepseek41).
- **block 0016** `ggml/src/ggml-cuda/mm.cu`: restored the AMD even-K `ggml_cuda_mul_mat_vec_f(...); return false;`
  in the `MUL_MAT_ID` MMVF dispatch (lost in the union with upstream `09c141064`), mirrored the
  `should_use_mmvf` arm in `ggml_cuda_mul_mat_id_needs_sync`; fixes `test-backend-ops -o MUL_MAT_ID` abort.

## Final validation on tree `4c27995e`
build rc 0; validate-set PASS (strict 21/21, rung 0 unexplained, closure 22/32, syntax 73/76, credit 0 debt);
check-rung OK; check-credit OK; check-shlib-symbols 16/16; check-gen-docs OK; coherence `7e6229b260f6`;
canonical KLD `0.000000 / 100.000 %`; op oracles x3: FA `8271/8271`, MUL_MAT `4223/4223`, MUL_MAT_ID
`1847/1847`, GDN `126/126`, QSA `59/59`, TOP_K_MASK `42/42`, HC_MIX `62/62`, HC_COMBINE `20/20`,
HC_COMBINE_MIX `23/23`; check-offline-tests PASS (4 env-exempt); gate-spec-purity PASS;
gate-graph-replay-width PASS; gate-optional-build SKIP; build-containers --check-module 11/11; cross-arch
fingon gfx1100 9B `0fcee4c7c9cb`, halo gfx1151 4B `7e6229b260f6`.  `mtp-four-axis`, `llama-batched-bench`
and gfx1100 `gate-gqa6-fold` were run on parent tree `4188f82c` (mm.cu restore does not reach quantized MoE
arms).  Evidence recorded on `4c27995e` (and the three parent-tree rows on `4188f82c`).

## Owed
Release promotion of r725 executed (merged to main, fork refreshed, tag `v20-2836c22f3-r725` pushed, GitHub Release published, issue #710 closed — WORKLOG 270101.008/270101.009); only the off-host radiance worker container build + `build-containers.sh --verify-only` remains owed.  Campaign archived at `archive/work/upstream-rebase-261231/`.  Follow-up TODO #513 resolved at r733 (FOLLOWUP-513.md; (a)/(b) evaluated and delivery kept, (c) labels completed).  TODO #514 closed (270101.005).
