# HANDOFF — campaign `upstream-rebase-261231`

**Updated 2027-01-01 (HOP-7 done, HOP-8 structural stop + re-cut at `9965d267d`).**
`~/llama.cpp`: `master` `2836c22f3` (pristine); `rebase-261231/up` `9965d267d`;
`rebase-261231/carry` `940f92319` tree `8b48e4962655eed3c601c1048078712b5f563f32`;
`rebase-261231/set` `ad12934e7` **same tree** `8b48e496...` (21 blocks on pristine `9965d267d`);
`rdna-boosts` untouched `42ffd8504`.
Delivery repo branch `rebase-270101`: **r723 rung** committed/pushed:
`release.json` `v20-9965d267d-r723`, base `9965d267d`, base_tree `a7041a60632d4e572d3881394ff257e3dddaa49a`,
derived tip `bc628a98e`, tree `8b48e4962655eed3c601c1048078712b5f563f32`, 20 official + `0300` = 21 default, 0 optional.

**Carried: 138 of 139 upstream commits** (HOP-1..HOP-7 + `9965d267d`). Only `2836c22f3` (opencl Adreno fix) remains.

## Priority: TODO #514 (FA #36325 overflow rescale) — fixed, awaiting maintainer confirmation to close
- Implemented accumulator-driven trigger in `fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn-tile.cuh`,
  `fattn-tile-gqa6-fold.cuh`: scan the F16 VKQ accumulator only once the row sum passes 8.0, raise
  `KQ_max` by log(2) only when an accumulator element exceeds 8192.0 (1/8 of F16 max); keeps the
  visible-cell width-purity guard.  Replaces upstream's row-sum > 2.0 trigger.
- Canonical `gate-prefill-logits.sh` restored to **0.000000 / 100.000 %** (was 0.000709/98.941 % on HOP-6).
- Width probe flat+boundary maxdiff 0 PASS; `FLASH_ATTN_EXT` 8243/8243 (fixup tree) and 8271/8271 (HOP-7/union);
  gfx1100 `gate-gqa6-fold` PASS (census 1/0, text `ca199dcf8218`, off/fold KLD 0.000001/100 %).
- No default-on logit movement remains -> no `scripts/numeric-defaults.tsv` row required.
- **TODO #514 left OPEN pending the maintainer's confirmation** (AGENTS rule 16); do not close unconfirmed.

## HOP-7 (`12994e6f6..87e4d57f6`, 25 commits) — DONE
- Carry tip `f0f5dd95b`, tree `26e752da6d18de770f50c2f59c690a566d187278`.
- `7d9b57b78` DFly2 quantized KV/mmproj unioned in `src/llama-graph.{cpp,h}` and `src/llama-context.cpp`
  (`self_k_rot{,_mla}` fields; kept delivery `build_attn_inp_kq_mask(mctx, ubatch, cparams, false)` signature).
- `621e704f5` vulkan MoE-cache ops unioned; `test-llama-archs.cpp` keeps `load_mode=LLAMA_LOAD_MODE_NONE`
  alongside delivery lazy args.  `f48be4fe7` mtmd batching; jinja/metal/opencl auto-merged.
- preserve PASS (0 LOST, FA 7742); builds rc 0 local/fingon(gfx1100)/halo(gfx1151); coherence `7e6229b260f6`
  (local 4B 3-GPU tensor + halo 4B), fingon 9B `0fcee4c7c9cb`; KLD 0.000000/100.000 %; FA 8271/8271;
  gfx1100 `gate-gqa6-fold` PASS; test-jinja/test-mtmd-model/test-mtmd-impl/test-arg-parser/test-chat/
  test-llama-archs hy_v4_next_dfly PASS; shlib 16/16; gen-docs OK; evidence rows on tree `26e752...`.

## HOP-8 structural stop + re-cut at `9965d267d` — DONE
- `9965d267d` (graph arenas per topology `#31156`) conflicted in `src/llama-context.cpp/.h` across delivery seams;
  aborted before staging, set `up` = `9965d267d`, resolved the union on carry commit `940f92319` tree `8b48e496...`.
- Union design: upstream topology-keyed `gf_res_arena` vector + per-arena child scheduler (for normal contexts) with
  delivery alt/lane schedulers retained (`gf_res_scheds` off for `ctx_other`, MTP, two-lane, tensor, pipeline);
  `gf_res_last` for DFly2; `graph_params` takes scheduler override and inline callback; `graph_compute` takes the
  graph's scheduler; `sched_owner` tracks each arena's scheduler; `gf_res_invalidate` clears active/alt/lane/last.
- Re-cut: reverse-applied the r722 patches from the union tree (T-75) to build 21 rungs on pristine `9965d267d`,
  then `make-patches.sh` + `make-release.sh --base 9965d267d --base-tree a7041a60... --release v20-9965d267d-r723
  --fork ~/llama.cpp`.  Set tree `8b48e496...` == carry tree.
- `validate-set.sh` PASS (strict 21/21; rung 0 unexplained / 0 loss / 0 shrunk / 0 moved, 29 new; closure 22 within
  ratchet 32; block syntax 73 within 76; hub churn code-only; credit 0 debt; numeric policy OK).
- Local build rc 0; coherence `7e6229b260f6`; canonical KLD **0.000000/100.000 %**; FA **8271/8271**; shlib 16/16;
  gen-docs OK; evidence recorded on tree `8b48e496...`.  Remote fingon/halo trees are still HOP-7 `26e752...`;
  union tree local validation only (remote not rebuilt after the 9965 union — next session should sync if needed).

## Owed / next
1. Carry the last commit `2836c22f3` (opencl Adreno fix, no delivery overlap):
   `cd ~/llama.cpp && git checkout rebase-261231/carry && git branch -f rebase-261231/up 2836c22f3 &&`
   `~/llama-cpp-rdna-boosts/wip/upstream-rebase-261231/tools/hop.sh 9965d267d..2836c22f3`
   then preserve build/coherence/KLD/FA (no re-cut needed unless a structural issue; if re-cut at 2836, fold by
   ownership and update release.json).
2. Ask maintainer confirmation to close TODO #514.
3. At the tip only with explicit maintainer approval: merge `rebase-270101` to `main`, `scripts/fork-refresh.sh`
   (personal fork `rdna-boosts` only, never upstream), next tag `v20-2836c22f3-r724` (or revision from tag list),
   GitHub Release, verify containers with `scripts/build-containers.sh --verify-only` after radiance worker.
4. `release.json` currently `v20-9965d267d-r723`; no tag cut (rung only).
