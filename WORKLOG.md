# WORKLOG — the dated delivery record

**Today's entries are here, newest first.  Every earlier day is in [`archive/worklog/`](archive/worklog/), one
file per day (`WORKLOG-YYYYMMDD.md`, newest first inside the file), and the table at the end of this file indexes
them.**  That keeps the current day in front of you without a second place to look for it, and the record still
has exactly one entry point.

**Recording work.**  Add the entry at the top of this file with the id `YYMMDD.VVV`: `YYMMDD` is the real local
calendar date, and `VVV` is a per-date sequence that increases in file order, so the topmost entry of a day
carries the highest number.  Never invent or extrapolate a future date, and never reuse an id.

**At the first entry of a new day**, move the previous day's entries into
`archive/worklog/WORKLOG-<that day>.md` (file header in the same form as its neighbours) and add its row to the
index below.  That is the whole roll-over: one move, one row.

A reference written `WORKLOG.md` 261124.012 means entry `261124.012` — it is in this file if it is today's,
otherwise look its day up in the index.
## 270101.009 (r725) -- campaign `upstream-rebase-261231` archived; close-out docs updated; issue #710 closed

**Scope.**  Archived the finished campaign from `wip/upstream-rebase-261231/` to `archive/work/upstream-rebase-261231/` (no `wip/` stub) and replaced the ACTIVE banner in `wip/CAMPAIGNS.md` with an ARCHIVED entry recording the release `v20-2836c22f3-r725`.  Updated the current-state headers: `MANIFESTS.md` current delivery (base `2836c22f3`, tip `2331f310a`, tree `4c27995e`, r725; previous release r722, r723/r724 rungs superseded), `BASELINE.md` "The base is fixed by a re-base" (2027-01-01 snapshot `2836c22f3`, 139 commits, 8 hops, tree `4c27995e`, derived tip `2331f310a`, closure 22/32, syntax 73/76; r629 recorded as the previous re-base), `patches/README.md` (270101.007 amendment entry plus per-block notes under `0016` and `0019` for the two r725 union fixes), `INVARIANTS.md` (r725 entries for the graph-arena `sched_owner` and `MUL_MAT_ID` AMD MMVF/sync fixes + placement/validation).  Closed GitHub issue #710 with the release summary; `TODO` #513 remains open (three Q2-deferred upstream capability A/Bs), #514 closed at 270101.005.  Container image publish/verify for `v20-2836c22f3-r725` remains owed from the radiance worker (`WORKLOG` 270101.008).

## 270101.008 (r725) -- release actions: `v20-2836c22f3-r725` tagged/pushed, `main` merged, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Release commit `95cf2176` on `main` (merged `rebase-270101`, pushed to `https://github.com/stew675/llama-cpp-rdna-boosts.git`), tagged annotated **`v20-2836c22f3-r725`** (tag object `5f33dda29b2493c8b473419c4d79e55199487654`) and pushed; this post-release record commit follows it on `main`.  `release.json` = `v20-2836c22f3-r725` (base `2836c22f3`, base_tree `a553bb5e775933583361db8f88d8ce9431acfbb2`, tree `4c27995eb666de006e3956bfe732075322ccb84c`, derived tip `2331f310a`); 20 official + `0300` = 21 default blocks, 0 optional.

**Personal fork.**  `ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git scripts/fork-refresh.sh --repo ~/llama.cpp --push --yes` re-cut the released tree: strict 21/21 apply at `2836c22f3`; applied tree `4c27995eb666de006e3956bfe732075322ccb84c` == `release.json.tree`; applied tip `2331f310a` == `release.json.tip`; force-with-lease push `rdna-boosts` `42ffd8504 -> 2331f310a` to the personal fork only; confirmed `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` = `2331f310ab3e9c9672c9ef53864d6ebad266c2a1`.

**GitHub Release.**  `Release patch set` run 53160313549 completed success; GitHub Release `v20-2836c22f3-r725` published (not a draft) with `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` runs on `main` (53160290597) and `rebase-270101` (53160283016) completed success; the tag-triggered run 53160313648 was in progress at record time (the same `validate-set.sh` passed locally on the release tree).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads `4 missing, 0 stale, 0 module-coverage, 0 unverifiable, 2/6 present`: the immutable `r725` tags and module coverage are missing while the moving tags resolve the previous worker build.  The off-host worker watcher on `radiance` polls for the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `2331f310ab3e9c9672c9ef53864d6ebad266c2a1` (tree `4c27995eb666de006e3956bfe732075322ccb84c`), clean and built (`build-rocm` rc 0); `fingon` (gfx1100) and `halo` (gfx1151) carry branch `carry-r725` at the same tree, clean and built rc 0; GPU journals clean on all three boxes.  `~/llama-src` worktree refreshed to the release tree by `--check-module --force`.

## 270101.007 (r725) -- release-gate defects fixed in the re-base union (graph-arena sched_owner, MUL_MAT_ID AMD MMVF dispatch); r724 re-cut as r725, tree 4c27995e

**Scope.**  Running the release ladder on the r724 tree `08ba6133` found two real union regressions; both are fixed, the 21-block set is re-cut (fold-into-blocks, last-touch owners), and the fixed tree is release revision **r725** (r724 was a rung, never tagged; previous tag revision r722).

- **`test-llama-context` `comp_padding` FAIL (check-offline-tests, gate 49)** on `deepseek4-moe.gguf` / `deepseek41-moe.gguf`: "compressed-cache graph was rebuilt for 3 tokens and 1 sequences".  Root cause: the HOP-8 union's graph-arena reuse check in `llama_context::prepare_ubatch` (`src/llama-context.cpp`) compared `arena_ptr->sched_owner` with `sched_ub` -- the per-arena child scheduler when `on_main` is false -- while `get_gf_res_prev` matches `params.sched`, the active top-level scheduler; so a non-main arena never matched on the next ubatch and rebuilt its graph every step.  Fix: record/check the active top-level scheduler (`sched.get()`) as `sched_owner` (matching upstream's allow_reuse match with the delivery's top-level-scheduler separation kept), header comment updated.  Folded into block `0019`.
- **`test-backend-ops -o MUL_MAT_ID` aborted (mm.cu:1706 `GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc))`)** on `type_a=bf16,type_b=bf16` under graph capture.  Root cause: the HOP-2/HOP-4 union of the delivery's AMD even-K MMVF branch with upstream `09c141064`'s BF16-src1 MMVF arm left the AMD branch as a bare `moe_cache_materialize_prefill_l1` with no `ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst); return false;`, so AMD F32/BF16 routed experts at `ne2 <= 8` fell through toward the sort/scatter fallback; and `ggml_cuda_mul_mat_id_needs_sync` did not mirror the new `ggml_cuda_should_use_mmvf` arm.  Fix: restore the AMD call+return, materialize before the non-AMD `ggml_cuda_should_use_mmvf` arm, and mirror the combined `(AMD && even K) || should_use_mmvf` predicate in `ggml_cuda_mul_mat_id_needs_sync` (`ggml/src/ggml-cuda/mm.cu`).  Folded into block `0016`.  After the fix `MUL_MAT_ID` **1847/1847** x3 ROCm backends PASS.

**Re-cut (fold-into-blocks, no block added/renumbered/retired).**  `src/llama-context.cpp`/`llama-context.h` fix -> block `0019`; `ggml/src/ggml-cuda/mm.cu` fix -> block `0016`.  Set chain on pristine `2836c22f3`: tip `2331f310a`, tree `4c27995eb666de006e3956bfe732075322ccb84c`; carry tip `4feffe3b0` same tree; `scripts/make-patches.sh` + `make-release.sh --base 2836c22f3 --base-tree a553bb5e --release v20-2836c22f3-r725 --fork ~/llama.cpp` derived tip `2331f310a` / tree `4c27995e` (20 official + `0300` = 21 default, 0 optional).  `validate-set.sh` PASS (strict 21/21, base tree OK, rung 0 unexplained/0 loss/0 shrunk/29 new, closure 22/32, syntax 73/76, hub churn code-only, credit 0 debt, numeric policy OK); `check-rung-file-sets.py` OK; `check-credit.sh` OK (67 handles / 285 rows / 0 debt).

**Validation on tree `4c27995eb666de006e3956bfe732075322ccb84c`.**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK (`2331f310a`); coherence 4B Q8_0 3-GPU tensor `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (journal clean); op oracles x3 ROCm backends: `FLASH_ATTN_EXT` 8271/8271, `MUL_MAT` 4223/4223, `MUL_MAT_ID` 1847/1847, `GATED_DELTA_NET` 126/126, `FLASH_ATTN_QSA` 59/59, `TOP_K_MASK` 42/42, `HC_MIX` 62/62 / `HC_COMBINE` 20/20 / `HC_COMBINE_MIX` 23/23; `check-offline-tests.sh` **PASS** (4 environment-exempt, `test-llama-context` comp_padding fixed); `gate-spec-purity.sh` PASS (plain == draft-mtp 3-device tensor, q8_0 + bf16 8/8 axes, width probe flat + boundary maxdiff 0); `gate-graph-replay-width.sh` PASS; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module --force` 11/11 image arches; cross-arch whole-set `all` builds rc 0 at tree `4c27995e`: `fingon` (gfx1100) 9B `116 chars sha=0fcee4c7c9cb`, `halo` (gfx1151) 4B `111 chars sha=7e6229b260f6`.  `mtp-four-axis` (Qwen3.6-35B-A3B UD-Q4_K_M 1 GPU `-n 3000` bf16 KV draft-mtp n3 vs none: `none == draft-mtp` R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462), `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG 32.32 / 137.47 / 226.77 t/s) and gfx1100 `gate-gqa6-fold` PASS were run on parent tree `4188f82c` (the mm.cu restore does not reach quantized MoE arms) and recorded there.  Evidence rows recorded on `4c27995e` for the gates run on it.

## 270101.006 -- upstream-rebase-261231 final commit 2836c22f3 carried (139/139) + final re-cut at 2836c22f3 (r724 rung, tree 08ba6133)

**Scope.**  Carried the last upstream commit `2836c22f3` (opencl Adreno A6x q4_0 noshuffle GEMM parent-buffer fix; 2 opencl files, no delivery overlap) via `tools/hop.sh 9965d267d..2836c22f3` (clean cherry-pick, carry tip `88a870312`, tree `08ba6133f4450d810ec0e6a0f680e43e4d66a09e`): **139 of 139 commits carried**.  `tools/preserve.py --before 9965d267d 940f92319 --after 2836c22f3 88a870312` PASS (0 LOST; FA quant instances 7742, files 1240, CLI options 26, defines 278, env vars 761; 24 pre-existing unreachable tile instances).

**Final re-cut at 2836c22f3.**  The 21-block set applied strictly onto pristine `2836c22f3` (`RDNA_BRANCH=rebase-261231/set bash scripts/apply-all.sh` with `RDNA_ALLOW_NEW_TREE=1`); set tip `53044d0bc`, tree `08ba6133...` == carry tree.  `scripts/make-patches.sh ~/llama.cpp 2836c22f3 53044d0bc` (only the `From <sha>` line of the 21 patches moved; `rdna-boosts-all.patch` byte-identical sha256 `2ab147e5...`); `scripts/make-release.sh --base 2836c22f3 --base-tree a553bb5e775933583361db8f88d8ce9431acfbb2 --release v20-2836c22f3-r724 --fork ~/llama.cpp` derived tip `53044d0bc`, tree `08ba6133...`; `release.json` = `v20-2836c22f3-r724`, base `2836c22f3`, 20 official + `0300` = 21 default, 0 optional.  `validate-set.sh` PASS (strict 21/21, base tree OK, rung 0 unexplained / 0 loss / 0 gone / 0 shrunk / 0 moved, 29 new, closure 22 within ratchet 32, block syntax 73 within 76, hub churn code-only, credit 0 debt, numeric policy OK); `check-rung-file-sets.py` OK; `check-credit.sh` OK (67 handles / 285 rows / 0 debt).

**Validation on tree `08ba6133...`.**  Local build rc 0 (`all` profile; the opencl delta is not compiled by the ROCm build and no OpenCL headers exist here -- upstream-verbatim change confined to two opencl files no delivery block touches); coherence Qwen3.5-4B Q8_0 3-GPU `-sm tensor -c 4096 -n 24` **`111 chars sha=7e6229b260f6`**; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (base PPL, GPU journal clean); `test-backend-ops -o FLASH_ATTN_EXT` **8271/8271** x3 ROCm backends; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK (`88a870312`); GPU journals + logs clean.  Final-tree cross-arch: `fingon` (gfx1100) 9B Q8_0 `116 chars sha=0fcee4c7c9cb`, `halo` (gfx1151) 4B Q8_0 `111 chars sha=7e6229b260f6`, both build rc 0 at tree `08ba6133`, and gfx1100 `gate-gqa6-fold.sh` **PASS** (census default=1 / kill-switch=0, text `ca199dcf8218` vs off `e1ab3bbfe2f8`, decode-width off/fold KLD `0.000001 / 100.000 %`, journal clean).  Evidence recorded on tree `08ba6133...`: `build-all`, `validate-set`, `coherence`, `gate-prefill-logits`, `flash-attn-op-matrix`, `check-shlib-symbols`, `check-gen-docs`, `cross-arch-coherence`, `check-credit`, `gate-gqa6-fold` (fingon).

**State.**  Delivery repo branch `rebase-270101`: r724 rung committed/pushed.  `~/llama.cpp` clean: `master` `2836c22f3`, `rebase-261231/up` `2836c22f3`, `rebase-261231/carry` `88a870312` tree `08ba6133...`, `rebase-261231/set` `53044d0bc` same tree (21 blocks on pristine `2836c22f3`); `rdna-boosts` untouched `42ffd8504`.  Campaign `upstream-rebase-261231` is **complete through the final carry + re-cut**; the remaining release promotion (merge `rebase-270101` to `main`, `scripts/fork-refresh.sh` to the personal fork `rdna-boosts` only, tag `v20-2836c22f3-r724`, GitHub Release, `scripts/build-containers.sh --verify-only` after the radiance worker) requires explicit maintainer approval.  TODO #513 unchanged; TODO #514 stays closed.

## 270101.005 -- TODO #514 closed on maintainer confirmation

**Scope.**  The maintainer confirmed closing **TODO #514** (upstream-rebase-261231 HOP-6 KLD regression, FA #36325 F16-accumulator rescale).  The fix landed in WORKLOG 270101.004 on r723 tree `8b48e496...`: accumulator-driven trigger (F16 VKQ scan after row sum > 8.0; `KQ_max` log(2) rescale only when an accumulator element > 8192.0) restored canonical `gate-prefill-logits.sh` to **0.000000 / 100.000 %**, with width probe flat+boundary PASS, FLASH_ATTN_EXT 8243/8243 (fixup tree) / 8271/8271 (HOP-7/union), and gfx1100 `gate-gqa6-fold` PASS.  No default-on logit movement remains, so no `scripts/numeric-defaults.tsv` row is owed.  Removed #514 from `TODO.md` (table row + section; closed items live in WORKLOG only) and updated `wip/upstream-rebase-261231/{HANDOFF.md,LEDGER.md,NEXT-SESSION-PROMPT.md}` to record the closure.

## 270101.004 -- upstream-rebase-261231 HOP-7 carried (137/139), HOP-8 structural stop at 9965d267d re-cut on r723 tree; TODO #514 FA overflow fix lands bit-exact (KLD 0.000000/100 %)

**Scope.**  HOP-7 ordinals 113-137 (`12994e6f6..87e4d57f6`, 25 commits) carried onto the delivery union tree: `7d9b57b78` DFly2 quantized KV/mmproj unioned in `src/llama-graph.{cpp,h}` and `src/llama-context.cpp` (kept delivery `build_attn_inp_kq_mask` signature; added `self_k_rot{,_mla}` fields), `621e704f5` vulkan MoE-cache ops unioned + `test-llama-archs.cpp` (`load_mode=NONE` kept alongside delivery lazy args), `f48be4fe7` mtmd batching; jinja/metal/opencl auto-merged.  Carry tip `f0f5dd95b`, tree `26e752da6d18de770f50c2f59c690a566d187278`; preserve PASS (0 LOST, FA 7742); local/fingon(gfx1100)/halo(gfx1151) builds rc 0; coherence `7e6229b260f6` local 4B 3-GPU tensor + halo 4B, fingon 9B `0fcee4c7c9cb`; canonical KLD **0.000000/100.000 %**; FA 8271/8271; gfx1100 `gate-gqa6-fold` PASS (census 1/0, text `ca199dcf8218`, off/fold KLD 0.000001/100 %); test-jinja/test-mtmd-model/test-mtmd-impl/test-arg-parser/test-chat/test-llama-archs hy_v4_next_dfly PASS; shlib 16/16; gen-docs OK.  Evidence rows on tree `26e752da6...` and fixup tree `b5c356a3...`.

**TODO #514 (FA #36325 overflow rescale).**  Replaced upstream's row-sum > 2.0 trigger with an overflow-driven trigger in `fattn-common.cuh` / `fattn-mma-f16.cuh` / `fattn-tile.cuh` / `fattn-tile-gqa6-fold.cuh`: scan the F16 VKQ accumulator only once the row sum passes 8.0 and raise KQ_max by log(2) only when an accumulator element exceeds 8192.0 (1/8 of the F16 max).  Canonical `gate-prefill-logits.sh` restored **0.000000 / 100.000 %** (was 0.000709/98.941 % on HOP-6 with upstream threshold 2.0); width probe flat+boundary maxdiff 0 PASS; FA 8243/8243; no default-on logit movement remains (classification not needed).  TODO #514 left OPEN pending maintainer confirmation to close (rule 16); no numeric-defaults row required.

**HOP-8 structural stop and re-cut.**  `9965d267d` (graph arenas per topology, `#31156`) conflicts in `src/llama-context.cpp/.h` across delivery seams -> aborted before staging, moved `rebase-261231/up` to `9965d267d`, resolved the union on carry (upstream topology-keyed `gf_res_arena` vector + child schedulers for normal contexts, delivery alt/lane schedulers retained with `gf_res_scheds` off for draft/MTP/two-lane/tensor, `gf_res_last` for DFly2, per-graph scheduler in `graph_compute`/`graph_params`, `gf_res_invalidate`), carry commit `940f92319` tree `8b48e4962655eed3c601c1048078712b5f563f32`.  Re-cut the 21-block set on pristine `9965d267d` by reverse-applying r722 patches from the union tree (T-75), then regenerating `patches/` + `rdna-boosts-all.patch` and `release.json` (`v20-9965d267d-r723`, base `9965d267d`, base_tree `a7041a60...`, derived tip `bc628a98e`, tree `8b48e496...`); set branch `ad12934e7` tree equals carry.  `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained/0 loss/0 shrunk, 29 new, closure 22 within ratchet 32, block syntax 73 within 76, hub churn code-only, credit 0 debt, numeric policy OK); local build rc 0; coherence `7e6229b260f6`; canonical KLD 0.000000/100.000 %; FA 8271/8271; shlib 16/16; gen-docs OK.  Remaining `2836c22f3` opencl Adreno fix is the only un-carried upstream commit (139 -> 138 carried).

**State.**  Delivery repo branch `rebase-270101`: r723 rung committed/pushed (campaign records + patches + release.json).  `~/llama.cpp`: `master` `2836c22f3`, `rebase-261231/up` `9965d267d`, `rebase-261231/carry` `940f92319`, `rebase-261231/set` `ad12934e7`, clean; `rdna-boosts` untouched `42ffd8504`.  Next: carry `2836c22f3`, then final re-cut/release only on maintainer approval.

## 270101.003 -- TODO #514 filed at maintainer request to follow up the HOP-6 canonical KLD regression (0.000000/100 % -> 0.000709/98.941 %); next-session prompt refreshed

**Scope.**  No code change.  The maintainer asked for a follow-up on the HOP-6 numeric move: canonical `gate-prefill-logits.sh` was `0.000000 / 100.000 %` through HOP-5 and read `0.000709 / 98.941 %` on HOP-6 tree `db3d9ff...` after porting upstream `12994e6f6` (`FATTN_KQ_SUM_LIMIT 2.0f` / `fattn_limit_KQ_sum`, now rescaling only visible-cell tiles to keep width purity).  Filed **TODO #514** (next free handle advanced to `#515`): investigate whether the row-sum threshold `2.0` fires on ordinary long-context tiles and can be replaced by an overflow-driven trigger or otherwise made bit-exact against the HOP-5 baseline while keeping the F16-overflow protection, width probe purity, FA matrix and gfx1100 `gate-gqa6-fold`; any remaining default-on logit movement must be recorded in `scripts/numeric-defaults.tsv` and decided by the maintainer before acceptance.  Updated `TODO.md`, `wip/upstream-rebase-261231/HANDOFF.md`, `NEXT-SESSION-PROMPT.md` and the LEDGER HOP-6 row; the fresh-session continuation prompt is in `wip/upstream-rebase-261231/NEXT-SESSION-PROMPT.md`.

## 270101.002 -- upstream-rebase-261231 HOP-6 carried (111/139): DFly2 native drafting unioned, FA #36325 F16 rescale ported with visible-tile width-purity fix, gfx1100 gate-gqa6-fold PASS; no structural stop yet

**Scope.**  HOP-6 ordinals 100-112 (`4943bdb97..12994e6f6`, 13 commits) carried onto the delivery union tree; `~/llama.cpp` `rebase-261231/carry` tip `b310e8d63` (tree `db3d9ffec50bedd7b6f9860d5d3b2dcc179b9972`), `rebase-261231/up` = `12994e6f6`.  No structural re-cut yet: r722 patch set on `96585a55b` and `release.json` unchanged (fixups listed below are owed at the re-cut).

**Conflicts / unions.**
- `f9400339c` DFly2 native drafting (15 shared): `COMMON_SPECULATIVE_TYPE_DRAFT_DFLY` unioned with delivery `DRAFT_MTP_ADAPTIVE`/`NGRAM_V2` (count 16, name map, to_str, config); `dfly_capture` called in the main decode extraction and in the delivery two-lane `extract_outputs` lambda (using `n_tokens_prev_l`); encode guard union and include dedupe.  **Delivery seam fix**: `sched_alt_for()` places a `ctx_other` draft batch with outputs on the second scheduler and `encode()`'s `sched_alt_restore()` swaps the graph result into `gf_res_prev_active_alt`; `dfly_draft()` now takes whichever slot carries `t_dfly_tokens`/`t_dfly_conf` (also with `LLAMA_DRAFT_SCHED2=0`).  `test-llama-archs -a hy_v4_next_dfly -b CPU` schema 1/2 outputs/all-tokens all PASS.
- `12994e6f6` FA F16 accumulator overflow (#36325): `FATTN_KQ_SUM_LIMIT` / `fattn_limit_KQ_sum` unioned into `fattn-common.cuh` and ported to `fattn-tile.cuh`, `fattn-mma-f16.cuh` and the delivery's padded GQA-6 fold copy (`fattn-tile-gqa6-fold.cuh`).  **Width-purity fix**: apply the rescale only when the tile has a visible cell for the column; unconditional rescaling on fully-masked trailing KV padding rescaled the F16 VKQ accumulator a width/extent-dependent number of times (boundary W=4 vs W=8 maxdiff `0.159474`, width probe FAIL); fixed to flat+boundary maxdiff 0 PASS.
- Carry fixups: `--moe-cache-mib` positive value sets `common_params::moe_cache_mib_arg` so upstream `--moe-cache-host-mib` dependency accepts it under the delivery translation (`test-arg-parser` PASS; `--moe-cache-host-mib` alone / with `--moe-cache-mib 0` still refuses); regenerated `tools/{cli,completion,server}/README.md` for `--moe-cache-host-mib` (HOP-2) and `draft-dfly` (HOP-6) (`check-gen-docs.sh` PASS).

**Validation (tree `db3d9ff...`).**  `preserve.py` PASS (0 LOST, FA 7742); builds rc 0 on gfx1201 (local), gfx1100 (`fingon`) and gfx1151 (`halo`); coherence 4B Q8_0 3-GPU tensor `111 chars sha=7e6229b260f6` (halo 4B same; fingon 9B `116 chars sha=0fcee4c7c9cb`); canonical `gate-prefill-logits.sh` **0.000709 / 98.941 % PASS** (moved from 0.000000 by upstream #36325 rescale arithmetic, within limits); `FLASH_ATTN_EXT` **8243/8243**; `test-logits-width-probe` flat+boundary maxdiff 0 PASS; `gate-gqa6-fold` PASS on gfx1100 (`fingon`: census 1/0, default/kill text `ca199dcf8218` identical, off/fold KLD `0.000001 / 100.000 %`); `test-arg-parser`, `test-server-component`, `test-chat`, `test-mtmd-impl` PASS; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; GPU journals clean; evidence rows recorded on tree `db3d9ff...`.

**Owed at the re-cut / next.**  Fold the three carry fixups/ports into their owning blocks (common.h+arg.cpp `--moe-cache-mib` marker/validation; generated CLI docs into the last official block touching `common/arg.cpp`, never `0300`; FA visibility fix in `fattn-common/tile/mma` and block `0005`'s GQA-6 fold; `llama-context.cpp` DFly2 alt-scheduler slot fix).  TODO #513 (a)-(c) unchanged; no new TODO filed.  Next: HOP-7 (`12994e6f6..87e4d57f6`, ordinals 113-137: jinja/mtmd/metal/vulkan/opencl, `7d9b57b78` DFly2 quantized KV/mmproj, `621e704f5` vulkan MoE cache ops), then HOP-8 (`87e4d57f6..2836c22f3`: `9965d267d` graph arenas expected structural stop + opencl Adreno fix).

## 270101.001 -- campaign `upstream-rebase-261231` opened: HOP-1..HOP-5 of 8 carried onto `2836c22f3` (98/139 upstream commits) by ping-pong ladder; HOP-1..HOP-5 each green on the local ladder; TODO #513 filed for three Q2-deferred upstream capabilities

**Scope.**  Re-base the released set `v20-96585a55b-r722` (base `96585a55b`, tree `dde18b77`, derived tip `42ffd8504`) onto the 2027-01-01 snapshot `2836c22f3` (139 commits, 87 shared files, 33 wholesale-merge conflicts) per the maintainer's ping-pong ladder; tracked by GitHub issue #710 (two status comments posted).  New campaign `wip/upstream-rebase-261231/` (README, PROCEDURE, TRAPS, HOP-PLAN.md/.tsv, CONFLICT-MAP.tsv, LEDGER, HANDOFF, DECISIONS, `tools/{hop.sh,scope.py,preserve.py}`); delivery-repo branch `rebase-261231`; `~/llama.cpp` branches `master` = `2836c22f3`, `rebase-261231/up` = hop anchor, `rebase-261231/carry` = union tree (`rdna-boosts` untouched at `42ffd8504`).  No structural re-cut yet; no delivery code dropped.

**Progress — 98 of 139 commits carried in 5 hops, each with `preserve.py` PASS (0 LOST, FA 7742), build rc 0, coherence `7e6229b260f6` (4B 111 chars, 3-GPU tensor), canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**, `test-backend-ops -o FLASH_ATTN_EXT` pass, `check-gpu-faults` clean (`gate-evidence.sh` rows on each carry tree).**
- **HOP-1** (ordinals 1-12, `96585a55b..7bda1fc7d`, tree `d02f94c80`): `7635c1fd4` Inkling-2 BF16 SiTU/depth-mix unioned with the delivery preloading depth-mix (`GGML_CUDA_DEPTH_MIX_PRE`); matcher BF16/transpose-mul_mat hunks ported into `ggml-cuda-try-fuse.cu`; the rest clean.
- **HOP-2** (13-21, `7bda1fc7d..5b90097e9`, tree `0a1c6d9b1` + fixup `a1dec1ae3`): `8899c4972` MMVQ config refactor — Q2: keep delivery's MMVQ kernel/config/vecdotq, adopt only the `ggml_cuda_mmvq_get_mmid_max_batch` rename (upstream's `mmvq-config-*.cuh` present+unused); `5f7397193` Blackwell pipelined MoE MMQ unioned (`nstages` after `fusion` in `mmq_args` for positional init); `e87e6459b` F8_E4M3 few-row MMQ unioned (delivery WMMA/inline writeback + `has_ids` `scale_x` port); `df263f8d2` upstream `llama_moe_cache` host tier kept dormant, CLI/args/tests unioned; `5b90097e9` MiniCPM-o clean.  Width probe PASS.
- **HOP-3** (22-51, `5b90097e9..4ce0974e7`, tree `051d95851`): 30 commits; `8fac5f182` gemm test union; `fb89eb95f` `--swa-full` `swa_keep_all` unioned (find_slot_ring guards in `llama-kv-region.cpp`, header fields unioned, state_write auto).
- **HOP-4** (52-71, `4ce0974e7..e5a20b0c0`, tree `f0085aa79` + fixup `509c5f0cd`): `e7cf04479` DSV4-HC vec union (delivery vec4+HC16 path ahead of upstream generic vec path); `cf8334daa` small-K MMVQ targeted upstream's config kernel → delivery mmvq.cu kept; `333ab2e26` HIP WMMA mmq-few rewrite — Q2 keep delivery's WMMA mmq-few kernel+quantizer, upstream `mma.cuh` helpers unused, TODO #513(a); `3e9bf4a13` prompt-cache 0600 union (`open_tmp`/`mkstemp` + chunked `fwrite`); `836b3d2dc` `/apply-template` union.
- **HOP-5** (72-99, `e5a20b0c0..4943bdb97`, tree `2fa132693`): 28 commits; `f7415fd02` dflash slice union (`is_reserve` + delivery reserve); `0d80acad2` vulkan BF16 union (recurrent.cpp `K=1` positional fixes, `offset_qkv`); `ec7af13de` attention test union; `879dd6d17` counting-sort union in `mm.cu` (Win32 flush kept); `0447d8f3f` fusion debug API ported into `ggml-cuda-try-fuse.{cu,cuh}` (API, `ggml_cuda_fusion_disabled(device)`/stats/count, backend proc addresses, `graph.disable_fusion` guard, main count labels; `fusion.cu/.cuh` remain deleted; label parity TODO #513(c)); `46974534e` misaligned MUL_MAT views union (`ggml_cuda_should_use_mmvf` takes `src1` tensor + src1 alignment, `ggml_cuda_mmf_can_read`, BF16-dst `via_type`); width probe PASS; `check-shlib-symbols.sh` 16/16.

**Decisions / owed.**  No maintainer decision open.  Three Q2 deferrals (delivery mechanism kept, no delivery code dropped) filed as `TODO` #513: (a) op-level A/B of upstream's rewritten HIP WMMA mmq-few kernel vs delivery's; (b) evaluate upstream's MMVQ config refactor (per-arch tables, small-K `k_mode`, `prefetch_dist`) vs delivery tables; (c) complete the `ggml_cuda_fusion_count` label set for `test-fusion` parity.

**Next.**  HOP-6 (`4943bdb97..12994e6f6`, ordinals 100-112) starts with `f9400339c` DFly2 native drafting (15 shared files — expect the first structural stop / ping-pong re-cut there; union with adaptive MTP, never drop the bucketing budget), then `625e27c65`.., mtmd Granite Docling V2, SYCL, CUDA FA F16 accumulator overflow `12994e6f6`.  Then HOP-7 (113-137) and HOP-8 (138-139: `9965d267d` graph arenas per topology — structural stop likely — and `2836c22f3`).  Carry tree clean at `2fa132693...` (tree `2fa132693d7562f68d0d56d7c64ad1e341dc4470`).

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
| 2026-12-31 | 35 | `261231.001-261231.035` | [`WORKLOG-20261231.md`](archive/worklog/WORKLOG-20261231.md) |
| 2026-12-30 | 23 | `261230.001-261230.023` | [`WORKLOG-20261230.md`](archive/worklog/WORKLOG-20261230.md) |
| 2026-12-29 | 37 | `261229.001-261229.037` | [`WORKLOG-20261229.md`](archive/worklog/WORKLOG-20261229.md) |
| 2026-12-28 | 35 | `261228.001-261228.035` | [`WORKLOG-20261228.md`](archive/worklog/WORKLOG-20261228.md) |
| 2026-12-27 | 39 | `261227.001-261227.039` | [`WORKLOG-20261227.md`](archive/worklog/WORKLOG-20261227.md) |
| 2026-12-26 | 29 | `261226.001-261226.029` | [`WORKLOG-20261226.md`](archive/worklog/WORKLOG-20261226.md) |
| 2026-12-25 | 39 | `261225.001-261225.039` | [`WORKLOG-20261225.md`](archive/worklog/WORKLOG-20261225.md) |
| 2026-12-24 | 28 | `261224.001-261224.028` | [`WORKLOG-20261224.md`](archive/worklog/WORKLOG-20261224.md) |
| 2026-12-23 | 33 | `261223.001-261223.033` | [`WORKLOG-20261223.md`](archive/worklog/WORKLOG-20261223.md) |
| 2026-12-22 | 45 | `261222.001-261222.045` | [`WORKLOG-20261222.md`](archive/worklog/WORKLOG-20261222.md) |
| 2026-12-21 | 38 | `261221.001-261221.038` | [`WORKLOG-20261221.md`](archive/worklog/WORKLOG-20261221.md) |
| 2026-12-20 | 13 | `261220.001-261220.013` | [`WORKLOG-20261220.md`](archive/worklog/WORKLOG-20261220.md) |
| 2026-12-19 | 37 | `261219.001-261219.037` | [`WORKLOG-20261219.md`](archive/worklog/WORKLOG-20261219.md) |
| 2026-12-18 | 32 | `261218.001-261218.032` | [`WORKLOG-20261218.md`](archive/worklog/WORKLOG-20261218.md) |
| 2026-12-17 | 26 | `261217.001-261217.028 (26; .010/.024 absent)` | [`WORKLOG-20261217.md`](archive/worklog/WORKLOG-20261217.md) |
| 2026-12-16 | 19 | `261216.001-261216.019` | [`WORKLOG-20261216.md`](archive/worklog/WORKLOG-20261216.md) |
| 2026-12-15 | 34 | `261215.001-261215.034` | [`WORKLOG-20261215.md`](archive/worklog/WORKLOG-20261215.md) |
| 2026-12-14 | 28 | `261214.001-261214.028` | [`WORKLOG-20261214.md`](archive/worklog/WORKLOG-20261214.md) |
| 2026-12-13 | 25 | `261213.001-261213.025` | [`WORKLOG-20261213.md`](archive/worklog/WORKLOG-20261213.md) |
| 2026-12-12 | 27 | `261212.001-261212.027` | [`WORKLOG-20261212.md`](archive/worklog/WORKLOG-20261212.md) |
| 2026-12-11 | 22 | `261211.001-261211.022` | [`WORKLOG-20261211.md`](archive/worklog/WORKLOG-20261211.md) |
| 2026-12-10 | 25 | `261210.001-261210.025` | [`WORKLOG-20261210.md`](archive/worklog/WORKLOG-20261210.md) |
| 2026-12-09 | 10 | `261209.001-261209.010` | [`WORKLOG-20261209.md`](archive/worklog/WORKLOG-20261209.md) |
| 2026-12-08 | 17 | `261208.001-261208.017` | [`WORKLOG-20261208.md`](archive/worklog/WORKLOG-20261208.md) |
| 2026-12-07 | 29 | `261207.001-261207.029` | [`WORKLOG-20261207.md`](archive/worklog/WORKLOG-20261207.md) |
| 2026-12-06 | 22 | `261206.001-261206.022` | [`WORKLOG-20261206.md`](archive/worklog/WORKLOG-20261206.md) |
| 2026-12-05 | 9 | `261205.001-261205.009` | [`WORKLOG-20261205.md`](archive/worklog/WORKLOG-20261205.md) |
| 2026-12-04 | 17 | `261204.001-261204.017` | [`WORKLOG-20261204.md`](archive/worklog/WORKLOG-20261204.md) |
| 2026-12-03 | 16 | `261203.001-261203.016` | [`WORKLOG-20261203.md`](archive/worklog/WORKLOG-20261203.md) |
| 2026-12-02 | 20 | `261202.001-261202.020` | [`WORKLOG-20261202.md`](archive/worklog/WORKLOG-20261202.md) |
| 2026-12-01 | 11 | `261201.001-261201.010` | [`WORKLOG-20261201.md`](archive/worklog/WORKLOG-20261201.md) |
| 2026-11-30 | 27 | `261130.001-261130.040` | [`WORKLOG-20261130.md`](archive/worklog/WORKLOG-20261130.md) |
| 2026-11-29 | 41 | `261129.001-261129.040` | [`WORKLOG-20261129.md`](archive/worklog/WORKLOG-20261129.md) |
| 2026-11-28 | 23 | `261128.001-261128.023` | [`WORKLOG-20261128.md`](archive/worklog/WORKLOG-20261128.md) |
| 2026-11-27 | 27 | `261127.001-261127.027` | [`WORKLOG-20261127.md`](archive/worklog/WORKLOG-20261127.md) |
| 2026-11-26 | 10 | `261126.001-261126.010` | [`WORKLOG-20261126.md`](archive/worklog/WORKLOG-20261126.md) |
| 2026-11-25 | 16 | `261125.001-261125.016` | [`WORKLOG-20261125.md`](archive/worklog/WORKLOG-20261125.md) |
| 2026-11-24 | 17 | `261124.001-261124.017` | [`WORKLOG-20261124.md`](archive/worklog/WORKLOG-20261124.md) |
| 2026-11-23 | 27 | `261123.001-261123.027` | [`WORKLOG-20261123.md`](archive/worklog/WORKLOG-20261123.md) |
| 2026-11-22 | 40 | `261122.001-261122.040` | [`WORKLOG-20261122.md`](archive/worklog/WORKLOG-20261122.md) |
| 2026-11-21 | 22 | `261121.001-261121.022` | [`WORKLOG-20261121.md`](archive/worklog/WORKLOG-20261121.md) |
| 2026-11-20 | 7 | `261120.001-261120.007` | [`WORKLOG-20261120.md`](archive/worklog/WORKLOG-20261120.md) |
| 2026-11-19 | 8 | `261119.001-261119.008` | [`WORKLOG-20261119.md`](archive/worklog/WORKLOG-20261119.md) |
| 2026-11-18 | 12 | `261118.001-261118.012` | [`WORKLOG-20261118.md`](archive/worklog/WORKLOG-20261118.md) |
| 2026-11-17 | 9 | `261117.001-261117.009` | [`WORKLOG-20261117.md`](archive/worklog/WORKLOG-20261117.md) |
| 2026-11-16 | 8 | `261116.001-261116.008` | [`WORKLOG-20261116.md`](archive/worklog/WORKLOG-20261116.md) |
| 2026-11-15 | 9 | `261115.001-261115.010 (9; .003 absent)` | [`WORKLOG-20261115.md`](archive/worklog/WORKLOG-20261115.md) |
| 2026-11-14 | 10 | `261114.001-261114.010` | [`WORKLOG-20261114.md`](archive/worklog/WORKLOG-20261114.md) |
| 2026-11-13 | 16 | `261113.001-261113.016` | [`WORKLOG-20261113.md`](archive/worklog/WORKLOG-20261113.md) |
| 2026-11-12 | 10 | `261112.001-261112.010` | [`WORKLOG-20261112.md`](archive/worklog/WORKLOG-20261112.md) |
| 2026-11-11 | 37 | `261111.001-261111.037` | [`WORKLOG-20261111.md`](archive/worklog/WORKLOG-20261111.md) |
| 2026-11-10 | 14 | `261110.001-261110.014` | [`WORKLOG-20261110.md`](archive/worklog/WORKLOG-20261110.md) |
| 2026-11-09 | 12 | `261109.001-261109.012` | [`WORKLOG-20261109.md`](archive/worklog/WORKLOG-20261109.md) |
| 2026-11-08 | 17 | `261108.001-261108.017` | [`WORKLOG-20261108.md`](archive/worklog/WORKLOG-20261108.md) |
| 2026-11-07 | 14 | `261107.001-261107.014` | [`WORKLOG-20261107.md`](archive/worklog/WORKLOG-20261107.md) |
| 2026-11-06 | 22 | `261106.001-261106.022` | [`WORKLOG-20261106.md`](archive/worklog/WORKLOG-20261106.md) |
| 2026-11-05 | 20 | `261105.001-261105.020` | [`WORKLOG-20261105.md`](archive/worklog/WORKLOG-20261105.md) |
| 2026-11-04 | 8 | `261104.001-261104.008` | [`WORKLOG-20261104.md`](archive/worklog/WORKLOG-20261104.md) |
| 2026-11-03 | 15 | `261103.001-261103.015` | [`WORKLOG-20261103.md`](archive/worklog/WORKLOG-20261103.md) |
| 2026-11-02 | 22 | `261102.001-261102.020` | [`WORKLOG-20261102.md`](archive/worklog/WORKLOG-20261102.md) |
| 2026-11-01 | 20 | `261101.001-261101.021 (20; .006 absent)` | [`WORKLOG-20261101.md`](archive/worklog/WORKLOG-20261101.md) |
| 2026-10-31 | 16 | `261031.001-261031.016` | [`WORKLOG-20261031.md`](archive/worklog/WORKLOG-20261031.md) |
| 2026-10-30 | 9 | `261030.001-261030.009` | [`WORKLOG-20261030.md`](archive/worklog/WORKLOG-20261030.md) |
| 2026-10-29 | 8 | `261029.001-261029.008` | [`WORKLOG-20261029.md`](archive/worklog/WORKLOG-20261029.md) |
| 2026-10-28 | 14 | `261028.001-261028.014` | [`WORKLOG-20261028.md`](archive/worklog/WORKLOG-20261028.md) |
| 2026-10-27 | 11 | `261027.001-261027.011` | [`WORKLOG-20261027.md`](archive/worklog/WORKLOG-20261027.md) |
| 2026-10-26 | 8 | `261026.001-261026.008` | [`WORKLOG-20261026.md`](archive/worklog/WORKLOG-20261026.md) |
| 2026-10-25 | 17 | `261025.001-261025.017` | [`WORKLOG-20261025.md`](archive/worklog/WORKLOG-20261025.md) |
| 2026-10-24 | 12 | `261024.001-261024.012` | [`WORKLOG-20261024.md`](archive/worklog/WORKLOG-20261024.md) |
| 2026-10-23 | 6 | `261023.001-261023.006` | [`WORKLOG-20261023.md`](archive/worklog/WORKLOG-20261023.md) |
| 2026-10-22 | 12 | `261022.001-261022.012` | [`WORKLOG-20261022.md`](archive/worklog/WORKLOG-20261022.md) |
| 2026-10-21 | 16 | `261021.001-261021.016` | [`WORKLOG-20261021.md`](archive/worklog/WORKLOG-20261021.md) |
| 2026-10-20 | 15 | `261020.001-261020.015` | [`WORKLOG-20261020.md`](archive/worklog/WORKLOG-20261020.md) |
| 2026-10-19 | 15 | `261019.001-261019.015` | [`WORKLOG-20261019.md`](archive/worklog/WORKLOG-20261019.md) |
| 2026-10-18 | 10 | `261018.001-261018.010` | [`WORKLOG-20261018.md`](archive/worklog/WORKLOG-20261018.md) |
| 2026-10-17 | 8 | `261017.001-261017.008` | [`WORKLOG-20261017.md`](archive/worklog/WORKLOG-20261017.md) |
| 2026-10-16 | 12 | `261016.001-261016.012` | [`WORKLOG-20261016.md`](archive/worklog/WORKLOG-20261016.md) |
| 2026-10-15 | 6 | `261015.001-261015.006` | [`WORKLOG-20261015.md`](archive/worklog/WORKLOG-20261015.md) |
| 2026-10-14 | 8 | `261014.001-261014.008` | [`WORKLOG-20261014.md`](archive/worklog/WORKLOG-20261014.md) |
| 2026-10-13 | 7 | `261013.001-261013.007` | [`WORKLOG-20261013.md`](archive/worklog/WORKLOG-20261013.md) |
| 2026-10-12 | 7 | `261012.001-261012.007` | [`WORKLOG-20261012.md`](archive/worklog/WORKLOG-20261012.md) |
| 2026-10-11 | 18 | `261011.001-261011.018` | [`WORKLOG-20261011.md`](archive/worklog/WORKLOG-20261011.md) |
| 2026-10-10 | 4 | `261010.001-261010.004` | [`WORKLOG-20261010.md`](archive/worklog/WORKLOG-20261010.md) |
| 2026-10-09 | 3 | `261009.001-261009.003` | [`WORKLOG-20261009.md`](archive/worklog/WORKLOG-20261009.md) |
| 2026-10-08 | 10 | `261008.001-261008.010` | [`WORKLOG-20261008.md`](archive/worklog/WORKLOG-20261008.md) |
| 2026-10-07 | 9 | `261007.001-261007.009` | [`WORKLOG-20261007.md`](archive/worklog/WORKLOG-20261007.md) |
| 2026-10-06 | 7 | `261006.001-261006.007` | [`WORKLOG-20261006.md`](archive/worklog/WORKLOG-20261006.md) |
| 2026-10-05 | 16 | `261005.001-261005.016` | [`WORKLOG-20261005.md`](archive/worklog/WORKLOG-20261005.md) |
| 2026-10-04 | 8 | `261004.001-261004.008` | [`WORKLOG-20261004.md`](archive/worklog/WORKLOG-20261004.md) |
| 2026-10-03 | 2 | `261003.001-261003.002` | [`WORKLOG-20261003.md`](archive/worklog/WORKLOG-20261003.md) |
| 2026-10-02 | 8 | `261002.001-261002.008` | [`WORKLOG-20261002.md`](archive/worklog/WORKLOG-20261002.md) |
| 2026-10-01 | 1 | `261001.001-261001.001` | [`WORKLOG-20261001.md`](archive/worklog/WORKLOG-20261001.md) |
| 2026-09-30 | 3 | `260930.001-260930.003` | [`WORKLOG-20260930.md`](archive/worklog/WORKLOG-20260930.md) |
| 2026-09-29 | 5 | `260929.001-260929.005` | [`WORKLOG-20260929.md`](archive/worklog/WORKLOG-20260929.md) |
| 2026-09-28 | 6 | `260928.001-260928.006` | [`WORKLOG-20260928.md`](archive/worklog/WORKLOG-20260928.md) |
| 2026-09-27 | 6 | `260927.001-260927.006` | [`WORKLOG-20260927.md`](archive/worklog/WORKLOG-20260927.md) |
| 2026-09-26 | 4 | `260926.001-260926.004` | [`WORKLOG-20260926.md`](archive/worklog/WORKLOG-20260926.md) |
| 2026-09-25 | 9 | `260925.001-260925.009` | [`WORKLOG-20260925.md`](archive/worklog/WORKLOG-20260925.md) |
| 2026-09-24 | 1 | `260924.001-260924.001` | [`WORKLOG-20260924.md`](archive/worklog/WORKLOG-20260924.md) |
| 2026-09-22 | 3 | `260922.001-260922.003` | [`WORKLOG-20260922.md`](archive/worklog/WORKLOG-20260922.md) |
| 2026-09-21 | 12 | `260921.001-260921.012` | [`WORKLOG-20260921.md`](archive/worklog/WORKLOG-20260921.md) |
| 2026-09-20 | 2 | `260920.001-260920.002` | [`WORKLOG-20260920.md`](archive/worklog/WORKLOG-20260920.md) |
| 2026-09-19 | 3 | `260919.001-260919.003` | [`WORKLOG-20260919.md`](archive/worklog/WORKLOG-20260919.md) |
| 2026-09-18 | 7 | `260918.001-260918.007` | [`WORKLOG-20260918.md`](archive/worklog/WORKLOG-20260918.md) |
| 2026-09-17 | 2 | `260917.001-260917.002` | [`WORKLOG-20260917.md`](archive/worklog/WORKLOG-20260917.md) |
| 2026-09-16 | 2 | `260916.001-260916.002` | [`WORKLOG-20260916.md`](archive/worklog/WORKLOG-20260916.md) |
| 2026-09-15 | 7 | `260915.001-260915.007` | [`WORKLOG-20260915.md`](archive/worklog/WORKLOG-20260915.md) |
| 2026-09-14 | 2 | `260914.001-260914.002` | [`WORKLOG-20260914.md`](archive/worklog/WORKLOG-20260914.md) |
| 2026-09-13 | 7 | `260913.001-260913.007` | [`WORKLOG-20260913.md`](archive/worklog/WORKLOG-20260913.md) |
| 2026-09-12 | 17 | `260912.001-260912.017` | [`WORKLOG-20260912.md`](archive/worklog/WORKLOG-20260912.md) |
| 2026-09-11 | 11 | `260911.001-260911.011` | [`WORKLOG-20260911.md`](archive/worklog/WORKLOG-20260911.md) |
