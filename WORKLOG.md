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

## 261227.039 (r675) -- `upstream-rebase-261227`: ping-pong re-cut at `fa786e7e9`; upstream `--act-type bf16` unioned with the delivery BF16 switches, corner cases guarded

**Re-cut.**  Created `rebase-261227/set` from pristine `fa786e7e9` via `scripts/apply-all.sh` and resolved every block conflict in the source tree (never by hand-editing patches): block 0000 (flash_attn_cm1 cast/liveness, `graph_build_reserve`/`graph_reserve` split with delivery `packed_kq_mask`/`reserve_injection`/`lane`, qwen4exp compute-type), block 0003 (flash_attn cast + if), 0004/0007/0012/0013/0014/0018/0019 conflicts resolved by union keeping the delivery graph/priority; block 0012 `/tmp` union folds the BF16 fixes.  Carry branch `rebase-261227/carry` remains at the c757 union; `rebase-261227/up` stays at `fa786e7e9`.  Re-cut set tree `d3f65ddb27e0be2a851e00b125c5c83cb3a84339` (set tip `b1af49c60`); `release.json` re-cut (`v20-fa786e7e9-r675`, base `fa786e7e9`, base_tree `333dc63d1f9df1617629ee63e9ba4f5a3db38c69`, derived tip `7fdb4fafd`, tree `d3f65ddb27e0be2a851e00b125c5c83cb3a84339`); 21 default blocks (20 official + 0300), block structure unchanged; no release/tag/push/containers/main merge.

**BF16 union / cleanup (D602).**  `resolve_act_type()` now supports `-sm tensor` and `-sm relaxed-tensor` through the Meta all-child `supports_op` probe (upstream's tensor decline removed); delivery host-resident MoE (`-ncmoe`/`--host-experts`/`-lme`) and MoE arena (`MOE_EXPERT_CACHE_MIB`/`--moe-cache-mib`) stay supported via `llm_graph_f32_act()`'s F32 host-weight guard (only upstream dormant `moe_cache_size > 0` declines); two-lane (`-tlp`), KV window/streaming/attendance, multi-device `-sm layer` and MTP contexts carry the resolved type; clean WARN declines remain for unsupported arch, LoRA, eval callbacks, un-offloaded KV, CPU layers, non-LoRA host-memory matmuls and upstream `llama_moe_cache`.  Delivery F32-only BF16 paths are guarded off on BF16 operands: MMB BF16-dense/FP8/I8/NVFP4 reject BF16 src1/dst; BF16 producer/src1 cache require F32; qwen4exp fused `ggml_hc_mix`/`ggml_hc_combine` require F32 streams and fall back to upstream's BF16 unfused chain (fixing a qwen4exp `ggml_hc_mix` assert).  `ggml_cuda_mul_mat_via_type` additionally yields MMB's pool-stack caches (`ggml_cuda_mmb_yield_caches`) beside `bf16_src1_cache_clear()`, fixing the Qwen3.8-27B-Q8_0 BF16 prefill `pool free OUT OF ORDER` abort (`GGML_CUDA_MMB=0` isolation rc 0).  `GGML_CUDA_MMB_HC16` stays opt-in OFF; BF16 K/V, `GGML_PREC_BF16`, GDN/HC/lossy switches stay independently selected; the `-lv 4` `resolve_act_type:` line records the accepted type and stand-down.  BF16 remains opt-in default F32; numeric row `r675-act-type-bf16` records canonical candidate KLD **0.000783 / 98.696 %** (base PPL 5.9322) and `INVARIANTS.md` r675 / `GREEDY-PURITY.md` §137.

**Validation (gfx1201, tree `d3f65ddb27e0be2a851e00b125c5c83cb3a84339`).**  Whole-set `all` build rc 0; default coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; BF16 candidate canonical point **0.000783 / 98.696 %** PASS; `MUL_MAT` **4126/4126**, `MUL_MAT_ID` **1805/1805**, `test-logits-width-probe` P=4096 ub=512 q8_0 `width_purity=PASS` (flat + boundary maxdiff 0); BF16 on/off arms (Qwen3.5-4B, Qwen3.6-35B-A3B, Qwen4-35B-A3B IQ4_XS, Flash-Next GSQ-RCO IQ3_S, Qwen3.8-27B NVFP4) exit 0 with tensor/relaxed-tensor, `--moe-cache-mib`, `-ncmoe`, `--host-experts pool`, KV window/attendance, `-tlp` (with `-ot` disabling pipeline parallelism) and `--act-type`/`LLAMA_ARG_ACT_TYPE` precedence, plus delivery-switch off arms (`GGML_CUDA_GDN_CHUNKED_BF16=0`, `GGML_CUDA_MMB_BF16_DENSE=0`, `LLAMA_HC_MIX_BF16=0`, `GGML_CUDA_BF16_PRODUCER=0`, `GGML_CUDA_BF16_SRC1_CACHE=0`, `LLAMA_HC_BLK16=1`/`RES16=1`, `LLAMA_MOE_AMAX_SKIP=1`, `GGML_CUDA_FUSE_GATE_BETA_BF16=0`).  `scripts/validate-set.sh` PASS (strict 21/21 fresh tarball apply, tree match, rung 0 unexplained, closure 17 within ratchet 32, block syntax 73, hub churn OK, cache/offline; numeric register 68 rows); `check-rung-file-sets.py` OK (0 unexplained, 0 moved/new); `check-credit.sh` PASS (66 handles/258 rows/0 debt); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt); `check-gpu-faults.sh` clean.  Additional gates run on this tree: `gate-lora-fusion` PASS, `gate-two-lane-prefill` PASS 14/14, `gate-moe-residency-repro --quick` PASS (4 fresh runs one text, evictions=9185, draft acceptance=0.68836), `gate-fusion-alias-copy` PASS (anchor `3fab4da87774`, band envelope 96.063 %); **OPEN BLOCKERS for next session (not PASSed):** `gate-hc-base-copy` FAIL (default text anchor moved `a6aa7c878368` vs `e52f27fb3492`; census `dead=40/551.1 MiB` retained 619.2 MiB on dev0 / 649.6 MiB dev1 above the 512 MiB ceiling with `hc=0`, `mmb=2`, `bf16=1`; cache-off arm still 569.2/599.6 MiB — attribute against r674/HOP-2 before treating as pass or updating any anchor), and `gate-gdn-epi` FAIL only in its `merged` model arms because the default `/llm/models/Qwen4/35B-A3B/Q8_0` requires 35 063 MiB on a 32 GiB card (cudaMalloc OOM; f32/q4k mechanism/text arms PASS `22bfcf93c0ab` at ub 2/4/8/512).  `gate-hc-fusions`, `gate-kv-residency`, `gate-prefill-fairness`/`duty` not run before the checkpoint; `gate-fast-topk-penalties` belongs to the pending `fd36a77cf` carry.  Evidence recorded on tree `d3f65ddb2` for coherence, gate-prefill-logits, gate-prefill-logits-bf16-candidate, flash-attn-op-matrix, mul-mat-op-matrix, width-probe, cross-arch-coherence, validate-set, check-gen-docs, check-shlib-symbols, check-offline-tests, check-credit, gate-lora-fusion, gate-two-lane-prefill, gate-moe-residency-repro, check-gpu-faults, bf16-activation-arms.

## 261227.038 (r674) -- `upstream-rebase-261227`: D602 approved for ping-pong re-cut at `fa786e7e9`; `c757` union carried; fresh-session prompt recorded

**Decision / state.**  Maintainer approved the ping-pong re-cut at `fa786e7e9` (D602, 2026-12-27) and directed
unioning upstream's opt-in BF16 activation capability (`--act-type bf16` / `LLAMA_ARG_ACT_TYPE`) with the
delivery's BF16-activation environment variables/switches, using the integration to clean up how those
activation knobs are selected/activated and covering corner cases (tensor split, host-resident MoE cache,
two-lane prefill, streaming KV, host weights, delivery BF16 producer/cache/dense/legacy arms); delivery
mechanisms/defaults stay priority, `--act-type bf16` remains opt-in, no delivery BF16 path/numeric default
narrowed.  No release/tag/push/main merge/block-structure change approved by that row.

**Carried to the conflict point.**  `rebase-261227/carry` fast-forwarded to the resolved `c75707e2f` union
(`a2c4435cc`, tree `6fae22ba2cf7e8810c18826d17acb8cdbae8cd9a`; `preserve.py --before 3c13a6e30 8d2304970 --after
c75707e2f a2c4435cc` PASS LOST 0; FA 7742, files 1233, options 25, defines 244, env 722).  `rebase-261227/up`
at `fa786e7e9`; tree clean; the 7 structural conflict files are recorded in `LEDGER.md` and `DECISIONS.md`.
Not yet built/validated at `a2c4435cc` (will be built as part of the `fa786e7e9` union).

**Fresh-session prompt.**  Added `wip/upstream-rebase-261227/NEXT-SESSION-PROMPT.md` (self-contained handover:
state, approved D602 direction, conflict files, BF16 activation env-knob inventory, ping-pong commands,
validation ladder, no-change fences) and updated `HANDOFF.md`/`LEDGER.md`/`DECISIONS.md`/`wip/CAMPAIGNS.md`.
No files under `patches/`, `scripts/`, `release.json`, `main`, the fork branch or containers changed.

## 261227.037 (r674) -- upstream re-base `upstream-rebase-261227`: HOP-3 stopped at structural `fa786e7e9` (`--act-type bf16`); D602 open

**HOP-3 stop (2026-12-27).**  `c75707e2f` (CUDA skinny mul_mat, NVIDIA-only) was carried and resolved by union
(`mm.cu`: add `mm-small-m.cuh` include, place upstream's `GGML_CUDA_CC_IS_NVIDIA(cc)` gemv16/small-M dispatch
block after the delivery MMB block before `use_mmq_few`, keeping every delivery band/include; tree
`6fae22ba2cf7e8810c18826d17acb8cdbae8cd9a`), preserved on branch `rebase-261227/hop3-c757` (unvalidated).  The
next commit `fa786e7e9` `--act-type bf16` (24 files, 20 shared) produced **7 structural conflicts**:
`src/llama-context.cpp` (upstream `graph_build_reserve` split vs delivery extended `graph_reserve` +
node-budget/two-lane reset), `src/llama-context.h` + `src/llama-cparams.h` (additive act_type fields),
`src/models/delta-net-base.cpp` (BF16 window cast/concat vs delivery conv-window path), `src/models/qwen35.cpp`
+ `qwen35moe.cpp` (logits-F32 MTP head block), `src/models/qwen4exp.cpp` (upstream BF16 compute-type plumbing
vs delivery fused HC mixer/residual, `build_layer_ffn(..., cur_full, reduce_scatter)` signature and
`build_qsa_sel*` region; D403 delivery graph is default).  `mm.cu` had auto-merged.  Cherry-pick aborted before
staging; carry reset to verified HOP-2 tip `8d2304970` (tree `f43133ac90da80325f5c61878d6f574788cea75a`), clean;
`rebase-261227/up` at `fa786e7e9`.  **D602 is OPEN** (`DECISIONS.md`): no delivery code dropped, no patch file or
`release.json` changed; maintainer approval requested before the ping-pong re-cut at `fa786e7e9` (delivery
mechanism/priority kept, upstream opt-in BF16 capability unioned around it).

## 261227.036 (r674) -- upstream re-base `upstream-rebase-261227`: HOP-2 carried (`e7f360d90..3c13a6e30`)

**HOP-2 (DONE 2026-12-27).** 14 commits carried, all auto-merged, carry tip `8d2304970`, tree
`f43133ac90da80325f5c61878d6f574788cea75a`.  Key shared-file semantic unions preserved: `3bc92c891`
`--moe-cache-fit` 8-retry loop in `common/common.cpp` with the delivery upstream-cache-dormant hunk (D402);
`358311e5f` granite `f_embedding_scale != 1.0f` in `src/llama-graph.cpp`; `3c13a6e30` strided-batched dim-3
`cublasGemmStridedBatchedEx` hunk in `ggml-cuda/mm.cu` without touching delivery MMQ/MMB/quantize routes;
new `gemm.cpp` BF16 dim-3 test case.  `preserve.py` PASS (LOST 0; FA 7742 unchanged); T-3 delivery line
multisets OK on all 37 shared files.  Whole-set `all` build rc 0; coherence Qwen3.5-4B Q8_0 111 chars
`sha=7e6229b260f6` == HOP-1; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
`test-backend-ops -o FLASH_ATTN_EXT` **8095/8095** x3; `-b ROCm0 -o MUL_MAT` **4053/4053**;
`test-logits-width-probe` P=4096/512 q8_0 `width_purity=PASS`; `gate-moe-cache-cli.sh` arms A-E PASS 42/42
(F pre-fix control SKIP: no pre-r507 binary, E3 non-vacuity PASS); GPU faults clean.  Cross-arch: fingon
(gfx1100) and halo (gfx1151) fetched bundle, whole-set builds rc 0, coherence 9B `0fcee4c7c9cb` and 4B
`7e6229b260f6` PASS.  Evidence recorded on tree `f43133ac90da80325f5c61878d6f574788cea75a` (`coherence`,
`gate-prefill-logits`, `flash-attn-op-matrix`, `mul-mat-op-matrix`, `width-probe`, `gate-moe-cache-cli`,
`cross-arch-coherence`).  Next: HOP-3 (`3c13a6e30..fd36a77cf`, 4 commits, `--act-type bf16` likely structural).

## 261227.035 (r674) -- upstream re-base campaign `upstream-rebase-261227` opened; HOP-1 carried (`9c6a37dab..e7f360d90`)

**Campaign.** Opened `wip/upstream-rebase-261227/` and delivery branch `rebase-261227` (off `main`) to re-base the
r674 delivery set onto the 2026-12-27 upstream snapshot `96585a55b` (39 commits, 118 files, +6 887 / −1 298;
37 shared files, 11 wholesale conflicts).  `master` in `~/llama.cpp` fast-forwarded `9c6a37dab..96585a55b`;
`rebase-261227/up` = `96585a55b`, `rebase-261227/carry` starts at `6a7539b8c`; `rdna-boosts` untouched.  Hop plan:
HOP-1 `9c6a37dab..e7f360d90` (15), HOP-2 `e7f360d90..3c13a6e30` (14), HOP-3 `3c13a6e30..fd36a77cf` (4, includes
`fa786e7e9` `--act-type bf16` across 20 shared files), HOP-4 `fd36a77cf..96585a55b` (6).  Named risks: BF16
activations, sampling top-k-from-logits, CUDA strided-batched/skinny mul_mat, nvcc unroll workaround, upstream
`--moe-cache-fit` fix vs delivery MoE cache (D402).  Nothing in `patches/` yet; no re-cut/release.

**HOP-1 (DONE 2026-12-27).** 15 commits carried, carry tip `32f169297`, tree `845307a01204c2a140b8268772b48f7187ae481e`.
One conflict, `db5c03862` `flash_attn_cm1.comp`: unioned upstream's `float(Pf[vec_idx])` cast with the delivery
`col_live[col] = 1` liveness block; no delivery line lost.  `preserve.py` PASS (LOST 0; FA 7742 unchanged);
T-3 shared-file line multisets OK.  Whole-set `all` build rc 0; coherence Qwen3.5-4B Q8_0 111 chars
`sha=7e6229b260f6` (1 GPU and 3-GPU `-sm tensor`, `-c 4096 -n 24`, no `-lv`) == r674 release; canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, GPU faults clean);
`test-backend-ops -o FLASH_ATTN_EXT` **8062/8062** x3 ROCm backends; `check-gpu-faults.sh` clean.  Evidence
recorded on tree `845307a01204c2a140b8268772b48f7187ae481e` (`coherence`, `gate-prefill-logits`,
`flash-attn-op-matrix`).  Next: HOP-2.

## 261227.034 (r674) -- release actions: release v20-9c6a37dab-r674 tagged/pushed, fork rdna-boosts refreshed, cross-arch applied/built/coherence green; container publish owed

**Release actions.**  Integration commit `66db9d364d08fc5006a0f4f8650b8b6672ffce84` on `main` tagged annotated
**`v20-9c6a37dab-r674`** (tag object `17b7af8ce48e74e3a16c0248e4006597eaceead8`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r674` -> `66db9d36` / `17b7af8c`).
`scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree
`3a418d240bc807831cc34eeebfbc3a6ee7e140e4` match, applied tip `6a7539b8c` == `release.json.tip`;
force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `76b7e08ef -> 6a7539b8c`);
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms
`6a7539b8c2e4f0ec6b6baa3efd84e0bd7c317f22`.  `~/llama.cpp` left on branch `rdna-boosts` at `6a7539b8c` with
`build-rocm` built at the same tree.  Remote gfx1100 (`fingon`) and gfx1151 (`halo`) pulled `origin/main`
`66db9d36`, applied the same tree via strict 21/21 apply (tip `6a7539b8c`), whole-set builds rc 0, and
coherence matched (gfx1100 9B `116 chars sha=0fcee4c7c9cb`; gfx1151 4B `111 chars sha=7e6229b260f6`, 9B
`116 chars sha=0fcee4c7c9cb`).  Gate 92 `scripts/gate-glimmer-norms.sh` also **PASS** on gfx1100 (`fingon`;
103 chains, KLD 0.000000 / 100.000 % at ub1+ub8, width probe identical hashes, GPU journal clean; neutral
section skipped there because the default 4B file is absent).  Gate evidence recorded for tree
`3a418d24` (`validate-set`, `gate-glimmer-norms`, `gate-prefill-logits`, `gate-lora-fusion`,
`gate-fusion-alias-copy`, `gate-norm-rows-alias`, `gate-gemma4-decode-fusions`, `check-gen-docs`,
`check-credit`, `check-shlib-symbols`, `check-offline-tests`, `coherence`).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r674` (present
`full-rocm-10.2`, `full-rocm-10.2-9c6a37dab`, `rocm-10.2`, `latest` at old digest `e4efcc74ae9a`; missing
`full-rocm-10.2-v20-9c6a37dab-r674`, `rocm-10.2-v20-9c6a37dab-r674` and module coverage of the release-tagged
full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.
Re-run `--verify-only` after the worker reports.

## 261227.033 (r674, contributor PR #674, co-author @briansp2020) -- Muse Glimmer sandwich norms fused into one launch (`0011`); release `v20-9c6a37dab-r674` prepared

**Submission.**  GitHub PR #674 (`@briansp2020`, co-author via the block's existing `Co-authored-by: bsp2020`)
packages `wip/glimmer-sandwich-norms-r665`: a three-file, +206-line patch adding
`rms_norm_post_pre_f32` / `ggml_cuda_rms_norm_post_pre_try_fuse` (`norm.cu`/`norm.cuh`) and a four-line hook in the
`RMS_NORM MUL ADD` arm of `ggml-cuda-try-fuse.cu`, so a Muse Glimmer layer's post-attention/post-FFN norm +
residual and the next input norm with its Q8_1 rows run as one launch instead of two (`rms_norm_fused_add` +
rms_norm_q8_1).  Knobs: `GGML_CUDA_FUSE_NORM_PP` (unset = RDNA3_0/RDNA4, `0` off, `1` every arch) and
`GGML_CUDA_FUSE_NORM_PP_CENSUS=1`.  The patch applied cleanly to the r673 tree.

**Assessment of the PR's claims.**  The claims were accurate and needed no code correction.  Independent checks on
Glimmer 1.5 30B UD-Q4_K_XL: `llama-bench -p 0 -n 128 -fa 1 -r 5` interleaved default vs `GGML_CUDA_FUSE_NORM_PP=0`
on 1x R9700 **36.85 / 36.87 vs 36.01 / 36.00 t/s (+2.35 %)** (PR +2 %); gfx1100 (fingon) **49.08 vs 48.37
(+1.47 %)**; census **103 unique `NORM_PP FUSE` chains** (2*52-1) with single-row and multi-row lines, kill switch
silent; text identical (`144 chars sha=b5c2b418ada4`); Qwen3.5-4B control takes no chain (`147 chars
sha=b065f37593b3`); `gate-prefill-logits.sh --record --ab "GGML_CUDA_FUSE_NORM_PP=0"` **0.000000 / 100.000 %** at
both `--ub 1` and `--ub 8` on gfx1201 (logits sha256 equals the PR's `af45164f2c5bc918...`) and **0.000000 /
100.000 %** at ub8 on gfx1100; width probe P=4096 ub=512 KV=q8_0 `width_purity=PASS` with identical W=1..8 arm
hashes; `test-backend-ops -o RMS_NORM` 121/121 and `-o MUL_MAT` 3796/3796.  On gfx1151, forced `=1` read
**-0.000002 / 100.000 %** at ub8 (not bit-identical) and rows>1 refuse because the verify-band Q8_1 match is
RDNA3_0/RDNA4-gated -- so the PR's default (RDNA3_5 OFF) is kept and documented.

**What landed / placement.**  Block `0011` only (`ggml-cuda-try-fuse.cu`, `norm.cu`, `norm.cuh`): folded the PR
patch as-is into the block commit and added the r674 note to its message; no block added/renumbered/retired; new
kill-switch `GGML_CUDA_FUSE_NORM_PP` and diagnostic `GGML_CUDA_FUSE_NORM_PP_CENSUS`; no CLI option, `#define` or
`TODO.md` item.  Added gate 92 `scripts/gate-glimmer-norms.sh`; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §72;
`GREEDY-PURITY.md` §136; `INVARIANTS.md` r674; `scripts/numeric-defaults.tsv` row `r674-glimmer-sandwich-norms`
(`exact`); `patches/README.md` r674; `MANIFESTS.md` gate 92 row; `scripts/README.md` entry; `CONTRIBUTORS.md`
PR #674 (co-author); `benchmarks/2026-12-27-pr674-glimmer-sandwich-norms.md` + `benchmarks/README.md`; PR branch
merged into `main` for the formal merged-PR acknowledgement and its submission moved to
`archive/work/pr-674-glimmer-sandwich-norms-r665/` with `RESOLUTION.md` (no stub).  Patches `0011`..`0300` and
`rdna-boosts-all.patch` regenerated; `release.json` derived with `scripts/make-release.sh --release
v20-9c6a37dab-r674` (tree `3a418d240bc807831cc34eeebfbc3a6ee7e140e4`, derived tip `6a7539b8c`).

**Validation (tree `3a418d240bc807831cc34eeebfbc3a6ee7e140e4`, derived tip `6a7539b8c`, release
`v20-9c6a37dab-r674`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match,
whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit
66 handles / 258 rows / 0 debt, numeric register 67 rows); gate 92 `scripts/gate-glimmer-norms.sh` **PASS** (103
fused chains, kill switch silent, text `144 chars sha=b5c2b418ada4`, neutral `147 chars sha=b065f37593b3`, KLD
**0.000000 / 100.000 %** at ub1 and ub8, width probe PASS identical hashes, GPU journal clean); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU
and 3-GPU `-sm tensor`); Glimmer + DFlash2 `n_max 7` greedy text `305 chars sha=82db501c54ab` default ==
`GGML_CUDA_FUSE_NORM_PP=0`; `gate-lora-fusion.sh`, `gate-fusion-alias-copy.sh`, `gate-norm-rows-alias.sh`,
`gate-gemma4-decode-fusions.sh` all **PASS**; `test-backend-ops -o RMS_NORM` 121/121 and `-o MUL_MAT` 3796/3796;
`test-kv-cache` rc 0; `check-gen-docs.sh` OK; `check-credit.sh` OK; `check-shlib-symbols.sh` 16/16;
`check-offline-tests.sh` PASS (4 environment-exempt); Windows portability / system headers / macro brace-init
clean; gfx1100 (`fingon`) KLD **0.000000 / 100.000 %** at ub8 and tg128 +1.47 %; gfx1151 (`halo`) forced `=1`
-0.000002 / 100.000 % at ub8 (stays default OFF) and default text identical; GPU journal clean.

## 261227.032 (r673) -- release actions: release v20-9c6a37dab-r673 tagged/pushed, fork rdna-boosts refreshed, issue #676 answered and closed; container publish owed

**Release actions.**  Integration commit `7da367343db302e69872368ef2f5b865dc5db78b` on `main` tagged annotated **`v20-9c6a37dab-r673`** (tag object `76f85e3daf9b75088031f3d0edffe8c77a958148`) and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r673` -> `7da36734` / `76f85e3d`).  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `5e23236c5f48c2dc2c1b08c9987598727f23d4ec` match, applied tip `76b7e08ef` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `c401ca0d3 -> 76b7e08ef`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms `76b7e08ef586e73a977e3c29a1f58d434ae143f2`.  `~/llama.cpp` left on branch `rdna-boosts` at `76b7e08ef` with `build-rocm` built at the same tree (tree `5e23236c5f48c2dc2c1b08c9987598727f23d4ec`); remote gfx1100 (`fingon`) and gfx1151 (`halo`) applied the same tree via strict 21/21 apply, whole-set builds rc 0, and coherence matched (gfx1100 9B `116 chars sha=0fcee4c7c9cb`; gfx1151 4B `111 chars sha=7e6229b260f6`, 9B `116 chars sha=0fcee4c7c9cb`).

**Issue #676 reply and close.**  Replied with the root cause (n_ff < n_embd, old ne0>ne1 matched gate/up, r664 name matched down and merged gate+up), the cache-off per-table split fix in block `0019`, honest reproduction notes (split counts reproduced; ~17 % gfx1101 magnitude not reproduced on gfx1100/gfx1201), and the low-memory delivery recommendation (keep `-ncmoe 8 --host-experts pinned`, drop `--moe-cache-mib 1536` so the delivery auto arena resolves ~1854 MiB, add `--spec-draft-mtp-vocab auto`; measured 180.82 vs ClassLRU 173.74 tok/s sustained decode on the emulated 16 GiB exact-model shape): https://github.com/stew675/llama-cpp-rdna-boosts/issues/676#issuecomment-8136204945 (reply posted without em dashes); issue CLOSED.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r673` (present `full-rocm-10.2`, `full-rocm-10.2-9c6a37dab`, `rocm-10.2` and `latest` at old sha `6a440c68b846`; missing `full-rocm-10.2-v20-9c6a37dab-r673`, `rocm-10.2-v20-9c6a37dab-r673` and module coverage of the release-tagged full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run `--verify-only` after the worker reports.

## 261227.031 (r673, GitHub issue #676, register @zbldr) -- cached-off pinned host-weight split restores per-table splits; delivery arena auto + `--spec-draft-mtp-vocab auto` beats upstream ClassLRU on the 16 GiB shape (`0019`); release `v20-9c6a37dab-r673` prepared

**Issue and what reproduced.**  GitHub issue #676 (`@zbldr`, gfx1101 RX 7800 XT 16 GiB, ROCm 10.2, `-ncmoe 8 --host-experts pinned`, 192k q4_0 KV, draft-mtp n_max 3) reported a 15-22 % regression after r664 and bisected it to the three `ggml-backend.cpp` hunks; the reported build carries a 6-line `common/arg.cpp` toggle that routes `--moe-cache-mib` to upstream `llama_moe_cache` (ClassLRU) when `MOE_EXPERT_CACHE_MIB=0`, so that arm runs upstream's cache, not the delivery arena.  Their split-log proof reproduced exactly on the exact Swift model: pre-r664 16 down-table splits / 35 graph splits vs r664 8 / 27.  `Qwen4-35B-A3B` (Swift) has `n_ff = 512 < n_embd = 2048` (not >= as the reporter thought), with per-expert tables down 110 MiB and gate/up 66 MiB each: the old `ne[0] > ne[1]` test matched gate/up and missed down, and the r664 `ffn_down`-name rule matched down alone while merging gate+up into one larger split set.  The reporter's ~17 % gfx1101 delta did not reproduce on gfx1100 (16 GiB emulated, exact model) or gfx1201 (all split arms within ~1 %), but the split-count mechanism did; the magnitude remains their hardware measurement.

**Fix and placement.**  Block `0019` only (`ggml/src/ggml-backend.cpp`): when the delivery expert-cache device band is 0 (cache disabled/streamed, `MOE_EXPERT_CACHE_MIB=0`) the split pass closes a split after every routed host-weight op (gate, up and down), restoring per-table splits; with the delivery cache active it keeps the r664 name-based down split (measured slightly better there); pool-backed masters still skip the split; `GGML_SCHED_SPLIT_AFTER_DOWN=0` disables all of it.  No block added/renumbered/retired; no new env var, option, `#define`, CLI option or numeric register row.  Block `0019`'s commit message carries the r673 note; `patches/` and `rdna-boosts-all.patch` regenerated; `release.json` derived with `scripts/make-release.sh --release v20-9c6a37dab-r673` (tree `5e23236c5f48c2dc2c1b08c9987598727f23d4ec`, derived tip `76b7e08ef`).

**Low-memory recommendation and evidence.**  Upstream ClassLRU is not mixed into or supported by the delivery.  On the exact Swift model, gfx1100 with 16 GiB emulated (`utilities/ballast/gpu-ballast --leave-free 15.95`) and the reporter's flags, 5 x 256-token sustained decode after warm-up: upstream ClassLRU (`-ncmoe 8 --host-experts pinned --moe-cache-mib 1536`) 173.74 t/s; delivery explicit 1536 173.28 t/s; delivery auto arena (drop `--moe-cache-mib`, resolves 1853.8 MiB plain no-slab fallback) 175.04 t/s; auto + `--spec-draft-mtp-vocab auto` **180.82 t/s (+4.1 %)**.  Delivery prefill is 3-4 % above ClassLRU (cold 3977-token pp 1678 vs 1618-1631, hit-571 pp 1057-1078 vs 1027-1041).  The recommendation is `-ncmoe 8 --host-experts pinned` without `--moe-cache-mib 1536`, plus `--spec-draft-mtp-vocab auto`.  Also confirmed delivery `-ncmoe 40 -lme auto` remains slower on sustained decode (152.9 t/s) on this shape, so `-ncmoe 8` with the auto arena stays the better low-VRAM configuration.

**Validation (tree `5e23236c5f48c2dc2c1b08c9987598727f23d4ec`, derived tip `76b7e08ef`, release `v20-9c6a37dab-r673`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 257 rows / 0 debt, numeric register 66 rows); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** PASS (Qwen3.8-27B Q8_0, journal clean); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU `-sm tensor`); exact Swift cache-off default == `GGML_SCHED_SPLIT_AFTER_DOWN=0` `79 chars sha=8dbb49155be7`; NemoChonk UD-Q8_K_XL 8K `117 chars sha=77e8cc853f26` default == switch off; `check-gen-docs.sh`, `check-credit.sh`, `check-shlib-symbols.sh` 16/16; whole-set `all` build rc 0 at the release tree on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`, 9B `116 chars sha=0fcee4c7c9cb`), strict 21/21 apply and tree match on both; `check-offline-tests.sh` PASS (4 environment-exempt).  Records: `patches/README.md` 261227.031; `INVARIANTS.md` r673; `benchmarks/2026-12-27-issue676-pinned-split-lowmem.md` and `benchmarks/README.md`; `CONTRIBUTORS.md` issue #676; `DIAGNOSTIC.md` §70; `scripts/numeric-defaults.tsv` `r656-nemochonk-split-after-down`.

## 261227.030 (r672, contributor PR #673, register @briansp2020) -- RDNA4 dense NVFP4 on the MMB BF16 dense tile default ON (`GGML_CUDA_MMB_NVFP4=0` restores MMQ) (`0006`); release `v20-9c6a37dab-r672` prepared

**Submission.**  GitHub PR #673 (`@briansp2020`, `register`) packages `wip/mmb-nvfp4-dense-rdna4-r665`: a one-file
patch (`ggml/src/ggml-cuda/mmb.cu`, +12/-2) adding NVFP4 to RDNA4's two MMB weight-type masks (`mmb_wtype_mask`,
`mmb_dense_tmask`) behind a default-on `GGML_CUDA_MMB_NVFP4=0` kill switch, so dense NVFP4 prefill runs on the MMB
BF16 dense tile on RDNA4.  It applied cleanly to the r671 tree.

**Assessment of the PR's claims.**  The claims were accurate.  The helper gates per device on RDNA4; the routed MMB
path stays RDNA3-only (`ggml_cuda_mmb_routed_weight_ok` / `ggml_cuda_mmb_supported_mmid`), so NVFP4 `MUL_MAT_ID`
experts stay on MMQ; other architectures' masks are unchanged.  Reproduced independently on a different NVFP4 file
(`Qwen3.8-27B-NVFP4-Q8_0`; the PR used `Qwen3.8-27B-NVFP4-QAD`) on 1x R9700, `HIP_VISIBLE_DEVICES=0`,
`ROCBLAS_USE_HIPBLASLT=0`, `llama-bench -fa on -r 3`, two interleaved rounds: pp512/pp2048 **+3.7/+3.5 %** at ub 512
and **+4.2/+9.6 %** at ub 2048 (tg64 flat), in line with the PR's QAD table (+4.1..+10.5 %).  `GGML_CUDA_MMB_LOG=1`
shows `MMB_DENSE ... type=nvfp4` launches on the default and none under `=0`.  `test-backend-ops -o MUL_MAT`
**3796/3796** (an initial full run hit one pre-existing f8_e4m3 `offset_a=1` tolerance case at 3795/3796; isolated
f8_e4m3 265/265 and the full rerun 3796/3796 passed).  The PR's KLD point (r662 QAD switch on/off) was
**0.000440 / 99.299 %**; the current-tree independent point on `Qwen3.8-27B-NVFP4-Q8_0`
(`gate-prefill-logits.sh --record --ab "GGML_CUDA_MMB_NVFP4=0" --ctx 2048 --chunks 6 --pin ROCBLAS_USE_HIPBLASLT=0`)
reads base PPL 5.4749, candidate PPL 5.4758, mean KLD **0.000960** / same-top-p **98.990 %** PASS (inside the
0.005 / 98.0 % limits).  Canonical Q8_0 gate **0.000000 / 100.000 %** (the change only touches NVFP4); greedy anchor
default == switch off (`110 chars sha=da2e2d192e21`).

**Policy decision.**  This is a BF16/WMMA approximate numeric arm (BF16 activations vs MMQ's q8_1) and is default ON
on RDNA4 while the generic dense NVFP4 path remains opt-in on RDNA3/RDNA3_5.  `AGENTS.md` requires a recorded
exception for that cross-arch default; the maintainer approved promotion and default ON as the recorded numeric
exception on 2026-12-27.  Register row `r672-rdna4-dense-nvfp4` (class `exception`), `GREEDY-PURITY.md` §135,
`INVARIANTS.md` r672, `DIAGNOSTIC.md` §10.3.

**What landed / placement.**  Block `0006` only (`ggml/src/ggml-cuda/mmb.cu`): `mmb_nvfp4_rdna4()` helper, NVFP4
added to `RDNA4_SET` in `mmb_wtype_mask()` and to the RDNA4 `mmb_dense_tmask()` return, stale RDNA4 exclusion comments
corrected.  No block added, renumbered or retired; new kill-switch env var `GGML_CUDA_MMB_NVFP4` (default ON, RDNA4
only); no CLI option, `#define` or `TODO.md` item.  PR #673 was merged into `main` for the formal merged-PR
acknowledgement, then folded into block `0006` (its commit message carries the r672 note); blocks `0007`-`0300`
replayed strictly; patches `0006`..`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived with
`scripts/make-release.sh --release v20-9c6a37dab-r672` (tree `61062a64c3131656829d3a5fe4930b1f434de42d`, derived tip
`c401ca0d3`).  Submission archived at `archive/work/pr-673-mmb-nvfp4-dense-rdna4-r665/` with `RESOLUTION.md`.
Records: `CONTRIBUTORS.md` PR #673; `patches/README.md` 261227.030; `INVARIANTS.md` r672; `GREEDY-PURITY.md` §135;
`benchmarks/2026-12-27-pr673-mmb-nvfp4-dense-rdna4.md` and `benchmarks/README.md`; `DIAGNOSTIC.md` §10.3;
`ENVIRONMENT.md` §10.2; `scripts/numeric-defaults.tsv` row `r672-rdna4-dense-nvfp4` (66 rows).

**Validation (tree `61062a64c3131656829d3a5fe4930b1f434de42d`, derived tip `c401ca0d3`).**
`scripts/validate-set.sh` **PASS** (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within
ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 256 rows / 0 debt,
numeric register 66 rows); whole-set `all` build rc 0 at the release tree on gfx1201, gfx1100 (`fingon`) and gfx1151
(`halo`), strict 21/21 apply and tree match on both remote boxes; `test-backend-ops -o MUL_MAT` **3796/3796**;
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0) and NVFP4 point **0.000960 /
98.990 %** PASS; `gate-park-idle-slots.sh` PASS (3-GPU tensor, park == lazyoff, post-concurrency compaction traced),
`gate-ckpt-reuse.sh` PASS (3 restored kept, 5 vs 8 created, A1-A4 identical), `gate-state-pipe.sh` PASS (7 arms,
5/5 cycles identical, banded); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU `-sm
tensor`), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `test-kv-cache` rc 0 on
all three; `check-gen-docs.sh` OK, `check-credit.sh` OK, `check-shlib-symbols.sh` 16/16, `check-offline-tests.sh`
PASS (4 environment-exempt), Windows path/portability lints clean, `build-containers.sh --check-module --force`
covers all 11 image arches, `gate-optional-build.sh` SKIP (0 artifacts); `check-gpu-faults.sh` clean.

## 261227.029 (r671) -- release actions: release v20-9c6a37dab-r671 tagged/pushed, fork rdna-boosts refreshed, gate evidence recorded

**Release state.**  Integration commit `bc10bfc1b847278e59c524237cc5b8b0264e5115` on `main` tagged annotated
**`v20-9c6a37dab-r671`** (tag object `ad33b7cf3180879a240dc4b637030c2accd5b938`) and pushed to `origin main` +
tag (`git ls-remote origin` confirms both); the personal fork's `rdna-boosts` branch is at `74c351302` (tree
`8b4ac82239faef45f4552023ac3dd6e746aa4314` == `release.json.tree`).  `scripts/gate-evidence.sh show --tree
8b4ac82239faef45f4552023ac3dd6e746aa4314` records PASS for `validate-set`, `gate-prefill-logits` (canonical
0.000000 / 100.000 %), `gate-nemochonk-decode` (gate 91, 33 checks), `coherence`, `cross-arch-coherence` (gfx1100
`fingon` + gfx1151 `halo` builds, `test-kv-cache`, 9B/4B hashes), `gate-park-idle-slots`, `gate-ckpt-reuse`,
`gate-state-pipe`, `check-gen-docs`, `check-shlib-symbols` 16/16, `check-offline-tests`, `gate-optional-build`
(SKIP), and `build-containers-check-module` (11 image arches).  Image publish/resolve was not re-verified in this
record.

## 261227.028 (r671, contributor PR #672, register @briansp2020) -- F16 KV decode/verify-width sparse attention uses the sparse tile kernel (`0012`); release `v20-9c6a37dab-r671` prepared

**Submission.**  GitHub PR #672 (`@briansp2020`, `register`) is a 5-line change in `src/llama-graph.cpp` adding the
F16 K/V check in the r657 dense-fallback branch (`attn_n_kv_max = n_top` when `n_tokens / k->ne[3] <= 8`).  The
PR's branch was `wip/nemochonk-f16-sparse-decode-r665` and its table was measured against r665, before r667
promoted decode-width sparse attention through `kv_rows` + compact mask; on r670 the patched `else` is only reached
with `LLAMA_NEMOCHONK_DECODE_SPARSE=0`.  The report nonetheless identified a real kernel-choice gap: the sparse tile
kernel over the dense top-k mask is F16-only, so a plain A/B on the current tree was run before deciding.

**Assessment / A/B on r670 default.**  NemoChonk Nano UD-Q4_K_XL, 2x R9700 `-sm tensor -c 262144 -np 4 -kvu -ub 1024`,
F16 KV, MTP-3, greedy, `ROCBLAS_USE_HIPBLASLT=0`, fresh server per arm, `prompt-{32768,131072,261000}.txt`:
MTP-3 ms/step **23.23 -> 22.35** (32K), **27.90 -> 25.20** (131K), **32.12 -> 27.62** (261K), accepted t/s
84.58->91.02 / 99.43->110.50 / 85.90->100.99; plain decode **14.08 -> 13.17** (32K), **14.59 -> 14.23** (131K)
ms/token.  Draft acceptance was near-identical at 131K/261K (mean len 2.78 vs 2.79, 2.77 vs 2.80).  The PR's idea
therefore won; it was adapted to the current graph structure rather than landed in the dead fallback branch.

**What landed / placement.**  Block `0012` only (`src/llama-graph.cpp`): F16 K/V at `n_tokens / k->ne[3] <= 8` goes
through the dense top-k mask branch with `attn_n_kv_max = n_top`, selecting the F16-only sparse tile kernel;
non-F16 KV types keep the r667 `kv_rows` + compact-mask path.  `LLAMA_NEMOCHONK_DECODE_SPARSE=0` still restores the
dense fallback for **every** KV type (gated on the shared decode-sparse enable).  No block added, renumbered or
retired; no new env var/option/`#define`/`TODO` item.  PR #672 was merged into `main` for the formal merged-PR
acknowledgement, then folded into block `0012`; submission moved to
`archive/work/pr-672-nemochonk-f16-sparse-decode-r665/` with `RESOLUTION.md`; block `0012`'s commit message carries
the r671 note; patches `0012`..`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived with
`scripts/make-release.sh --release v20-9c6a37dab-r671` (tree `8b4ac82239faef45f4552023ac3dd6e746aa4314`, derived tip
`74c351302`).  Records: `CONTRIBUTORS.md` PR #672, `patches/README.md` 261227.028, `INVARIANTS.md` r671,
`GREEDY-PURITY.md` §134, `benchmarks/2026-12-27-pr672-nemochonk-f16-sparse-decode.md`, `benchmarks/README.md`,
`scripts/numeric-defaults.tsv` row `r671-nemochonk-decode-sparse-f16` (65 rows), `DIAGNOSTIC.md`/`ENVIRONMENT.md`
§71, gate 91 `scripts/gate-nemochonk-decode.sh` F16 arms + `MODEL` default repointed to `UD-Q4_K_XL`.

**Numeric / text evidence.**  F16 decode-width point (`gate-prefill-logits.sh --record --ab
"LLAMA_NEMOCHONK_DECODE_SPARSE=0"` on NemoChonk Q8_K_XL, `--kv f16 --ctx 4096 --chunks 1 --ub 1 --extra
"-ncmoe 40 -lme mirror"`, pins): base PPL 7.2074, candidate **0.000054 / 99.805 %** PASS (within the absolute
limits; no same-kernel ubatch control at ub=1, sibling of `r667-nemochonk-decode-sparse`).  F16 8K pinned text
(`-n 20`, no `-lv`): default **`110 chars sha=c9756d944848`**, nospares **`105 chars sha=6dc6594e5d70`**
(kill-switch non-vacuity); census `LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1 -lv 4`: decode-width `n_tokens=1/3/4
ncols1=1 ncols2=8 n_kv_max=2048` lines on default, absent under `=0`.  Existing q8_0 gate 91 anchors unchanged and
`gate-nemochonk-decode.sh` PASS (33 checks).  Full validation is in the release entry 261227.029 and
`benchmarks/2026-12-27-pr672-nemochonk-f16-sparse-decode.md`.

## 261227.027 -- `wip/nemochonk-prefill/` campaign closed and archived; continuation campaign `wip/nemochonk-followup/` opened; campaign branch merged to `main`

**Scope.**  Campaign record and `wip/` housekeeping only; no delivery patch artifact changed (`patches/*.patch`,
`rdna-boosts-all.patch`, `release.json`, `optional/*/*.patch` untouched), no block, env var, CLI option or
`TODO.md` item added or closed.  `scripts/validate-set.sh` is not owed for this docs/`wip/` change; the active
files the move touched were sanity-checked (`check-numeric-policy.py`, `check-credit.sh`, path grep).

**Branch merge.**  `nemochunk-tuning` was rebased onto the current `origin/main` `a8d44f98` (r670, release
`v20-9c6a37dab-r670`, base `9c6a37dab`, tree `f415707fb23657526116e97435e3bfabcad4edc9`, tip `c71283b2f`; the
8 campaign docs commits replayed cleanly) and merged into `main` (fast-forward).

**Archive.**  `wip/nemochonk-prefill/` moved whole to [`archive/work/nemochonk-prefill/`](archive/work/nemochonk-prefill/README.md)
with a resolution record [`RESOLUTION.md`](archive/work/nemochonk-prefill/RESOLUTION.md) and an archived banner on
its README/HANDOVER; no stub is left in `wip/`.  The resolution records what shipped from the campaign: `r656`
prefill subset (`0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`), the `r657` decode-indexer fallback fix,
and the `r667` decode promotion (covering host-pool partial repair `0008`+`0012`, decode-width fused lightning
indexer `0010`+`0012`, decode/verify-width `kv_rows` sparse attention `0012`), plus what was refuted (STEP 4 bits
2/3, STEP 5 bit 1, `FP4-L1`).

**Continuation campaign.**  New [`wip/nemochonk-followup/`](wip/nemochonk-followup/README.md) for the work
the archived campaign did not finish: STEP 6 leftovers (32K shipping-default profile: indexer side kernels,
`ffn_act_f32` BF16-only path, MoE output add `k_bin_bcast`, routed MXFP4/down tails, attention FA, hc norm, exact
fast dense BF16, shared-expert/routed overlap, dense/HC/router/latent items), STEP 7 (residency at `-ctx 262144`
large `-ub`, prefetch, full 131K/297K long-context benchmark vs the STEP 0 baseline, promotion prep/closeout), the
`r667` deep-context MTP follow-up (fixed MTP-3 vs `draft-mtp-adaptive` at 131K/262K `-n 512`, server `runme`
decision) and the unmeasured FP4/decode leads `FP4-L2`..`L6` (`FP4-L1` refuted).  It carries self-contained
`README.md`, `HANDOVER.md` (delivery state at r670, anchors/oracles, hygiene, do-not-redo, continuation prompt),
`PLAN.md` (STEP 6/7 plan + profile table + exit criteria), `FP4-LEADS.md`, and copies of the campaign harness
`prompts/` (the 6 prompt files) and `tools/` (`compare-logits.py`, `indexer-topk-oracle.cpp`, `logits-dump.cpp`,
`mmid-bench.cpp` + `mmid-bench`).

**Path repoints (active references).**  The move repointed the active references that pointed at the old
`wip/nemochonk-prefill/` location: `scripts/gate-nemochonk-decode.sh` prompt defaults (now
`wip/nemochonk-followup/prompts/`), `scripts/numeric-defaults.tsv` (`r656-nemochonk-*` command paths, now
`wip/nemochonk-followup/prompts/`; `--base-dir ~/.cache/rdna-boosts/nemochonk-prefill` is the cache dir and is
unchanged), `DIAGNOSTIC.md` §70/§71, `patches/README.md`, `GREEDY-PURITY.md` §132/§133, `benchmarks/README.md`
and the two dated Nemochonk benchmark records, `.gitignore` (new campaign tool binaries), and `wip/CAMPAIGNS.md`
(archive banner + new campaign row, old row removed).  Dated records (`WORKLOG.md`, `INVARIANTS.md`) keep their
historical `wip/nemochonk-prefill/` paths per the move rule.

## 261227.026 (r670) -- release actions: PR #671 merged/answered, release v20-9c6a37dab-r670 tagged/pushed, fork rdna-boosts refreshed, containers published and verified

**Release actions.**  Integration commit `0183856f31c294537028f25943567ffbd631a718` on `main` tagged annotated **`v20-9c6a37dab-r670`** (tag object `1b182aa9db7d7eeb6e2f741fefacfe1f38b855ac`) and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r670` -> `0183856f` / `1b182aa9`).  PR #671 was merged into `main` first (`1eee6680`) for the formal merged-PR acknowledgement.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `f415707fb23657526116e97435e3bfabcad4edc9` match, applied tip `c71283b2f` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `d7fc204cc -> c71283b2f`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `c71283b2fecbb9d923357e711ce459d2fed61351` and tree `f415707fb23657526116e97435e3bfabcad4edc9`.  Gate evidence recorded for tree `f415707fb23657526116e97435e3bfabcad4edc9`: `validate-set`, `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-state-pipe`, `gate-prefill-logits`, `coherence`, `cross-arch-coherence`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests`, `build-containers-check-module` and `gate-optional-build` PASS.  `~/llama.cpp` left on branch `rdna-boosts` at `c71283b2f` with `build-rocm` built at that tree (whole-set `all` rc 0); gfx1100 (`fingon`) and gfx1151 (`halo`) re-applied tree `f415707fb23657526116e97435e3bfabcad4edc9` via `scripts/apply-all.sh` (tip `c71283b2f`), whole-set builds rc 0, `test-kv-cache` rc 0 and coherence matched (9B `0fcee4c7c9cb`, 4B `7e6229b260f6`).

**PR reply.**  PR #671 answered with the integration summary (assessment, polish, block 0012 fold, local timing reproduction, gate results, archive/credit): https://github.com/stew675/llama-cpp-rdna-boosts/pull/671#issuecomment-8132191900

**Containers.**  The off-host `radiance` worker (`scripts/container-watch.sh`, cron) picked up `v20-9c6a37dab-r670` at 16:40 and pushed it at 16:52; `scripts/build-containers.sh --verify-only` then reported all 6 tags present at `sha256:2d6171443dd2` (`full-rocm-10.2`, `full-rocm-10.2-9c6a37dab`, `full-rocm-10.2-v20-9c6a37dab-r670`, `rocm-10.2`, `rocm-10.2-v20-9c6a37dab-r670`, `latest`) and the release-tagged full image's module covers all 11 image architectures (`gfx1030`..`gfx1201`).

## 261227.025 (r670, contributor PR #671, register @briansp2020) -- unified-KV scattered compaction reads cells in windows (`0012`); release `v20-9c6a37dab-r670` prepared

**Submission.**  GitHub PR #671 (`@briansp2020`, `register`) packages `wip/kv-park-windowed-reads-r665`: a small
follow-up to PR #665.  `cells_move()` coalesced ranges with a 256-cell gap but fell back to `max_gap = 0` (one
synchronous read per consecutive run per layer and K/V tensor) whenever the coalesced read exceeded `2 * n` rows;
three or four interleaved unified-KV slots spread a sequence thinly enough to exceed that cap, so the next solo
launch's `seq_compact()` waited on one read per run.  The patch removes the `2 * n` cap: gaps up to 256 cells are
always read through, windows are capped at `max(n, 4096)` cells, and the host read buffer is sized by the largest
window (write side unchanged).

**Assessment of the PR's claims.**  The defect and mechanism are exactly as described: on the r669 tree the
`build_ranges(256)` read count over `2 * n` flips to `build_ranges(0)`, and the windowed form preserves the
value mapping (`src[k]` still lands at `dst + k`).  Reproduced on gfx1201 / ROCm 10.2 (Qwen3.5-4B Q8_0, 2-GPU
`-sm tensor`, `-c 32768 -np 4 -kvu`, q8_0 KV, four interleaved slots then a solo turn, `LLAMA_KV_PARK_DEBUG=1`
confirming `seq_compact`): solo turn 400 tokens **0.70 -> 0.30 s** and 1,000 tokens **1.45 -> 0.43 s**, with the
already-compact turn 2 at 0.16-0.17 s on both.  The contributor's Flash-Next UD-IQ4_XS 2x R9700 table (6.38 ->
1.83 s at 4,000 tokens; compaction 4.36 -> 0.04 s; 46 checked compactions, 0 mismatches with their test-only row
checker) is theirs; the mechanism and direction reproduce here.  The patch moves cells only and changes no
arithmetic.  Polish applied: `max_rows` / `n_read` are `size_t` (no `size_t` -> `uint32_t` narrowing), the window
span uses `size_t` arithmetic, and the comment states the real `max(n, 4096)` bound.

**What landed / placement.**  Block `0012` only (`src/llama-kv-park.cpp` `cells_move()`); no block added,
renumbered or retired; no new env var, CLI option, `#define`, numeric register row or `TODO.md` item.  PR #671 was
merged into `main` for the formal merged-PR acknowledgement, then folded into block `0012` (the commit message
carries the r670 note); blocks `0013`-`0300` replayed strictly; patches `0012`..`0300` and `rdna-boosts-all.patch`
regenerated; `release.json` re-derived with `scripts/make-release.sh --release v20-9c6a37dab-r670` (tree
`f415707fb23657526116e97435e3bfabcad4edc9`, derived tip `c71283b2f`).  Submission moved whole to
`archive/work/pr-671-kv-park-windowed-reads-r665/` with `RESOLUTION.md`; records `CONTRIBUTORS.md` PR #671,
`patches/README.md` 261227.025, `INVARIANTS.md` r670,
`benchmarks/2026-12-27-pr671-kv-park-windowed-reads.md`.

**Validation (tree `f415707fb23657526116e97435e3bfabcad4edc9`, derived tip `c71283b2f`).**
`scripts/validate-set.sh` **PASS** (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17
within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 254 rows / 0
debt, numeric register 64 rows); whole-set `all` build rc 0 at the release tree on gfx1201, gfx1100 (`fingon`) and
gfx1151 (`halo`), strict 21/21 apply and tree/tip match on both remote boxes; `test-kv-cache` rc 0 on all three;
`gate-park-idle-slots.sh` PASS on 3-GPU tensor default (8 park / 6 unpark moves, post-concurrency compaction
traced, E == lazyoff, journal clean); `gate-ckpt-reuse.sh` PASS (3 restored checkpoints kept, 5 vs 8 created,
A1-A4 byte-identical); `gate-state-pipe.sh` PASS (7 arms, 5/5 cycles identical, banded 28 bands); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %** PASS (Qwen3.8-27B Q8_0, journal clean); coherence Qwen3.5-4B
Q8_0 `-n 24` **111 chars sha=7e6229b260f6** on 1 GPU and 3-GPU `-sm tensor`, gfx1100 9B **116 chars
`0fcee4c7c9cb`**, gfx1151 4B **111 chars `7e6229b260f6`**; `check-gen-docs.sh` OK, `check-shlib-symbols.sh` 16/16,
`check-offline-tests.sh` PASS (4 environment-exempt), `check-windows-paths.sh` / `check-windows-portability.sh`
clean, `build-containers.sh --check-module --force` covers all 11 image arches, GPU journal clean.

## 261227.024 (r669, GitHub issue #675, @DanoPTT) -- the dense exact k-quant INT8-WMMA arm is declined on RDNA4; gfx12 keeps stock MMQ (`0006`); release `v20-9c6a37dab-r669` prepared

**Scope.** Delivery patch artifacts changed in existing block `0006` only: no block added, renumbered or retired,
no new env var/define/CLI option/`TODO` item, no arithmetic change and no new default (the arm remains default ON
on RDNA3_0/RDNA3_5).  `release.json` was re-derived with `scripts/make-release.sh --release v20-9c6a37dab-r669`
(tree `b513fe42506b616a427d84fe894acca3ff54571a`, derived tip `d7fc204cc`); the two stale
`r655-mmb-kquant-rdna4-*` rows are removed from `scripts/numeric-defaults.tsv` (register 66 -> 64 rows).
`~/llama.cpp` carries the re-cut chain on branch `issue675-cut` (tree matches `release.json`).

**Finding and fix.**  r655 extended the exact per-32 Q4_K/Q5_K/Q6_K INT8-WMMA dense arm (`mmb_kquant_i8_supported_mm`,
`ggml/src/ggml-cuda/mmb.cu`) to RDNA4 under `ROCBLAS_USE_HIPBLASLT=0`; its worklog timed Q4_K_M only.  Issue #675
(`@DanoPTT`, 1x R9700, Qwen3.8-27B UD-Q5_K_XL, `-ub 512 -b 1024`, q8_0 KV, MTP n-max 3) reported default prefill
1.2-5.6 % slower than `GGML_CUDA_MMB_KQUANT_I8=0` with identical text.  Reproduced on gfx1201 (pure 27B
Q4_K/Q5_K/Q6_K models requantized from Qwen3.8-27B-Q8_0 plus the reporter's file; `llama-bench`, 1 GPU, pinned
`ROCBLAS_USE_HIPBLASLT=0`): pre-fix default vs switch-off at `-ub 512` pp512/pp2048 was pure Q4_K -0.7/-1.1 %,
pure Q5_K -0.5/-0.5 %, Qwen3.8-27B Q6_K **-4.8/-4.3 %**, UD-Q5_K_XL **-5.0/-2.9 %**; the loss held at
T=128/256/512/2048 (Q6_K -4.1..-6.1 %).  The fix changes the arch gate to `GGML_CUDA_CC_IS_RDNA3(cc)` only;
RDNA4 keeps its stock MMQ (and hipBLASLt large-T route where `should_use_mmq()` already returns false), while
RDNA3_0/RDNA3_5 keep the exact arm, its `should_use_mmq()` cutoffs and the `GGML_CUDA_MMB_KQUANT_I8=0` kill switch
(inert on gfx12).  Post-fix default == switch-off within ±0.5 % on pure Q4_K/Q5_K, Q6_K and UD-Q5_K_XL, and the
gfx1201 `GGML_CUDA_MMB_LOG=1` arm prints zero `MMB_KQUANT` lines.  Block `0006`'s commit message carries the r669
note; blocks `0007`-`0300` replayed strictly.  Full tables: `benchmarks/2026-12-27-issue675-rdna4-kquant-i8.md`.

**Validation (tree `b513fe42506b616a427d84fe894acca3ff54571a`, derived tip `d7fc204cc`).**
`scripts/validate-set.sh` **PASS** (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within
ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn OK -- 1 header from the r668 layer, none
touched by r669, credit 66 handles / 253 rows / 0 debt, numeric register 64 rows); whole-set `all` build rc 0 at
the release tree on gfx1201; `test-backend-ops -o MUL_MAT -p 'type_a=q[456]_K'` 397/397; canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 % PASS** (gfx1201, GPU journal clean); coherence Qwen3.5-4B Q8_0
`-n 24` **111 chars sha=7e6229b260f6** on 1 GPU and 3-GPU `-sm tensor`; `check-gen-docs.sh` OK,
`check-credit.sh` OK, `check-shlib-symbols.sh` 16/16; `scripts/check-gpu-faults.sh --since "2 hours ago"` clean.
Cross-arch via strict 21/21 apply + whole-set build rc 0 on **`fingon` (gfx1100)**: 9B coherence **116 chars
`0fcee4c7c9cb`**; **`halo` (gfx1151)**: 4B coherence **111 chars `7e6229b260f6`**.  Records: `patches/README.md` 261227.024; `INVARIANTS.md`
r669; `CONTRIBUTORS.md` issue #675; `ENVIRONMENT.md` §10.10; `DIAGNOSTIC.md` §10.11;
`benchmarks/2026-12-27-issue675-rdna4-kquant-i8.md`; `scripts/numeric-defaults.tsv`.

## 261227.023 (r668, `wip/mtp-vocab-oracle` Phase 2 validation) -- four-axis, r464 matrix, gemma4 refusal, cross-arch builds and release gates on tree `364d7b91`; opt-in `auto` validated, campaign ready for close/archive decision, no tag/push/promotion

**Scope.** Validation and records only: no patch artifact changed (`patches/`, `rdna-boosts-all.patch`, `release.json`
untouched), no block/env var/option/`TODO` item changed and no default changed.  `release.json` remains
`v20-9c6a37dab-r668` (tree `364d7b91410a0654af02ce933303a2a29085cca6`, derived tip `47a6ff439`); `~/llama.cpp` is
`mtp-oracle-r668` at `1a8907a7f` with tree `364d7b91...`.  **No tag, GitHub release, fork push or container publish
was performed** — those remain behind the explicit approval stop.  `wip/mtp-vocab-oracle/` stays in `wip/` pending the
maintainer's close/archive decision (opt-in validation complete).

**Four-axis Protocol A (Qwen3.5-4B Q8_0, 1 GPU, `-n 3000`, `--spec-draft-n-max 7`, bf16 KV, ctx 32768, seed 42, temp
0).**  `none`, default `draft-mtp`, `auto`, explicit `98304`, `auto+FALLBACK=0` and `auto+BALANCED=0` read one greedy
text per axis (R 9773 `a10ed764c809`, P 5550 `3748d296573c`, C 13091 `1a2c50898029`, K 2164 `a36b056175c4`); MTP >=
plain on every axis (172.9 vs 104.2 R, 145.0 vs 101.8 P, 181.3 vs 103.8 C, 300.8 vs 104.6 K t/s); `auto` resolves
98304 balanced and is +3.0 % P / +13.5 % C / +10.3 % K over the default draft (R -0.5 %, within spread); acceptance
is lower with the subset (P 0.38005 vs 0.40654, K 0.89286 vs 0.94066); `auto+BALANCED=0` resolves 49152 legacy.

**r464 matrix (six prompts, `-n 256`, `--spec-draft-n-max 2`, `-c 4096 --fit off`).**  Every arm reads one sha per
prompt per model/device count: Qwen3.5-4B Q8_0 1/2/3 GPU, Qwen4-35B-A3B Q8_0 1/2/3 GPU (1-device host experts
`-ncmoe 40 -lme mirror` because the 57 GiB model OOMs device-only: 35,935.81 MiB allocation on 32,554 MiB free) and
Qwen3.8-27B Q8_0 2 GPU.  `auto` resolves 98304 at 1/2 devices (49152 with `BALANCED=0` on 4B) and **no subset at 3
devices**, where it equals the full head exactly (4B and Qwen4).  Gemma4 26B-A4B Q8_0 + `mtp-gemma-4-26B-A4B-it.gguf`
`auto` refuses (full vocabulary, 0 subset estimate) and explicit 16384 builds the subset.  **Opt-in framing /
criterion check:** the option default is unchanged (`--spec-draft-mtp-vocab` omitted or `0` = off/full head); `auto`
is the automated value only when the user sets it, and explicit `N` wins.  In that framing the criterion is met:
`auto` resolves the measured optimum (98304 at 1/2 devices, no subset at 3) and matches explicit `98304` on every
arm where both ran (Qwen3.5-4B 1 GPU, Qwen4 2 GPU, Qwen4 1 GPU host-expert), while declining the subset at 3 devices
where explicit `98304` still builds it.  The off-vs-enabled deltas measured on Qwen4-35B-A3B Q8_0 1/2 GPU and
Qwen3.8-27B Q8_0 2 GPU (e.g. en-sky -5.8 % / -3.6 % / -8.1 % against the off arm) are the r623 balanced-subset
tradeoff shared with explicit `98304`, not an `auto` regression.  Full tables: `wip/mtp-vocab-oracle/RESULTS.md` ->
*r668 validation*.

**Gates and cross-arch (tree `364d7b91...`).**  `test-mtp-vocab-plan` OK, `test-arg-parser` OK,
`test-mtp-draft-vocab -m Qwen3.5-4B-Q8_0 -ngl 99` PASS; `gate-mtp-dev-rows.sh` PASS (text `ef279d67a708`, acceptance
84/126); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (`7faa30b876f7` q8_0, `9fde951db8b9` bf16);
`gate-moe-residency-repro.sh --quick` PASS (`86b796d314e3`, evictions 9178, acceptance 0.68836); canonical
`gate-prefill-logits.sh` PASS (**0.000000 / 100.000 %**, GPU journal and logs clean); coherence 4B `-n 24` 1 GPU and
3-GPU tensor **111 chars `7e6229b260f6`**, `-n 64` **280 `7386359e5dac`**; `llama-batched-bench -npp 16 -ntg 32 -npl
1,4,8` Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 36.87 / 133.12 / 231.88 t/s); `scripts/check-gpu-faults.sh` kernel
journal clean; `check-gen-docs.sh` OK, `check-credit.sh` OK (66 handles / 252 rows / 0 debt),
`check-shlib-symbols.sh` 16/16; `validate-set.sh` PASS and `check-offline-tests.sh` PASS stand from the r668
preparation on the same tree.  Cross-arch rebuilds via strict 21/21 apply + whole-set build rc 0 and
`test-mtp-vocab-plan` OK on **`fingon` (gfx1100)**: 9B coherence **116 chars `0fcee4c7c9cb`**; **`halo` (gfx1151)**:
4B **111 `7e6229b260f6`**, 9B **116 `0fcee4c7c9cb`** (both match the r667 anchors).  Records:
`wip/mtp-vocab-oracle/RESULTS.md`, `README.md`, `wip/CAMPAIGNS.md`, `INVARIANTS.md` r668 follow-up.
`scripts/gate-evidence.sh` rows recorded against tree `364d7b91410a0654af02ce933303a2a29085cca6` for `validate-set`,
`test-mtp-vocab-plan`, `test-arg-parser`, `test-mtp-draft-vocab`, `check-gen-docs`, `check-credit`,
`check-offline-tests`, `check-shlib-symbols`, `gate-mtp-dev-rows`, `gate-spec-purity`, `gate-moe-residency-repro`,
`gate-prefill-logits`, `coherence`, `batched-bench`, `mtp-four-axis` and `cross-arch-coherence`.  **Open/owed:**
maintainer close/archive decision for the campaign and explicit approval for r668 release actions (tag, push, fork
refresh, container publish).

## 261227.022 (r668, `wip/mtp-vocab-oracle` Phase 2) -- `--spec-draft-mtp-vocab auto`: model-derived subset size + subset charged to `--fit` and the slab reserve (`0012` + `0013` + `0014` + `0017` + `0019`)

**Scope.** Delivery patch artifacts changed in existing layer blocks only: no block added, renumbered or retired, no new env var/define/`TODO.md` item, and no default changed (`0` remains off when the option is omitted; `auto` is an opt-in value, explicit `N` still wins). `release.json` was re-derived with `scripts/make-release.sh --release v20-9c6a37dab-r668` (tree `364d7b91410a0654af02ce933303a2a29085cca6`, derived tip `47a6ff439`) but **no tag, release, push to the fork or container publish was performed**. `wip/mtp-vocab-oracle/` remains in `wip/` (Phase 2 landed; full four-axis/r464-matrix evidence owed before any default-on/close decision).  **Rebased onto the released r667 tree** (`origin/main` 9c25d42c / tag `v20-9c6a37dab-r667`, NemoChonk decode promotion included) before the re-cut; the r668 tree is `364d7b91410a0654af02ce933303a2a29085cca6`, derived tip `47a6ff439`.

**What landed.** `--spec-draft-mtp-vocab auto` (also `LLAMA_ARG_SPEC_DRAFT_MTP_VOCAB=auto`) resolves N at MTP-context creation from the model using the validated analyser policy: one-pass r623 script buckets and 50/45/5 water-fill (or the legacy prefix under `LLAMA_MTP_VOCAB_BALANCED=0`), candidate grid multiples of 8192 above 65,536 head rows (else head_rows/32, <=64), coverage floors ASCII/Latin 30 % / CJK 75 % (other-only 75 %; legacy applies the ASCII floor only), width rule `N * n_devices < head_rows` plus `n_sel < head_rows` and `n_sel * n_devices < head_rows`, where `n_devices` is the physical split count from the new `llama_model::n_devices_split()` (Meta child count under `-sm tensor`/`relaxed-tensor`, `model.devices.size()` otherwise, 1 CPU-only; `model.n_devices()` is 1 for a Meta wrapper and was not used). If no candidate pays, or the arch/nextn/shared-head/merge-order/BPE check declines, auto behaves as no subset and leaves the file's `d2t` trim or full vocabulary in charge with a `-lv 4` census reason; on a `d2t`-trimmed head N is a draft-row count and is accepted only when the mapped prefix clears coverage and mapped-id merge-rank monotonic checks. Explicit `N` keeps its path, `0` is unchanged, and `LLAMA_MTP_VOCAB_BALANCED`/`FALLBACK=0` keep their meaning. The subset estimate `n_sel * (row_bytes + 8)` per copy (head + I64 id table, mirrored per Meta child or one copy otherwise) is computed without allocation (`llama_model_mtp_draft_vocab_estimate`, C API `llama_model_mtp_draft_vocab_estimate`/`llama_model_n_devices_split`) and charged to `common_fit_extra_model.subset_bytes` (both `--fit` paths) and the slab's draft reserve via `common_mtp_vocab_subset_for()`; a no_alloc probe cannot read a `d2t` table so auto there charges the width-bounded worst case.

**Placement.** `0012` — `src/llama-mtp-vocab-plan.h` auto helpers, `src/llama-model.{h,cpp}` `n_devices_split`/auto resolver/estimate, `src/llama-context.cpp` auto ctor path and census, `src/llama-ext.h` C API; `0013` — `tests/test-mtp-vocab-plan.cpp` auto oracle; `0014` — `common/fit.{h,cpp}` `subset_bytes`, `common/common.cpp` probe/estimate + slab reserve, `tests/test-arg-parser.cpp` parse cases; `0017` — `common/arg.cpp` `N|auto` parser/help; `0019` — regenerated `tools/cli/README.md` + `tools/server/README.md` (`tools/completion/README.md` unchanged). `ENVIRONMENT.md` §3 and `DIAGNOSTIC.md` §3 updated; `patches/README.md` 261227.022; `INVARIANTS.md` r668.

**Verification.** `scripts/validate-set.sh` **PASS** (strict 21/21 fresh-tarball apply, tree match `364d7b91`, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 2 code headers `ggml-backend.h`/`llama-model.h`, credit 66 handles / 252 rows / 0 debt, numeric register 66 rows); whole-set `all` build rc 0 at the new tree (gfx1201); `test-mtp-vocab-plan` **OK** (auto Qwen-shaped 98304 at 1/2 devices, 0 at 3, legacy 49152, explicit counts); `test-arg-parser` **OK** (0/N/auto/invalid); `test-mtp-draft-vocab -m Qwen3.5-4B-Q8_0 -ngl 99` **PASS** (58 rows, 0 mismatches, max |diff| 0, both balanced and legacy arms); `check-gen-docs.sh` **OK**, `check-credit.sh` **OK**, `check-offline-tests.sh` **PASS** (4 environment-exempt). gemma4 real-file check (`Gemma4/26B-A4B/Q8_0` Q8_0 target + `mtp-gemma-4-26B-A4B-it.gguf` assistant): the analyser tokenizer decoder was fixed for the forced gemma4 pre-type (buckets ascii=162041 / cjk=20950 / other=78764 / fixed=389 match runtime), a pre-guard auto arm at 81920 measured draft acceptance **0.55401 (159/287)** vs full head **0.61338 (165/269)** on 2-device `-sm layer` 256-token prose, so `auto` now refuses gemma4/gemma4-assistant with a reason and leaves the full vocabulary (explicit N still overrides; `RESULTS.md` records the r107 64k/196k evidence); CLI census/coherence: Qwen3.5-4B Q8_0 1 GPU auto -> **98304** (ascii 49009/140071 35.0 %, cjk 44106/55571 79.4 %), fit/slab estimate **256 MiB** (runtime subset 255.00 MiB + ids), 3-device tensor auto -> **no subset** (full vocabulary); Qwen4-35B-A3B Q8_0 `-c 4096` 2-device tensor auto -> **98304** (subset 204.00 MiB/device, estimate 205 MiB/device = 410 MiB total), 3-device tensor auto -> **no subset**; legacy `LLAMA_MTP_VOCAB_BALANCED=0` 1 device auto -> **49152** (49,185 prefix rows, 128 MiB estimate); generated `d2t` fixture (32,768 rows, offset 1000): auto -> no subset / leaves d2t trim, explicit 16384 -> 16,384-row mapped subset (42.50 MiB runtime, 43 MiB estimate); explicit 65536 and 0 keep their pre-change paths/no auto log; same-seed greedy text Qwen3.5-4B Q8_0 1 GPU `none` == `auto` == explicit `98304` == `auto`+`LLAMA_MTP_VOCAB_FALLBACK=0` = **280 chars sha=7386359e5dac**. GPU journal not separately scanned in this session; full MTP four-axis protocol (`-n 3000`), the complete r464 matrix (en/zh/ru/mixed/code, 1/2/3 devices, 4B N=98304 throughput), and cross-arch (gfx1100/gfx1151) builds/coherence are **owed** before any default-on or campaign-close decision; the gemma4 real-file check is done. Records: `patches/README.md` 261227.022, `INVARIANTS.md` r668, `wip/mtp-vocab-oracle/RESULTS.md`.

## 261227.021 (r667) -- release actions: release v20-9c6a37dab-r667 tagged/pushed, fork `rdna-boosts` refreshed, cross-arch builds/coherence; containers building (r666 superseded)

**Release actions.**  Integration commit `9c25d42c9b24b23b01808a1b365fd4a54447f954` on `main` tagged annotated
**`v20-9c6a37dab-r667`** (tag object `082ee5ee6b5a1a6cdccda2a6ea391c4e338c20ab`) and pushed to `origin`.
`scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree
`f4411e9b838023282f743e9da56e413d63f24a4a` match, applied tip `65e5a193c` == `release.json.tip`; force-with-lease
push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `fc82bdb10 -> 65e5a193c`).

**Cross-arch validation (r667 tree, remote boxes).**  `fingon` (gfx1100): delivery `origin/main` pulled, `fork-refresh
--build` strict 21/21 apply at `9c6a37dab`, tree `f4411e9b...` match, whole-set build rc 0; coherence Qwen3.5-9B Q8_0
`116 chars sha=0fcee4c7c9cb`.  `halo` (gfx1151): same apply/tree match, whole-set build rc 0; coherence 9B
`116 chars sha=0fcee4c7c9cb`, 4B Q8_0 `111 chars sha=7e6229b260f6`.  Both match the previously recorded anchors.

**Containers (owed).**  The off-host `radiance` watcher was still building the r666 images when the r667 tag was
pushed: its log records `v20-9c6a37dab-r667 superseded v20-9c6a37dab-r666 during the build; aborting` (r666 build was
at 94 %, aborted and not counted as a failure), so **r666 never published release-tagged images** (its tag exists;
`--verify-only` for r666 would report the r666 per-tag tags missing -- the moving tags still carry sha256 `7179c5025540`
from the previous published release).  The watcher picks up r667 on its next 10-minute tick; `scripts/build-containers.sh
--verify-only` at tag time reports `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r667`.
**Container verification (done).**  The `radiance` watcher picked r667 up at 14:00, pushed at 15:03 and `scripts/build-containers.sh
--verify-only` now reports **all 6 tags PRESENT** (`latest`, `rocm-10.2`, `full-rocm-10.2`,
`full-rocm-10.2-9c6a37dab` and the two per-tag `...-v20-9c6a37dab-r667` tags) at sha256 `58d2f2af22ac`, and the module
covers the image's full 11-architecture list (`gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201`).  r666
has no per-tag images (its build was superseded and aborted); its tag remains for the record and r667 is the published release.

## 261227.020 (r667) -- NemoChonk decode-width fused lightning indexer + `kv_rows` sparse decode attention (`0010` + `0012`), and the covering host-pool partial repair (`0008` + `0012`); release v20-9c6a37dab-r667 prepared

**Scope.**  Two validated `wip/nemochonk-prefill/` promotions folded into existing blocks (no block added, renumbered or
removed; no CLI option, no `#define`, no new `TODO` item).  Both default ON with named kill switches; numeric rows:
`r667-host-pool-partial-repair` (`exact`), `r667-nemochonk-decode-indexer` (`exact`), `r667-nemochonk-decode-sparse`
(`family-switch`, `GREEDY-PURITY.md` §133).  `CONTRIBUTORS.md` unchanged (maintainer's own campaign work).

**A. Covering host-pool partial repair (`0008` + `0012`, `MOE_HOST_POOL_PARTIAL_REPAIR` default 1).**
`devremap_pinned_partial_repair_locked()` generalises to `devremap_partial_repair_locked(t)` (pinned partial masters
unchanged; a covering host pool `-lme mirror` / `--host-experts pool` with device arena `slots < n_experts` joins it,
gated by the new kill switch, `=0` restores the pre-r667 async cold map), `devremap_submirror_job_locked()` /
`devremap_ok_locked()` call it (block `0008`), and `devremap_prep_locked()` stops seeding a cold-capable partial
table's map with the covering pool's cold ids (non-resident entries stay `-1`; block `0012`).  Placement path only
(same expert bytes), decode/verify-width only (sub-mirror pairs <= 256).  Measured: NemoChonk UD-Q4_K_XL `-lme mirror`
short prompt MTP-3 **79.3** vs 73.4 t/s with `=0` (plain 63.9 vs 62.6; MXFP4 MTP-3 79.5); 8K anchor
`110 chars sha=c9756d944848`; `gate-prefill-logits.sh --record --ab "MOE_HOST_POOL_PARTIAL_REPAIR=0" --family-switch`
on NemoChonk Q8_K_XL `-ncmoe 40 -lme mirror` `--ctx 8192 --chunks 1 --ub 8192 --control-ub 4096`: base PPL 6.5231,
control PPL 6.5277, candidate **-0.000000 / 100.000 %**.

**B. Decode-width fused lightning indexer + sparse attention (`0010` + `0012`, `LLAMA_NEMOCHONK_DECODE_INDEXER` and
`LLAMA_NEMOCHONK_DECODE_SPARSE`, both default 1).**  Block `0010`: `LI_TOPK_DECODE_MAX_TOKENS 7` and the decode-width
warp-cooperative kernels (`li_topk_decode_{sample,filter,merge,select,sort_invalid}_kernel`), `li_topk_launch_typed()`
selecting the path at `n_batch <= 7`; the CPU reference in `ggml-cpu/ops.cpp` now emits ascending key order at
`q->ne[2] <= 7` (F1 review finding: the graph skips the rows argsort on the ascending-row contract, so every backend
must honour it); the forced-fallback decode arm marks `row_flag` non-VALID; the indexer census skips its host-side
sync under graph capture (`ctx.capturing`).  Block `0012`: `llama_nemochonk_decode_indexer_enabled()` widens
`indexer_filtered_ok` to `tokens <= 7`; `build_attn()` routes `n_tokens <= 8` through the existing `kv_rows` +
compact-mask sparse form (skipping the 2048-element argsort when the fused select already emitted ascending rows).
Exactness/non-vacuity: decode-width ub=1 point `gate-prefill-logits.sh --record --ab "LLAMA_NEMOCHONK_DECODE_INDEXER=0"`
(`--ctx 4096 --chunks 1 --ub 1`, 4096 scored tokens, `n_kv` past `top_k=2048`): base PPL 7.2137, **0.000000 / 100.000 %**;
same point with `--ab "LLAMA_NEMOCHONK_DECODE_SPARSE=0"`: base PPL 7.2156, **0.000509 / 98.876 %** (inside 0.005 / 98.0 %;
no same-kernel ubatch control exists at ub=1, recorded beside prefill row `r656-nemochonk-sparse-attn`); 131K `n=512`
pinned plain default == noindexer `efaa7f631349`, nospares == bothoff `09e9ab7224e3` (!= default: near-tie family
flip; MTP-3 default == noindexer `f493353e8e60`); 131K `n=64` anchor `271c568b23d5`, 8K `c9756d944848` /
`77e8cc853f26`, short `6ef84c3c8334` / `bf979aeb58c4` all preserved; op oracle decode cases (`n_tokens` 1/4/8) ALL PASS.
Performance (pinned, `-n 512`, Q4_K_XL): 131K plain 57.2 vs 51.8 t/s (sparse on/off), MTP-3 63.4 vs 52.3 t/s.

**Gates and records.**  `scripts/validate-set.sh` PASS (strict 21/21, tree
`f4411e9b838023282f743e9da56e413d63f24a4a`, derived tip `65e5a193c`, whitespace OK, closure 17 within ratchet 32, rung 0
unexplained / 0 new, hub churn 0, credit 0 debt, numeric register 66 rows); `gate-moe-devremap-partial.sh` (gate 88,
new `pool-*` arms) PASS 25 checks (`submirror_repairs=441`, `=0` no sub-mirror line, one hash `16c01822b96f`);
`gate-nemochonk-decode.sh` (gate 91, new) PASS 23 checks; `gate-host-pool.sh` PASS (13 arms, one hash `8c39335bbceb`);
`gate-moe-residency-repro.sh` PASS (8 runs one text `86b796d314e3`); canonical `gate-prefill-logits.sh` PASS
(0.000017 / 99.922 %); `check-shlib-symbols.sh` 16/16; `test-recurrent-state-depth` PASS (Qwen3.5-4B-Q8_0, total
failures 0); coherence 4B `7e6229b260f6`; evidence rows recorded for tree `f4411e9b...`.  Cross-arch builds/coherence
recorded in the release-actions entry.  Records: `patches/README.md` (0008/0010/0012), `DIAGNOSTIC.md` / `ENVIRONMENT.md`
§71, `scripts/numeric-defaults.tsv`, `INVARIANTS.md` r667, `GREEDY-PURITY.md` §133,
`benchmarks/2026-12-27-nemochonk-decode-promotion.md` + `benchmarks/README.md`, `scripts/README.md` gate rows,
`wip/nemochonk-prefill/tools/indexer-topk-oracle.cpp` decode cases.

## 261227.019 (r666) -- release actions: release v20-9c6a37dab-r666 tagged/pushed at `origin/main`, fork `rdna-boosts` refreshed; containers owed

**Release actions.**  Annotated tag **`v20-9c6a37dab-r666`** (tag object `9f7f0719c427e77811e4ecd0c14dd7ce62e6a386`) on
`origin/main` **`9e96e1bd`** (the maintainer's decision: the tag sits at `origin/main`, not the earlier `4869e398`
release commit, so the non-delivery `wip/` audit follow-up commit is carried) and pushed to `origin`.
`scripts/fork-refresh.sh --gates --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree
`576beb2e6702cc0319e239996ce0a6bc8eeb6e52` match, applied tip `fc82bdb10` == `release.json.tip`; force-with-lease
push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `f610b2f7c -> fc82bdb10`).  `--gates`: shared-library
symbol check 16/16; coherence 4B `111 chars sha=7e6229b260f6`; `gate-prefill-logits.sh` default arm mean KLD
0.000017 / same-top-p 99.922 % against the ROCm 10.2 base (GPU journal clean).  `scripts/validate-set.sh` re-run
PASS (strict 21/21, tree `576beb2e...`, rung 0, numeric register 63 rows).  Gate-evidence rows for tree
`576beb2e6702cc0319e239996ce0a6bc8eeb6e52`: `check-shlib-symbols`, `coherence`, `gate-prefill-logits` PASS
(recorded this session); the r666 preparation entry 261227.017's `gate-host-pool.sh` 64/64,
`gate-host-read-transport.sh` 33/33 and whole-set `all` build rc 0 stand as the recorded evidence for that tree
(not re-run here; the ledger carries no rows for the earlier r665 tree either).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` at release time: `3 missing, 0 stale, 0
module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r666` (present `full-rocm-10.2`,
`full-rocm-10.2-9c6a37dab`, `rocm-10.2`, `latest` all at sha256 `7179c5025540`; missing
`full-rocm-10.2-v20-9c6a37dab-r666`, `rocm-10.2-v20-9c6a37dab-r666` and the module grade).  The off-host
`radiance` worker publishes them from the tag; re-run `--verify-only` after it reports.

## 261227.018 -- `wip/bench-56gb/` wrapped up and archived; ballast utilities moved to `utilities/ballast/`; r666 cgroup-rig and 93 GiB control results recorded

**Scope.**  Docs, utilities and one tooling gate-script path update only.  No delivery patch artifact changed
(`patches/*.patch`, `rdna-boosts-all.patch`, `release.json`, `optional/*/*.patch` untouched), no block, env var,
CLI option or `TODO.md` item was added or closed, and `scripts/validate-set.sh` is not owed for this docs/utilities
change.  No tag, release, fork push or container publish was performed.

**Utility relocation.**  `wip/bench-56gb/ballast.c` and `gpu-ballast.c` moved to [`utilities/ballast/`](utilities/ballast/README.md)
(`git mv`; compiled binaries stay ignored, not committed).  New `utilities/ballast/README.md` documents both build
commands, host ballast (`mlock`, fractional GiB, 31 / 32.4 GiB on the 93 GiB box for a 59 GiB field box), GPU
ballast (`HIP_VISIBLE_DEVICES` / `-d`, fixed GiB or `--leave-free <GiB>`, eviction re-touch, SIGINT/SIGTERM free),
the `RLIMIT_MEMLOCK`/sudo/systemd-scope caveats and the outside-the-target-scope rule.  `utilities/README.md` lists
the tool; `scripts/gate-host-read-transport.sh`'s default `BALLAST` path and build hint now point at
`utilities/ballast/`, and its `--with-starve` argument parsing now happens before the ballast setup block so the
relocated path is actually reached (the block previously tested `WANT_SCOPE` before the flag was parsed).  Active
references updated in `COMMUNITY-CONFIG.md`, `archive/work/bench-56gb/{README,RESULTS}.md`, `benchmarks/README.md`,
`benchmarks/2026-12-27-host-expert-coverage-cgroup.md`, `patches/README.md` (path text only),
`wip/kv-residency-cleanup/README.md`, `.gitignore`, and `wip/CAMPAIGNS.md`; dated historical records keep their
historical `wip/bench-56gb` paths per the move rule.

**Campaign close-out and archive.**  `wip/bench-56gb/` moved whole to
[`archive/work/bench-56gb/`](archive/work/bench-56gb/README.md) with no stub.  README/RESULTS gained a close-out
section and the `wip/CAMPAIGNS.md` table row was replaced by an archive banner.  r666 cgroup-rig results recorded
from `runs/cov-auto`, `cov-auto90b` and `cov-lme52` (plus the extra 80 % `cov-auto90` log): the placement line
reports **55.7-55.9 GiB** in the 56 GiB cgroup instead of the host's ~78 GiB; default `-lme auto` with
`MOE_HOST_LIMIT_FRAC=80` still lands partial (45 648.3 MiB = 44.6 GiB < 46.84 GiB set, `COMPLEMENT 488/512`, 95.3 %);
`MOE_HOST_LIMIT_FRAC=90` covers the set in bytes and resolves `NEAR-MIRROR 510/512` (2 slots in the 1 024 MiB arena);
explicit `-lme 47` / `-lme 52` resolves `MIRROR 512/512`, and `-lme 52` prints the loader guard WARN naming set
47 962.5 MiB (46.84 GiB), 100.0 % coverage, `-lme 47` mirror value and available 57 191.2 MiB (55.9 GiB).  Details:
`benchmarks/2026-12-27-host-expert-coverage-cgroup.md` and `INVARIANTS.md` r666.

**Owed-run audit.**  `-sm tensor` mirror rows closed/refuted (`host-expert-mirror` RESOLUTION, 2026-11-05); KV-pool
32k/64k high-hit rows closed/moot (`kv-residency-cleanup` §2.4 closed at r247, derived size not a knob);
`MOE_HOST_POOL_H2D` / `_ALLOC` rows closed (`host-expert-mirror` RESOLUTION: no transport movement); split-sweep
`(47, auto)` and `(44, auto)` covered by the archived host-expert-parity crossover, while explicit paired arena
`(40, 26)` / `(34, 32)` remain unmeasured (campaign closed at r224; expensive 200k-context sweep, needs a
decision).  The **93 GiB control row** (no cgroup, no ballast) was run on 2026-12-27 as a placement/verdict control
(`llama-cli`, Flash-Next GSQ-RCO-IQ3_S, 1 024 MiB arena, `MOE_EXPERT_HEATMAP=load`, `HIP_VISIBLE_DEVICES=0`,
`ROCBLAS_USE_HIPBLASLT=0`): available **81 994.4 MiB = 80.1 GiB**, default auto budget the whole set 47 962.5 MiB,
`MIRROR 512/512 slots (100.0 % coverage)`, fills buffered (log kept at
`archive/work/bench-56gb/runs/93g-control/server.log`, ignored like the other run logs).  The **cold-page-cache
mirror arm** was not run: it is a full ~4 min 56 GiB rig row on a tree/model that have moved since the 2026-11-05
warm matrix, so it needs a methodology decision.  Both unmeasured arms are reported in the campaign README/RESULTS
and left for the maintainer.

**Verification.**  Both C utilities compile with their documented commands (`gcc -O2 -o ballast ballast.c`;
`gcc -O2 -D__HIP_PLATFORM_AMD__ -I/opt/rocm/include -o gpu-ballast gpu-ballast.c -lamdhip64`), and `gpu-ballast --help`
runs.  `bash -n scripts/gate-host-read-transport.sh` OK; default `BALLAST` resolves to the built
`utilities/ballast/ballast` (executable), and `BALLAST=/nonexistent ./scripts/gate-host-read-transport.sh --with-starve`
exits 2 with the relocated `utilities/ballast/ballast.c` build hint.  Full default gate mode was attempted but
its 8 arms exceeded the 900 s bound (last arm still running, killed cleanly), so a bounded smoke was run with
`NGEN=1`: **32 PASS / 1 FAIL**, the single failure being the decode-rate assertion (`0.0 t/s` from one generated
token) — all text/transport/census/verdict/mlock assertions passed.  `scripts/check-credit.sh` PASS (66 handles,
252 rows, 0 debt); `git diff --check` clean.

## 261227.017 (r666, `wip/host-expert-coverage` closed) -- cgroup-aware host-expert memory, the visible RESOLVED verdict + `/props` field, and the `-lme` budget explanation (`0016` + `0019`)

**Scope.**  The remaining `host-expert-coverage` work (steps 1-4 in the campaign README) is landed in existing
blocks `0016` + `0019`; the campaign directory is archived to [`archive/work/host-expert-coverage/`](archive/work/host-expert-coverage/README.md)
with no stub.  No new env var, CLI option, `#define`, `TODO` item or numeric register row; no kernel or arithmetic
change on a box with no memory cgroup.

**What changed.**

* **cgroup-aware available memory (`0016`).**  `host_experts_available_bytes()` (`src/llama-expert-tier.cpp`) and
  `pool_available_ram_bytes()` (`ggml/src/ggml-cuda/moe-expert-cache.cu`) take
  `min(MemAvailable, cgroup v2 memory.max - memory.current)`, walking up unlimited cgroup ancestors from the
  process's own `/proc/self/cgroup` path; a cgroup v1 shape, a box with no limit and every Windows path keep
  the previous figure.
* **Visible verdict + `/props` (`0016` + `0019`).**  The RESOLVED pool WARN now leads with `MIRROR` /
  `NEAR-MIRROR` / `COMPLEMENT`, `n/N slots (coverage %)` and `fills: buffered (page cache as L3)` /
  `buffered (pread, page cache as L3)` / `O_DIRECT (page cache bypassed)`; a teardown WARN names `NONE`
  when no pool was built.  The verdict is exposed in `GET /props` as `host_experts` (`state`, `slots`,
  `n_experts`, `coverage_pct`, `fill_mode`, `verdict`) via a new device API + `llama-ext.h` wrapper.
* **`-lme` guard explanation (`0016`).**  `plan_host_expert_placement()` emits one WARN for every explicit
  `-lme N` naming the host expert set size, the byte coverage `N` would buy, the smaller `-lme` value that
  covers the whole set (a `MIRROR`), and the cgroup-aware available memory; the parse-time check in
  `common/arg.cpp` cannot know the set size.

**Measured (56 GiB cgroup rig via `wip/bench-56gb/run.sh`, Flash-Next GSQ-RCO-IQ3_S 47 962.5 MiB set).**
The placement line reports **57 060.4 MiB = 55.7 GiB** (default auto) and 57 191.2 MiB = 55.9 GiB (`-lme 52`)
instead of the host's ~78 GiB.  Default `-lme auto` (`MOE_HOST_LIMIT_FRAC=80`) resolves
`COMPLEMENT 488/512 slots (95.3 % coverage)` at budget 45 648.3 MiB; `MOE_HOST_LIMIT_FRAC=90` covers the set
in bytes and resolves `NEAR-MIRROR 510/512` with the 1 024 MiB arena (2 slots left in VRAM); explicit `-lme 52`
prints set 47 962.5 MiB (46.84 GiB) / 100.0 % / `-lme 47` / available 57 191.2 MiB (55.9 GiB) and resolves
`MIRROR 512/512`.  Server `/props` returned `COMPLEMENT 62/512` (12.109375 %, buffered fill) on an IQ4_NL run and
`MOE_HOST_POOL_PIN=0` printed the `NONE` verdict.  **Finding:** the campaign's acceptance phrase `-lme auto`
mirrors on the 56 GiB rig is not reachable at the shipped `MOE_HOST_LIMIT_FRAC=80` default: 80 % of 55.8 GiB is
44.6 GiB < the 46.84 GiB set, so the default lands partial (95.3 %); a mirror needs `MOE_HOST_LIMIT_FRAC >= 86`
or explicit `-lme 47`/`mirror` (`INVARIANTS.md` r666).

**Gates and records.**  `scripts/validate-set.sh` PASS (strict 21/21, tree
`576beb2e6702cc0319e239996ce0a6bc8eeb6e52`, derived tip `fc82bdb10`, release `v20-9c6a37dab-r666`, whitespace OK,
closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 new, hub churn 1 code header
`ggml-backend.h` 34 tokens, credit 0 debt, numeric register 63 rows); `scripts/gate-host-pool.sh` **64/64**
(new `visible` arm at `-lv 2` + verdict/fill/NONE checks; one greedy hash `83d058e8af9c`; KLD mixture
0.000000 / 100.000 %; GPU journal clean); `scripts/gate-host-read-transport.sh` **33/33** (verdict fill mode on
`refc`/`filec`/`dioc`; text `bcff534f778e`); `scripts/check-shlib-symbols.sh` 16/16; whole-set `all` build rc 0
(ROCm 10.2, gfx1201).  Records: `INVARIANTS.md` r666, `patches/README.md` 261227.017, `ENVIRONMENT.md` §1.2.1/§20
rows (and a new `-lme` row), `benchmarks/2026-12-27-host-expert-coverage-cgroup.md` + `benchmarks/README.md`,
`scripts/README.md` gate rows, `archive/work/host-expert-coverage/README.md`, `wip/CAMPAIGNS.md` archive banner.
No release tag, fork push or container publish was performed.

## 261227.016 -- `wip/` audit corrections: beta/prefill-decode-arms-v2 retraction recorded, `mtp-vocab-oracle` and `kv-residency-cleanup` stale records fixed

**Scope.** Records only. No patch artifact changed (`patches/*.patch`, `rdna-boosts-all.patch`,
`release.json`, `optional/*/*.patch` untouched), so `scripts/validate-set.sh` is not owed; `wip/` is never
applied.

**Corrections.**

* **`prefill-decode-arms-v2` / `beta/`.**  The earlier v2 beta candidate was **retracted from beta status
  because of the open issues** (including the known heavy-load corruption tracked as `TODO` #378); `beta/` is
  empty and the project is `wip/`-only.  Fixed `beta/README.md`'s broken `beta/prefill-decode-arms/` links to
  the frozen artifact at `archive/work/prefill-decode-arms/artifact-r382/`, removed the stale "candidate staged
  in `beta/`" claim from the `wip/CAMPAIGNS.md` row, and recorded the retraction in
  `wip/prefill-decode-arms-v2/{README,PLAN}.md` (PLAN STEP 12: do not stage in `beta/` while the open issues
  stand; a re-cut against the current tree is needed before any promotion ask).
* **`mtp-vocab-oracle`.**  Removed the wrong `TODO` #461 citation from `wip/mtp-vocab-oracle/README.md` and
  the `wip/CAMPAIGNS.md` row/banner: `#461` was the closed `mixed-split-boundary` `ce` single-exchange handle
  (r467/r468).  The campaign has no open `TODO.md` handle, and filing one needs the maintainer's approval first.
* **`kv-residency-cleanup`.**  Marked §2.4 closed at r247 (`TODO` #313): the attendance-pool size is derived
  from the model and is not a knob; a legacy numeric value or `auto` is accepted-and-ignored with a WARN.
  Refreshed §2.3 and the knob table (window default `0` since r247; MTP draft contexts — embedded or separate
  `-md` MTP head — are supported; a non-MTP separate draft such as DFlash2 still keeps the full `-c` cache) and
  updated the `wip/CAMPAIGNS.md` row to remove the obsolete pool-size-policy item.

## 261227.015 -- `wip/` audit: `fa-rdna3-head256-noncausal/` retired to `archive/work/` (already fixed in r588); the remaining campaigns classified

**Scope.** Records only. No patch artifact changed (`patches/*.patch`, `rdna-boosts-all.patch`,
`release.json`, `optional/*/*.patch` untouched), so `scripts/validate-set.sh` is not owed; `wip/` is never
applied.

**Archived.** `wip/fa-rdna3-head256-noncausal/` -> [`archive/work/fa-rdna3-head256-noncausal/`](archive/work/fa-rdna3-head256-noncausal/README.md)
(README + `repro/` moved whole, no stub, `RESOLUTION.md` added).  The campaign was already **FIXED and
released in r588** as block `0000`'s mask-selected diagonal scalar VKQ path + permanent
`tests/test-fa-causal.cpp`; nothing remained open, and the separate gfx1151 reference-band issue is
`TODO.md` #491.  `wip/CAMPAIGNS.md` loses the table row and gains an archive banner; the dated r588
`INVARIANTS.md` record keeps its historical `wip/` path per the move rule.

**Audit of the remaining 14 campaigns** (excluding `nemochonk-prefill/`, under another host's work):

* **Mostly done, small remaining work:**
  * `prefill-decode-arms-v2/` -- STEPs 0-16 landed/green (implementation + gate ladder complete); what is
    left is a re-cut of the candidate against the current delivery tree and the maintainer's block-17
    promotion decision.  `beta/` is empty and the last candidate cut is against r372; the CAMPAIGNS row's
    "staged in beta/" wording and `beta/README.md`'s candidate links are stale.
  * `host-expert-coverage/` -- steps 2-5 largely shipped (explicit `-lme` budget authoritative, cgroup-aware
    pool ceiling, RESOLVED-layout WARN with coverage/shape, guard message/doc updates).  Remaining:
    `host_experts_available_bytes()` (`src/llama-expert-tier.cpp`) still reads host-wide `/proc/meminfo`
    only (not cgroup-aware), no `/props` field, and the fill mode is still INFO-only rather than on the
    visible verdict line.
  * `slab-draft-aux-reserve/` -- bug measured and four fix options costed; still unfixed in the shipped
    tree (`ggml_cuda_slab_set_aux_reserve` remains last-preflight-wins).  Remaining: pick a fix, implement
    it, run the listed gates.
  * `bimodal-slab/` -- assessment complete and S (arena steady sizing) shipped at r292; remaining is the
    §9 decisions (A/C/D) plus the disk/`DIO` tier (or partial-pool) arm.
  * `vram-headroom-audit/` -- investigation complete; F2/F4 shipped at r496 (rocBLAS device memory + llama
    workspace knobs); remaining F1 (512 MiB H2D calibration probe outside the slab) and the QSA3 scratch
    decline/pool-growth fallback (§5d), plus the multi-device arm.
  * `kv-residency-cleanup/` -- residency gate done, pool sizing closed by r247 (derived size, numeric
    ignored), MTP draft windows (embedded and separate `-md` MTP head) supported; remaining is O1's go/no-go,
    a window for a DFlash/separate non-MTP draft if still wanted, and the §2.5 close-out decisions.
  * `bench-56gb/` -- the rig works; the "runs we still owe" matrix is incomplete (several rows reference
    campaigns since closed/moot).
* **Substantially open / untouched:** `host-memory-unification/`, `rdna4-decode-survey/`,
  `mtp-vocab-oracle/`, `seqpar-gather-overlap/`, `glimmer-30b-rdna4-opt/`.
* **Parked:** `fp8-support/` (`TODO` #472), `vram-resident-slots/` (`TODO` #112).

**Findings (reported, not acted on):**
1. `mtp-vocab-oracle/README.md` cites `TODO` #461, which is not in `TODO.md`; #461 was the
   mixed-split-boundary `ce` single-exchange handle closed at r467/r468, so the campaign has stale/foreign
   handle citations and no open TODO row.
2. `beta/README.md` still links to `beta/prefill-decode-arms/` files that do not exist (the frozen artifact
   lives at `archive/work/prefill-decode-arms/artifact-r382/`), and `wip/CAMPAIGNS.md`'s
   `prefill-decode-arms-v2/` row still says a v2 candidate is staged in `beta/` although `beta/` is empty
   and the last cut is against r372.
3. `kv-residency-cleanup/README.md` §2.4 still describes a fixed pool size / asks for a size policy even
   though r247 made the pool size derived and not a knob.

## 261227.014 (r665) -- release actions: release v20-9c6a37dab-r665 tagged/pushed, fork rdna-boosts refreshed, PR #670 answered; container publish owed

**Release actions.**  Integration commit `4102added68feee709b861d0952bfdb66aa5a8b6` on `main` tagged annotated
**`v20-9c6a37dab-r665`** (tag object `c3ea89db5db77b8f78ee04744d5134d049233926`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r665` -> `4102adde` / `c3ea89db`).  PR #670 was
merged into `main` first (`33e16984`, GitHub PR state MERGED with that merge commit) for the formal merged-PR
acknowledgement.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree
`0fe53d25116996fc944bab6c54f8cc39840997c0` match, applied tip `f610b2f7c` == `release.json.tip`; force-with-lease
push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `1bc750ab7 -> f610b2f7c`); `gh api
repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `f610b2f7c19caba37df3e3ba039da24a54fdf5b1` and tree
`0fe53d25116996fc944bab6c54f8cc39840997c0`.  `~/llama.cpp` left on branch `rdna-boosts` at `f610b2f7c` with
`build-rocm` built at that tree (whole-set `all` rc 0); gfx1100 (`fingon`) and gfx1151 (`halo`) applied the release
tree, whole-set builds rc 0 and coherence `0fcee4c7c9cb` / `7e6229b260f6`.  Container `--check-module --force` (11
arches) and all release gates/evidence recorded on tree `0fe53d2511...` in the integration entry.

**PR reply.**  PR #670 answered with the integration summary (block `0016` fold, new `keepfull` gate-62 arm,
validation and accepted LRU tradeoff): https://github.com/stew675/llama-cpp-rdna-boosts/pull/670#issuecomment-8123632071
(reply posted without em dashes).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing,
0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r665` (present `full-rocm-10.2`,
`full-rocm-10.2-9c6a37dab`, `rocm-10.2` and `latest` at old sha `122e31bb4cf2`; missing
`full-rocm-10.2-v20-9c6a37dab-r665`, `rocm-10.2-v20-9c6a37dab-r665` and module coverage of the release-tagged full
image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run
`--verify-only` after the worker reports.

## 261227.013 (r665) -- contributor PR #670 integrated (block `0016`): a restored prompt kept in the prompt cache is the last to be evicted; release v20-9c6a37dab-r665 prepared

**Integration.**  PR #670 (`@briansp2020`, `register`) was merged into `main` (`33e16984`) for the formal merged-PR
acknowledgement, then folded into existing block `0016` in `v20-9c6a37dab-r665` (tree
`0fe53d25116996fc944bab6c54f8cc39840997c0`, derived tip `f610b2f7c`).  `server_prompt_cache::load()`'s keep branch
splices the restored entry to `states.end()` (the last to be evicted) instead of `states.begin()`: the r666 code
put it first in line, so with a full cache the `update()` right after the restore popped it and a second request on
the same conversation still re-processed the whole prompt.  An older conversation is now evicted instead; this is
plain LRU order (the restored entry is the most recently used), bounded by `--cache-ram`.  The contributor's
`test_restored_prompt_stays_in_full_cache` is added to `tools/server/tests/unit/test_kv_keep_only_active.py`; gate
62 `scripts/gate-cache-ram.sh` gains a sixth arm, `keepfull` (default dense 4B, `-c 8192`, `--cache-ram 400`, three
sequential 600-token prompts: the full-cache update must evict an older conversation and the second request must
still restore the prefix).  No block added, renumbered or retired; no new env var, CLI option, `#define`,
arithmetic change or numeric register row (`LLAMA_SERVER_CACHE_KEEP=0` unchanged).  Block `0016`'s commit message
carries the r665 note; `patches/0016`..`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived.
`DIAGNOSTIC.md` §15's `LLAMA_SERVER_CACHE_KEEP` row, `MANIFESTS.md` gate 62, `scripts/README.md`,
`patches/README.md` 261227.013, `INVARIANTS.md` r665, `CONTRIBUTORS.md` PR #670, `benchmarks/2026-12-27-pr670-prompt-cache-keep-last.md`
and `wip/CAMPAIGNS.md` updated; submission moved whole to `archive/work/pr-670-prompt-cache-keep-last-r662/` with
`RESOLUTION.md` (no stub).

**Assessment of the PR's claims.**  The defect and mechanism are exactly as described.  On gfx1201 / ROCm 10.2
with the tiny unit model (4096 ctx, `--cache-ram 1`, prompts 700/800/500): pre-fix (r664) logs the full-cache
eviction and reads second request `cache_n=0 prompt_n=603`; fixed reads `cache_n=700` with the stream at
`cache_n=700 predicted_n=1000`, and `LLAMA_SERVER_CACHE_KEEP=0` restores consume-on-restore (`cache_n=0`, no kept
line).  `pytest unit/test_kv_keep_only_active.py`: 9/9 PASS fixed; the new test alone FAILS pre-fix (1 failed / 8
deselected).  On the real 4B shape, the new gate arm `keepfull` reads pre-fix 1 restore / 1 kept / 1 full-cache
eviction / second request `cache_n=0 prompt_n=603` (FAIL) and fixed 2 restores / 2 kept / 1 full-cache eviction /
`cache_n=600 prompt_n=3` (PASS).  The contributor's 2x R9700 Flash-Next table (64,375 tokens / 19.9 s vs 26 tokens
/ 0.2 s) and their own pytest run remain theirs; the mechanism and the full-cache failure reproduce here, and the
server path is architecture-independent.  Their tradeoff note (an older conversation is evicted instead of the
kept clone when the cache is full) is the natural LRU order and stays bounded by `--cache-ram`; no blocker, no
switch change.

**Validation (tree `0fe53d25116996fc944bab6c54f8cc39840997c0`, derived tip `f610b2f7c`, release
`v20-9c6a37dab-r665`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace
check 15, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66
handles / 252 rows / 0 debt, numeric register 63 rows); gate 62 `gate-cache-ram.sh` full PASS (6 arms: `limit`
worst reserved 2044.1/2048 MiB, `evict` 870.0/1024 MiB with 30 evictions, `reuseoff` 2043.3/2048 MiB, `keep`
`cache_n=600 prompt_n=3`, `keepoff` `cache_n=0 prompt_n=603`, `keepfull` 2 restores / 2 kept / 1 full-cache
eviction / `cache_n=600 prompt_n=3`, journal clean); `gate-cache-disk.sh` PASS 18/18; `gate-park-idle-slots.sh`
PASS (3-GPU tensor: 8 park / 6 unpark, post-concurrency compaction, E == lazyoff); `gate-ckpt-reuse.sh` PASS
(3 restored kept, 5 vs 8 created, A1-A4 identical); `gate-server-text-reuse.sh` PASS 20/20 (multi-slot pin1 9 of
3058, no splice); `gate-kv-admit.sh` PASS (10 prompt-cache restores); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, journal clean); whole-set `all` build rc 0 at the release tree on
gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU
and 3-GPU `-sm tensor`), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`;
`check-gen-docs.sh` PASS, `check-shlib-symbols.sh` 16/16, `check-offline-tests.sh` PASS (4 environment-exempt),
`check-windows-paths.sh` (8183 paths), `check-windows-portability.sh` (1456 files), `check-macro-brace-init.py`,
`check-tree-hygiene.sh`, `check-credit.sh` PASS, `build-containers.sh --check-module --force` (11 arches) and
`gate-optional-build.sh` SKIP PASS.  Gate evidence recorded on tree `0fe53d25116996fc944bab6c54f8cc39840997c0` for
`gate-cache-ram`, `gate-cache-disk`, `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-server-text-reuse`,
`gate-kv-admit`, `gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests` and
`build-containers-check-module`.

## 261227.012 (r664) -- release actions: release v20-9c6a37dab-r664 tagged/pushed, fork rdna-boosts refreshed, issue #669 answered and closed; container publish owed

**Release actions.**  Integration commit `8b08f85ce439b5605d5ca04af608403978edeb8c` on `main` tagged annotated
**`v20-9c6a37dab-r664`** (tag object `3d18c8041a75732a162fcf5530049738e94d3125`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r664` -> `8b08f85c` / `3d18c804`).
`scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree
`5387577617c48b9819f453cb226ede5f13277d10` match, applied tip `1bc750ab7` == `release.json.tip`; force-with-lease
push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `fe4ddc0af -> 1bc750ab7`); `gh api
repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `1bc750ab7e39f22b701addabbbaf6a4098685238` and tree
`5387577617c48b9819f453cb226ede5f13277d10`.  `~/llama.cpp` left on branch `rdna-boosts` at `1bc750ab7` with
`build-rocm` built at that tree (whole-set `all` rc 0); gfx1100 (`fingon`) and gfx1151 (`halo`) applied the release
tree via `scripts/apply-all.sh`, whole-set builds rc 0 and coherence `0fcee4c7c9cb` / `7e6229b260f6`.  Gate
evidence recorded on tree `5387577617c4...` for `gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols` and
`check-offline-tests`.

**Issue #669 reply and close.**  Replied with the two fixes (`LLAMA_NEMOCHONK_STEP3` bit 0 2048-token floor and
`GGML_SCHED_SPLIT_AFTER_DOWN` name-based down detection plus pool-backed skip), the measured 425.9 -> 557.7 t/s
Flash-Next recovery and exactness/validation results:
https://github.com/stew675/llama-cpp-rdna-boosts/issues/669#issuecomment-8123107016 (reply posted without em
dashes); issue CLOSED.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r664` (present
`full-rocm-10.2`, `full-rocm-10.2-9c6a37dab`, `rocm-10.2` and `latest` at old sha `122e31bb4cf2`; missing
`full-rocm-10.2-v20-9c6a37dab-r664`, `rocm-10.2-v20-9c6a37dab-r664` and module coverage of the release-tagged full
image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run
`--verify-only` after the worker reports.

## 261227.011 (r664) -- issue #669 fixed (blocks `0012` + `0019`): STEP3 stage-first width floor and split-after-down restricted to pinned-master staging with name-based down detection; release v20-9c6a37dab-r664 prepared

**Issue and mechanism.**  GitHub issue #669 (`@DanoPTT`, 1 x R9700 gfx1201, NemoChonk UD-Q4_K_XL + Flash-Next
UD-IQ4_XS, `--host-experts pool -ncmoe 40/47 --load-mode auto --lazy-mode on -c 262144 -np 2 --kv-unified -b/-ub
8192`) reported two defaults promoted at r656 as prefill regressions:
- `LLAMA_NEMOCHONK_STEP3` bit 0 (stage the first wide graph): on a 444-token Flash-Next request it staged the whole
  host table set for a tiny compute.  Reproduced on gfx1201 with the reporter's exact server config (58-token
  first request then 460 tokens): pre-fix default **65.1 / 425.9 t/s** vs `LLAMA_NEMOCHONK_STEP3=0` **73.6 /
  552.4 t/s**.  Fix (block `0012`, `sched_stage_exposure_decides`): stage-first requires the first wide graph to be
  at least **2048 tokens**; fixed default reads **74.7 / 557.7 t/s** (+30.9 % on the 460-token request, matching the
  reporter's 102 -> 156 t/s).  Bit 1 (tail gather) unchanged.
- `GGML_SCHED_SPLIT_AFTER_DOWN`: two defects.  (1) brian's follow-up (`issuecomment-8122290123`): the down table
  was recognised by `K > N`, but Flash-Next has `n_ff < n_embd` (640 vs 2560), so gate/up tables matched and the
  real down table did not; fixed to the `ffn_down` tensor name (about 18 % prefill loss at 13.9k).  (2) The split
  regressed the pool-backed host-expert path (~35 % NemoChonk on the reporter's box): the split now requires the
  staging pipeline and a non-pool-backed (pinned) host master (`moe_cache_pool_backed() == false`).  On the
  pool-backed compute graph the `split-after-down prefetch` line is gone; the pinned-master arm still logs 28 down
  splits and reads the same greedy text as `=0` (`109 chars sha=faa959fc2aed`).  The reporter's 35 % NemoChonk split
  regression did not reproduce on this box's faster PCIe 5 fill (~50 GB/s link; pre-fix default server 15.2k read
  4079/4095 t/s), so the fix is the path restriction plus the name fix, with the reporter's evidence recorded.

**Placement and records.**  No block added, renumbered or retired; no new env var, option, `#define` or numeric
register row.  Block `0012` carries the 2048-token stage-first threshold (its `sched_stage_exposure_decides` lines);
block `0019` carries `ggml_backend_sched_split_graph`'s split-after-down lines (the r656 note named `0012`; current
line ownership is `0019`).  Both block commit messages carry the r664 note.  `patches/` and
`rdna-boosts-all.patch` regenerated; release `v20-9c6a37dab-r664`, tree
`5387577617c48b9819f453cb226ede5f13277d10`, derived tip `1bc750ab7`.

**Validation (tree `5387577617c48b9819f453cb226ede5f13277d10`, derived tip `1bc750ab7`, release
`v20-9c6a37dab-r664`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace
OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 0 debt,
numeric register 63 rows); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS
(4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS** (base Qwen3.8-27B Q8_0
rocm-10.2, journal clean); whole-set `all` build rc 0 at the release tree on gfx1201, gfx1100 (`fingon`) and
gfx1151 (`halo`); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU), gfx1100 9B
`116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; NemoChonk UD-Q4_K_XL default vs
`LLAMA_NEMOCHONK_STEP3=0` and pinned split on/off all `109 chars sha=faa959fc2aed`.  Records:
`patches/README.md` 261227.011; `INVARIANTS.md` r664; `CONTRIBUTORS.md` issue #669 (`@DanoPTT`, `@briansp2020`);
`benchmarks/2026-12-27-issue669-split-after-down-step3.md`; `DIAGNOSTIC.md` §70; `scripts/numeric-defaults.tsv`
`r656-nemochonk-step3-staging` / `r656-nemochonk-split-after-down`.

## 261227.010 (r663) -- release actions: release v20-9c6a37dab-r663 tagged/pushed, fork rdna-boosts refreshed; container publish owed

**Release actions.**  Integration commit `59e149e46cba97e59ed55a1ddab845ebe7f81ed3` on `main` tagged annotated **`v20-9c6a37dab-r663`** (tag object
`8f6b87ba787bbf8df1dbe32876c7374eb72b6807`) and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r663` ->
`59e149e4` / `8f6b87ba`).  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`,
tree `0e481ed60689f90ed7303c5452b7f9ab5f9da32a` match, applied tip `fe4ddc0af` == `release.json.tip`; force-with-lease
push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `c0df3ced6 -> fe4ddc0af`); `gh api
repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `fe4ddc0af640662baaeca4b268e5761fd9ede39a` and tree
`0e481ed60689f90ed7303c5452b7f9ab5f9da32a`.  `~/llama.cpp` left on branch `rdna-boosts` at `fe4ddc0af` (tree
`0e481ed6...`) with `build-rocm` built at that tree; the dynamic-loading shape-B build `build-dl`/`build-gfx1036`/
`build-multi-ar` carries the same tree (`gfx1201` + `gfx1036`, module ABI 3).  No cross-arch whole-set rebuild was
run on `fingon`/`halo` this session; the changed allreduce/module source was cross-compiled in the module for
`gfx1036 gfx1100 gfx1151 gfx1201`.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r663` (present
`full-rocm-10.2`, `full-rocm-10.2-9c6a37dab`, `rocm-10.2` and `latest` at sha `122e31bb4cf2`; missing
`full-rocm-10.2-v20-9c6a37dab-r663`, `rocm-10.2-v20-9c6a37dab-r663` and module coverage of the release-tagged full
image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run
`--verify-only` after the worker reports.

## 261227.009 (r663) -- TODO #495 retired: the mixed-architecture all-reduce gets the shared q8ce 8-bit wire (module ABI 3, block `0016`); release v20-9c6a37dab-r663 prepared

**Decision and what landed.**  TODO #495 is resolved by implementation rather than deferred as an accepted
limitation: `GGML_CUDA_ALLREDUCE=q8ce` now works on a mixed-architecture `-sm tensor` split through the collective
module `libggml-multi-ar.so`.  The q8_0/Hadamard kernels moved from `ggml-cuda.cu` into the shared
`ggml/src/ggml-cuda/allreduce-q8.cuh`; the 2-rank single-exchange and N-rank reduce-scatter+all-gather q8 forms are
shared raw entries in `allreduce-hip.cu`, called by both the homogeneous q8ce chain and the module so the arithmetic
cannot drift.  Module **ABI 3** adds `ggml_multi_ar_set_wire(handle, 0|1)` (`GGML_MULTI_AR_WIRE_BF16`/`_Q8`); the
comm init selects q8 when `GGML_CUDA_ALLREDUCE=q8ce` (both mixed and the homogeneous `GGML_CUDA_AR_MODULE=force`
oracle), using the same tensor-size boundary as the homogeneous copy-engine arm
(`ggml_cuda_ar_ce_q8_min_bytes`: 131072 elements for 2-3 ranks, 262144 for 4+).  A shape q8 cannot represent
(`ne % 32 != 0`, too many ranks) logs once and downgrades to bf16.  `mixedce` has no cross-backend q8_0 add, so
without the module a mixed split prints one WARN (`cannot use the 8-bit wire ... using the bf16 wire`) and keeps
its bf16 wire -- a downgrade, never a failure.  No new env var/CLI option/block was added; the default stays bf16
and q8 remains opt-in lossy.

**Fold and patches.**  All six source paths folded into existing block `0016` (the module/mixed-comm layer):
`allreduce-q8.cuh` (new, the shared kernels), `allreduce-hip.cu` (the shared raw q8 forms), `allreduce.cuh`
(declarations), `allreduce-module.h` (ABI 3 + `set_wire`), `multi-ar.cu` (wire selector + q8 scratch/selection +
teardown census), `ggml-cuda.cu` (include, homogeneous q8ce calls the shared raw form, mixed/module-force init).
The chain was rebuilt minimally from `9c6a37dab` preserving the original ownership of blocks `0000`-`0015` and
replaying `0017`-`0300`; the r663 note is in block `0016`'s commit message.  `patches/` and
`rdna-boosts-all.patch` regenerated; `release.json` derived to **`v20-9c6a37dab-r663`**, tree
`0e481ed60689f90ed7303c5452b7f9ab5f9da32a`, tip `fe4ddc0af`.

**Fix along the way.**  `scripts/module-bytes-probe.cpp` read its result back through a default-stream copy with
only a device synchronise *after* the copy, racing the module's kernels on their own non-blocking streams: the
4 MB q8 arm returned the rank's input partial for blocks the kernel had not reached.  The probe now drains each
device before the readback (measured: 1,048,576/1,048,576 elements exact before/after; the pre-fix probe failed
the new q8 expectation).

**Gate 90 (`scripts/gate-mixed-q8-wire.sh`) PASS 34/34 on tree `0e481ed6...`.**
- Homogeneous 2 x R9700 oracle: `GGML_CUDA_ALLREDUCE=q8ce` (delivery) vs `GGML_CUDA_ALLREDUCE=q8ce
  GGML_CUDA_AR_MODULE=force` exactness KLD **-0.000000 / 100.000 %** at 2 ranks (single exchange) and
  **-0.000001 / 100.000 %** at 3 ranks (N-rank form; the 1e-6 run-to-run self-KLD is also present on the
  pre-change build, so the gate uses |KLD| <= 0.000002 / 100 %); q8 form and teardown censuses non-vacuous
  (`the 8-bit wire ran: 62 call(s)`), bf16 control silent, `AR_CE_SINGLE=0` logs `all-reduce: q8ce N-rank arm`.
- Mixed pair gfx1036 + gfx1201 (`HIP_VISIBLE_DEVICES=3,0`, `LLAMA_TENSOR_SPLIT_ALLOW_INTEGRATED=1`):
  `transport=multi-ar (libggml-multi-ar.so, ABI 3, q8ce 8-bit (LOSSY, opt-in) wire)`, q8 form line, q8 teardown
  N > 0, no decline/latch; bf16 control names `ABI 3, bf16 wire` and has no q8 line; `AR_CE_SINGLE=0` reaches the
  N-rank q8 form; `GGML_CUDA_AR_MODULE=0` prints the q8-unavailable WARN, `transport=mixedce`, bf16 census, exit 0.
- `scripts/gate-module-bytes.sh --wire q8` on the mixed pair: 1,048,576 q8 single-exchange elements,
  `ranks-identical differing=0`, `matched 1048576, neither 0 (worst |err| 0.000e+00)` against the exact CPU
  q8_0/Hadamard expectation; bf16 control PASS (65536 pipeline elements, `neither 0`).  GPU journal clean.

**Cost and rate.**  Mixed-pair prefill-logit cost (Qwen3.5-4B Q8_0, ctx 512 x 1, pin `ROCBLAS_USE_HIPBLASLT=0`):
mean KLD **0.000640 / 98.824 %** vs bf16 (base PPL 5.9856), inside 0.005 / 98.0 %.  Homogeneous dynamic-loading
build (`build-dl`, 2 x R9700, Qwen3.8-27B Q8_0, `-p 2048 -n 64 -r 3`): default pp2048 **2665.32**, `ce`
**2658.35**, `q8ce` **2724.09** (+2.2 % vs default, +2.5 % vs ce; tg64 flat 35.93 vs 36.07); module oracle
bf16 2641.76 vs q8 **2741.23** (+3.8 %, decode flat).  Mixed pair gfx1036+gfx1201 (4B Q8_0, `-p 512,2048 -n 64
-r 3`): bf16 pp512 210.00 / pp2048 204.18 / tg64 10.12 vs q8 209.03 / 203.48 / 10.14 -- the iGPU dominates that
pair (compute-bound), so its end-to-end rate is flat while the wire itself works.

**Validation (tree `0e481ed6...`, derived tip `fe4ddc0af`).**  `scripts/validate-set.sh` PASS (strict 21/21
fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung
reconciliation 0 unexplained / 5 new, hub churn 0, credit 0 debt, numeric policy 63 rows); whole-set `all` build
rc 0 (gfx1201) and module cross-compile for `gfx1036 gfx1100 gfx1151 gfx1201`; `check-shlib-symbols.sh` 16/16
(build-rocm) and 33/33 (build-dl); `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt);
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 3-GPU tensor
`111 chars sha=7e6229b260f6`; GPU journal clean.  Campaign records: `TODO.md` #495 retired; `INVARIANTS.md` r663;
`patches/README.md` 261227.009; `MANIFESTS.md` gate 90; `scripts/README.md`; `DIAGNOSTIC.md` §46;
`ENVIRONMENT.md` §6/§37; `HIGH-SPEED.md`; `BUILDING.md`; `CONTAINERS.md`; `benchmarks/2026-12-27-mixed-ar-q8-wire.md`.

## 261227.008 (r662) -- release actions: release v20-9c6a37dab-r662 tagged/pushed, fork rdna-boosts confirmed; container publish owed

**Release actions.**  Integration commit `a63d39834aa7a3dad545c347199c2fa889f00764` on `main` tagged
annotated **`v20-9c6a37dab-r662`** (tag object `21927968d7dac551acdfbe564b604fa752122c9c`) and pushed
to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r662` ->
`a63d3983` / `21927968`).  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base
`9c6a37dab`, tree `d43af4a86194377214d2a031c43d3793df15eb6e` match, applied tip `c0df3ced6` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts`
already at `c0df3ced6`, everything up-to-date); `gh api repos/stew675/llama.cpp/branches/rdna-boosts`
confirms sha `c0df3ced62c9164c6571fd169e9d494b7ed10131`.  `~/llama.cpp` left on branch `rdna-boosts` at
`c0df3ced6` (tree `d43af4a8...`) with `build-rocm` built at that tree; gfx1100 (`fingon`) and gfx1151
(`halo`) carry the same tree/build from r661.  No patch artifact changed (release carries the TODO #501
validation records and permanent opt-in decision, `release.json` release string only).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r662` (present
`full-rocm-10.2` / `full-rocm-10.2-9c6a37dab` / `rocm-10.2` / `latest` at sha `b0e26970ddc2`; missing
`full-rocm-10.2-v20-9c6a37dab-r662`, `rocm-10.2-v20-9c6a37dab-r662` and module coverage of the
release-tagged full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and
pushes them from the tag.  Re-run `--verify-only` after the worker reports.

## 261227.007 (r662) -- TODO #501 retired: CPU-miss MoE pool Linux validation complete; stays opt-in default OFF; release v20-9c6a37dab-r662 prepared

**Decision.**  The maintainer's decision, 2026-12-27: the CPU-miss MoE expert pool (`MOE_CPU_MISS_POOL`,
blocks `0001`/`0012`/`0016`) stays **opt-in, default OFF**; the default-on promotion is declined.  The
Linux matrix showed the mechanism is sound, faster and fault-free when active, but CPU and GPU arithmetic
are not bit-identical: active greedy text differs from the GPU path (gate 87 default/off `e378db26a5fb`
vs opt-in `0cc705e2ff62` on gfx1100), the reaching prefill-logit point is **0.001368 / 98.413 %**
(base PPL 7.7226, within limits but not exact), and the MTP verify/plain and auto/off texts can differ on
some shapes.  No delivery patch changed; the default-on experiment was reverted before recut.

**Linux validation (tree `d43af4a86194377214d2a031c43d3793df15eb6e`, derived tip `c0df3ced6`, release
`v20-9c6a37dab-r662`; gfx1201 / ROCm 10.2 unless named).**  Full record:
`benchmarks/2026-12-27-todo501-moe-cpu-pool-linux-validation.md`.
- `test-moe-cpu-pool` 12/12 + `--falsify` RC=1; gate 87 PASS on gfx1201 (default/off `e378db26a5fb`,
  opt-in armed, batches/jobs >0, timeouts/overflows 0, auto-oracle bench, all three fault arms 0-ULP,
  journal clean) and gfx1100 (`fingon`, default/off `0cc705e2ff62`, opt-in `e378db26a5fb`); gfx1151
  (`halo`) unit/falsify, 4B coherence `7e6229b260f6`, and 35B `auto` stays dormant (APU/GTT, no census).
- `gate-host-pool.sh` 60/60 (`83d058e8af9c`), `gate-moe-devremap-partial.sh` PASS (`16c01822b96f`,
  `submirror_repairs=445`), `gate-moe-promise.sh` PASS (`stale=2598`; fault `120/120`,
  `c16ca3874bc2`), `gate-moe-residency-repro.sh --quick` PASS (`86b796d314e3`, acceptance `0.68836`),
  `gate-mwr-exact.sh` PASS (`175fec3fe943`, scaled `6aa9a8265ab2`), canonical `gate-prefill-logits.sh`
  **0.000000 / 100.000 %** (base PPL 5.9322), reaching point **0.001368 / 98.413 %** (base PPL 7.7226),
  `check-offline-tests.sh` PASS (4 environment-exempt), `check-shlib-symbols.sh` 16/16,
  `check-gen-docs.sh` PASS.
- 32K/128K host-expert coherence with `auto` (q8_0 KV, Qwen3.6-35B-A3B UD-Q4_K_M, `-ncmoe 40`): gfx1201
  32K 1282 chars `c09a5aea57a2` (2181 t/s prompt, 40.4 t/s gen), 128K 1286 chars `50e795eaf2b0`
  (1644.5 / 38.9 t/s; off 1637.3 / 33.5 t/s); gfx1100 32K `8c1344310039`, 128K `986be89d8cc3`; all
  coherent, `gpu_timeouts=0`, `gpu_overflows=0`, `graph_invalidations=1` (teardown), no
  `l2_fence_fallbacks`, no GPU fault.
- `-sm layer`/`-sm tensor` 1/2/3-device matrix, 256/1024-token decode: auto faster in every arm
  (1 GPU +14.9/+15.4 %, 2 GPU layer +15.9/+19.3 %, 2 GPU tensor +6.4/+0.4 %, 3 GPU layer +5.0/+8.2 %,
  3 GPU tensor Q8_0 +9.3/+3.6 %), all `gpu_timeouts=0 gpu_overflows=0`; no short-run guard owed.
- Server: `gate-park-idle-slots.sh` PASS with auto on 1 GPU layer and 2 GPU tensor; `llama-server -np 4`
  four concurrent requests on 1 GPU layer, 2 GPU tensor and 3 GPU layer all complete coherently with
  `batches/jobs` and zero timeouts/overflows and clean journals (no co-batched text diff used).
- MTP embedded (Qwen3.6 UD-Q4_K_M) auto == off text 1 GPU `e048d3e5a9c9` (50.81 vs 46.91 t/s,
  acceptance 0.83871 vs 0.80717) and 2 GPU tensor `16fa4f15b3b8` (51.95 vs 50.51 t/s); sidecar
  (Qwen4 Q4_K_M + Q4_0 head) auto 53.84 vs off 50.34 t/s (1 GPU) and 63.62 vs 59.44 (2 GPU tensor), text
  moves on the active numeric arm as expected.  Prefill: 128K auto 71.34 s vs off 71.66 s (no regression);
  no separate prefill cap needed.
- Records: `TODO.md` #501 retired; `INVARIANTS.md` r662; `GREEDY-PURITY.md` §130; `ENVIRONMENT.md`/
  `DIAGNOSTIC.md` §69; `MANIFESTS.md` gate 87 and `scripts/README.md`; `scripts/numeric-defaults.tsv`
  `r642-moe-cpu-miss-pool`; `benchmarks/2026-12-27-todo501-moe-cpu-pool-linux-validation.md`;
  campaign moved to `archive/work/moe-cpu-overlap-r662/`; `wip/CAMPAIGNS.md` entry moved to archived.

**Release prepared.**  `release.json` names `v20-9c6a37dab-r662` with the unchanged patch set/tree
`d43af4a86194377214d2a031c43d3793df15eb6e` / tip `c0df3ced6`.

## 261227.006 (r661) -- release actions: release v20-9c6a37dab-r661 tagged/pushed, PR #667 answered, fork rdna-boosts refreshed; container publish owed

**Release actions.**  Integration commit `5be427d2ac1284fba80f040e6ef498851e9cf800` on `main` tagged annotated **`v20-9c6a37dab-r661`** (tag object `4c73f15a3e788e7f523f8f29aa8134b90fa9a2a7`) and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r661` -> `5be427d2` / `4c73f15a`).  PR #667 was merged into `main` first (`faa9c55e`) for the formal merged-PR acknowledgement.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `d43af4a86194377214d2a031c43d3793df15eb6e` match, applied tip `c0df3ced6` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `7b94f9c5d -> c0df3ced6`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `c0df3ced62c9164c6571fd169e9d494b7ed10131` and tree `d43af4a86194377214d2a031c43d3793df15eb6e`.  Gate evidence recorded for tree `d43af4a8...`: `gate-rdna-verify-step`, `gate-rdna-few-waves`, `gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests` and `build-containers-check-module` PASS.  `~/llama.cpp` left on branch `rdna-boosts` at `c0df3ced6` with `build-rocm` built at that tree (whole-set `all` rc 0); gfx1100 (`fingon`) and gfx1151 (`halo`) re-applied tree `d43af4a8...` via `scripts/apply-all.sh` (tip `c0df3ced6`), whole-set builds rc 0.

**PR reply.**  PR #667 answered with the integration summary (block 0007 fold, exactness and bit-hash verification, ROCm 10.2 per-launch measurements on gfx1201/gfx1100/gfx1151, gates and archive/credit): https://github.com/stew675/llama-cpp-rdna-boosts/pull/667#issuecomment-8120214417 (reply posted without em dashes).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r661` (present `full-rocm-10.2` / `full-rocm-10.2-9c6a37dab` / `rocm-10.2` / `latest` at old sha `4f330e312262`; missing `full-rocm-10.2-v20-9c6a37dab-r661`, `rocm-10.2-v20-9c6a37dab-r661` and module coverage of the release-tagged full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run `--verify-only` after the worker reports.

## 261227.005 (r661) -- contributor PR #667 integrated (block `0007`): few-row WMMA Q4_K/Q5_K scale multiply uses `ggml_cuda_mul_small`; release v20-9c6a37dab-r661 prepared

**Integration.** PR #667 (`@briansp2020`, `register`) was merged into `main` (`faa9c55e`) for the formal merged-PR acknowledgement, then folded into existing block `0007` (`ggml/src/ggml-cuda/mmq-few.cu`, `mmq_few_wmma_vec_dot_q45_K()`) in `v20-9c6a37dab-r661` (tree `d43af4a86194377214d2a031c43d3793df15eb6e`, derived tip `c0df3ced6`).  `float(C.x[v]*ls)` becomes `float(ggml_cuda_mul_small(C.x[v], ls))` (`__mul24` on HIP, plain multiply on NVIDIA); the operands stay inside the signed 24-bit range (32 int8 products of at most 31: magnitude <= 126,976 < 2^17; 6-bit scale <= 63 < 2^6; product magnitude < 2^23), so the change is exact and bit-identical.  No block added, renumbered or retired; no new env var, CLI option, `#define`, hub header or numeric knob.  Block `0007`'s commit message carries the r661 note; patches `0007`..`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived.  Submission moved whole to `archive/work/pr-667-few-row-wmma-mul24-r657/` with `RESOLUTION.md`.

**Assessment of the PR.**  The mechanism and exactness argument are correct.  Direct GPU `MUL_MAT` output hashes at 9 and 16 columns (Q4_K/Q5_K, `LLAMA_TEST_SEED=12345`) are identical stock vs patched on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); the reaching ub16 prefill-logit point (Glimmer 1.5 30B UD-Q4_K_XL, `--ctx 64 --chunks 4 --ub 16`, pin `ROCBLAS_USE_HIPBLASLT=0`, base recorded from pre-change build `7b94f9c5d`, base PPL 10.5448) reads **0.000000 / 100.000 %**, and canonical `gate-prefill-logits.sh` reads **-0.000000 / 100.000 %**.  `test-backend-ops perf` at 79872x6656, 9/12/16 columns: gfx1201 Q4_K -5.7/-5.5/-6.0 %, Q5_K -3.9/-4.3/-4.3 %; gfx1100 (ROCm 10.2) Q4_K -3.9/-4.1/-3.8 %, Q5_K -1.6/-1.9/-1.8 %; gfx1151 flat (Q5_K >8 columns does not take WMMA there) and <=8 columns unchanged on every arch.  The contributor's gfx1100 ROCm 10.1 numbers (-7 % Q4_K, -4..-5 % Q5_K) reproduce in direction; the delta here is smaller, matching the faster stock absolute times on ROCm 10.2.  Whole-model `llama-bench -p 9,12,16 -n 0` on Glimmer gfx1201 is noisy (two interleaved rounds: pp9 195/233 -> 240/246, pp12 282/324 -> 332/331, pp16 384/407 -> 417/423 t/s); the contributor disclosed no end-to-end measurement.

**Validation (tree `d43af4a86194377214d2a031c43d3793df15eb6e`, derived tip `c0df3ced6`, release `v20-9c6a37dab-r661`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 249 rows / 0 debt, numeric register 63 rows); whole-set `all` build rc 0 at tree `d43af4a8` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); gates 80 and 85 PASS on all three (few-row WMMA census/switch controls, `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl and derived-FA subsets on/off, width probe P=4096 identical arm hashes, DFlash2 W=16 greedy text `9c7d38614880` identical on/off, journal clean); full `test-backend-ops test -b ROCm0 -o MUL_MAT` **3796/3796** on gfx1201 and gfx1100; canonical `gate-prefill-logits.sh` **-0.000000 / 100.000 %** (NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512 --chunks 2 --ub 2048`, pinned) and reaching ub16 point **0.000000 / 100.000 %** (base PPL 10.5448); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `check-gen-docs.sh` PASS, `check-shlib-symbols.sh` 16/16, `check-offline-tests.sh` PASS (4 environment-exempt), `check-windows-paths.sh`, `check-windows-portability.sh`, `check-system-headers.py`, `check-macro-brace-init.py`, `check-tree-hygiene.sh`, `check-rung-file-sets.py` PASS, `build-containers.sh --check-module` (11 arches) and `gate-optional-build.sh` SKIP.  Gate evidence recorded on tree `d43af4a8` for `gate-rdna-verify-step`, `gate-rdna-few-waves`, `gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests` and `build-containers-check-module`.  Records: `patches/README.md` 261227.005, `INVARIANTS.md` r661, `CONTRIBUTORS.md` PR #667, `scripts/numeric-defaults.tsv` `r661-few-row-wmma-mul24`, `benchmarks/2026-12-27-pr667-few-row-wmma-mul24.md`, `benchmarks/README.md`, `wip/CAMPAIGNS.md`.

## 261227.004 (r660) -- release actions: release v20-9c6a37dab-r660 tagged/pushed, PR #666 answered, fork rdna-boosts refreshed; container publish owed

**Release actions.**  Integration commit `bca40ad1177192690b437fa1b4c1eebd97751bf8` on `main` tagged annotated **`v20-9c6a37dab-r660`** (tag object `c605b341c5868def09f56c6ac13f17695ea24b38`) and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r660` -> `bca40ad1` / `c605b341`).  PR #666 was merged into `main` first (`4fd34f19`) for the formal merged-PR acknowledgement.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `dd3dec988ebb718113901efdf5326fbc885f6e81` match, applied tip `7b94f9c5d` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `2580f1885 -> 7b94f9c5d`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `7b94f9c5dd10757bbdf893e53a3eec9fa53441cf` and tree `dd3dec988ebb718113901efdf5326fbc885f6e81`.  Gate evidence recorded for tree `dd3dec98...`: `gate-cache-ram`, `gate-cache-disk`, `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-server-text-reuse`, `gate-kv-admit`, `gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests` and `build-containers-check-module` PASS.  `~/llama.cpp` left on branch `rdna-boosts` at `7b94f9c5d` with `build-rocm` built at that tree (whole-set `all` rc 0); gfx1100 (`fingon`) and gfx1151 (`halo`) applied tree `dd3dec98...`, whole-set builds rc 0 and coherence `0fcee4c7c9cb` / `7e6229b260f6`.

**PR reply.**  PR #666 answered with the integration summary (block 0016 fold, `take()` reuse census, text-reuse multi-slot adaptation) and validation results: https://github.com/stew675/llama-cpp-rdna-boosts/pull/666#issuecomment-8119044787 (reply posted without em dashes).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r660` (present `full-rocm-10.2` / `full-rocm-10.2-9c6a37dab` / `rocm-10.2` / `latest` at old sha `4f330e312262`; missing `full-rocm-10.2-v20-9c6a37dab-r660`, `rocm-10.2-v20-9c6a37dab-r660` and module coverage of the release-tagged full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run `--verify-only` after the worker reports.

## 261227.003 (r660) -- contributor PR #666 integrated (block `0016`): a restored prompt stays in the prompt cache while its slot runs; release v20-9c6a37dab-r660 prepared

**Integration.** PR #666 (`@briansp2020`, `register`) was merged into `main` (`4fd34f19`) for the formal merged-PR acknowledgement, then folded into existing block `0016` (`tools/server/server-slot-sched.cpp`, `tools/server/tests/unit/test_kv_keep_only_active.py`) in `v20-9c6a37dab-r660` (tree `dd3dec988ebb718113901efdf5326fbc885f6e81`, derived tip `7b94f9c5d`).  No block added, renumbered or retired; one new default-on kill switch `LLAMA_SERVER_CACHE_KEEP=0` (documented in `DIAGNOSTIC.md` §15), no CLI option, `#define`, arithmetic change or numeric register row.  `server_prompt_cache::load()` gives the slot `it_best->prompt.clone()` and splices the entry to the front of `states` (the first to be evicted), keeping its state buffers in the cache and counted against `--cache-ram`; the next save of the slot removes it when contained.  `take()` logs `prompt cache spare buffer reused` at `-lv 4`; `scripts/gate-cache-ram.sh` gains `keep` / `keepoff` arms (second request on one cached conversation arriving while the first slot runs: default restores 600/600 tokens, `=0` restores 0); `scripts/gate-server-text-reuse.sh`'s multi-slot isolation now requires no splice (`prompt_n > tail + 2`) rather than the exact full prompt, because with keep default on the shared prompt cache serves the entry the auto request just restored (measured `pin1 = 9` of `3058`, `tail = 5`).  The contributor's `test_restored_prompt_serves_second_request` is kept (with the fixture's env cleanup); submission moved whole to `archive/work/pr-666-prompt-cache-keep-restored-r657/` with `RESOLUTION.md`.  Block `0016` commit message carries the r666 note; `patches/0016`..`0300` and `rdna-boosts-all.patch` regenerated; `release.json` derived.  Records: `patches/README.md` 261227.003, `INVARIANTS.md` r660, `CONTRIBUTORS.md` PR #666, `MANIFESTS.md` gate 62, `scripts/README.md`, `DIAGNOSTIC.md` §15, `benchmarks/2026-12-27-pr666-prompt-cache-keep.md`, `wip/CAMPAIGNS.md` archived note.

**Validation (tree `dd3dec988ebb718113901efdf5326fbc885f6e81`, derived tip `7b94f9c5d`, release `v20-9c6a37dab-r660`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 1 new env, hub churn 0, credit 66 handles / 247 rows / 0 debt, numeric register 62 rows); whole-set `all` build rc 0 at derived tip `7b94f9c5d` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`), each applying tree `dd3dec988ebb718113901efdf5326fbc885f6e81`; `gate-cache-ram.sh` full PASS (5 arms: `limit` worst 2016.4/2048 MiB, `evict` 983.6/1024 MiB with 28 evictions, `reuseoff` 1622.6/2048 MiB, reuse census 5/7/0, `keep` `cache_n=600 prompt_n=3`, `keepoff` `cache_n=0 prompt_n=603`, journal clean); `gate-cache-disk.sh` PASS 18/18; `gate-park-idle-slots.sh` PASS (3-GPU tensor default: 8 park / 6 unpark, post-concurrency compaction, E == lazyoff, journal clean); `gate-ckpt-reuse.sh` PASS (3 restored kept, 5 vs 8 created, A1-A4 identical); `gate-server-text-reuse.sh` PASS 20/20; `gate-kv-admit.sh` PASS (10 prompt-cache restores); canonical `gate-prefill-logits.sh` **-0.000000 / 100.000 %** (NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512 --chunks 2 --ub 2048`, pinned, base `r657-prefill-r656.kld`, journal clean); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `check-gen-docs.sh` PASS, `check-shlib-symbols.sh` 16/16, `check-windows-paths.sh` (8165 paths), `check-windows-portability.sh`, `build-containers.sh --check-module` (11 image arches), `gate-optional-build.sh` SKIP (0 optional artifacts) and `check-offline-tests.sh` PASS (4 environment-exempt).  Gate evidence recorded on tree `dd3dec988ebb...` for `gate-cache-ram`, `gate-cache-disk`, `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-server-text-reuse`, `gate-kv-admit`, `gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests` and `build-containers-check-module`.

## 261227.002 (r659) -- release actions: release v20-9c6a37dab-r659 tagged/pushed, fork rdna-boosts refreshed, issue #668 answered and closed; container publish owed

**Release actions.**  Integration commit `8cdbdf4cd68550a4ce889e6d088c797d9858a316` on `main` tagged annotated **`v20-9c6a37dab-r659`** (tag object `19b8bba27a503164f53ac3425a196bdac9c32fee`) and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r659` -> `8cdbdf4c` / `19b8bba2`).  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `9dc4b25ed16414e8d4f1988fda0c331a4810b83f` match, applied tip `2580f1885` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `1458c6e73 -> 2580f1885`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `2580f188570beba65831bfc72e29a33bc526d54f` and tree `9dc4b25ed16414e8d4f1988fda0c331a4810b83f`.  Gate evidence recorded for tree `9dc4b25ed...`: `gate-prefill-logits` PASS (canonical point **0.001165 / 99.216 %** vs recorded r656 base, journal clean).  `~/llama.cpp` left on `rdna-boosts` at `2580f1885` with `build-rocm` built at that tree (whole-set `all` rc 0); gfx1100 (`fingon`) and gfx1151 (`halo`) whole-set builds rc 0 and Glimmer odd-batch census `dead=0` on both.

**Issue #668 reply and close.**  Replied with the root cause (`pool_stack_push` recorded the requested size rather than the pool's `actual_size`), the fix, reproduction numbers and cross-arch validation: https://github.com/stew675/llama-cpp-rdna-boosts/issues/668#issuecomment-8118555493 (reply posted without em dashes); issue CLOSED.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r659` (present `full-rocm-10.2` / `full-rocm-10.2-9c6a37dab` / `rocm-10.2` / `latest` at old sha `4f330e312262`; missing `full-rocm-10.2-v20-9c6a37dab-r659`, `rocm-10.2-v20-9c6a37dab-r659` and module coverage of the release-tagged full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run `--verify-only` after the worker reports.

## 261227.001 (r659) -- issue #668 fixed (blocks `0000`/`0006`/`0012`/`0014`/`0016`): `pool_stack_push` records the pool's `actual_size`; patch whitespace warnings are now a release gate; release v20-9c6a37dab-r659 prepared

**Issue and mechanism.** GitHub issue #668 (`@geekyjackson`, gfx1100, Muse-Glimmer-1.5-30B UD-Q4_K_XL + DFlash, `-c 196608 -b 2048 -ub 2048`): odd-sized prefill batches accumulated 131 dead pool allocations (1522.6 MiB at batch 923, 3343.7 MiB at 2027) and OOM'd in `q8_1_cache_get`; `GGML_CUDA_MMB_KQUANT_I8=0` avoided it.  `pool_stack_push` stored the requested byte count while the pool rounds allocations to its own extent (`ggml_cuda_pool_vmm` 128 B, legacy look-ahead, wide band the request) and returns `actual_size`; `is_newest()` compares `ptr + size` with the pool top and `free()` uses `actual_size`.  The MMB k-quant activation cache's `total_bytes` (`align256(T*K) + (K>>6)*T*8` = `7488*T` at K=6656) leaves 64 B mod 128 for odd `T`, so killed cache blocks failed `is_newest()` and stayed dead until graph end.  All five `pool_stack_push` sites now pass `buf->actual_size`: `mmb_fp8_act_acquire` (`0006`), `hyperconn.cu` base copy (`0012`), `bf16_src1_cache_put` + the contract comment (`0014`), `mmb_cache_insert` and `ggml_cuda_mmb_slot_reserve` (`0016`).  The reporter's suggested `actual_size` fix is confirmed.

**Patch whitespace gate.** Block `0000`'s tree added a trailing blank line to `ggml/src/ggml-cuda/gated_delta_net_chunked_bf16.cu`, making `git am` print `warning: 1 line adds whitespace errors` (`new blank line at EOF`) on every apply.  The block now adds the file without it (block `0005`'s hunk context follows).  New `scripts/check-patch-whitespace.sh` checks every commit diff with `git -c core.whitespace=blank-at-eol,blank-at-eof,space-before-tab diff --check`; wired into `validate-set.sh` as check 15 and into `make-patches.sh` before it overwrites `patches/`; scripts/README updated.

**Validation (tree `9dc4b25ed16414e8d4f1988fda0c331a4810b83f`, derived tip `2580f1885`, release `v20-9c6a37dab-r659`).**  Reproduced on gfx1201 with Glimmer 1.5 30B UD-Q4_K_XL: pre-fix 859-token prompt (146 + 709 odd graphs) read `POOL_STACK_CENSUS dev=0 live=2 dead=139/1210.1 bytes=1230.3 MiB | ... mmb=2/20.3`, fixed read `dead=0/0.0 bytes=20.3 MiB`; an even 960-token prompt (810-token second graph) read dead=0 pre-fix.  Default and `GGML_CUDA_MMB_KQUANT_I8=0` read one Glimmer greedy text (`72 chars sha=11feb1a77b52`); coherence Qwen3.5-4B `111 chars sha=7e6229b260f6`; canonical prefill-logit gate vs the recorded r656 base **0.001165 / 99.216 % PASS** (NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512 --chunks 2 --ub 2048`, pinned, journal clean); `scripts/validate-set.sh` PASS (strict 21/21, whitespace check 15, closure 17 within ratchet 32, block syntax 73 within 76, hub churn OK, credit 0 debt, numeric register 62 rows); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); whole-set `all` build rc 0 on gfx1201.  Whole-set `all` build rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`) too; the same Glimmer 859-token prompt (odd 709-token graph) read `dead=0/0.0 bytes=20.3 MiB` on all three arches; coherence unchanged (gfx1201 4B `111 chars sha=7e6229b260f6`, gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`).  Records: `patches/README.md` 261227.001; `INVARIANTS.md` r659; `CONTRIBUTORS.md` issue #668; `benchmarks/2026-12-27-r659-pool-stack-actual-size.md`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
