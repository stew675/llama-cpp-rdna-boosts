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

## 261226.029 (r658) -- release actions: PR #665 merged/answered, release v20-9c6a37dab-r658 tagged/pushed, fork rdna-boosts refreshed; container publish owed

**Release actions.**  Integration commit `2e56081348a097b2b6f375a3c68db563465b95c7` on `main` tagged annotated **`v20-9c6a37dab-r658`** (tag object `1fdc92c41f515a4b241041c2128eef06e1d514ee`) and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r658` -> `2e560813` / `1fdc92c4`).  PR #665 was merged into `main` first (`a98d1ff4`) for the formal merged-PR acknowledgement.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `9fd90179aa796b766249b17c967f6945e35de01b` match, applied tip `1458c6e73` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `ed9f71fc4 -> 1458c6e73`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `1458c6e7365a7af9c3ba17fb32664abdebe2e210` and tree `9fd90179aa796b766249b17c967f6945e35de01b`.  Gate evidence recorded for tree `9fd90179...`: `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-state-pipe`, `gate-prefill-logits` PASS.  `~/llama.cpp` left on branch `rdna-boosts` at `1458c6e73` with `build-rocm` built at that tree (whole-set `all` rc 0).

**PR reply.**  PR #665 answered with the integration summary (adapted read-ahead cap, scratch buffers, block layering, test case) and validation results: https://github.com/stew675/llama-cpp-rdna-boosts/pull/665#issuecomment-8111461557 (reply posted without em dashes).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r658` (present `full-rocm-10.2` / `rocm-10.2` / `latest` at old sha `005d6ee152a4`; missing `full-rocm-10.2-v20-9c6a37dab-r658`, `rocm-10.2-v20-9c6a37dab-r658` and the module coverage of the release-tagged full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run `--verify-only` after the worker reports.

## 261226.028 (r658) -- contributor PR #665 integrated (blocks `0012` + `0014`): out-of-order unified-KV compaction moves cells in bulk; release v20-9c6a37dab-r658 prepared

**Submission.** GitHub PR #665 (`@briansp2020`, register) packages `wip/kv-park-bulk-move-r656`: when two unified-KV slots overlap and one continues alone, `seq_compact()`'s general-permutation branch moved one cell at a time (a synchronous copy per layer and K/V tensor per cell; their Flash-Next UD-IQ4_XS 2x R9700 logs show ~250 s pauses at ~65K).  The PR adds `cells_move()` (read each tensor's rows once, reorder in host memory, write once), `llama_kv_cells::mv(src, dst)` bulk metadata move, a 32-block threshold in `park_move()`, and removes the scratch-cell full-cache refusal.  Their arms: `gate-park-idle-slots.sh` PASS with UD-IQ4_XS on 2 GPU, 46 checked compactions with a test-only row checker (row/pos/other OK, 0 faults), 73 s -> ~2 s first token at 18.7K tokens.

**Assessment (accuracy of claims).** The defect and mechanism are as described: pre-fix `seq_compact()` moved one cell per `park_move(...,1)` on the non-monotonic path and `-sm tensor` makes each a host round trip; their logs are internally consistent with that path.  Locally (gfx1201 / ROCm 10.2, Qwen3.8-27B IQ4_NL q8_0) a monotonic 5 260-cell compaction needing 44 block copies (crossing 32) measured baseline -> patched: 1 GPU 0.266 -> 0.262 s, 2-GPU layer 0.315 -> 0.311 s, 2-GPU tensor 0.527 -> 0.339 s -- neutral on 1 GPU / layer, a clear win on tensor split, so 32 was kept.

**Integration.** Folded by line ownership into existing blocks (no block added/renumbered/retired, no new env var/CLI option/define/arithmetic): block `0012` carries `cells_move()`/`mv()`/the `park_move` threshold/`seq_compact` rework and the `tests/test-kv-cache.cpp` bulk-mv metadata case; block `0014` adds `cells_move()`'s `kv_pool_invalidate()` call beside `park_move()`'s (closure stays 17 within ratchet 32).  Polish: read-ahead capped at `2 * n` moved rows (fallback to consecutive ranges when scattered) and uninitialised `unique_ptr<uint8_t[]>` scratch buffers.  Block `0012`/`0014` commit messages carry the r658 note; `CONTRIBUTORS.md` PR #665 row; submission moved whole to `archive/work/pr-665-kv-park-bulk-move-r656/` with `RESOLUTION.md`; `patches/README.md` 261226.028; `INVARIANTS.md` r658; `benchmarks/2026-12-26-pr665-kv-park-bulk-move.md`; `wip/CAMPAIGNS.md` archived note.  PR #665 merged into `main` (`a98d1ff4`) before the integration commit for the formal merged-PR acknowledgement.

**Validation (tree `9fd90179aa796b766249b17c967f6945e35de01b`, derived tip `1458c6e73`, release `v20-9c6a37dab-r658`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 0 debt, numeric register 62 rows, Windows/macro/system-header/tree-hygiene OK); whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); `gate-park-idle-slots.sh` PASS on 3-GPU tensor default (8 park / 6 unpark, post-concurrency compaction traced 2 moves, E == lazyoff, journal clean), 1-GPU tensor q8_0 / 27B IQ4_NL and 2-GPU layer q8_0 / 27B IQ4_NL (journal clean); `gate-ckpt-reuse.sh` PASS (3 restored kept, 5 vs 8 created, A1-A4 identical, journal clean); `gate-state-pipe.sh` PASS (7 arms, 5/5 cycles identical, banded 28 bands); `gate-prefill-logits.sh` **-0.000000 / 100.000 %** (base r657, NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512 --chunks 2 --ub 2048`, pinned, journal clean); `test-kv-cache` rc 0 on all three arches; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `check-gen-docs.sh`, `check-shlib-symbols.sh` (16/16), `check-windows-paths.sh`, `check-windows-portability.sh`, `build-containers.sh --check-module` (11 image arches) and `check-offline-tests.sh` PASS.  (The initial gfx1151 check failed because `halo`'s `~/bin/build-llama-rocm` predated r649's ccache depend-mode update and reused stale objects; updating the script to the current flags and a clean rebuild passes the same tree with the same 4B hash -- no delivery code fix was needed.)  Gate evidence recorded on tree `9fd90179aa796b766249b17c967f6945e35de01b` for `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-state-pipe`, `gate-prefill-logits`.

## 261226.027 (r657) -- release actions: release v20-9c6a37dab-r657 tagged/pushed, fork rdna-boosts refreshed; container publish owed

**Release actions.**  Integration commit `f0742fbae87458d35663009e00f22079a689f588` on `main` tagged annotated
**`v20-9c6a37dab-r657`** (tag object `c72f6d16082bd966dc67ed3447c7e55ef698745e`) and pushed to `origin main` +
tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree
`8a2ff8c941a86ca008bf43b49a8503e7f63ff2be` match, applied tip `ed9f71fc4` == `release.json.tip`; force-with-lease
push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `73de104ef -> ed9f71fc4`);
`gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha
`ed9f71fc4c4b0b786463f072e811b7e5c8de9b2a` and tree `8a2ff8c941a86ca008bf43b49a8503e7f63ff2be`.  `~/llama.cpp`
left clean on `rdna-boosts` at `ed9f71fc4` with `build-rocm` rebuilt at that tree (whole-set `all` rc 0).
Gate evidence recorded in the ledger for tree `8a2ff8c9...`: `gate-prefill-logits` PASS (NemoChonk MXFP4
2-device tensor `--kv q8_0 --ctx 512 --chunks 2 --ub 2048`, **-0.000000 / 100.000 %** vs the r656 base) and
`gate-nemochonk-tensor-split` PASS (gate 74; hashes `7237543b6dda` / `7c30b7613866` / `d6b95785f1b4`).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r657` (present
`full-rocm-10.2` / `rocm-10.2` / `latest` at old sha `96b93d179d72`; missing
`full-rocm-10.2-v20-9c6a37dab-r657`, `rocm-10.2-v20-9c6a37dab-r657` and the module coverage of the
release-tagged full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes
them from the tag.  Re-run `--verify-only` after the worker reports.

## 261226.026 (r657) -- NemoChonk deep-context decode cliff: filtered indexer narrowed to prefill widths + decode/verify dense top-k mask fallback (block `0012`)

**What changed (block `0012` only, no new block/env var/option/numeric row/TODO).**  Two delivery-introduced
defects from the r656 NemoChonk promotion (`src/models/nemochonk.cpp` `build_indexer_top_k`,
`src/llama-graph.cpp` `build_attn`; both lines owned by block `0012`, not upstream base `9c6a37dab`):
(1) the fused filtered indexer op launches `ceil(n_tokens/8)` blocks (8 tokens per block, one warp per row),
so decode `n_tokens=1` ran one block per DSA layer serially over the whole KV cache (isolation at 65K:
default 19.3 t/s vs `LLAMA_NEMOCHONK_FILTERED_INDEXER=0` 61.4 t/s).  The fused op now runs only for prefill
widths `tokens >= 64`; narrow batches (decode/verify/short tails) use the dense reference indexer + generic
`top_k`.  (2) `build_attn` set `sparse_topk` at every width, but the q8_0 dense tile fallback ignores it
(RDNA4 sparse MMA requires `ncols >= 16`), so decode attended with the causal mask only.  The direct sparse
path is now taken only for `n_tokens > 8`; decode/verify builds the existing dense top-k mask fallback and
clears `attn_sparse_topk`.

**Measurements (NemoChonk MXFP4, 2 x R9700 `-sm tensor`, q8_0 KV, `llama-bench -p 0 -n 64 -d N -r 1 -b/-ub 4096`).**
Before -> after: d0 80.5 -> 84.3 t/s, d16384 41.1 -> 68.5 t/s, d65536 19.6 -> **64.4 t/s**, d131072 -> **57.1 t/s**.
Plain == MTP-3 (`--spec-draft-n-max 3`) 8K pinned text `89 chars sha=d7202f8ede4d`; default == dense reference
(`LLAMA_NEMOCHONK_SPARSE_ATTN=0`) same hash.  Prefill-logit point vs r656 base (MXFP4 2-device tensor,
`--kv q8_0 --ctx 512 --chunks 2 --ub 2048`, pinned): **-0.000000 / 100.000 %** (1024 tokens, journal clean).
Gate 74 `gate-nemochonk-tensor-split.sh` **PASS** (3-device Q8 plain/MTP `7237543b6dda`, rollback clamp;
2-device Q4 default/all-off `7237543b6dda`, MTP-3 `7c30b7613866`, all censuses/kill switches; Q6_K MTP-3
`d6b95785f1b4`; no GPU faults).  Server smoke with the exact `runme` flags (2-device tensor, 131K, unified KV,
checkpoints, cache-ram 0) health ok + completion 8 tokens clean.  `validate-set.sh` PASS (strict 21/21, tree
`8a2ff8c941a86ca008bf43b49a8503e7f63ff2be`, rung 0 unexplained / 4 allowed rows, closure 17 within 32, block
syntax 73 within 76, hub churn OK, credit 0 debt, numeric register 62 rows); `check-rung-file-sets.py` 0
unexplained; `check-gen-docs.sh`, `check-shlib-symbols.sh` (16/16), `check-windows-paths.sh`,
`check-windows-portability.sh`, `check-credit.sh` PASS; coherence Qwen3.5-4B `100 chars sha=1c5d32ac537d`.
Block `0012` commit message carries the r657 note.  Release `v20-9c6a37dab-r657` (base `9c6a37dab`, derived
tip `ed9f71fc4`, tree `8a2ff8c941a86ca008bf43b49a8503e7f63ff2be`, 20+1 blocks).
Records: `benchmarks/2026-12-26-r657-nemochonk-decode-fix.md`; `patches/README.md` 261226.026;
`INVARIANTS.md` r657; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §70; `wip/nemochonk-prefill/MEASUREMENTS.md` §25.

## 261226.025 (r656) -- release actions: release v20-9c6a37dab-r656 merged/tagged/pushed, fork refreshed; container publish owed; campaign directory trimmed to post-promotion record

**Release actions.**  `wip/nemochonk-prefill` (tip `e6cb8a6c`, based on `origin/main` `75abc0d7` r655) was merged into `main` (`--no-ff`) as `f046b583` ("r656: NemoChonk prefill campaign subset promoted into the delivery (blocks 0000/0004/0005/0006/0007/0010/0012/0016); release v20-9c6a37dab-r656 prepared"), tagged annotated **`v20-9c6a37dab-r656`** (tag object `6c03892a`), and pushed to `origin main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-9c6a37dab-r656` -> `f046b583` / `6c03892a`; the tag-triggered `release.yml` packages the assets).  Whole-set `all` build on the shipped tree `a597a4b88d26eccda3db9ce0f240b45127350ee9` rc 0 (`~/bin/build-llama-rocm`).  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `a597...` match, applied tip `73de104ef` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`rdna-boosts` `b03bdd0ac -> 73de104ef`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `73de104efb647b962e4527f971383ac5f4b68530` and tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`.  The fork checkout `~/llama.cpp` is left on `rdna-boosts` at `73de104ef` with `build-rocm` built at that tree.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r656` (present: `full-rocm-10.2`, `rocm-10.2`, `latest` still at old sha `6fcd2248c7bd`; missing: `full-rocm-10.2-v20-9c6a37dab-r656`, `rocm-10.2-v20-9c6a37dab-r656` and module coverage of the release-tagged full image); the off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag.  Re-run `--verify-only` after the worker reports; the same owed state as r655.

**Campaign directory cleanup (promotion code is in delivery).**  Removed the historical WIP backup directory `wip/nemochonk-prefill/patches/` (29 files, 2.3 MB r655-base WIP cuts) and the spent `PROMPT-rebase-and-promote.md`; the old WIP cuts remain recoverable from git history (`5402d8124` / `24202254`, branch `backup/nemochonk-r655-wip`).  What remains in `wip/nemochonk-prefill/` is the documentation/evidence of what was done (`README.md`, `HANDOVER.md`, `MEASUREMENTS.md` §1-§24, `results/`, and the delivery record `benchmarks/2026-12-26-nemochonk-prefill-promotion.md`) plus the material for the remaining work (`PLAN.md`, `HANDOVER.md`, `prompts/`, `tools/`).  `README.md`, `HANDOVER.md`, `MEASUREMENTS.md` §24 and the `wip/CAMPAIGNS.md` row updated; the campaign stays **OPEN** for STEP 6 leftovers + STEP 7 (no archive move, no stub).  `CONTRIBUTORS.md` unchanged.

## 261226.024 (r656) -- NemoChonk prefill campaign subset promoted into the delivery (sparse attention, filtered indexer, RDNA4 MXFP4 grouped experts, GDN/STEP 6 folds, derived kq mask); campaign stays OPEN

**What changed (blocks `0000` + `0004` + `0005` + `0006` + `0007` + `0010` + `0012` + `0016`, no new block, no renumbering, no new CLI option, no `TODO.md` change).**  The maintainer approved folding the validated campaign subset from `wip/nemochonk-prefill/` into the delivery while keeping the campaign OPEN: **STEP 1** direct sparse top-k attention, **STEP 2** filtered/streamed lightning indexer + exact top-k, **STEP 3** prompt-pass staging fixes, **STEP 4/4b** RDNA4 exact MXFP4 grouped routed experts + tail-aware tiling (`BN=128/96/64/32`), **STEP 5 bits 0+2** prefill GDN front fold + q|k|v direct-store concat fusion, **STEP 6 bits 0-12** (routed activation Q8_1 cross-split cache, indexer masked-key skip, 128-thread GDN front, prefill hc read/write + RMS_NORM + BF16 src1 fusion, filter K-tile bound + half2 pre-dequant, split-after-down prefetch, narrow RDNA4 `rms_norm`, BV=32 rectangular GDN scan, prefill GDN tail fusion, KKT K-row LDS staging, FFN-act BF16 producer, fused prefill GDN conv + front), and the **derived causal kq mask** (+2 % host compute-buffer margin).  The refuted **STEP 4 bits 2/3** and **STEP 5 bit 1** are NOT promoted.  Releases: **`v20-9c6a37dab-r656`**, base `9c6a37dab`, derived tip `73de104ef`, tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`, 20 official + 1 temporary = 21 default blocks (`release.json` refreshed from the promoted chain `~/llama-recut7` `35d73316a` via `make-patches.sh`/`make-release.sh`).  Branch push only here; release tag/fork refresh not done in this entry.

**Defaults and numeric policy.**  Every promoted beneficial mechanism is default ON behind a named `FEATURE=0` kill switch (`DIAGNOSTIC.md` §70; `ENVIRONMENT.md` §70 pointer): `LLAMA_NEMOCHONK_SPARSE_ATTN`, `LLAMA_NEMOCHONK_FILTERED_INDEXER`, `LLAMA_NEMOCHONK_STEP3`, `GGML_CUDA_MMB_ROUTED_RDNA4`, `GGML_CUDA_FUSE_GDN_FRONT_PREFILL`, `GGML_CUDA_GDN_QKV_DIRECT`, `GGML_CUDA_MMB_ACT_Q8_XSPLIT`, `LLAMA_NEMOCHONK_INDEXER_MASK_SKIP`, `GGML_CUDA_GDN_FRONT_128T`, `GGML_CUDA_FUSE_HC_PREFILL_NORM`, `LLAMA_NEMOCHONK_DERIVED_MASK`, `LLAMA_NEMOCHONK_INDEXER_FILTER_OPT`, `GGML_SCHED_SPLIT_AFTER_DOWN`, `GGML_CUDA_RMS_NORM_NARROW`, `GGML_CUDA_GDN_SCAN_BV32`, `GGML_CUDA_GDN_TAIL_PREFILL`, `GGML_CUDA_GDN_KKT_STAGE_K`, `GGML_CUDA_FFN_ACT_BF16_PRODUCER`, `GGML_CUDA_GDN_CONV_FRONT_FUSE` (old WIP bitmask names are retired/unread).  `scripts/numeric-defaults.tsv` gains **one `family-switch` row** `r656-nemochonk-sparse-attn` (base PPL 6.5213, control PPL 6.5258, candidate 0.000589 / 98.852 %, same-kernel ub4096 control 0.000558 / 98.999 %; 32K KLD 0.000570 / 98.968 % vs dense r646 base, base PPL 6.2072; `GREEDY-PURITY.md` §132/§46) and **17 `exact` rows** (`r656-nemochonk-*`, each with its kill-switch text arm / campaign logits evidence); register now 62 rows (`check-numeric-policy.py` OK).  Retained diagnostics/censuses (`SPARSE_TOPK_CENSUS`, `INDEXER_TOPK_CENSUS`, `INDEXER_TOPK_FALLBACK`, `INDEXER_TOPK_DEBUG`, `STEP3_CENSUS`, `STEP5_CENSUS`, `STEP6_CENSUS`, `MXFP4_EXPERT_CENSUS`, `MXFP4_EXPERT_DEBUG`, `CONV_FRONT_DEBUG`) are catalogued in `DIAGNOSTIC.md` §70.

**Re-cut records.**  `patches/FILE-SET-RETIREMENTS.tsv` gains 4 rows scoped to `v20-9c6a37dab-r655`: three `env` LOSS rows for block `0012` (`LLAMA_GRAPH_REUSE_DISABLE`, `LLAMA_KV_ROWS_DISABLE`, `LLAMA_MOE_RANDOM_ROUTING` — retained upstream base context lines, not lost) and one `file` SHRUNK row for block `0003` `ggml/src/ggml-cuda/ggml-cuda.cu` (line ownership re-derived; block adds 8 lines where it added 26, same final content).  Closure reads **17** within ratchet 32 (was 9; the 8 added are pre-existing delivery-name inversions from line-ownership shifts: `GGML_ENV_STR` x2 in `0000`<-`0001`, `sched_pipe_choose_bufs` `0000`<-`0019`, `batch_has_pos_2d` `0000`<-`0001`, `ggml_backend_dev_implements_kq_derived` `0000`<-`0013`, `ggml_backend_dev_moe_cache_preflight` `0008`<-`0013`, `ggml_cuda_low_free_warn` `0012`<-`0015`; no new NemoChonk symbol and the ratchet is not raised).  Block syntax **73** within 76 (was 74); hub-header churn **OK** (5 hub headers real code changes; delivery-only declarations moved to `ggml-ext.h`).  Cross-backend consistency added: CPU reference `ggml_compute_forward_lightning_indexer_topk` + dispatch, RPC patch version 13 / assert 111, Meta split handler for `GGML_OP_LIGHTNING_INDEXER_TOPK`, `test-backend-ops` count 111 / group mapping, and `ggml-ext.h` includes in CPU/CUDA files.

**Validation on the promoted default tree** (built at `97dfba761` / tree `a597...`; logs `wip/nemochonk-prefill/results/step23-promote-*`): pinned 8K greedy text **`117 chars sha=77e8cc853f26`**, production-default 8K **`110 chars sha=c9756d944848`**; 8K/32K final-token logits vs §22 dumps **`mean_KLD=0.000000 same_top1=True maxabs=0.000000`**; 32K prefill-logit KLD gate vs r646 base `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld` **`0.000570 / 98.968 % PASS`**, GPU journal clean; §46 family-switch gate at `ctx 8192 chunks 1 ub 8192 control-ub 4096` **PASS** (base PPL 6.5213, control PPL 6.5258, candidate 0.000589 / 98.852 %, control 0.000558 / 98.999 %, journal clean); MTP 8K `--spec-type none` == `draft-mtp` (`--spec-draft-n-max 3 --spec-draft-p-min 0.05`, `-md` MTP head) **`77e8cc853f26`**; `test-recurrent-state-depth` **`PASS: total failures = 0`**; 299K pinned `sched_reserve` ROCm0 compute buffer **`4420.72 MiB`** (+580.8 MiB held `x_root` from conv+front alloc deps) + ROCm_Host **`491.09 MiB`**, auto-cache floor **`8225.3 MiB`**, final arena **`17502.6 MiB`** > floor, prompt eval **`1222.9 tok/s`** (baseline 1116.79, +9.5 %); decode `-n 1024` **`47.04/47.08 t/s`** unchanged; shipping-default `llama-bench` 32K **`4588.58 ± 13.27`** (r=2), 64K **`3941.25`**, 131K **`3216.28`** (single-rep session sanity consistent with §22's 4511.5 / 3976.6 / 3302.0 within spread).  Non-vacuity censuses (`-lv 4`, 8K pinned) print every promoted mechanism (`conv_front_fused`, `qkv_direct_store`, `sparse FA census ... mask=0.0 MiB derived=1`, `filter_opt`, `gdn_scan_bv32`, `kkt_stage_k`, `TAIL_PREFILL`, `ffn_act_bf16`, `gdn_front_b128`, `PREFILL_NORM`, `split-after-down`, `STEP3 pass census`, `MXFP4_EXPERT_CENSUS ... tiling=tail_32_64_96_128`); all 19 kill switches individually tested at 8K pinned (18 switches -> `77e8cc853f26`: the 17 exact mechanisms plus `LLAMA_NEMOCHONK_FILTERED_INDEXER=0`; `LLAMA_NEMOCHONK_SPARSE_ATTN=0` -> dense `113 chars sha=08925572e725`), all-off census arm prints zero promoted lines, and key-census suppression verified (`ROUTED_RDNA4=0` no MXFP4 census; `DERIVED_MASK=0` `mask=131.9 MiB derived=0`; `GDN_CONV_FRONT_FUSE=0` `mode=4095` no `conv_front_fused`; `SPARSE_ATTN=0` no sparse FA census).  `test-backend-ops -o FLASH_ATTN_EXT` sparse MQA case (head 256, MQA, q8_0, 8192 KV, nb 16) **1/1 PASS**; `-o LIGHTNING_INDEXER_TOPK` has no test-backend-ops case (the CPU reference exists).  `scripts/validate-set.sh` **PASS** (strict 21/21, tree `a597...`, tree match, rung 0 unexplained / 4 allowed rows, closure 17 within ratchet 32, block syntax 73 within 76, hub churn OK, credit 0 debt, numeric register 62 rows); `check-gen-docs.sh` **PASS**; `check-credit.sh` **PASS**; `check-rung-file-sets.py` **PASS**; `check-offline-tests.sh` **PASS** (`OFFLINE_TESTS=PASS`, 4 documented environment exemptions, 1 stale-cache refresh of `test-quant-type-selection`; log `wip/nemochonk-prefill/results/step23-promote-offline-tests.log`); `check-windows-portability.sh`/`check-macros` inside validate-set clean; GPU journal clean.

**Findings / open points (documented, no decision needed for this commit).**  (1) Unreachable refuted STEP 4 code (`compact_x`/`row_map`/mode bits 16+32; `ggml_cuda_nemochonk_mxfp4_expert_mode()` returns only 0/1) remains compiled in `mmb.cu`/`mmb.cuh` and is explicitly documented as non-promoted/unreachable in `patches/README.md`, `INVARIANTS.md` r656 and the benchmark record; stripping it is deferred so the validated tree stays byte-identical.  (2) Some inline campaign comments still say "WIP ... default off"; the actual shipped defaults are the named kill-switch table in `DIAGNOSTIC.md` §70 and `numeric-defaults.tsv` (no behaviour impact; comment cleanup deferred with the tree-identity rule).  (3) The +580.8 MiB 299K compute-buffer growth from the conv+front alloc deps stands (arena 17502.6 MiB > 8225.3 MiB floor); 64K A/B is noisy and the 131K indexer candidate distribution is still unmeasured.  (4) Campaign stays **OPEN** for STEP 6 leftovers + STEP 7; `wip/nemochonk-prefill/patches/` are historical WIP backups now (`MEASUREMENTS.md` §23, `README.md`, `HANDOVER.md`, `wip/CAMPAIGNS.md` row updated; no archive/move, no stub).  Records: `benchmarks/2026-12-26-nemochonk-prefill-promotion.md`; `patches/README.md` 261226.024; `INVARIANTS.md` r656; `GREEDY-PURITY.md` §132; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §70; `scripts/numeric-defaults.tsv` rows `r656-nemochonk-*`; `wip/nemochonk-prefill/MEASUREMENTS.md` §23.

## 261226.023 (r655) -- release actions: release v20-9c6a37dab-r655 tagged/pushed, fork refreshed; container publish owed

**Release actions.**  Integration commit `5afa1ed2` on `main` tagged annotated `v20-9c6a37dab-r655`
(`git ls-remote origin refs/tags/v20-9c6a37dab-r655` -> `e4c8bb3f2310a042547a194b0c4d8a62b558f140`, commit
`5afa1ed2` = integration commit) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`:
strict 21/21 apply at base `9c6a37dab`, tree `de2ca0be3fd4a010c9e234e7c6e64129886b31a2` match, applied tip
`b03bdd0ac` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`;
`gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha
`b03bdd0ac78a467cf9ff80b401f9d00e303f2bf2` and tree `de2ca0be3fd4a010c9e234e7c6e64129886b31a2`.

**Gate checks on the final tree.**  `scripts/check-shlib-symbols.sh` 16/16 resolved (85 stale sonames skipped);
`check-gen-docs.sh` PASS at `b03bdd0ac`; `check-windows-portability.sh` and `check-windows-paths.sh` PASS;
`check-system-headers.py` and `check-macro-brace-init.py` clean; `check-offline-tests.sh` PASS (4
environment-exempt); `scripts/validate-set.sh` PASS; full `test-backend-ops` and per-arch gates recorded in
261226.022.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3
missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r655` (missing
`full-rocm-10.2-v20-9c6a37dab-r655`, `rocm-10.2-v20-9c6a37dab-r655` and module coverage); the off-host
radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag.  Re-run `--verify-only` after
the worker reports.

## 261226.022 (r655) -- TODO #496 retired: r621's dense exact k-quant, routed MXFP4 and fused FFN-activation optimizations extended to RDNA3_0 and RDNA4

**What changed (blocks `0006` + `0012` + `0016`, no new block, no new env var/option).**  Dense exact per-32
Q4_K/Q5_K/Q6_K INT8-WMMA (`mmb_kquant_i8_supported_mm`, block `0006`) now serves
`GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4(cc)` and replaces the fixed `Q6_K T <= 256` cap with
`ggml_cuda_should_use_mmq(t, cc, T, 0)` so it is admitted only where that arch's own stock dense route is MMQ
(RDNA3_5 Q6_K `T <= 256`; RDNA3_0 Q6_K `T <= 128`, `GGML_CUDA_Q6K_MMQ=1` only where that opt-in routes MMQ;
RDNA4 declines its default Q4_K/Q6_K `ne11 >= 1536` hipBLASLt-BF16 route and runs under
`ROCBLAS_USE_HIPBLASLT=0` where stock is MMQ again; Q4_K/Q5_K on gfx11 stay MMQ at every width).  Routed MXFP4
exact per-32 INT8-WMMA (block `0012`, `mmb_routed_weight_ok` / `ggml_cuda_mmb_supported_mmid` in `mmb.cu`) now
runs on RDNA3_0 as well as RDNA3_5; RDNA4 keeps its `routed=0` default / stock MMQ and `mmq-moe-kq-f16.cu` is
untouched (routed MXFP4 on RDNA4 deliberately deferred).  The fused FFN activation chain
(`mmb_ffn_act_q8_1_impl` block `0006`, `ggml_cuda_ffn_act_f32_try_fuse` block `0016`) now accepts
RDNA3_0/RDNA3_5/RDNA4; the older RDNA4 decode-side MMVQ `GGML_CUDA_FFN_ACT_Q8_1` fuse keeps its order and
default.  Block commit messages carry the r655 note; docs `ENVIRONMENT.md` §10.10 / `DIAGNOSTIC.md` §10.11 /
`patches/README.md` 261226.022 / `INVARIANTS.md` r655 / `scripts/numeric-defaults.tsv` (7 new exact rows, 44
total) / `benchmarks/2026-12-26-r655-rdna3-rdna4-extensions.md`.

**Validation (tree `de2ca0be3fd4a010c9e234e7c6e64129886b31a2`, derived tip `b03bdd0ac`, release
`v20-9c6a37dab-r655`).**  Prefill-logit exact vs kill switches (pins `ROCBLAS_USE_HIPBLASLT=0`, and MoE
`MOE_EXPERT_HEATMAP=load`): gfx1100 Qwen3.8-27B Q4_K_M `--ab "GGML_CUDA_MMB_KQUANT_I8=0"` **-0.000011 /
100.000 %** (base PPL 5.8988); Qwen3.5-4B Q5_K requant **-0.000012 / 100.000 %** (8.7371); Q6_K requant at
`-ub 128` **0.000001 / 100.000 %** (8.5580); NemoChonk MXFP4 `-ncmoe 32` vs `GGML_CUDA_MMB_ROUTED=0`
**0.000000 / 100.000 %** (5.4410) and gpt-oss-20B-MXFP4_MOE full-GPU **-0.000000 / 99.902 %** (base PPL 445.9936,
one near-tie); NemoChonk FFN pair off **0.000000 / 100.000 %** (5.4410).  gfx1201 Qwen3.8-27B Q4_K_M
**-0.000000 / 100.000 %** (5.8688), Q5_K **0.000001 / 100.000 %** (5.8127), Q6_K **-0.000000 / 100.000 %**
(5.7926), NemoChonk UD-Q4_K_XL 3-device tensor FFN pair off **-0.000000 / 100.000 %** (5.4504).  Same-build
`llama-bench` A/B pinned: gfx1100 `gpt-oss-20B-MXFP4_MOE` pp512/pp2048 **+25.7 % / +14.2 %** (4499.89 -> 5657.00
/ 5293.84 -> 6044.84), Q4_K_M `-b/-ub 2048` +0.1 % / +0.7 %; gfx1201 Q4_K_M +1.3 % / +0.1 % (default large-T
RDNA4 keeps hipBLASLt); gfx1100 NemoChonk FFN +0.5 % (CPU-offload mask).  Full `test-backend-ops -o MUL_MAT`
**3796/3796** and `-o MUL_MAT_ID` **1805/1805** on gfx1100 and gfx1201; filtered Q4_K/Q5_K/Q6_K matrices pass
on gfx1100/gfx1201/gfx1151 (gfx1100 185/116/96, gfx1151 185/116/96; gfx1201 Q4_K 185, Q5_K 116, Q6_K 96) and
`MUL_MAT_ID type_a=mxfp4` 134/134 on gfx1100/gfx1151; whole-set `all` builds rc 0 on gfx1201, gfx1100
(`fingon`) and gfx1151 (`halo`); `scripts/validate-set.sh` PASS (strict 21/21, tree match, closure 9 within
ratchet 32, block syntax 74 within 76, hub churn 0, numeric register 44 rows); coherence Qwen3.5-4B Q8_0
`111 chars sha=7e6229b260f6` on gfx1201 1 GPU and 3-GPU tensor and on halo, gfx1100 9B `116 chars
sha=0fcee4c7c9cb`; GPU journal clean.

**Retirement.**  `TODO.md` #496 row and detail section removed (the three r621 layers now have their own
arch-scoped validation on gfx1100/gfx1201 and the stock-MMQ admission rule those items required; no new TODO was
filed, and the later MXFP4.md §8 items were not in this scope and are not carried as a stub).  Release
`v20-9c6a37dab-r655` prepared for tag/push; detail `benchmarks/2026-12-26-r655-rdna3-rdna4-extensions.md`.

## 261226.021 (r654) -- TODO #499 retired: the full `gate-uma-experts.sh` passes 66/66 on `halo` (gfx1151 APU) on the final r654 tree

**Validation.**  Ran `scripts/gate-uma-experts.sh --keep` (no `--quick`, no `--no-ram`) on `halo` (gfx1151 APU, ROCm 10.2.0-gfx1151, 123 GiB RAM) against the final r654 tree (`0141444df7d464456b47c98cbd132e0107782031`, binary commit `e5ee0d7c2`).  The default `MODEL` and `MODEL_RAM` were used; `MODEL_LAZY` was pointed at the available Qwen4-35B-A3B UD-Q4_K_M shard 1 (its shard 2 is the 10 986.6 MiB PLE table).  Result: **66 checks, 0 failures** (exit 0).  Every main arm's greedy text is `575 chars sha=4f29f1e4a4d6`, the `ram` arm `570 chars sha=4cc5ad1b40a4`, and the lazy arms `609 chars sha=66920ee6607b`.  The arena is non-vacuous (`120` tables, `6323` evictions, `0` arena releases, `4096.0 MiB` extent for an `18662.5 MiB` expert set); the budget/lock/shape arms, the issue #435 fit arithmetic (`21991.2 + 10986.6 == 32977.8 MiB`), the issue #439 device-pool ceilings, the fault/streaming/in-place/pfverify arms, the >RAM and no-`-lme` refusals all pass, and no arm logs a GPU fault, abort or assert.  The in-script `--kld` call was omitted: no delivery code changed and the r654 release already carries the canonical prefill-logit evidence on this tree.  No HOP-10 `38eff1303` prefetch interaction with the GTT store was found; no fix or release was needed.  Gate evidence recorded on tree `0141444df7d464456b47c98cbd132e0107782031` (`gate-uma-experts`, PASS, box `halo`).

**Retirement.**  `TODO.md` #499 row and detail section removed (maintainer request, 2026-12-26); no new TODO filed and no block, patch set or release changed (docs-only record).  Detail: `benchmarks/2026-12-26-r654-uma-experts-halo.md`.

## 261226.020 (r654) -- TODO #500 retired: the server `pool_groups` / `pool_unit` embeddings API passes the upstream Python test module on the final r654 tree

**Validation.**  Ran `tools/server/tests/unit/test_embedding.py` on the final r654 tree (`0141444df7d464456b47c98cbd132e0107782031`, derived tip `e5ee0d7c2`, whole-set `all` build rc 0 after a fresh rebuild at that tree) on gfx1201 / ROCm 10.2 (`HIP_VISIBLE_DEVICES=0`, `N_GPU_LAYERS=99`, `LLAMA_SERVER_BIN_PATH=~/llama.cpp/build-rocm/bin/llama-server`, `LLAMA_CACHE=~/.cache/llama.cpp`, `PYTEST_WORKERS=1`): **54/54 PASS** in 11.7 s.  The run exercises the HOP-10 `aa23e8815` `pool_groups` / `pool_unit` path in 18 cases: mean/cls/last pooling across one/disjoint/overlapping/whole-prompt groups (`test_embedding_pool_groups` 3/3), whole-prompt token equality (1/1), `pool_unit=byte` token/byte equivalence (1/1), the 64-span cap (1/1), and the 12 invalid-request cases (unsupported pooling, wrong endpoint, multi-input, empty/malformed/out-of-range/negative ranges, bad `pool_unit`, token input with byte unit, and the 65-span refusal, all HTTP 400 `invalid_request_error`).  The remaining 36 module cases (single/multiple/mixed input, normalisation, base64, OpenAI client, usage, pooling none, prompt-too-long, same-prompt reproducibility) also pass.  The upstream suite's `load_all` preset warm-up was skipped in an isolated copy of the test harness (only the BERT preset was pre-cached); no delivery or `~/llama.cpp` test source was changed.  No delivery code change was needed: the row-width contract (`n_embd_out_impl`) and server admission/parking already held, and the new API shows no interaction with them.  Detail: `benchmarks/2026-12-26-r654-pool-groups-server-test.md`.

**Retirement.**  `TODO.md` #500 row and detail section removed (maintainer request, 2026-12-26); no new TODO filed and no block, patch set or release changed (docs-only record).

## 261226.019 (r654) -- release actions: PR #661 merged/answered, release tagged, fork refreshed; container publish owed

**Release actions.**  Integration commit `81118869` on `main` tagged annotated `v20-9c6a37dab-r654` (`git ls-remote origin refs/tags/v20-9c6a37dab-r654` -> `260f625b22d530607f4ac537ea931296314176ca`, commit `811188697b8014f42fcdf40479f0d49b0224ec63`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `0141444df7d464456b47c98cbd132e0107782031` match, applied tip `e5ee0d7c2` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `e5ee0d7c238f1a5ffb8eb6fd69e9cf46f6c09f26` and tree `0141444df7d464456b47c98cbd132e0107782031`.

**PR reply.**  PR #661 merged and answered with the integration summary and validation results: https://github.com/stew675/llama-cpp-rdna-boosts/pull/661#issuecomment-8100340160 (reply posted without em dashes).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r654` (missing `full-rocm-10.2-v20-9c6a37dab-r654`, `rocm-10.2-v20-9c6a37dab-r654` and module coverage); the off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag.  Re-run `--verify-only` after the worker reports.

## 261226.018 (r654) -- contributor PR #661 integrated (blocks `0000` + `0012`): the Q8_1 cache's view-key walk stops at the first pointer change; release v20-9c6a37dab-r654 prepared

**Submission.**  GitHub PR #661 (`@overdoingism`, register) follows up PR #218 (r132): the Q8_1 activation cache's
view-key walk compares `src1->data` with the key it already stands on (`src1` itself on the first turn), so the
condition is always true and the walk always takes one step.  An offset view is therefore keyed on its parent (the
root) although `quantize_row_q8_1_cuda` fills the arena from the view's own pointer; two offset views of one parent
with the same canonical row layout share one entry and the second `MUL_MAT` computes with the first's rows.  The PR
fixes all seven sites by comparing with the next tensor (`src1_key->view_src->data`: five in `mmvq.cu`, two in
`unary.cu`), adds `test-backend-ops` case `MUL_MAT_OFFSET_VIEWS` (one weight times two offset views of one computed
parent in one graph; Q4_K/Q5_K/Q8_0; 1/2/4/8 rows; offsets 0/8 and 8/16), and notes that `GREEDY-PURITY.md` §55 has
the old expression.  No new env var, CLI option, `#define` or arithmetic change.

**Assessment (accuracy of claims).** Both the defect and the fix are as described.  On gfx1201 / ROCm 10.2:
`test-backend-ops -o MUL_MAT_OFFSET_VIEWS` read **0/24** on the r653 tree and **24/24** with the fix; the new test
is well-formed (`--check-groups` 40637/40637), `test-backend-ops -o MUL_MAT` is 3796/3796, and the canonical
prefill-logit point is **0.000000 / 100.000 %** with unchanged coherence.  As the submitter says, no model in the
fleet was found to deliver an offset view as a `MUL_MAT` `src1`, so this is a latent correctness repair with no
visible text symptom today; the op case is the oracle.  The one site the submitter could not test (the RDNA3_0-only
`mmvq.cu` `x2_half` repacked Q4_K activation, added by PR #644) carries the identical one-line condition and was
folded into block `0012`; the gfx1100 and gfx1151 whole-set builds both pass the new case.

**Integration.**  The PR branch was merged into `main` first (`00e2d5d8`) for the formal merged-PR acknowledgement,
then the rebased diff was folded by line ownership into existing blocks (no block added, renumbered or retired):
block `0000` carries six of the seven sites (`mmvq.cu` x4, `unary.cu` x2) and the new `test-backend-ops` case; block
`0012` carries the `mmvq.cu` `x2_half` site.  Both block commit messages gained the r654 PR #661 note.  Gate **82**
`scripts/gate-q8-1-cache-lifetime.sh` gained the offset-view arm (`test-backend-ops -o MUL_MAT_OFFSET_VIEWS`,
`TEST_BACKEND_OPS` override); `GREEDY-PURITY.md` §55 carries the corrected rule expression; the submission
directory was moved whole to `archive/work/pr-661-q8-1-key-offset-view-r647/` with `RESOLUTION.md` (no stub) and
`wip/CAMPAIGNS.md` archived note.

**Validation (tree `0141444df7d464456b47c98cbd132e0107782031`, derived tip `e5ee0d7c2`, release
`v20-9c6a37dab-r654`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match,
checksums/counts, closure 9 within ratchet 32, block syntax 74 within 76, hub churn 0, rung 0 unexplained / 0 moved /
0 new, credit 0 debt); whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`);
`test-backend-ops -o MUL_MAT_OFFSET_VIEWS` **24/24** on all three arches (pre-fix 0/24 on gfx1201), `-o MUL_MAT`
3796/3796 and `--check-groups` 40637/40637; gate **82** PASS including the offset-view arm (Qwen4-35B-A3B Q8_0 as
the model present on this box: PPL `3.7064 +/- 0.39011`, two fresh CLI starts `c5ab6d894de5`, GPU journal clean);
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, GPU journal clean); coherence
Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 (`fingon`) 9B `116 chars
sha=0fcee4c7c9cb`; gfx1151 (`halo`) 4B `111 chars sha=7e6229b260f6`; `check-offline-tests.sh` PASS (4
environment-exempt); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-windows-portability.sh` and
`check-windows-paths.sh` PASS; `build-containers.sh --check-module` covers all eleven image architectures.

**Records.** `patches/README.md` 261226.018; `INVARIANTS.md` r654; `CONTRIBUTORS.md` PR #661; `GREEDY-PURITY.md`
§55 corrected; `scripts/gate-q8-1-cache-lifetime.sh` + `scripts/README.md` + `MANIFESTS.md` gate 82;
`benchmarks/2026-12-26-pr661-q8-1-key-offset-view.md`; `archive/work/pr-661-q8-1-key-offset-view-r647/`;
`wip/CAMPAIGNS.md`.  Release `v20-9c6a37dab-r654` prepared: `release.json` tree
`0141444df7d464456b47c98cbd132e0107782031`, tip `e5ee0d7c2`.

## 261226.017 (r653) -- release actions: PR #660 merged/answered, release tagged, fork refreshed; container publish owed

**Release actions.**  Integration commit `74dfbf6c` on `main` tagged annotated `v20-9c6a37dab-r653` (`git ls-remote origin refs/tags/v20-9c6a37dab-r653` -> `07002a3d9ea6eddaa0b38c767e84b34712c8c179`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `e7c9736c7d2ef6f0f177712317d8572eb8104676` match, applied tip `4a2123bae` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `4a2123bae43f46d18bdb3fd1512261daf0d35411` and tree `e7c9736c7d2ef6f0f177712317d8572eb8104676`.

**PR acknowledgement and reply.**  PR #660 (`@overdoingism`) was merged into `main` first (`b62af57f`) for the formal merged-PR acknowledgement; the two `resolve_fused_ops()` commits were folded into block `0012` and the submission directory moved to `archive/work/pr-660-fused-op-probes-r647/` with `RESOLUTION.md`.  A summary comment with the reproduced claims, option (c) / TODO #498 retirement, the gemma4 gate fixture and the validation record was posted and the PR closed as merged: https://github.com/stew675/llama-cpp-rdna-boosts/pull/660#issuecomment-8099784880  Reply posted without em dashes.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r653` (missing `full-rocm-10.2-v20-9c6a37dab-r653`, `rocm-10.2-v20-9c6a37dab-r653` and module coverage); the off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag.  Re-run `--verify-only` after the worker reports.

## 261226.016 (r653) -- contributor PR #660 integrated (block `0012`): Gemma 4 KV-shared layers keep the packed kq mask (TODO #498 option c), and a fused-op probe graph is capped at `n_ubatch` tokens a sequence

**Submission.** GitHub PR #660 (`@overdoingism`, register) packages two independent `resolve_fused_ops()` fixes in `src/llama-context.cpp` (cut against r647, applied cleanly on r652): (1) disable the derived kq mask for Gemma 4 with KV-shared layers (`0 < n_layer_kv_from_start < n_layer()`) so `llm_graph_input_gemma4_prune::set_input` keeps the packed host mask it reads to prune rows before the first shared layer (TODO #498 option c); (2) cap a fused-op probe graph at `min(probe.n_tokens_per_seq, cparams.n_ubatch)` tokens a sequence so a small-`n_ubatch` context no longer asks for 64 tokens and overruns upstream `llama_moe_cache`'s 32-token `max_batch` (`test-llama-archs -a deepseek2`, "MoE cache, non-host").  No block added, renumbered or retired; no new env var, CLI option, hub header or arithmetic change.

**Assessment (accuracy of claims).** Both claims reproduced on the r652 tree (gfx1201 / ROCm 10.2): `test-llama-archs -a gemma4` aborted at `gemma4.cpp:654` and a real Gemma 4 E4B UD-Q8_0 (18 shared layers; E2B is not in this fleet) aborted in both `llama-bench -p 64,512 -n 0` and `llama-cli --ctx-checkpoints 0`; after the fix both complete and `-a gemma4` passes 10/10.  Gemma 4 12B (0 shared layers) still logs `derived kq mask flash attention enabled`.  `test-llama-archs -a deepseek2` failed at the MoE-cache non-host row pre-fix and passes 10/10 post-fix on gfx1201 (7/7 gfx1100); the synthetic non-host fixture fails model load with `Bad address` on the gfx1151 APU (unrelated model-load path), so gate 35 carries only the `gemma4` regression fixture.

**Integration.** Both commits were folded by line ownership into existing block `0012` (`src/llama-context.cpp`), with the block commit message amended (PR #660 note).  Gate **35** `scripts/gate-fused-probe-splits.sh` gained the `gemma4` regression fixture (no abort + the disable line; `REGRESSION_ARCHS="gemma4"`); `MANIFESTS.md` gate 35 detail and `scripts/README.md` updated.  TODO #498 retired (maintainer decision, 2026-12-26; option c, upstream `src/models/gemma4.cpp` untouched); `CONTRIBUTORS.md` PR #660 row; `patches/README.md` 261226.016; `INVARIANTS.md` r653; `benchmarks/2026-12-26-pr660-fused-op-probes.md`; `archive/work/pr-660-fused-op-probes-r647/` (+ `RESOLUTION.md`); `wip/CAMPAIGNS.md` archived note.  Release `v20-9c6a37dab-r653` prepared (release.json derived: tree `e7c9736c7d2ef6f0f177712317d8572eb8104676`, tip `4a2123bae`).

**Validation (tree `e7c9736c7d2ef6f0f177712317d8572eb8104676`).** `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, rung 0 unexplained, closure 9 within ratchet 32, block syntax 74 within 76, hub churn 0, credit 0 debt); whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); `test-llama-archs -a gemma4` 10/10 gfx1201, 6/6 gfx1151, `-a deepseek2` 10/10 gfx1201 and 7/7 gfx1100; gate **35** `gate-fused-probe-splits.sh` PASS `--fixture-only` and full 3-device STEW675-IQ4_NL arms (default/rows-off `bc37512f6d87`, plain/dense-always `c4744213ee09`, GPU journal clean); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, GPU journal clean); `check-offline-tests.sh` PASS (4 environment-exempt); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`, gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; Gemma 4 E4B Q8_0 `llama-bench -p 64,512 -n 0` (`pp64 659.84`, `pp512 4685.52` t/s) and `llama-cli --ctx-checkpoints 0` complete.

## 261226.015 (r652) -- release actions: issue #663 answered and closed, release tagged, fork refreshed; container publish owed

**Release actions.**  Integration commit `30631569` on `main` tagged annotated `v20-9c6a37dab-r652` (`git ls-remote origin refs/tags/v20-9c6a37dab-r652` -> `42363221055dcd3f3aa6efdad196a12900c0aaed`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `2969f5191612fd7475855990d8442451480469c4` match, applied tip `fa8a9fbf4` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `fa8a9fbf44d45aa2504262e03ce01b2cb957195d` and tree `2969f5191612fd7475855990d8442451480469c4`.

**Issue reply/close.**  Issue #663 answered with both root causes (the load-time flat 3584 MiB preflight placeholder not re-running at the derived reserve, and the slab creation fit failure disabling the cache instead of taking the plain no-slab arena), the fix and validation, and the r652 re-test request; closed as completed: https://github.com/stew675/llama-cpp-rdna-boosts/issues/663#issuecomment-8099001062  Reply posted without em dashes.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r652` (missing `full-rocm-10.2-v20-9c6a37dab-r652`, `rocm-10.2-v20-9c6a37dab-r652` and module coverage); the off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag.  Re-run `--verify-only` after the worker reports.

## 261226.014 (r652) -- issue #663 fixed (block `0012`): auto MoE-cache preflight re-runs with the derived draft reserve, and an AUTO slab that cannot be created falls back to the plain arena

**Issue.** GitHub issue #663 (`@zbldr`, r646/r647 tree, 16 GiB `gfx1101` RX 7800 XT, Qwen4-35B-A3B GSQ-RCO-IQ3_XXS with embedded `draft-mtp` n_max=3, `-ncmoe 8 -lme auto`, no `--host-experts pinned`, no `--moe-cache-mib`): two stacked checks disabled the expert cache and fell back to host streaming (~45-49 t/s instead of ~135 t/s).  (1) The model-load preflight charged the flat `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT=3584` MiB placeholder and declined (`free 4666 - reserve 1024 - aux 3584 < floor 449.3`), setting `g_enabled=false`; the `common` call then derived the real embedded-MTP reserve (`1501` MiB) but `moe_cache_preflight`'s early `if (!g_enabled) return false` skipped it, so the decline survived.  (2) With the real aux supplied by env, the movable-boundary slab failed its creation fit (`FREE 3134 < reserve 1536 headroom + 1501 aux + 128 = two 64 MiB chunks`, leaving 97 MiB) and the AUTO path called `moe_cache_disable_streaming` instead of taking the plain no-slab arena.

**Fix (block `0012`, no new block, env var, option or arithmetic change).** (a) `moe_cache_preflight` remembers a decline it caused (`g_preflight_disabled`) and, when a later call arrives with a strictly smaller aux (the real derived draft reserve vs the load-time placeholder), re-arms and re-evaluates the floor; a same-aux call (another device in the same preflight sweep) or an operator/shared-pool disable stays off.  An accepting smaller aux replaces the pessimistic `g_preflight_aux` high-water so a later intermediate value can still decline.  (b) The slab records `fit_failed` on a creation fit failure (reserve + two chunks, or the work buffer after the reserve) and exposes `ggml_cuda_slab_fit_failed()`; the `declined` branch in `ggml_cuda.cu` now lets an AUTO budget take `ggml_cuda_slab_plain_fallback_begin()` and run the plain no-slab automatic arena (with the existing latch so a later preflight cannot re-arm the slab), logging `falling back to the plain (no-slab) path with the automatic raw expert-cache arena`.  A creatable slab that cannot host work + the arena floor (`cache_unusable`, e.g. `GGML_CUDA_SLAB_MIN_ARENA_MIB=999999`) keeps the issue #136 streaming fallback; explicit small budgets keep their existing plain bounded fallback.  Gate **68** `scripts/gate-moe-cache-cli.sh` section G gains `G-autofit` (`GGML_CUDA_SLAB_HEADROOM_MIB=999999` forces the creation fit failure while the AUTO preflight stays on): it must log the plain fallback with `tables>0`, not stream, and read T0.

**Verification.** Reproduced both stages on gfx1201 / ROCm 10.2 with Qwen3.6-35B-A3B UD-Q3_K_M and `gpu-ballast --leave-free 15.8` (`-ngl 99 -c 65536 -b/-ub 512 -fa on -ncmoe 8 -lme auto --spec-type draft-mtp --spec-draft-n-max 3`, `MOE_EXPERT_HEATMAP=load`): pre-fix load-time `free 3076 - reserve 1024 - aux 3584` declined and the derived `717` MiB never re-ran; with `MOE_EXPERT_CACHE_AUX_RESERVE_MIB=717` the slab logged `FREE 1726 < reserve 2252` and `moe_cache_disable_streaming` (cache off).  After the fix the same run logs the load-time decline, then `auto cache preflight: projected arena 1335.2 MiB (free 3076 - reserve 1024 - aux 716.8) >= floor 531.7; cache stays on`, then `falling back to the plain (no-slab) path with the automatic raw expert-cache arena`, and ends with `tables=24`, 165.4 MiB arena; the no-`-lv` greedy text is `73 chars sha=86b7f9b5aa80`, byte-identical to `MOE_EXPERT_CACHE_MIB=0`, with generation 135.2 vs 90.4 t/s on the same shape (**+49.5 %**).  On gfx1100 (`fingon`) the same shape with Qwen3.6-35B-A3B IQ3_S logs the load-time decline followed by the derived-aux re-accept (`projected arena 2735.2 >= floor 482.0; cache stays on`), and the forced creation-shortfall arm (`GGML_CUDA_SLAB_HEADROOM_MIB=999999`) logs the AUTO plain fallback with `tables=120` while `GGML_CUDA_SLAB_MIN_ARENA_MIB=999999` still logs the streaming fallback.  Local validation on tree `2969f5191612fd7475855990d8442451480469c4` / release `v20-9c6a37dab-r652`: `scripts/validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained, closure 9 within ratchet 32, block syntax 74 within 76, hub churn 0, credit 0 debt); whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); gate **68** PASS (including G6/G7); gate **78** `gate-moe-sizing.sh` PASS (`7a8734a9f1a6`, 2-GPU MTP); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, GPU journal clean); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; `check-credit.sh` PASS; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 (`fingon`) coherence 9B `116 chars sha=0fcee4c7c9cb`; gfx1151 (`halo`) coherence 4B `111 chars sha=7e6229b260f6`.  Records: `patches/README.md` 261226.014, `INVARIANTS.md` r652, `CONTRIBUTORS.md` issue #663 row, `benchmarks/2026-12-26-issue663-moe-cache-preflight-slab-fallback.md`.

## 261226.013 (r651) -- release actions: issue #662 answered and closed, release tagged, fork refreshed; container publish owed

**Release actions.**  Integration commit `b1b89823` on `main` tagged annotated `v20-9c6a37dab-r651` (`git ls-remote origin refs/tags/v20-9c6a37dab-r651` -> `47153df0d7808a919a812c567f26404222fa07d5`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `0408db67dddcf4c9c552c142a50fc41fafd1fc0c` match, applied tip `4069e0e0b` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `4069e0e0b8af6470f607c6b1da443fa425914d1b` and tree `0408db67dddcf4c9c552c142a50fc41fafd1fc0c`.

**Issue reply/close.**  Issue #662 answered with the root cause (type-pinned BF16 layers starving the NVFP4 layers out of identity placement, plus the looped-layer alias check), the fix and validation, the r651 re-test request and the small-arena cache-off advisory; closed as completed: https://github.com/stew675/llama-cpp-rdna-boosts/issues/662#issuecomment-8098045576  Reply posted without em dashes.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r651` (missing `full-rocm-10.2-v20-9c6a37dab-r651`, `rocm-10.2-v20-9c6a37dab-r651` and module coverage); the off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag.  Re-run `--verify-only` after the worker reports.

## 261226.012 (r651) -- issue #662 fixed (block `0012`): mixed type-pinned expert sets keep the quantized layers at identity in a small arena, and looped-layer expert aliases resolve

**Issue.** GitHub issue #662 (`@zbldr`, r647 tree): Inkling-2-Mini UD-Q8_K_XL with `--n-cpu-moe 8` and an automatic 2187 MiB arena (22.0 % of 9963 MiB host experts) read 8.5-8.6 t/s decode with 112 `moe_cache_repair_copy` lines per start, while `MOE_EXPERT_CACHE_NONCLIFF=0` read 15.0-15.1 t/s with 64 lines and the cache-off arm 20.0 t/s.  The model has four small NVFP4 host layers (16-19, 546.8 MiB each) and four large BF16 host layers (20-23, 1944 MiB each); the BF16 tables hit the type-pinned `need_full` path (issue #471), so the non-cliff fallback deducted 7776 MiB of pinned bytes from the eligible layers' slab budget and shrank layers 16-19 from full identity to a partial remap (or 0 slots) whenever the pinned set dominated the slab.  A separate defect in the same TU broke looped-layer host tables (inkling2_loop): `alias_find_checked` compared the op node's virtual cache-slot layer (34) against the physical table layer (16), refused the alias, and `moe_cache_repair_copy` re-filled the whole table from the host every prefill ubatch and decode fusion.

**Fix (block `0012`).** (a) When type-pinned (`need_full`) layers are present, the identity placement pass is allowed to run instead of being suppressed by `MOE_EXPERT_CACHE_NONCLIFF`; the non-cliff fallback is skipped when every eligible layer is already at full slots, and eligible layers are placed before the type-pinned layers so a kept pinned table cannot take their planned slab range.  (b) `alias_find_checked` validates the alias layer from the key tensor's own `blk.N` name (falling back to the op layer only when the name carries none), so a looped virtual cache slot resolves its physical table while a recycled pointer for another layer still fails the check.  No new block, env var, option or arithmetic change.

**Verification.** Reproduced the planner defect on gfx1201 with Inkling-2-Mini Q8_0 (`-ncmoe 8`, slab arena capped via `GGML_CUDA_SLAB_RESERVE_MIB` so the four host layers 20-23 act as the pinned set): default non-cliff printed `slots 0/0, zero_layers=4` and read 17.9 t/s (16-token prompt) against `MOE_EXPERT_CACHE_NONCLIFF=0` 3/4 full identity 24.7 t/s; after the fix both arms read the same 3/4 full identity plan and timing, and the all-full case keeps all eligible layers at identity.  The looped-alias fix removed every `moe_cache_repair_copy` line from the Q8_0 Inkling run (48 -> 0, `take-over promises broken=0 repaired=0`), prefill 353.9 -> 413.1 t/s and decode 5.4 -> 26.6 t/s on the same prompt/arena.  Local validation: `scripts/validate-set.sh` PASS (strict 21/21, tree `0408db67dddcf4c9c552c142a50fc41fafd1fc0c`, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained, hub churn 0, credit 0 debt); gate **78** `gate-moe-sizing.sh` PASS (four arms `7a8734a9f1a6`); gate **34** `gate-moe-promise.sh` PASS (`c16ca3874bc2`, 120/120); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, GPU journal clean); coherence Qwen3.5-4B Q8_0 `100 chars sha=1c5d32ac537d` on 1 GPU and 3-GPU `-sm tensor`; Q8_0 Inkling cache-on vs cache-off greedy text identical (`68 chars sha=e7c281cdfdd9`); whole-set `all` build rc 0 on gfx1201 plus gfx1100 (`fingon`, 9B coherence `101 chars sha=aa6691ba9089`) and gfx1151 (`halo`, 4B coherence `100 chars sha=1c5d32ac537d`).  Records: `patches/README.md` 261226.012, `INVARIANTS.md` r651, `CONTRIBUTORS.md` issue #662 row, `benchmarks/2026-12-26-issue662-moe-pinned-identity.md`.

## 261226.011 (r650) -- release actions: PR #658 merged/acknowledged and answered, release tagged, fork refreshed; container publish owed

**Release actions.**  Integration commit `58a92fef` on `main` tagged annotated `v20-9c6a37dab-r650` (`git ls-remote origin refs/tags/v20-9c6a37dab-r650` -> `685d178679ef19c9c3e2d0a2801bac0f0e9263ab`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `25f593e5d5885204cd6e305477eaa4ca7798f058` match, applied tip `bcc335615` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `bcc3356156416f3a18e2d573a8d5db802e79d393` and tree `25f593e5d5885204cd6e305477eaa4ca7798f058`.

**PR acknowledgement and reply.**  PR #658 was merged into `main` first (`1194421c`, after close/reopen) so `@Radu0120` received the formal merged-PR acknowledgement; the adapted code was then folded into block `0016` and the WIP directory moved to `archive/work/pr-658-gfx1100-head128-iq4nl-r641/`.  A friendly comment was posted with the independent gfx1100 validation, the opt-in default-OFF adaptation and the repository fidelity policy (lossy arms accepted but never enabled by default): https://github.com/stew675/llama-cpp-rdna-boosts/pull/658#issuecomment-8097266034

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r650` (missing `full-rocm-10.2-v20-9c6a37dab-r650`, `rocm-10.2-v20-9c6a37dab-r650` and module coverage); the off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag.  Re-run `--verify-only` after the worker reports.

## 261226.010 (r650) -- contributor PR #658 integrated (block 0016): RDNA3_0 head-128 GQA-16 attention also for iq4_nl K/V -- opt-in, default OFF

**Submission.** GitHub PR #658 (`@Radu0120`, register) adds the follow-up to PR #646: the RDNA3_0-only head-128 GQA-16 WMMA attention kernel (`fattn-prefill-rdna3.cu`, block `0016`) also reads `iq4_nl` K/V (same type on both; prefill `n_q >= 192`, decode/verify `n_q <= 8` with `K->ne[1] >= 64`), plus the r638 attention cases extended to `iq4_nl` and widths 1/4/8 packed/derived masks.  The loader is a per-cache-type struct (`p3_src<GGML_TYPE_IQ4_NL>`): an 8-byte load carries 16 values in two row halves, the codebook is looked up in registers with `v_perm_b32` (entries biased +128, the same idiom as PR #619 / r614), and the score math, mask bias and fixed 96-part decode split are unchanged.  The PR branch was merged into `main` first (`1194421c`) so the submitter gets the formal merged-PR acknowledgement; the adapted code was then folded by line ownership into block `0016` and the submission directory moved to `archive/work/pr-658-gfx1100-head128-iq4nl-r641/`.

**Assessment (accuracy of claims).** The mechanism is sound and the submitted tests apply cleanly to the current tree.  Reproduced on Linux ROCm 10.2 gfx1100 (`fingon`, Glimmer 1.5 30B UD-Q4_K_XL, `-ctk iq4_nl -ctv iq4_nl`): `llama-bench` `pp32768 -b 2048 -ub 512` reads **1051.11 -> 1136.12 t/s (+8.1 %)** off -> on (the contributor's +7 % order); `test-logits-width-probe KV=iq4_nl P=4096 ub=512` PASS on both arms (worst maxdiff 0) with moved arm hashes proving the opt-in reached the kernel; `test-backend-ops -o FLASH_ATTN_EXT -p iq4_nl` 398/398 with the opt-in on; default iq4_nl greedy text equals `GGML_CUDA_PP_ATTN_RDNA3=0` (`b5c2b418ada4`); q8_0 text unchanged.  The contributor's 64K-120K depth sweep and 4-token step timings remain their Windows/ROCm 10.3a arms.

**Policy adaptation (opt-in, default OFF).** The iq4_nl arm is a **lossy numeric path**: on gfx1100 Glimmer Q4_K_XL `--kv iq4_nl`, default off vs `GGML_CUDA_ATTN_RDNA3_IQ4NL=1` read prefill `--ctx 2048 --chunks 8 --ub 1024` mean KLD **0.011273** / same-top-p **95.601 %** (base PPL 5.4199) and decode `--ctx 512 --chunks 8 --ub 8` mean KLD **0.010155** / **94.608 %** (base PPL 7.6501) -- both over the delivery's 0.005 / 98.0 % default-on limits (the contributor's r641 register arms read 0.01332 / 95.82 % and 0.01408 / 95.20 %, same-kernel ubatch control 0.01290 / 95.86 %).  The maintainer's decision (2026-12-26): ship it as **opt-in, default OFF** behind `GGML_CUDA_ATTN_RDNA3_IQ4NL=1` (value-gated `1` enables, unset/`0` leaves the generic path), document it in `HIGH-SPEED.md` as a speed-for-fidelity mechanism, and add the two `opt-in` / `reported` rows to `scripts/numeric-defaults.tsv` (`r650-pp-attn-rdna3-iq4nl`, `r650-dec-attn-rdna3-iq4nl`).  The q8_0 arm stays default ON; `GGML_CUDA_PP_ATTN_RDNA3=0` / `GGML_CUDA_DEC_ATTN_RDNA3=0` still disable the whole kernel.  No block added, renumbered or retired; no hub header touched.

**Integration and docs.** Block `0016` gains the kernel loader, the opt-in predicate and the attention test cases; block commit note amended.  `scripts/gate-rdna3-gqa16-attn.sh` (gate 84) extended with the iq4_nl default-off vs opt-in width probe (moved hashes), default vs `PP_ATTN_RDNA3=0` text, opt-in text, filtered `FLASH_ATTN_EXT` op matrix and other-arch opt-in inertness; `ENVIRONMENT.md` §8 row, `DIAGNOSTIC.md` §8 note, `HIGH-SPEED.md` one-liner/table row, `scripts/README.md`, `MANIFESTS.md` gate 84, `patches/README.md` 261226.010, `CONTRIBUTORS.md` PR #658 row, `INVARIANTS.md` r650, `GREEDY-PURITY.md` §131, `benchmarks/2026-12-26-pr658-rdna3-gqa16-iq4nl.md`, `archive/work/pr-658-gfx1100-head128-iq4nl-r641/`.

**Validation (tree `25f593e5d5885204cd6e305477eaa4ca7798f058`, derived tip `bcc335615`, release `v20-9c6a37dab-r650` prepared).** `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 66 handles / 241 rows / 0 debt, numeric register 37 rows); whole-set `all` build rc 0 on gfx1201; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; `check-credit.sh` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, base PPL unchanged, GPU journal clean); gate **84** PASS on gfx1201 (non-RDNA3_0: opt-in inert on iq4_nl text `6fc7e69a39a2`, conv on/off and attention switches inert); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 (`fingon`) whole-set `all` build rc 0, gate **84** PASS including the iq4_nl opt-in arms (width probe off/on PASS with moved hashes, default/PP-off/opt-in greedy arms `b5c2b418ada4`, filtered op matrix 398/398) and the full `FLASH_ATTN_EXT` matrix, opt-in `llama-bench` pp32768 +8.1 %; gfx1151 (`halo`) whole-set `all` build rc 0, gate **84** PASS (opt-in inert), coherence 400 chars `sha=fc101fa708d3`.  `scripts/check-offline-tests.sh` PASS (4 environment-exempt tests).

## 261226.009 (r649) -- release actions: issue #659 validated/answered/closed, release tagged, fork refreshed; container publish owed

**Validation.**  `scripts/validate-set.sh` PASS (strict 21/21, tree `2aa30695e2aa474c2a3563559fce95b4c72285db`, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 66 handles / 240 rows / 0 debt, numeric register 35 rows); whole-set `all` build rc 0 on gfx1201 plus gfx1100 (`fingon`) and gfx1151 (`halo`) with `-MD` present on every HIP compile rule on all three boxes; `check-shlib-symbols.sh` 16/16; coherence Qwen3.5-4B Q8_0 `100 chars sha=1c5d32ac537d` on 1 GPU and 3-GPU tensor (same hash); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (base PPL unchanged, GPU journal clean); the ccache device-only edit/revert test in `261226.008` rebuilt fresh and restored the original object.  No runtime code, arithmetic, env var or CLI option changed; the only tree delta is block `0001`'s HIP CMake dependency flags.

**Release actions.**  Release commit `4029ddfb` on `main` tagged annotated `v20-9c6a37dab-r649` (`git ls-remote origin refs/tags/v20-9c6a37dab-r649` -> `42ba26fe12d9f036d708fac38bb729ef7339f23e`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `2aa30695e2aa474c2a3563559fce95b4c72285db` match, applied tip `dfdd91d67` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `dfdd91d67dbf8fc3e9bb544e12114641804f2e8f` and tree `2aa30695e2aa474c2a3563559fce95b4c72285db`.

**Issue reply/close.**  Issue #659 answered with the reproduction, the CMake depfile root cause, the fix/update guidance (no em dashes) and closed as completed: https://github.com/stew675/llama-cpp-rdna-boosts/issues/659#issuecomment-8096297102

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r649` (missing `full-rocm-10.2-v20-9c6a37dab-r649`, `rocm-10.2-v20-9c6a37dab-r649` and module coverage); the off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag.  Re-run `--verify-only` after the worker reports.

## 261226.008 (r649) -- issue #659 fixed (block `0001` + build scripts/docs): HIP compiler depfiles and ccache depend mode prevent stale device-only objects

**Issue.** GitHub issue #659 (`@overdoingism`): ccache's default direct mode falls back to hashing `clang -E`; for a HIP file `-E` emits only the host pass, so an edit inside `#ifdef __HIP_DEVICE_COMPILE__` or an architecture `#if` that keeps the line count produced a preprocessed hit and replayed the pre-change object with no diagnostic. Reproduced on this box with ccache 4.13.6 / ROCm 10.2.0 clang: default and `CCACHE_NODIRECT=1` returned the old object, `CCACHE_DEPEND=1` the new one.

**Root cause beyond the report.** The reporter expected CMake to pass `-MD` (issue: "CMake passes it"), but this tree's CMake 4.3 Linux `Clang-HIP.cmake` omits `CMAKE_HIP_DEPENDS_USE_COMPILER`/`CMAKE_HIP_DEPFILE_FORMAT` (the Windows module sets both), so HIP compile rules passed no `-MD/-MF` and `CCACHE_DEPEND=1` still fell back to the host-only preprocessed stream (reproduced through CMake: stale object). The same omission meant CMake's own `depend.make` did not list the force-included `device-pass.h`.

**Fix.** Block `0001` (`ggml/src/ggml-hip/CMakeLists.txt`) opts HIP into compiler depfiles (`CMAKE_HIP_DEPENDS_USE_COMPILER=TRUE`, `CMAKE_HIP_DEPFILE_FORMAT=gcc`; CMake supplies `-MD -MT <DEP_TARGET> -MF <DEP_FILE>`). `.devops/rdna-rocm.Dockerfile`, `BUILDING.md`, `README.md`, `CONTAINERS.md`, `scripts/scratch-tree.sh`, `scripts/gate-per-block-build.sh`, `scripts/build-containers.sh`, `scripts/gate-module-decline.sh` and the local `~/bin/build-llama-rocm-*` scripts set `CCACHE_DEPEND=1`; the scripts and Dockerfile also set `CCACHE_NAMESPACE=rdna-boosts-hip-depend`, isolating pre-change direct-mode entries (manual builds can instead run `ccache -C` once, as documented in `BUILDING.md`). Residual gap documented: a header included only inside a device-only `#if` is absent from the host depfile; the current tree was searched and has no such include. No block added, renumbered or retired; no runtime code, arithmetic, env var or CLI option changed.

**Verification (tree `2aa30695e2aa474c2a3563559fce95b4c72285db`, derived tip `dfdd91d67`, release `v20-9c6a37dab-r649`).** Repro on ccache 4.13.6 (default/nodirect stale, depend fresh); through CMake pre-fix stale, post-fix fresh; every HIP rule in `build-rocm` now carries `-MD/-MT/-MF`; a real device-only edit in `moe-cpu-pool.cu` (`__builtin_amdgcn_s_sleep(16)` -> `(17)`) rebuilds the object (`0eb41689...` -> `d865089a...`) and reverting restores the original byte-for-byte (`0eb41689...`). Whole-set `all` build rc 0 (warm cache with namespace); further release validation and release actions in `261226.009`.

## 261226.007 (r648) -- TODO #501 filed for the Linux-side CPU-miss pool default-on validation

Filed `TODO.md` #501 (next free handle advanced to `#502`) to track our Linux-side validation scope for the
CPU-miss MoE expert pool before default-on promotion: 128K/32K coherence, gate 87 + release ladder, two-slot
and `-np 4` server concurrency, the full `-sm layer`/`-sm tensor` matrix including short-run oracle
amortization, MTP acceptance parity, prefill-side role, and the default-on policy/gate/numeric-record change.
The Windows-side arms stay with the submitter per the PR #657 split; results combine before the default flip.
Docs-only change: no block, patch set or release changed.

## 261226.006 (r648) -- PR #657 default-on follow-up split agreed with the submitter

Posted a follow-up comment on PR #657 splitting the remaining default-on work between the Linux-side validation the delivery repo can run (128K/32K coherence on gfx1201/gfx1100, full gate 87/release ladder, two-slot/server concurrency, `-sm layer`/`-sm tensor` matrix including the short-run oracle amortization, MTP acceptance parity, prefill-side role, and the default-on policy/gate/numeric-record change) and the Windows-side validation the submitter can run on their 2x R9700 (fault-injection 0-ULP, 32K coherence, `IQ3_S` MTP parity, `-np 4`, `-sm layer`/`-sm tensor`, MSVC host tests, short-run amortization, and any code-change follow-up).  Results to be combined on the PR before the default-on promotion decision.  Comment: https://github.com/stew675/llama-cpp-rdna-boosts/pull/657#issuecomment-8095716005.  Docs-only change: no block, patch set or release changed.

## 261226.005 (r648) -- release actions: PR #657 accepted/integrated, release tagged, fork refreshed; container publish on the radiance worker owed

**PR response and close.** PR #657 (`@zhq445078388`) accepted and integrated into blocks `0001`/`0012`/`0016` as `v20-9c6a37dab-r648`; summary comment posted with the validation record and the remaining default-on checklist (`wip/moe-cpu-overlap/README.md`), and the PR closed as completed:
https://github.com/stew675/llama-cpp-rdna-boosts/pull/657#issuecomment-8095636330

**Release actions.** Integration commit `cff4da44` on `main` tagged annotated `v20-9c6a37dab-r648`
(`git ls-remote origin refs/tags/v20-9c6a37dab-r648` -> `f63f7f19cfe060e5648efa44f56ecb3a532f17c2`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `508e9488310edcfae0b9c97e51d5e534a04b7bef` match, applied tip `a2d3e5a0d` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms sha `a2d3e5a0d8477051aead0be968837abd340e5464` and tree `508e9488310edcfae0b9c97e51d5e534a04b7bef`.

**Containers (owed).** `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r648` (missing `full-rocm-10.2-v20-9c6a37dab-r648`, `rocm-10.2-v20-9c6a37dab-r648` and module coverage).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261226.004 (r648) -- contributor PR #657 integrated (blocks `0001` + `0012` + `0016`): CPU-miss MoE pool hardening -- wall-step ABBA auto oracle, graph/fault safety, per-stream doorbell, host-pool eviction fencing

**Submission.** GitHub PR #657 (`@zhq445078388`, register) packages the invited follow-up hardening for PR #645's opt-in CPU-miss MoE expert pool (`wip/moe-cpu-overlap/README.md`, `archive/work/pr-645-moe-cpu-miss-pool-r635/RESOLUTION.md`) as three standalone patches cut against r646: `0001` wall-step ABBA auto-policy oracle + startup CPU micro-bench + Dekker wakeup + high-hit-rate stand-down, `0002` graph-capture invalidation + 4-slot per-stream doorbell pool + Dekker host-pool slot eviction fencing, `0003` true GPU fallback on timeout/invalid/overflow via a 16 B VRAM flag + shared lane resolver + fail-closed `mmvq-moe.cu` + `MOE_CPU_MISS_POOL_INJECT_FAULT`.  The series applied cleanly onto r647 (only `moe-expert-cache.cu` changed r646->r647, issue #653's partial-pinned sub-mirror repair, no overlap); no block added, renumbered or retired; no hub header touched; default stays `MOE_CPU_MISS_POOL` **opt-in, OFF**.

**Assessment (accuracy of claims).** The contributor's claims reproduce on Linux ROCm 10.2 / gfx1201 and their Windows-only items stay theirs: `test-moe-cpu-pool` 12/12 PASS + `--falsify` RC=1; 3-arch compile of the four touched TUs on gfx1201/gfx1100/gfx1151 rc 0 / 0 new warnings; `MOE_CPU_MISS_POOL=auto` armed with `cpu_bench=77.2 GB/s -> init pcie_frac=0.10`, ABBA read `gpu=0.673 ms/pass` vs `cpu(frac=0.10)=0.580 ms/pass` (+16.1 %) -> `STEADY_ACTIVE` (1764 batches / 7308 jobs, 0 timeouts/overflows); fault injection `timeout`/`invalid`/`overflow` all exited 0, logged `status=6/1/4` + `gpu_fallbacks=1`, and read the OFF greedy hash `0c2291183d46` at 64 tokens (true GPU fallback is 0-ULP); gate 87 PASS with the new auto-oracle and three fault arms; `gate-host-pool.sh` 56/56; `gate-moe-devremap-partial.sh` PASS (`16c01822b96f`); `validate-set.sh` PASS (strict 21/21, tree `508e9488310edcfae0b9c97e51d5e534a04b7bef`, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained / 6 new env mentions, hub churn 0, credit 0 debt); whole-set `all` build rc 0; `check-offline-tests.sh` PASS (4 env-exempt); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; `gate-moe-promise.sh` PASS (fault repaired=120 == broken=120, text `c16ca3874bc2`); `gate-moe-residency-repro.sh --quick` PASS (4 runs one text at 8192, acceptance 0.68836, journal clean); `gate-mwr-exact.sh` PASS (unfused-chain anchor `175fec3fe943`); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, base PPL unchanged); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor) unchanged from r647.  Cross-arch: gfx1100 (`fingon`) whole-set `all` build rc 0 + gate 87 PASS (default/off `0cc705e2ff62`; opt-in + auto-oracle + all three fault arms 0-ULP; GPU journal clean); gfx1151 (`halo`) whole-set `all` build rc 0, unit 12/12 + falsify, 4B coherence `7e6229b260f6`, `MOE_CPU_MISS_POOL=auto` on 35B MoE stays dormant (APU/GTT, no census).  One closure finding was fixed in the fold: the new test local `stood_down` added a tenth FIELD inversion (against block `0008`'s name), so it was renamed `hit_standdown` to keep closure at 9.  The contributor's Windows 11 / 2x R9700 arms (32K `q8_0` coherence, `IQ3_S` MTP acceptance parity, `llama-server -np 4`, `-sm layer`/`-sm tensor` matrix) remain theirs; Linux 128K coherence, two-slot purity and the full `-sm layer`/`-sm tensor` acceptance matrix remain open for default-on and are recorded in `wip/moe-cpu-overlap/README.md`.

**Integration.** Rebuilt the r647 block chain on base `9c6a37dab` with the three patches folded by line ownership into blocks `0001` (`moe-cpu-pool-plan.h`/`moe-cpu-pool.cu`/`moe-cpu-pool.h`/`tests/test-moe-cpu-pool.cpp`), `0012` (`moe-expert-cache.cu`, `mmvq-moe.cu`) and `0016` (`ggml-cuda.cu` pass-width scan); block commit messages amended with the r648 PR #657 note (register credit).  Gate **87** `scripts/gate-moe-cpu-pool.sh` extended with the auto-oracle arm and the `timeout`/`invalid`/`overflow` census + 0-ULP text arms; `MANIFESTS.md` gate 87 and `scripts/README.md` updated; `ENVIRONMENT.md` §69 and `DIAGNOSTIC.md` §69 document the auto oracle, per-stream/graph/fence/fault behaviour and `MOE_CPU_MISS_POOL_INJECT_FAULT`; `patches/README.md` 261226.004; `INVARIANTS.md` r648; `CONTRIBUTORS.md` PR #657 row; `archive/work/pr-657-moe-cpu-overlap-hardening-r646/`; `benchmarks/2026-12-26-pr657-moe-cpu-overlap-hardening.md`; `wip/moe-cpu-overlap/README.md` / `wip/CAMPAIGNS.md` updated (campaign stays open for the remaining gates).

## 261226.003 (r647) -- issue #653 follow-up: the host-expert cache configuration reviewed for `@zbldr` on 16 GiB gfx1100

**Context.**  Issue #653 was fixed in r643 (blocks `0008` + `0012`); `@zbldr`'s follow-up on r646 reported the
remaining short_512 gap to the same-binary `ClassLRU` control (`98.53` vs `102.97 t/s`) with
`-ncmoe 7 --host-experts pinned --moe-cache-mib 576` and a 192k `q4_0` KV cache.  The maintainer's reply suggested
letting the adaptive cache manage the whole host expert set (`-ncmoe 40`, a larger or default arena, and a lower
`-lme`) instead of forcing 33 layers resident on the card.

**Measured (gfx1100 / fingon, 16 GiB emulated with `gpu-ballast --leave-free 15.8`, ROCm 10.2, tree
`f3ffc2bed752b86f349fdb62783ee812a1e8bea8` / r647, Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS, `llama-server`, 192k `q4_0` KV,
`draft-mtp n_max=3`, `MOE_EXPERT_HEATMAP=load`, 1024-token warm generation then 5x 512-token sustained decode,
plus two 58.7k-token prefill + 256-token decode requests).**  Host expert set 11548 MiB; at `-ncmoe 40` the auto
arena is 7849 MiB (68.0 % residency) and `-lme auto` resolves to the full host mirror (h=1.0000, 10648 MiB pinned
because 12 full-VRAM tables are skipped by the overflow-only pool).  Sustained short decode: baseline
`-ncmoe 7 --host-experts pinned --moe-cache-mib 576` 155.1 / 154.6 t/s; `-ncmoe 40 -lme auto` 159.5 / 159.6;
`-ncmoe 40 -lme auto` + `MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` **162.7** (arena 9292.5 MiB, 80.5 % residency, long 64k
decode 127.3 vs baseline 126.2).  `-ncmoe 40` `-lme` sweep: 4 GiB 144.3, 6 GiB 149.5, 8 GiB 150.3, 10 GiB 155.2,
12 GiB 158.6, mirror 159.0, with host-pool L2 hit 0.9344 / 0.9705 / 0.9863 / 0.9983 / 1.0000 / 1.0000 - every
miss below 12 GiB fell through to the pageable mapping.  `-ncmoe 40 --host-experts pinned` (whole-tensor master)
153.2; `-ncmoe 40 -lme auto --moe-cache-mib 576` 55.5 (explicit small arena starves the cache); `-ncmoe 28 / 32 /
36 -lme auto` 155.3 / 156.6 / 157.4, so keeping layers resident helps only cold-start and loses slightly sustained
once the cache is warm.  `-ncmoe 0 --kv-window` shrank the KV but OOM'd in the long prefill on this 16 GiB budget
(not a recommended configuration here).

**Recommendation and reply.**  For this 16 GiB shape: drop `--host-experts pinned` and `--moe-cache-mib`, use
`-ncmoe 40 -lme auto` (or `-lme 12` / `-lme mirror` to force the full host pin), optionally add
`MOE_EXPERT_CACHE_SIZE_AT_PRIME=0` to recover the withheld slab reserve.  Added the table to
[`COMMUNITY-CONFIG.md`](COMMUNITY-CONFIG.md).  Reply posted without em dashes (issue remained closed):
https://github.com/stew675/llama-cpp-rdna-boosts/issues/653#issuecomment-8094043381  Docs-only change: no block,
patch set, `release.json` or release changed.

## 261226.001 (r647) -- issue #655 fixed (block `0012`): a host-weight `GET_ROWS` lookup starts its own split when its index tensor is computed in the current split (`--no-kv-offload` + MoE cache lookup)

**Issue.** GitHub issue #655 (`@rdnaboostuser`, RX 9070 XT `gfx1201`, reported on r484 tip `fe9b742e5`): combining
`--no-kv-offload` with `--moe-cache-mib > 0` aborts at `src/llama-moe-cache.cpp:1331` (line 2486 on the current
base) with `the experts of layer N are selected in the same split as their MoE cache lookup`.  At r484
`--moe-cache-mib` still activated upstream `llama_moe_cache`; since r507 the delivery CLI translates the option
onto the delivery arena and leaves upstream dormant, but the scheduler split bug is still reachable through the C
API and through upstream's `GET_ROWS` over the host `slot_map` whenever its index tensor is computed in the same
split.  `--workaround` forcing `--moe-cache-mib 0` avoided the abort, as reported.

**Root cause.** `ggml_backend_sched_split_graph`'s host-weight split rule is gated on `split->n_inputs > 0` (the
delivery's r327 staging rule).  With `--no-kv-offload` the attention runs on the host, so the GPU split that starts
at its output has no input yet and the router chain / index producer plus the host-weight lookup (`GET_ROWS` over
`slot_map`) land in ONE split; upstream's `llama_moe_cache::copy()` then cannot read the selected experts before the
lookup's split runs (or refuses the same-split shape).  Issue #129 fixed the same class for the routed
`MUL_MAT_ID`, but did not cover the host-weight `GET_ROWS`.

**Fix (block `0012`, no new env var / option / `#define` / arithmetic change).**  Extend the Issue #129 lookahead
to a `GET_ROWS` that reads a host-resident weight (`sched_node_reads_host_weight`): when the view-root of its index
`src[1]` is a node in the current split, start a new split AT the lookup, so the index chain stays in the previous
split and the scheduler copies the selected experts into the lookup's split input.  The existing `MUL_MAT_ID`
behaviour and `next_moe_layer` carry are unchanged.  Added a CPU-only regression in `tests/test-sched-nosplit.cpp`
(`run_host_get_rows_split`): the index op and host-weight `GET_ROWS` must be separated into 2 splits and the host
weight copied into the lookup's split.

**Validation (tree `f3ffc2bed752b86f349fdb62783ee812a1e8bea8`, release `v20-9c6a37dab-r647`).**  Reproduced on the current tree with upstream `llama_moe_cache` temporarily re-armed: a >8-token prompt under `--no-kv-offload` aborted at `src/llama-moe-cache.cpp:2486` before the fix and exits 0 after it (the shipped CLI itself now uses the delivery arena and already passed, so the scheduler regression test is the non-vacuous oracle).  `test-sched-nosplit` PASS (8/8 including `host get_rows split`); `gate-moe-cache-cli.sh` PASS (B12/B13 `--no-kv-offload` + `--moe-cache-mib` arms added); `validate-set.sh` PASS (strict 21/21, tree match, closure 9 within ratchet 32, syntax 74 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 0 debt); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; `check-offline-tests.sh` PASS (4 environment-exempt); `check-credit.sh` PASS (66 handles / 238 rows / 0 debt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (base PPL unchanged, GPU faults clean); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; gfx1151 (`halo`) whole-set `all` build rc 0 on the same changed files, `test-sched-nosplit` PASS including `host get_rows split`, coherence `111 chars sha=7e6229b260f6`.

**Records.** `patches/README.md` 261226.001; `INVARIANTS.md` r647; `CONTRIBUTORS.md` (`@rdnaboostuser`, issue #655, `register`); `scripts/gate-moe-cache-cli.sh` B12/B13 + `scripts/README.md`/`MANIFESTS.md` gate 68; `WORKLOG.md` (2026-12-25 rolled to `archive/worklog/WORKLOG-20261225.md`); block `0012`, no block added, renumbered or retired.

## 261226.002 (r647) -- release actions: tag/push, fork refresh, issue #655 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `72372b61` on `main` tagged annotated `v20-9c6a37dab-r647`
(`git ls-remote origin refs/tags/v20-9c6a37dab-r647` -> `931e9e968a122841e14ff4f9cbeaea1f3d927a23`) and
pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`,
tree `f3ffc2bed752b86f349fdb62783ee812a1e8bea8` match, applied tip `7f526c10c` == `release.json.tip`; force-with-lease
push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip
`7f526c10c550509148d9146dd40f456127682c42` and tree `f3ffc2bed752b86f349fdb62783ee812a1e8bea8`.

**Issue reply.**  Issue #655 answered with the root cause, scheduler split fix, r507 translation note, validation and
update guidance (no em dashes), and closed as completed:
https://github.com/stew675/llama-cpp-rdna-boosts/issues/655#issuecomment-8093094858

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r647` (missing
`full-rocm-10.2-v20-9c6a37dab-r647`, `rocm-10.2-v20-9c6a37dab-r647` and module coverage; moving tags still on
digest `6e721c31ccb3`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed
tag; re-run `--verify-only` after the worker reports.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
