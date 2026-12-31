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
## 261231.009 (r711) -- release actions: `v20-96585a55b-r711` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Release commit `884a7af5` on `main` (pushed to `https://github.com/stew675/llama-cpp-rdna-boosts.git` `7da2c125..884a7af5`), tagged annotated **`v20-96585a55b-r711`** (tag object `7d25f953f662ad33d218fa12b12356801055fd7c`) and pushed; this post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r711` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `a0ae2727969025a4e8f4adddc2b3b0dce5614ce2`, derived tip `3fbdec9e1`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --build --gates --push --yes` with `ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git` re-cut the released tree: strict 21/21 apply at `96585a55b`; applied tree `a0ae2727969025a4e8f4adddc2b3b0dce5614ce2` == `release.json.tree`; applied tip `3fbdec9e1` == `release.json.tip`; force-with-lease push `rdna-boosts` `5bd421d39 -> 3fbdec9e1` to the personal fork only; confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` = `3fbdec9e10f68c697085130e733311d4f7c186a4`.  The refresh build rc 0, `check-shlib-symbols.sh` 16/16, coherence ran, and the prefill-logit gate read **0.000000 / 100.000 %**.

**GitHub Actions / Release.**  `Release patch set` run 52985566902 completed success; GitHub Release published at https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r711 with `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` runs 52985566857 (tag) and 52985563923 (`main`) completed success.

**Gate evidence.**  Recorded with `scripts/gate-evidence.sh` on tree `a0ae2727969025a4e8f4adddc2b3b0dce5614ce2` (11 PASS rows: validate-set, build-all, check-shlib-symbols, check-gen-docs, check-offline-tests, gate-prefill-logits, gate-host-pool, gate-host-expert-text, gate-uma-experts, coherence, slab-draft-aux-reserve-slab-init).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r711` tags (`full-rocm-10.2-v20-96585a55b-r711`, `rocm-10.2-v20-96585a55b-r711`) and module coverage are missing while the moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `3fbdec9e10f68c697085130e733311d4f7c186a4` (tree `a0ae2727969025a4e8f4adddc2b3b0dce5614ce2`), clean and built (`build-rocm` rc 0); `fingon` (gfx1100) and `halo` (gfx1151) carry branch `r711-test` at the same commit/tree, clean and built rc 0.

## 261231.008 (r711) -- `slab-draft-aux-reserve` closed and archived: the `common`-derived slab draft reserve is authoritative over a later draft-model preflight; folded into block `0019`; release `v20-96585a55b-r711` prepared (release actions owed)

**Campaign close (docs + one code fix into an existing block; no block added/renumbered/retired, `0300` untouched, no new env/option/`#define`/TODO/numeric row).**  `wip/slab-draft-aux-reserve/` moved whole to `archive/work/slab-draft-aux-reserve/` with `RESOLUTION.md` (no stub left), `wip/CAMPAIGNS.md` row removed/archived note added, and the two wiki links updated to the archive path.  The campaign harness's own 21 pre-fix rows are preserved in `results.jsonl`; the throughput comparison was not re-run (the accounting proof is the SLAB_INIT census + arena rise, with greedy text unchanged).

**Fix (option a, writer identity).**  The derived target+draft CONTEXT reserve from `common` (`common_draft_reserve_derive`) is now passed through a new authoritative preflight path: `llama_model_moe_cache_preflight_derived()` (`src/llama-ext.h`, `src/llama-model.cpp`) -> `ggml_backend_dev_moe_cache_preflight_derived()` (`ggml/include/ggml-ext.h`, `ggml/src/ggml-backend.cpp`) -> new optional iface callback `moe_cache_preflight_derived` appended at the very end of `ggml_backend_device_i` (`ggml/src/ggml-backend-impl.h`) -> `ggml-cuda.cu` wrapper passes `aux_derived` to `ggml_cuda_slab_set_aux_reserve(bytes, derived)` (`ggml-cuda-vmm.h`, `ggml-cuda-slab.cu`); `common/common.cpp` calls the derived variant.  Once a derived value is recorded (`g_slab_aux_reserve_derived`), a later non-derived model-load preflight (the separate draft model's own load, which can only pass the flat weights-inclusive `LLAMA_MOE_CACHE_AUX_RESERVE_MIB_DEFAULT` = 3 584 MiB) is ignored; a derived call always updates (a second load/server wake may derive a different reserve), so both a smaller `--spec-draft-kv-window` derivation and a larger long-context derivation are preserved.  The `moe_cache_preflight` latch and `g_preflight_aux` max are untouched (completeness gate/floor re-check unchanged); no arithmetic or numeric-default change.

**Measured.**  gfx1201 (`soar`, one R9700, 32 GiB), Qwen3.8-Flash-Next GSQ-RCO-IQ3_S + `mtp-Qwen3.8-Flash-Next-shared-Q4_K_M`, `-c 32768 -b/-ub 2048 --n-cpu-moe 48 --spec-draft-cpu-moe --spec-draft-n-max 3`, `GGML_CUDA_SLAB_HEADROOM_MIB=1280`, `MOE_EXPERT_HEATMAP=load`, 1 GPU: pre-fix `SLAB_INIT aux=3.50 GiB` (derived line said 684 MiB), arena **21077.3 MiB** (43.9 %); fixed `aux=0.67 GiB`, arena **23887.6 MiB** (49.8 %, +2810.3 MiB) -- exactly the `MOE_EXPERT_CACHE_AUX_RESERVE_MIB=684` workaround arm.  Device-draft arm unchanged (`aux=0.67 GiB`, arena 22201.4 MiB); no-draft `aux=0`.  Greedy text (`prompts/reasoning.txt`, 32 tokens, temp 0, seed 42, no `-lv`): all three arms pre and post `668 chars sha=462259bcfbc8`.  gfx1100 (`fingon`, one 7900 XTX 24 GiB), GSQ-IQ3_XXS + `mtp-...-Q8_0`, `-c 80000 --n-cpu-moe 48 --spec-draft-cpu-moe`: derived 967 MiB, `SLAB_INIT aux=0.94 GiB`, arena **14867.3 MiB** (36.3 %).

**Placement and validation (tree `a0ae2727969025a4e8f4adddc2b3b0dce5614ce2`, derived tip `3fbdec9e1`, release `v20-96585a55b-r711`).**  Folded with `scripts/fold-into-blocks.py --fix-whitespace` onto r710 (`base` `96585a55b`, old tip `5bd421d39`) into existing block `0019` only (nine files: `common/common.cpp`, `ggml/include/ggml-ext.h`, `ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/ggml-cuda-slab.cu`, `ggml/src/ggml-cuda/ggml-cuda-vmm.h`, `src/llama-ext.h`, `src/llama-model.cpp`; `ggml-ext.h`/`ggml-cuda-slab.cu`/`ggml-cuda-vmm.h` explicitly deferred to `0019` so declaration, setter and call sites share one rung).  `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 276 rows / 0 debt, numeric register 110 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three (a clean rebuild on fingon was needed after an earlier interrupted build left stale objects); `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`); `gate-host-expert-text.sh` 3/3 (`337 chars sha=bed4f0c88454`); `gate-uma-experts.sh --quick --no-ram` **55 checks / 0 failures** on halo; coherence 4B `100 chars sha=1c5d32ac537d` on halo; GPU journals clean.  Release actions (tag/push, fork refresh, GitHub Release, container publish/verify) are **owed** pending maintainer approval; no release/tag/push/container action was taken.

**Records.**  `archive/work/slab-draft-aux-reserve/RESOLUTION.md` (+ `README.md`/`ab-server.sh`); `patches/README.md` 261231.008; `INVARIANTS.md` r711; `MANIFESTS.md`; `wip/CAMPAIGNS.md`; `wiki/QFN-Memory-Usage.md`; `wiki/QFN-Memory-Usage-R9700.md`; `release.json`.

## 261231.007 (r710) -- release actions: `v20-96585a55b-r710` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Release commit `73ed436f` on `main` (pushed to `https://github.com/stew675/llama-cpp-rdna-boosts.git` `51fd78a9..73ed436f`), tagged annotated **`v20-96585a55b-r710`** (tag object `3d9043b27522f1fb0e361f675bcd5837c698aa2f`) and pushed; this post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r710` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `123261af42169a4a44599607ddb24f8bf40be64f`, derived tip `5bd421d39`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --push --yes` with `ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git` re-cut the released tree: strict 21/21 apply at `96585a55b`; applied tree `123261af42169a4a44599607ddb24f8bf40be64f` == `release.json.tree`; applied tip `5bd421d39` == `release.json.tip`; force-with-lease push `rdna-boosts` `505e56edf -> 5bd421d39` to the personal fork only; confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` = `5bd421d396f14bfe0df8f1139abc3962957d2a75`.

**GitHub Actions / Release.**  `Release patch set` run 52976335320 completed success; GitHub Release published at https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r710 with `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` runs 52976335267 (tag) and 52976331815 (`main`) completed success.

**Gate evidence.**  Recorded with `scripts/gate-evidence.sh` on tree `123261af42169a4a44599607ddb24f8bf40be64f` (8 PASS rows: validate-set, build-all, check-shlib-symbols, check-gen-docs, check-gpu-faults, coherence, gate-prefill-logits, gate-host-pool).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r710` tags (`full-rocm-10.2-v20-96585a55b-r710`, `rocm-10.2-v20-96585a55b-r710`) and module coverage are missing while the moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `5bd421d396f14bfe0df8f1139abc3962957d2a75` (tree `123261af42169a4a44599607ddb24f8bf40be64f`), clean and built (`build-rocm` rc 0).

## 261231.006 (r710) -- `vram-headroom-audit` closed and archived: F1 fixed (H2D link calibration runs from slab registration before priming sizing), folded into block `0012`; release `v20-96585a55b-r710` prepared (release actions owed)

**Campaign close (docs + one code fix into an existing block; no block added/renumbered/retired, `0300` untouched, no new env/option/`#define`/TODO/numeric row).**  `wip/vram-headroom-audit/` moved whole to `archive/work/vram-headroom-audit/` with `RESOLUTION.md` (no stub left) and `wip/CAMPAIGNS.md` row removed/archived note added.  Consolidated summary written to `VRAM-AUDIT.md` (links to the archived campaign).  Disposition: **F2/F4 shipped r496** (`GGML_CUDA_ROCBLAS_DEVMEM_MIB` / `ROCBLAS_DEVICE_MEMORY_SIZE` and `GGML_CUDA_CUBLAS_WS_MIB`); **F3** accepted library one-shot; **F5** default headroom kept at 1536/1664/1792 MiB (sized for recorded late transients); **F6/F7** recorded; **§5c** per-session growth confirmed bounded (grow-to-max-then-flat, replacements not accumulation); **§5d** re-tested on r709 default-VMM build: the 1-card Flash-Next GSQ-RCO-IQ3_S `-ncmoe 48 -c 204800 -b/-ub 4096 --spec-type draft-mtp` server 83 936-token request **completes** (no abort, `SLAB_STATS free_min=124 MiB`, `wide[... aux_refused=0]`, wide band armed before the QSA3 workspace; failed VMM pool growths fall back to the wide band).  The legacy `pool_leg` hard-abort path was not re-tested; `ggml_cuda_pool_leg::alloc` still has no OOM fail-soft and low headroom on a non-VMM build still relies on `GGML_CUDA_SLAB_HEADROOM_MIB >= 1024` or `GGML_CUDA_QSA3=0` (recorded limitation).

**F1 fix.**  `ggml_backend_cuda_moe_cache_register()` (`ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cu`, block `0012`) now calls the cached `cuda_h2d_gbps()` when the slab is active and `moe_cache_pending()` is true — at table registration, after the slab exists and before the priming sizing fills the arena free runs — so the one-shot 512 MiB probe is served from the slab arena instead of falling back to raw `cudaMalloc` after priming.  Folded with `scripts/fold-into-blocks.py --fix-whitespace` onto r709 (`base` `96585a55b`, old tip `505e56edf`; temp fork commit `2b4599e90`, fold tip `5bd421d39`, tree `123261af42169a4a44599607ddb24f8bf40be64f`); `scripts/make-patches.sh` + `scripts/make-release.sh` produced release `v20-96585a55b-r710`.  Probe arm (35B-A3B Q8_0 `-ncmoe 40 -c 8192 -b/-ub 4096`): `H2D bandwidth calibration: 28.7 GB/s (512 MiB x3 in 56.21 ms, from the slab arena)` (was `from cudaMalloc`), no outside 512 MiB `hipMalloc`, `SLAB_STATS` free low-water 1036 → 1312/1408 MiB, actual generated text unchanged vs r709 (log-line-excluded diff empty).

**Validation (tree `123261af42169a4a44599607ddb24f8bf40be64f`, derived tip `5bd421d39`, release `v20-96585a55b-r710`).**  `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 276 rows / 0 debt, numeric register 110 rows); whole-set `all` build rc 0 (gfx1201); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`); GPU journal clean.  Release actions (tag/push, fork refresh, GitHub Release, container publish/verify) are **owed** pending maintainer approval; no release/tag/push/container action was taken.

**Records.**  `VRAM-AUDIT.md`; `archive/work/vram-headroom-audit/README.md` + `RESOLUTION.md`; `patches/README.md` 261231.006; `INVARIANTS.md` r710; `MANIFESTS.md`; `wip/CAMPAIGNS.md`; `.gitignore`.

## 261231.005 (r709) -- release actions: `v20-96585a55b-r709` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Release commit `2f784cc7` on `main` (pushed to `https://github.com/stew675/llama-cpp-rdna-boosts.git` `067f350b..2f784cc7`), tagged annotated **`v20-96585a55b-r709`** (tag object `1b8f37612a93867e73ac3d7e9ef5bdd18f55bbd3`) and pushed; this post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r709` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `6d3e07980646863e8a42be5a175772c59ba995ed`, derived tip `505e56edf`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --push --yes` with `ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git` re-cut the released tree: strict 21/21 apply at `96585a55b`; applied tree `6d3e07980646863e8a42be5a175772c59ba995ed` == `release.json.tree`; applied tip `505e56edf` == `release.json.tip`; force-with-lease push `rdna-boosts` `b7a497917 -> 505e56edf` to the personal fork only; confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` = `505e56edfad51fa94bf635bac9709c2bb370eee9`.

**GitHub Actions / Release.**  `Release patch set` run 52969713496 completed success; GitHub Release published at https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r709 with `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  Validate delivery set runs 52969711818 / 52969708468 were still in progress at record time (the same `validate-set.sh` passed locally on the release tree).

**Gate evidence.**  Recorded with `scripts/gate-evidence.sh` on tree `6d3e07980646863e8a42be5a175772c59ba995ed` (21 PASS rows: validate-set, build-all, check-credit, check-gen-docs, check-gpu-faults, check-offline-tests, check-shlib-symbols, coherence, gate-host-pool, gate-kv-residency, gate-kv-window-split, gate-optional-build, gate-prefill-logits, llama-batched-bench, mtp-four-axis, test-kv-cache, gate-spec-purity, gate-park-idle-slots, gate-ckpt-reuse, gate-state-pipe, gate-seqpar).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r709` tags (`full-rocm-10.2-v20-96585a55b-r709`, `rocm-10.2-v20-96585a55b-r709`) and module coverage are missing while the moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `505e56edfad51fa94bf635bac9709c2bb370eee9` (tree `6d3e07980646863e8a42be5a175772c59ba995ed`), clean and built (`build-rocm` rc 0); `fingon` (gfx1100) and `halo` (gfx1151) built the same tree via `pr699-verify` and passed `test-kv-cache`, `check-shlib-symbols.sh` 16/16 and coherence rc 0.

## 261231.004 (r709) -- PR #699 integrated (blocks `0012` + `0014`): KV cell removals and the first attention-mask row from the sequence index; release `v20-96585a55b-r709` prepared

**Assessment (contributor PR #699, `@briansp2020`, branch `wip/kv-seq-index-r707`, base r707, patch sha256 `4158292d02d027dc8ee0185f1d17f5ce36f3c70b262e787c6d8141d157f8a073`).**  The submission is sound and exact: `seq_rm_scan()` now calls `llama_kv_cells::seq_rm(seq_id, p0, p1, lim)` with `lim = park_bound()` when the sequence is not parked (and `cells.size()` otherwise), walking the per-sequence position index instead of every used cell while leaving the parked region untouched (issue #273); the first attention-mask row (`!alibi && !swa && !is_2d && !prev && rows == nullptr`) is built from the per-sequence cell bitmap `seq_bits` (the maintained transpose of `seq` through add/remove/move/`seq_rm`) plus the near-batch cells from the position index, with causal-future cells dropped and the same `idxs` set recorded; SWA, M-RoPE, ALiBi and row-gathered masks keep the old loop and `LLAMA_KV_MASK_BITS=0` restores the old mask loop (removal has no switch).  Both are CPU-side cell/mask bookkeeping with no kernel or arithmetic change.  Their timing table (2x R9700, legacy pool, Nano UD-Q4_K_XL + MTP, 52K/121K chats; 8-12 % at 121K) is recorded as theirs in `benchmarks/2026-12-31-pr699-kv-seq-index.md` and was not independently re-timed here; the mechanism and exactness were verified.

**Integration (no block added/renumbered/retired; `0300` unchanged; one new kill switch `LLAMA_KV_MASK_BITS`).**  PR #699 merged into `main` (`067f350b`) for the formal merged-PR acknowledgement; submission moved whole to `archive/work/pr-699-kv-seq-index-r708/` with `RESOLUTION.md` (no stub).  Folded with `scripts/fold-into-blocks.py --fix-whitespace` (last-touch) onto r708 (`base` `96585a55b`, old tip `b7a497917`): `0012` `src/llama-kv-cells.h` + `tests/test-kv-cache.cpp` (added `check_seq_bits()` and a bounded-`seq_rm` case with shared/above-`lim`/out-of-range cells and the default-`lim` overload); `0014` `src/llama-kv-cache.cpp` + `src/llama-kv-park.cpp`.  `make-patches.sh` + `make-release.sh` produced release `v20-96585a55b-r709` (tree `6d3e07980646863e8a42be5a175772c59ba995ed`, derived tip `505e56edf`, 20 official + `0300` = 21 default, 0 optional).  `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 67 handles / 276 rows / 0 debt, numeric register 110 rows); `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP.

**Validation (tree `6d3e07980646863e8a42be5a175772c59ba995ed`, derived tip `505e56edf`, release `v20-96585a55b-r709`).**  Whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three; `test-kv-cache` PASS all three (new cases included); `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  Coherence: 4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor; default == `LLAMA_KV_MASK_BITS=0`), 9B Q8_0 `116 chars sha=0fcee4c7c9cb` on `fingon`, `halo` 4B `7e6229b260f6`.  Independent long-context MTP rollback arm (Qwen3.6-35B-A3B UD-Q4_K_M, `-c 24576 -b/-ub 2048`, `--spec-type draft-mtp --spec-draft-n-max 3`, ~15k-token prompt, `-n 256`): default == `LLAMA_KV_MASK_BITS=0` (`1378 chars sha=e8216c7497f0`).  `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `94d1f9071ec4`, bf16 `9fde951db8b9`, plain == draft-mtp on 3-device tensor).  `gate-park-idle-slots.sh` PASS (8 park + 6 unpark moves traced, 1 fallback, post-concurrency solo compaction traced, park == lazyoff A/B/C/D/E).  Block-0012 gates: `gate-ckpt-reuse.sh` PASS (keep 3, created 5<8, A1-A4 text identical); `gate-state-pipe.sh` PASS (5/5 cycles byte-identical, pipelined -14.2 %, threaded copy -12.1 %); `gate-seqpar.sh` PASS (ON == OFF `91ef8940d66e`, KLD 0.000000 / 100.000 %, BF16 wire == round control 0.011538 / 96.716 %, 2-rank scratch 13.39 MiB cap 24, `-sm relaxed-tensor` `91ef8940d66e`).  `gate-kv-window-split.sh` PASS (3/2/1-device, uneven split, MTP acceptance 0.40476, big2, fit arms).  `gate-kv-residency.sh --window-only` PASS (window `wref == wres == wspill be904e86f248`, `wspill` 16 credits taken/freed, `wres` 0; restore holder 27518 MiB, restored 24392 tokens, ref/restored `605ada875848`, 0 refused writes; stage `865b41ce941e`, sstale `10cb3f2e2d08`/`81eb31796938`; a concurrent-run attempt was discarded, the alone run PASSed).  `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`, tsplit).  MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, `draft-mtp n3` vs none) `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; the pre-PR r708 build reproduces the R hash, rates 114.4->212.9 / 111.6->206.3 / 114.2->233.5 / 115.0->253.2 t/s).  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0 (TG 30.98 / 133.27 / 224.96 t/s).  `gate-optional-build.sh` SKIP (0 optional).  GPU journals clean on all three boxes (session window since 06:13 clean).

**Records.**  `patches/README.md` 261231.004; `INVARIANTS.md` r709; `CONTRIBUTORS.md` PR #699; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §85; `MANIFESTS.md` block 0012/0014 gate row; `benchmarks/2026-12-31-pr699-kv-seq-index.md`; `archive/work/pr-699-kv-seq-index-r708/RESOLUTION.md`; `wip/CAMPAIGNS.md` archived note.  Release actions (tag/push, fork refresh, GitHub Release, container publish/verify) follow in the next entry.

## 261231.003 (r708) -- release actions: `v20-96585a55b-r708` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Release commit `dd0760d0c4c2de5744c42584d8eeb70860bb7864` on `main` (pushed to `https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `5865e03e..dd0760d0`), tagged annotated **`v20-96585a55b-r708`** (tag object `6350a6dc382683c94d621321793e8fc5bd4d7b59`) and pushed; this post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r708` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `f1a7896eb0588504baa2f9f381bb91a1472b3769`, derived tip `b7a497917`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --push --yes` (with `ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`) re-cut the released tree: strict 21/21 apply at `96585a55b`; applied tree `f1a7896eb0588504baa2f9f381bb91a1472b3769` == `release.json.tree`; applied tip `b7a497917` == `release.json.tip`; force-with-lease push `rdna-boosts` `41c967993 -> b7a497917` to the personal fork only; confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` = `b7a497917ff32ea3535c74f86fd08add371708f1`.

**GitHub Actions / Release.**  `Release patch set` run 52961726282 completed success; GitHub Release published at https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r708 with `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` run 52961722968 (`main`) completed success; the tag-push run 52961726197 was still in progress at record time (the same `validate-set.sh` passed locally on the release tree).

**Gate evidence.**  Recorded with `scripts/gate-evidence.sh` on tree `f1a7896eb0588504baa2f9f381bb91a1472b3769` (21 PASS rows: validate-set, build-all, check-credit, check-gen-docs, check-gpu-faults, check-offline-tests, check-shlib-symbols, coherence, gate-host-pool, gate-kv-residency, gate-kv-window-split, gate-optional-build, gate-prefill-logits, gate-prefill-logits-r1-shape, gate-prefill-logits-r4b-exact, llama-batched-bench, mtp-four-axis, mul-mat-id-op-matrix, mul-mat-op-matrix, r2b-shexp-check, test-kv-cache).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r708` tags (`full-rocm-10.2-v20-96585a55b-r708`, `rocm-10.2-v20-96585a55b-r708`) and module coverage are missing while the moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `b7a497917ff32ea3535c74f86fd08add371708f1` (tree `f1a7896eb0588504baa2f9f381bb91a1472b3769`), clean and built (`build-rocm` rc 0); `fingon` (gfx1100) and `halo` (gfx1151) are on `rdna-boosts` at the same commit/tree, clean and built rc 0.  `TODO` #507 remains **OPEN** (its r685 BF16 cross-arch arm checklist was not run; no TODO edit was made).

## 261231.002 (r708) -- fold `archive/work/rdna3-residuals/` R1+R2b+R4b into existing blocks `0014` + `0016`; release `v20-96585a55b-r708` prepared

**Fold (no block added/renumbered/retired, `0300` untouched, no new env/option/`#define`/TODO).**  Folded the three maintainer-approved campaign candidates onto r707 (`base` `96585a55b`, old tip `41c967993`) with `scripts/fold-into-blocks.py --fix-whitespace`: `0014` `ggml/src/ggml-cuda/mmvq.cu` (R2b Q8_0 `small_m` router+shexp-down co-launch); `0016` `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`, `mm.cu`, `mm.cuh`, `mmb.cu`, `mmq.cu` (R1 dense k-quant hipBLASLt route shape predicate on RDNA3_5 with `mm.cu`/`mm.cuh` explicitly deferred to `0016` for closure; R4b RDNA3_5 routed k-quant exact path declined for `T<1024`).  New tree `f1a7896eb0588504baa2f9f381bb91a1472b3769`, derived tip `b7a497917`, release `v20-96585a55b-r708`, 20 official + `0300` = 21 default, 0 optional; one new numeric row `r708-rdna35-cublas-kquant` (`family-switch`).  `make-patches.sh` regenerated the 21 patches + `rdna-boosts-all.patch`; `make-release.sh` derived tip/tree; `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 0 moved / 0 new, hub churn code-only, credit 67 handles / 275 rows / 0 debt, numeric register 110 rows); `check-credit.sh`/`check-gen-docs.sh`/`check-windows-portability.sh`/`check-windows-paths.sh` OK.

**Validation (tree `f1a7896eb0588504baa2f9f381bb91a1472b3769`).**  Whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-offline-tests.sh` PASS (4 environment-exempt); `test-kv-cache` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (soar 1 GPU + 3-GPU tensor, and halo), 9B Q8_0 `116 chars sha=0fcee4c7c9cb` on fingon, halo anchors Glimmer `ffae1bf513fd` / Qwen4 `705847fd24a5` / Flash-Next `7a8734a9f1a6`; R1 family-switch KLD halo Glimmer (`--ctx 2048 --chunks 3 --ub 2048 --kv q8_0`, base/control PPL 7.8227) **0.000453 / 99.055 %** PASS (control 0.000000 / 100.000 %); R4b exact KLD halo Qwen4 UD-Q4_K_M (`--ctx 2048 --chunks 4 --ub 2048 --kv q8_0`, base PPL 6.9681) **0.000000 / 100.000 %** PASS vs `GGML_CUDA_MMB_TYPES` k-quant-off; R2b `GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` on fingon Flash-Next + MTP draft **0 mismatched words**; op matrices halo `MUL_MAT` **4132/4132** and `MUL_MAT_ID` **1805/1805**, soar `MUL_MAT_ID` 1805/1805 (`MUL_MAT` 4131/4132 with the known pre-existing wide f16 `n=2105344` case under `ROCBLAS_USE_HIPBLASLT=0`, INVARIANTS r604); `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`); `gate-kv-residency.sh --window-only` PASS (16 credits, restore `605ada875848`, 0 refused, reclaim 8 MiB at 64 MiB, sstale `10cb3f2e2d08`/`81eb31796938`); `gate-kv-window-split.sh` PASS (`win3 057ea27b1009`, `win2 7a7430617465`, MTP acceptance 0.40476); `gate-optional-build.sh` SKIP (0 optional); MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`) with MTP faster on all four; `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0 (TG 15.73 / 57.65 / 98.21 t/s); GPU journals clean on all three boxes.  Gate evidence recorded for tree `f1a7896eb0588504baa2f9f381bb91a1472b3769` (21 rows including the R1/R4b/R2b/op-matrix rows).

**`TODO` #507:** left **OPEN** — its r685 cross-arch BF16 arm checklist was not run here; the campaign's R5/R8 recorded it and the maintainer has not yet confirmed closing/re-scoping it.  Records: `patches/README.md` 261231.002; `INVARIANTS.md` r708; `MANIFESTS.md` r708; `scripts/numeric-defaults.tsv` `r708-rdna35-cublas-kquant`; `archive/work/rdna3-residuals/RESOLUTION.md` and results.  Release actions (tag/push, fork refresh, GitHub Release, container verify) follow.

## 261231.001 (r707) -- `rdna3-residuals` campaign closed and archived: R1 gfx1151 shape-scoped k-quant hipBLASLt route candidate, R2 MoE reach/co-launch residuals closed with census; two candidates kept for maintainer decision, no delivery change

**Campaign close (docs/campaign only; no delivery patch/block/env/option/TODO touched, so no release gate is owed).** `archive/work/rdna3-residuals/` moved whole from `wip/` (no stub left; `wip/CAMPAIGNS.md` row removed and archived note added). Records: `archive/work/rdna3-residuals/RESOLUTION.md`, `results/r1-kquant-cublas-gfx1151-shape.md`, `results/r2-moe-reach-residuals.md`.

**R1 -- candidate validated, NOT folded (block `0006`/`0012` fold decision).** Halo gfx1151 dense Q4_K/Q6_K hipBLASLt route shape predicate: RDNA3_5 only, `ne11 >= 1536`, `K % 1024 == 512` (selects Glimmer `K=6656/19968` and Flash-Next `K=2560` wins, excludes Glimmer `K=4096`, Qwen4 `K=2048/4096` and Flash-Next `K=6144` losses). Halo candidate vs kill-switch off: Glimmer pp2048/4096 **+15.4 %/+14.4 %** (544/525 vs 471/459 t/s), Flash-Next **+0.6 %/+1.1 %** (927.5 vs 917.1 pp4096), Qwen4 neutral; family-switch KLD `--ctx 2048 --chunks 3 --ub 2048 --kv q8_0` **0.000453 / 99.055 %** PASS (control `0.000000 / 100.000 %`); long-prompt greedy text identical on all three packs (Glimmer `6a26fb7118ca`, Qwen4 `bfe9cbd8d06c`, Flash-Next `62338d35b583`); width probe PASS maxdiff 0; `MUL_MAT` op matrix 4132/4132; gfx1100 route unchanged by construction (candidate compiled on halo only; fold validation owes gfx1100 build). Patch `archive/work/rdna3-residuals/patches/2026-12-31-r1-kquant-cublas-gfx1151-shape.diff` sha256 `01c0e8f283d53f7933c5487fbe106166bf0ba733dd65cc412a3103601cdaec02`.

**R2 -- CLOSED with census.** R2a NemoChonk MXFP4 fingon + GSQ halo: router topk-moe folded T=1/2/4 f32, zero `SHEXP_DOWN` events (graph-order adjacency not met; no code). R2b gfx1100 Flash-Next + MTP draft: main `ffn_down_shexp` IQ4_NL co-launches, draft `blk.48.ffn_down_shexp` Q8_0 T=1 declines 4/4 via `small_m=1`; 2-line `mmvq.cu` candidate makes it co-launch exact (`GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` 0 mismatched words), greedy text `82 chars sha=7a8734a9f1a6` default == `SHEXP_DOWN=0`, timing below host-stream noise (53.8/59.9 vs 59.4/59.2 t/s) -> reach candidate validated, no default-win claim, NOT folded. Patch `.../patches/2026-12-31-r2b-shexp-q8-small-m-co-launch.diff` sha256 `e7176406d0931dfbbd83281e80e5882769e5a70f13b6be69c0041f33e05713e4`. R2c gfx1151 co-launch never arms (zero `SHEXP_DOWN` events Flash-Next halo plain/MTP+draft), Q8_0 `nwarps=2` packing remains conditional/unreached. R2d: cat2 reached Flash-Next halo (`row_concat_cat2: iq4_xs + q6_K tokens 1`), qkvz Q6_K now reached Flash-Next fingon (`qkvz_reorder: attn_qkv rows 10240 attn_gate rows 6144 tokens 2/4`), `glu_q8_1_mark: mmid` unreached, F32-mix HC write+read fires (halo NemoChonk GSQ `82 fused writes, 82 with the read`) vs MXFP4 BF16 mix decline. R2e closed/not justified per parent §5. Also archived earlier closed items: R3b/R3d closed, R3a/R3c deferred, R4a closed / R4b candidate, R5/R6/R7 closed, R8 record done.

**Pending maintainer decisions (left untouched):** R1 fold, R2b fold/drop, R4b fold, R6 GDN conv decode/norm non-bit-identical finding, `TODO` #507 close/re-scope.

**State.** Both `fingon`/`halo` `~/llama.cpp` clean on r707 tree `1174918da9fd52e1664c9b64548d4e37985e3d44`, rebuilt; `check-shlib-symbols.sh` 16/16 both, `check-gpu-faults.sh` clean both (all temporary instrumentation reverted).


## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
