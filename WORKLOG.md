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
## 261230.023 (r707) -- release actions: `v20-96585a55b-r707` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Integration commit `bbe5d73b534fcc762b7058bdfd6cebf9e7757ccc` on `main` (pushed to `https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `6fc91cb8..bbe5d73b`), tagged annotated **`v20-96585a55b-r707`** (tag object `f8f1cfd4ce435bba9770f460d4fb08bfa6d32076`) and pushed; this post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r707` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `1174918da9fd52e1664c9b64548d4e37985e3d44`, derived tip `41c967993`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --push --yes` (with `ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`) re-cut the released tree: strict 21/21 apply at `96585a55b`; applied tree `1174918da9fd52e1664c9b64548d4e37985e3d44` == `release.json.tree`; applied tip `41c967993` == `release.json.tip`; force-with-lease push `rdna-boosts` `4d35c82b2 -> 41c967993` to the personal fork only; confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` = `41c9679936cb72c8c3e643bcf48209516ef83086`.  The tree was already built and gated on `soar` (`--build --gates` full run logged in `/tmp/fork-refresh-r707-build.log`: build rc 0, `check-shlib-symbols.sh` 16/16, coherence, canonical prefill-logit `0.000000 / 100.000 %`), so the push pass did not rebuild or re-buy the gates.

**GitHub Actions / Release.**  `Release patch set` run 52893883621 success; GitHub Release published at https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r707 with `patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` runs 52893878131 (`main`) and 52893883610 (`v20-96585a55b-r707`) both success.

**Gate evidence.**  Recorded with `scripts/gate-evidence.sh` on tree `1174918da9fd52e1664c9b64548d4e37985e3d44` for validate-set, build-all, check-credit, check-gen-docs, check-shlib-symbols, check-offline-tests, gate-optional-build, gate-prefill-logits, coherence, gate-kv-residency, gate-kv-window-split, test-kv-cache, mtp-four-axis, llama-batched-bench, gate-host-pool and check-gpu-faults (16 PASS rows; raw logs in `/tmp`: `validate-r707-draft.log`, `fork-refresh-r707-build.log`, `check-credit-r707-final.log`, `check-gen-docs-r707.log`, `check-offline-r707.log`, `gate-optional-r707.log`, `gate-kv-res-final.log`, `gate-kv-window-split-r707.log`, `coh-r707-*.log`, `test-kv-cache-r707.log`, `mtp_axes_r707_summary.txt`, `batched-r707.log`, `gate-host-pool-r707.log`, `check-gpu-faults-r707.log`).  `test-kv-cache` and `check-gpu-faults` were re-run to capture their logs on this tree; both green.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r707` tags (`full-rocm-10.2-v20-96585a55b-r707`, `rocm-10.2-v20-96585a55b-r707`) and module coverage are missing while the moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `41c9679936cb72c8c3e643bcf48209516ef83086` (tree `1174918da9fd52e1664c9b64548d4e37985e3d44`), working tree clean and built (`build-rocm` rc 0); `fingon` (gfx1100) and `halo` (gfx1151) carry branch `r707-test` at the same commit/tree, clean and built rc 0.  `~/llama-fold-pr697` remains a disposable scratch clone.

## 261230.022 (r707) -- PR #697 integrated: windowed KV slides keep their released VRAM as VMM slide credits, with a pool reclaim fallback and debug/selftest/gate coverage; folded into blocks `0016` + `0019`; release `v20-96585a55b-r707` prepared

**Assessment (contributor PR #697, `@briansp2020`, branch `wip/kv-window-credits-r705`, base r705).**  The diagnosis and fix are sound: with `--kv-window`, a device->host slide released VRAM to the driver where workspace pools could take it before the region's next device mapping, causing the intermittent `grow_regions ... growth refused ... free device memory` abort on a full card.  The submission applied cleanly to r706 (`27d7f748` -> `5b0623e2` on r705); its 7900 XTX / ROCm 10.1 / legacy-pool evidence (r702 stock 3/5 aborts vs patch 0/5, r704 stock 2/3 vs 0/3; greedy replies identical 5/5 at `-c 24576`/`32768`) is consistent with its logs.  **Finding and adaptation (the PR tested only `GGML_HIP_NO_VMM=ON`, while the delivery default is the VMM pool):** on the default build `gate-kv-residency.sh --window-only` failed `rrestore` (64 MiB free) after a 0-refused-write restore because the plain-`cudaMalloc` credits retained ~52 MiB of the window's precommit/grid-rounding cushion and the workspace pool's `cuMemCreate(6 MiB)` then failed at 42 MiB reported free.  The integrated form keeps credits as **VMM physical allocation handles** (`cuMemCreate`/`cuMemRelease`, same allocator as mappings and slide reserve, not HIP-runtime blocks), and adds `ggml_cuda_vmm_region_reclaim_credits(device, bytes)` called by `ggml_cuda_pool_vmm::alloc` when its own `cuMemCreate` fails (reclaims oldest credits and retries once) before the wide-band fallback or abort.  Also added a selftest credit take/spend check pair, `LLAMA_KV_REGION_DEBUG` `slide credit taken/spent/freed` lines, and non-vacuity assertions in `gate-kv-residency.sh --window-only` (`wspill` logs credits taken/freed, `wres` logs none; pre-fix r706 fails these and the 64 MiB restore arm).

**Fold (no new block/renumber/retirement/`0300` change; no new env var/option/define/TODO).**  PR #697 merged into `main` (`6fc91cb8`) for the formal merged-PR acknowledgement; submission moved whole to `archive/work/kv-window-credits-r705/` with a `RESOLUTION.md` (no stub).  Folded with `scripts/fold-into-blocks.py --fix-whitespace` (last-touch) onto r706 (`base` `96585a55b`, old tip `4d35c82b2`): `0016` `ggml-cuda-vmm-region.cu` + `ggml-cuda-vmm-region.h`, `0019` `ggml-cuda.cu`; `make-patches.sh` + `make-release.sh` produced release `v20-96585a55b-r707` (tree `1174918da9fd52e1664c9b64548d4e37985e3d44`, derived tip `41c967993`, 20 official + `0300` = 21 default, 0 optional).  `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 275 rows / 0 debt, numeric register 109 rows); `check-gen-docs.sh` OK; `check-windows-portability.sh`/`check-windows-paths.sh` OK; `gate-optional-build.sh` SKIP.

**Validation (tree `1174918da9fd52e1664c9b64548d4e37985e3d44`, derived tip `41c967993`, release `v20-96585a55b-r707`).**  Whole-set build rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-offline-tests.sh` PASS (4 environment-exempt); `test-kv-cache` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  `gate-kv-residency.sh --window-only` **PASS** gfx1201 (selftest PASS both quarantine states; window `wref == wres == wspill be904e86f248`, 16 flips/64 MiB host, 16 credits taken and freed, `wres` 0 credits; restore holder 27524 MiB, restored 24392 tokens, ref/restored `605ada875848`, 0 refused writes, reclaim 8 MiB for a 6 MiB pool request; stage `865b41ce941e`, sstale `10cb3f2e2d08`/`81eb31796938`; faults 0, journal clean) and **PASS** on gfx1100 `fingon` (`MODEL_WIN=Qwen3.5-9B-Q8_0`, holder 15700 MiB, restore ref/restored `6cdf9720a759`, 0 refused writes, 16 credits); selftest PASS on gfx1151 `halo`.  `gate-kv-window-split.sh` **PASS** gfx1201 (3/2/1-device, uneven split, MTP acceptance 0.40476, `-c 1048576` big2, fit arms; `win3 057ea27b1009`, `win2 7a7430617465`, 32 flips/device, journal clean).  Coherence: 4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU + 3-GPU tensor) and `halo`; 9B Q8_0 `116 chars sha=0fcee4c7c9cb` on `fingon`.  MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (27B Q8_0, q8_0 KV) rc 0 (TG 19.10 / 72.90 / 131.77 t/s); `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`); GPU journals clean.

**Records.**  `patches/README.md` 261230.022; `INVARIANTS.md` r707; `CONTRIBUTORS.md` PR #697; `DIAGNOSTIC.md` §17.0 `LLAMA_KV_REGION_DEBUG` row; `scripts/README.md` gate-kv-residency row; `MANIFESTS.md` block 0016/0019 + gate 19 + release header; `benchmarks/2026-12-30-pr697-kv-window-credits.md`; `archive/work/kv-window-credits-r705/RESOLUTION.md`; `wip/CAMPAIGNS.md` archived note.  Release actions (tag/push, fork refresh, GitHub Release, container publish/verify) are owed and recorded in the next entry.

## 261230.021 (r706) -- release actions: `v20-96585a55b-r706` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Promotion commit `699db2ac526149fa0abd973b9b3e7a6de12ba487` on `main` (pushed to
`https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `59075c00..699db2ac`), tagged annotated
**`v20-96585a55b-r706`** (tag object `f7679b7c4311dfe69fc5b3c81f978139b6e41857`) and pushed; this post-release
record commit follows it on `main`.  `release.json` = `v20-96585a55b-r706` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `9db24d1bbbff15cccaba3acb4f2fc8b096dd858f`, derived tip
`4d35c82b2`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --build --gates --push --yes` (with
`ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`) built the released tree and passed the shared-library
check (16/16), the coherence gate and the canonical prefill-logit gate (`0.000000 / 100.000 %` on Qwen3.8-27B
Q8_0, candidate build `4d35c82b2`); strict 21/21 apply at `96585a55b`; applied tree
`9db24d1bbbff15cccaba3acb4f2fc8b096dd858f` == `release.json.tree`; applied tip `4d35c82b2` ==
`release.json.tip`; force-with-lease push `rdna-boosts` `c02a23451 -> 4d35c82b2` to the personal fork only;
confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
`4d35c82b24449717d66f9f58de0b608b12217f40`.

**GitHub Actions / Release.**  `Release patch set` run 52882508449 success; GitHub Release published at
https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r706 with `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` runs 52882505367 (`main`) and
52882508450 (`v20-96585a55b-r706`) were in progress at record time.

**Gate evidence.**  Recorded with `scripts/gate-evidence.sh` on tree `9db24d1bbbff15cccaba3acb4f2fc8b096dd858f`
for build-all, validate-set, check-credit, check-gen-docs, check-shlib-symbols, check-offline-tests,
gate-optional-build, gate-prefill-logits, coherence, gate-host-pool, mtp-four-axis, llama-batched-bench and
check-gpu-faults.  Raw logs in `/tmp` (`validate-r706.log`, `build-r706-final.log`, `check-offline-r706.log`,
`kld-default-r706.log`, `kld-bimodal-cmp.log`, `kld-bim-layer-cmp.log`, `kld-bim-tensor-cmp.log`,
`gate-host-pool-r706.log`, `mtp_axes_r706_summary.txt`, `batched-r706.log`, `fork-refresh-r706.log`); names in
`WORKLOG.md` 261230.020.  GPU journal clean on soar; cross-arch builds rc 0 on gfx1100 (`fingon`) and gfx1151
(`halo`).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r706` tags
(`full-rocm-10.2-v20-96585a55b-r706`, `rocm-10.2-v20-96585a55b-r706`) and module coverage are missing while the
moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for
the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it
reports pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `4d35c82b2` (tree
`9db24d1bbbff15cccaba3acb4f2fc8b096dd858f`) and built clean (`build-rocm` rc 0); `fingon` (gfx1100) and `halo`
(gfx1151) carry the same tree content on branch `r706-test` (tree `9db24d1bbbff15cccaba3acb4f2fc8b096dd858f`),
built rc 0, with halo guard/coherence checked and GPU journals clean.

## 261230.020 (r706) -- `TODO` #510 resolved: `--bimodal on` extended to multi-device `-sm layer` and `-sm tensor` splits (per-device complete-layer packing, all-or-nothing across a Meta tensor split, fused in-place); folded into blocks `0016` + `0019`; release `v20-96585a55b-r706` prepared

**What changed (no new block/renumber/retirement; `0300` unchanged; no new env var, CLI option, `#define` or numeric-register row).**
* **`0016` `ggml/src/ggml-cuda/moe-expert-cache.cu`**: `moe_cache_bimodal_enter()` now groups by within-layer device as well as layer: a layer split's candidates are costed/budgeted per device; a tensor split's layer must fit EVERY device's own `seed_floor` + `g_size_request[dev]` budget and allocation/rollback is all-or-nothing across the layer's per-device tables, matching the Meta take-over/in-place all-device contract; existing all-identity layers are counted as kept; the enter census prints the device count.
* **`0019` `src/llama-context.cpp`**: guard now requires every physical device (including all children of a Meta wrapper) to be a discrete `GGML_BACKEND_DEVICE_TYPE_GPU`; one GPU, `-sm layer` and `-sm tensor` over discrete GPUs are accepted, integrated/CPU-only/non-discrete WARN (`--bimodal requires discrete GPU device(s) only; disabling it (...)`) and disable, MTP draft stays silently disabled.
* **`0019` `ggml/src/ggml-backend-meta.cpp`**: Meta device iface forwards `moe_cache_bimodal_enter`, `moe_cache_bimodal_active` and `slab_enabled` so `sched_bimodal_force_stage()` works for `-sm tensor`'s whole-split `stage_input` ring; Meta `moe_cache_take_over`/`moe_cache_in_place` drop the contiguous-axis-1 restriction so fused/segmented (`n_segments > 1`) identity tables are consumed in place across the split, all-or-nothing.
* **`0019` `common/arg.cpp` + generated docs**: `--bimodal` help updated to discrete GPU device(s) wording; `tools/{cli,completion,server}/README.md` regenerated.

**Placement.**  Folded with `scripts/fold-into-blocks.py --fix-whitespace` onto the official r705 chain (`base` `96585a55b`, old official tip `31267c16c`, new official tree `e792051de4d99695eedf6d159dec53ff3d3792b7`), then temporary `0300` replayed unchanged on top (`git cherry-pick --no-commit c02a23451`, clean): final tree `9db24d1bbbff15cccaba3acb4f2fc8b096dd858f`, derived tip `4d35c82b2`, release `v20-96585a55b-r706`, 20 official + `0300` = 21 default, 0 optional.  Check-patch-whitespace OK; closure stays 17 within ratchet 32; block syntax 73 within 76; rung reconciliation 0 unexplained / 0 moved / 0 new.

**Validation on the folded tree.**
* **Greedy coherence (heatmap pinned, no `-lv` on text arms; on vs off identical):** Qwen4 GSQ `-ncmoe 40 -lme mirror` `653 chars sha=5e8dbddf7e48` on 2-device `-sm layer` (19 layers pinned, 57 tables, 7562 MiB, 2 devices), 2-device `-sm tensor` (20 layers, 120 tables, 8080 MiB, 2 devices; `--bimodal active -> STAGE`, `staged in-place set=120 served=114`) and 3-device `-sm layer` (3 kept + 25 pinned, 75 tables, 10054 MiB, 3 devices; with `GGML_SCHED_STAGE_FILL_KEEPUP=0` to carve staging on the 8.7 GB/s link, default zero-carve same text); 3-device uneven `-sm tensor` Flash-Next GSQ-RCO-IQ3_S `-ncmoe 47 -lme mirror` `693 chars sha=f274b3c660dc` (13 layers, 117 tables, 11126 MiB, 3 devices); 2-device fused-table Gemma4 26B-A4B Q4_0 `-ncmoe 20 -lme mirror` `612 chars sha=02e7af5a0fb2` (9 layers, 36 tables, 3708 MiB).
* **Prefill-logit (`gate-prefill-logits.sh`):** canonical 27B point **0.000000 / 100.000 %**; Qwen4 GSQ bimodal off vs on single GPU **0.000000 / 100.000 %** (base PPL 3.6816), 2-device `-sm layer` **0.000000 / 100.000 %** (base PPL 3.6816), 2-device `-sm tensor` **0.000000 / 100.000 %** (base PPL 3.7035).
* **`gate-host-pool.sh`:** **64/64** with true 2-device `tsplit` (`GPU2` default 0,2; 32538.1 MiB pinned, demoted 17 / retired 1, `tsplit SINK=1 == SINK=0` `156 chars sha=83d058e8af9c`, pinlate KLD 0.000000 / 100.000 %).
* **Induced eviction:** `MOE_EXPERT_TAKEOVER_FAULT=1` on both 2-device `-sm layer` and `-sm tensor` evicted pinned complete layers mid-prefill (`evicted 86..146 MiB ... 1 table(s) stood down` layer; `44..70 MiB ... 1 table(s) stood down` tensor), re-armed all 120/240 tables at the drop and kept `5e8dbddf7e48` on both.
* **MTP / batched-bench:** MTP four-axis Protocol A with `--bimodal on` (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, q8_0 KV) rc 0 (TG 19.57 / 75.51 / 132.61 t/s).
* **Guard:** halo gfx1151 integrated GPU WARNs `--bimodal requires discrete GPU device(s) only; disabling it (integrated GPU (shared host/device memory))`; `--device none` WARNs `(no GPU device)`.
* **Cross-arch:** whole-set builds rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); halo 4B Q8_0 coherence `100 chars sha=1c5d32ac537d` identical off/on; fingon build rc 0 (runtime coherence not run -- GPU 0 occupied by a live server during the session).
* **Gates on the final tree:** `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree `9db24d1bbbff15cccaba3acb4f2fc8b096dd858f`, whitespace OK, closure 17/32, block syntax 73/76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 274 rows / 0 debt, numeric register 109 rows); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `gate-optional-build.sh` SKIP (0 optional); whole-set build rc 0 on gfx1201 (and gfx1100/gfx1151); `check-gpu-faults.sh` clean since 19:00.  Gate evidence recorded with `scripts/gate-evidence.sh` on tree `9db24d1bbbff15cccaba3acb4f2fc8b096dd858f`.  Release actions (commit/tag/push, fork refresh, GitHub Release, container verify) are recorded in 261230.021.

**Records.**  `ENVIRONMENT.md` §79, `DIAGNOSTIC.md` §79, `patches/README.md` 261230.020, `MANIFESTS.md` r706, `INVARIANTS.md` r706, `TODO.md` #510 removed; `archive/work/bimodal-slab/RESOLUTION.md` remains the r693 single-GPU record.

## 261230.019 (r705) -- release actions: `v20-96585a55b-r705` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; PR #696 comment posted with 3-GPU finding; container image publish/verify owed

**Release state.**  Promotion commit `44b15d77e81090a2ade4aed5785da2cc117379cd` on `main` (pushed to
`https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `b4e71d35..44b15d77`), tagged annotated
**`v20-96585a55b-r705`** (tag object `b6b0e7abad9b2f1f861f9d2ee230d8b7cfe7f3f0`) and pushed; this post-release
record commit follows it on `main`.  `release.json` = `v20-96585a55b-r705` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `27d7f748d03a372ec548be28810d4a78ae0e2851`, derived tip
`c02a23451`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --build --gates --push --yes` (with
`ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`) built the released tree and passed the shared-library
check (16/16), the coherence gate and the canonical prefill-logit gate (`0.000000 / 100.000 %` on Qwen3.8-27B
Q8_0, candidate build `c02a23451`); strict 21/21 apply at `96585a55b`; applied tree
`27d7f748d03a372ec548be28810d4a78ae0e2851` == `release.json.tree`; applied tip `c02a23451` ==
`release.json.tip`; force-with-lease push `rdna-boosts` `51967c036 -> c02a23451` to the personal fork only;
confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
`c02a234517a1d9985ab8c6b43e57673214141f70`.

**GitHub Actions / Release.**  `Release patch set` run 52874497613 success; GitHub Release published at
https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r705 with `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` runs 52874490447 (`main`) and
52874497732 (`v20-96585a55b-r705`) were in progress at record time (the PR #696 merge-run 52872081126 was
success).

**PR #696 report.**  Comment posted on https://github.com/stew675/llama-cpp-rdna-boosts/pull/696#issuecomment-8239928747
reporting the reproduced 2-GPU wins (+24 % Flash-Next pp8192, +32 % dense 27B, +21 % Qwen4 host experts,
identical text, no faults), the 3-GPU Flash-Next decode regression (tg128 48.27 -> 38.43/40.07 t/s, -17..-20 %,
no faults, `TODO` #512), the adaptation (`defer_alloc_sync_active` gating, `GGML_ENV_STR`, one-time census, gate
95, default-OFF decision), and inviting a follow-up patch for 3+ GPUs.

**Gate evidence.**  Recorded with `scripts/gate-evidence.sh` on tree `27d7f748d03a372ec548be28810d4a78ae0e2851`
for build-all, validate-set, check-credit, check-gen-docs, check-numeric-policy, check-shlib-symbols,
check-offline-tests, gate-optional-build, gate-prefill-logits, coherence, gate-sched-defer-alloc (gate 95),
gate-sched-prefetch, gate-two-lane-prefill (gate 67), mtp-four-axis, llama-batched-bench and check-gpu-faults.
Raw logs in `/tmp` (`validate696-final.log`, `build707-clean.log`, `check-offline-r705.log`,
`gate-prefill-logits-r705.log`, `gate95-final.log`, `gate-sched-prefetch-r705.log`, `gate-two-lane-r705.log`,
`mtp4-summary.log`, `batched-r705.log`, `coh-1g.log`, `coh-3g.log`, `fork-refresh-r705.log`); names in
`WORKLOG.md` 261230.018.  Clean `CLEAN=1` builds rc 0 on all three boxes (gfx1201/gfx1100/gfx1151); GPU
journals clean on all three.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r705` tags
(`full-rocm-10.2-v20-96585a55b-r705`, `rocm-10.2-v20-96585a55b-r705`) and module coverage are missing while the
moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for
the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it
reports pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `c02a23451` (tree
`27d7f748d03a372ec548be28810d4a78ae0e2851`) and built clean (`build-rocm` rc 0); `fingon` (gfx1100) and `halo`
(gfx1151) carry the same tree content on branch `r705-test` (fetched from a bundle, `27d7f748d03a372ec548be28810d4a78ae0e2851`), built clean (`CLEAN=1` rc 0), with `check-shlib-symbols.sh` 16/16, coherence 9B
`0fcee4c7c9cb` on fingon, 4B `7e6229b260f6` / 9B `0fcee4c7c9cb` on halo, gate 95 1-device PASS on both, and
GPU journals clean.  No campaign or `wip/` state remains for PR #696 beyond the archived submission move;
`wip/rdna3-residuals/` remains seeded and untouched.

## 261230.018 (r705) -- PR #696 integrated: opt-in `-sm layer` multi-device alloc-sync deferral (`GGML_SCHED_DEFER_ALLOC_SYNC`, default OFF); 2-GPU prefill +21..+32 %, 3-GPU Flash-Next decode -17..-20 % recorded as TODO #512; folded into block `0019`; release `v20-96585a55b-r705` prepared

**Assessment (contributor PR #696, `@briansp2020`, branch `wip/defer-alloc-sync-r701`, base r701).**  One file
`ggml/src/ggml-backend.cpp`: `GGML_SCHED_DEFER_ALLOC_SYNC=1` (opt-in, default off) makes
`ggml_backend_sched_alloc_splits()` skip the full multi-device synchronize when `buffers_grown == false` and no
Meta backend is present (`-sm layer`, >1 async device), and makes the two blocking split-input copy fallbacks in
`ggml_backend_sched_copy_input()` synchronize their whole destination backend while the skip is active.  The PR
measured 2x R9700 Flash-Next IQ3_XXS `-sm layer -ub 2048 -b 2048 -c 131072`: pp 8K/31K/100K +19/+22/+21 %,
decode -1-2 %; it disclosed 3 GPUs, other models, several slots and host experts as untested.

**Claims reproduced and the 3-GPU finding (gfx1201 `soar`, ROCm 10.2, pins `ROCBLAS_USE_HIPBLASLT=0
MOE_EXPERT_HEATMAP=load`, interleaved).**  **2x R9700 `-sm layer`**: Flash-Next `llama-bench -p 8192 -n 128`
pp8192 2346.75/2361.59 -> **2921.67/2932.00 t/s (+24 %)**, tg128 51.00/50.99 -> 49.88/49.85 (-2.2 %), greedy
8K/31K/100K identical (`b2942a391920` / `4e8c5b3d4d89` / `acd9f217ea61`); dense Qwen3.8-27B Q8_0 pp8192
1890.40/1878.21 -> **2492.83/2503.74 (+32 %)**, tg128 18.98 -> 18.85; Qwen4-35B-A3B UD-Q4_K_XL `-ncmoe 40` pp
3141.8 -> **3789.3 (+21 %)**, tg flat.  **3x R9700 `-sm layer`**: Flash-Next pp8192 2478.34/2495.70 ->
2560.39/2572.34 (+3 %) but tg128 **48.27 -> 38.43/40.07 (-17..-20 %)** (`llama-cli` 8K decode 46.2 -> 38.5);
greedy text identical on 8K/31K/100K and no GPU faults; dense 27B pp +8 % / tg -1 %, Qwen4 host experts pp +3 %
/ tg flat.  The 3-GPU decode regression was reported to the contributor and filed as `TODO` #512 (maintainer
confirmed the filing); the switch ships **opt-in default OFF** (maintainer decision), not default-on.

**Adaptations.**  Gated the two `copy_input` full-backend synchronizations on a scheduler
`defer_alloc_sync_active` flag set only when the skip actually ran, so 1-device and `-sm tensor` (Meta) are
truly inert (the submitted patch changed them whenever the env was set); switched to `GGML_ENV_STR`; added the
one-time `-lv 4` activation census.  Added gate 95 `scripts/gate-sched-defer-alloc.sh`, `ENVIRONMENT.md` /
`DIAGNOSTIC.md` §84, `TODO` #512, `CONTRIBUTORS.md` PR #696 and the archived submission
`archive/work/pr-696-defer-alloc-sync-r701/RESOLUTION.md` (no stub).  Also fixed
`scripts/gate-sched-prefetch.sh`'s literal `KEEPOUT="(mktemp -d)"` default expansion (stray directory on a
host run).  PR #696 merged into `main` (`b4e71d35`) for the formal merged-PR acknowledgement.

**Fold (no new block/renumber/retirement/`0300` tree change).**  Folded with
`scripts/fold-into-blocks.py --fix-whitespace` (last-touch) onto r704 (`base` `96585a55b`, old tip `51967c036`,
new tree `27d7f748d03a372ec548be28810d4a78ae0e2851`, derived tip `c02a23451`): `0019`
`ggml/src/ggml-backend.cpp`; 20 official + `0300` = 21 default blocks, 0 optional; rung reconciliation 0
unexplained / 0 moved / 1 new env (`GGML_SCHED_DEFER_ALLOC_SYNC`), closure 17 within ratchet 32, block syntax 73
within 76, whitespace OK, hub churn 0.

**Validation (tree `27d7f748d03a372ec548be28810d4a78ae0e2851`, derived tip `c02a23451`, release
`v20-96585a55b-r705`).**  Whole-set clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0 on gfx1201, gfx1100 (`fingon`)
and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 on all three;
`check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `check-credit.sh --strict` PASS
(67 handles / 274 rows / 0 debt); `check-numeric-policy.py` OK (109 rows); `gate-optional-build.sh` SKIP (0
optional); `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure
17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn 0);
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence 4B Q8_0 `111 chars sha=7e6229b260f6`
(1-GPU layer + 3-GPU tensor) and 9B `116 chars sha=0fcee4c7c9cb` on `fingon`; MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp`
all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`);
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0 (TG 32.47 /
143.38 / 228.14 t/s); gate 95 `gate-sched-defer-alloc.sh` **PASS** on 3x R9700 (1-device and 2-device tensor
inert, 2-device layer default/`=0` silent and `=1` one `(2 async device(s))` census with identical text
`56c8c4e51a4c`, 3-device `=1` `(3 async device(s))`, journal clean) and 1-device PASS on `fingon` (9B) and
`halo`; `gate-sched-prefetch.sh` **PASS** (A 3118 inputs after compute, `=0` 0, tensor 3118, dense 0, journal
clean); `gate-two-lane-prefill.sh` **PASS 15/15** (engaged text `86b7f9b5aa80`, journal clean); GPU journals
clean on all three boxes.

**Records.**  `patches/README.md` 261230.018; `INVARIANTS.md` r705; `CONTRIBUTORS.md` PR #696;
`ENVIRONMENT.md`/`DIAGNOSTIC.md` §84; `TODO.md` #512; `MANIFESTS.md` gate 95 row + current release;
`benchmarks/2026-12-30-pr696-defer-alloc-sync.md`;
`archive/work/pr-696-defer-alloc-sync-r701/RESOLUTION.md`; `wip/CAMPAIGNS.md` archived note.

## 261230.017 (r704) -- release actions: `v20-96585a55b-r704` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Promotion commit `4833cb813dfc28fbe51aaccda6246c4a4dca0375` on `main` (pushed to
`https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `20eb7b91..4833cb81`), tagged annotated
**`v20-96585a55b-r704`** (tag object `1c0ec310901db6161c353543a9caf76e6c95b5d4`) and pushed; this post-release
record commit follows it on `main`.  `release.json` = `v20-96585a55b-r704` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `6c5d50b81d8c510cc4e7e08ca73dddf87fcf6c94`, derived tip
`51967c036`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --build --gates --push --yes` (with
`ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`) built the released tree and passed the shared-library
check (16/16), the coherence gate and the canonical prefill-logit gate (`0.000000 / 100.000 %` on Qwen3.8-27B
Q8_0, candidate build `51967c036`); strict 21/21 apply at `96585a55b`; applied tree
`6c5d50b81d8c510cc4e7e08ca73dddf87fcf6c94` == `release.json.tree`; applied tip `51967c036` ==
`release.json.tip`; force-with-lease push `rdna-boosts` `1148a3feb -> 51967c036` to the personal fork only;
confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
`51967c036115487579d4c57c84fb07260690bbe8`.

**GitHub Actions / Release.**  `Release patch set` run 52868177148 success; GitHub Release published at
https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r704 with `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` runs 52868169191 (`main`) and
52868177209 (`v20-96585a55b-r704`) were in progress at record time.

**Gate evidence.**  Recorded with `scripts/gate-evidence.sh` on tree `6c5d50b81d8c510cc4e7e08ca73dddf87fcf6c94`
for build-all, validate-set, check-credit, check-gen-docs, check-shlib-symbols, check-offline-tests,
gate-optional-build, gate-prefill-logits, coherence, gate 84 (`gate-rdna3-gqa16-attn`), the r704 attention KLD
points, MTP four-axis Protocol A, `llama-batched-bench` and check-gpu-faults; raw logs in `/tmp` and names in
`WORKLOG.md` 261230.016.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r704` tags
(`full-rocm-10.2-v20-96585a55b-r704`, `rocm-10.2-v20-96585a55b-r704`) and module coverage are missing while the
moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for the
new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports
pushed.  No container image build ran on the primary box.

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `51967c036` (tree
`6c5d50b81d8c510cc4e7e08ca73dddf87fcf6c94`) and built clean (`build-rocm` rc 0); `fingon` and `halo` carried the
same final tree content (`fattn-prefill-rdna3.cu` + `attention.cpp`) and built `all` rc 0, with gate 84 /
coherence / op-matrix validation run there.  No campaign or `wip/` state changed beyond the PR #695 submission
move to `archive/work/pr-695-attn-24w-gfx11-r700/`; `wip/rdna3-residuals/` remains seeded and untouched.

## 261230.016 (r704) -- PR #695 integrated: RDNA3_0 prefill attention handles 24 tokens per block (three staged tiles between two barriers, bit-identical); folded into block `0016`; release `v20-96585a55b-r704` prepared

**Assessment (contributor PR #695, `@briansp2020`, branch `wip/attn-24w-gfx11-r700`, base r700).**  One file
`ggml/src/ggml-cuda/fattn-prefill-rdna3.cu` (+370/-118): the RDNA3_0 head-128 GQA-16 prefill path (q8_0, plus
opt-in iq4_nl K/V) changes from 8/12-wave blocks to **24-wave blocks** (`P3_WGP = 48` blocks per round, the WGPs
of a 7900 XTX/W7900; smaller cards schedule more rounds) staging **three** 32-key K/V tiles between two
barriers, so every tile is dequantized once for 24 tokens instead of 8; whole rounds of one 24-token block per
WGP and rest blocks of 8/12/16/24 active waves (other waves still stage); fully-visible sub-tiles skip mask
work, scales and derived cell positions load ahead of the barriers, softmax rearranged to fewer instructions,
and `p3_src` gains `expand2`, offset-based loads and `p3_opaque`.  The decode/verify/short-read path
(`p3_decode`, `M=1`, `SPLIT`), applicability predicate and `GGML_CUDA_PP_ATTN_RDNA3` /
`GGML_CUDA_DEC_ATTN_RDNA3` / `GGML_CUDA_ATTN_RDNA3_IQ4NL` switches are unchanged.  No new env var, CLI option,
`#define`, temporary block or `TODO`.

**Claims reproduced (ROCm 10.2; gfx1100 `fingon`, gfx1201 `soar`, gfx1151 `halo`).**  The patch applies cleanly
to r703.  **Bit-identical**: two-tree `gate-prefill-logits.sh` comparisons against the pre-change r703 binary
(Glimmer 1.5 30B UD-Q4_K_XL, q8_0 KV, pin `ROCBLAS_USE_HIPBLASLT=0`) read **0.000000 / 100.000 %** at ctx 2048
chunks 1 `-ub 192` (rest code 0), `256` (code 1), `320` (code 2), `448` (code 3) and `1024` (whole rounds +
rest), at ctx 512 chunks 1 `-ub 8/16/48` (decode/short-read; ub8 record-mode self-noise 0.000001 / 100.000 %),
and at the opt-in `iq4_nl` prefill arm (ub 1024); the four existing q8_0 family-switch points reproduce exactly
(0.000417/98.827 %, 0.000439/98.824 %, 0.000428/98.431 %, 0.000344/99.608 %).  **Speed**: interleaved
`llama-bench` gfx1100 (`-b/-ub 2048`, q8_0 KV, `-r 3`) pre-change -> patched t/s: `-p 2048` at depth
0/16K/49K/82K 1266.1/1162.0/1045.5/947.8 -> 1274.2/1190.3/1081.5/993.7 (**+0.6/+2.4/+3.4/+4.8 %**), `-p 512`
at 82K 830.7 -> 865.4 (+4.2 %), `-p 256` at 82K 683.5 -> 720.4 (+5.4 %) -- the same -4..-5 % time at 82K the
PR's r697 box reported; no VRAM change.  **Scope**: only gfx1100 was measured (PR discloses gfx1101/gfx1102 share
`P3_RDNA3` but are unmeasured; gfx1102 register spill would cost speed, not correctness); gfx1201/gfx1151
compile the kernel out and gate 84 confirms their text/hashes unchanged.

**Adaptations made here.**  (1) Clarified the `P3_WGP` comment (fixed 48-block round; smaller cards schedule
more rounds).  (2) Extended `tests/test-backend-ops/attention.cpp` (block `0016`) with prefill dispatch-width
cases at **192, 320, 448 and 576** tokens (rest codes 8/16/24 plus one whole 24-token round) for packed and
derived masks on q8_0 and iq4_nl (+16 op-matrix cases; the existing 256-token case covers code 1), so the new
dispatch mapping is covered by gate 84 rather than only by the PR's own harness.  (3) Moved the submission whole
to `archive/work/pr-695-attn-24w-gfx11-r700/` with a `RESOLUTION.md`; PR merged into `main` (`20eb7b91`) for the
formal merged-PR acknowledgement.

**Fold (no new block/renumber/retirement/`0300` change/TODO).**  Folded with `scripts/fold-into-blocks.py
--fix-whitespace` (last-touch) onto r703 (`base` `96585a55b`, old tip `1148a3feb`, new tree
`6c5d50b81d8c510cc4e7e08ca73dddf87fcf6c94`, derived tip `51967c036`): `0016`
`ggml/src/ggml-cuda/fattn-prefill-rdna3.cu` + `tests/test-backend-ops/attention.cpp`; 20 official + `0300` = 21
default blocks, 0 optional; closure 17 within ratchet 32, block syntax 73 within 76, rung reconciliation 0
unexplained / 0 moved / 0 new, whitespace OK, hub churn 0.

**Validation (tree `6c5d50b81d8c510cc4e7e08ca73dddf87fcf6c94`, derived tip `51967c036`, release
`v20-96585a55b-r704`).**  Whole-set `all` builds rc 0 on gfx1201/gfx1100/gfx1151; `check-shlib-symbols.sh`
16/16 all three; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; gate 84 `gate-rdna3-gqa16-attn.sh` PASS on gfx1100
(`fingon`, FLASH_ATTN_EXT **8157/8157**, width probe PASS, iq4_nl opt-in, kill switches), inert on gfx1201
(`soar`, gate 84 PASS) and gfx1151 (`halo`, gate 84 PASS); `FLASH_ATTN_EXT` **8221/8221** on gfx1201;
`check-shlib-symbols.sh` 16/16; coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer + 3-GPU tensor, and
halo) and 9B Q8_0 `116 chars sha=0fcee4c7c9cb` (fingon and halo); MTP four-axis Protocol A (Qwen3.6-35B-A3B
UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes
(R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`);
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0 (TG
31.73 / 139.41 / 226.01 t/s); GPU journals clean on all three boxes.

**Records.**  `patches/README.md` 261230.016; `INVARIANTS.md` r704; `GREEDY-PURITY.md` §155;
`scripts/numeric-defaults.tsv` row `r704-pp-attn-rdna3-24w`; `CONTRIBUTORS.md` PR #695;
`MANIFESTS.md` gate 84 row + current release; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §8 note;
`benchmarks/2026-12-30-pr695-attn-24w-gfx11.md`;
`archive/work/pr-695-attn-24w-gfx11-r700/RESOLUTION.md`; `wip/CAMPAIGNS.md` archived note.

## 261230.015 (r703) -- release actions: `v20-96585a55b-r703` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; issue #693 replied to and closed; container image publish/verify owed

**Release state.**  Promotion commit `dbeaaf24` on `main` (pushed to
`https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `82b07db4..dbeaaf24`), tagged annotated
**`v20-96585a55b-r703`** (tag object `4d145dd41836a871c4d58810a77e8a70202d53e7`) and pushed; this post-release
record commit follows it on `main`.  `release.json` = `v20-96585a55b-r703` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `83d4804b88b3af870d192335f29a0e58586c98a1`, derived tip
`1148a3feb`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --build --gates --push --yes` built the released
tree and passed the shared-library check (16/16), the coherence gate and the canonical prefill-logit gate
(`0.000000 / 100.000 %` on Qwen3.8-27B Q8_0); its push step refused the checkout's HTTPS origin against the
script's default SSH allow-list, so the push was rerun with
`ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`: strict 21/21 apply at `96585a55b`; applied tree
`83d4804b88b3af870d192335f29a0e58586c98a1` == `release.json.tree`; applied tip `1148a3feb` == `release.json.tip`;
force-with-lease push `rdna-boosts` `4606b46ef -> 1148a3feb` to the personal fork only; confirmed by
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
`1148a3feb6cf1d76fa471004ac514b3e35a41d34`.

**GitHub Actions / Release.**  `Release patch set` run 52853009297 success; GitHub Release published at
https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r703 with `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`.  `Validate delivery set` runs 52853009273 (`v20-96585a55b-r703`)
and 52853005960 (`main`) were dispatched and in progress at record time.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r703` tags
(`full-rocm-10.2-v20-96585a55b-r703`, `rocm-10.2-v20-96585a55b-r703`) and module coverage are missing while the
moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for the
new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports
pushed.  No container image build ran on the primary box.

**Issue #693.**  Replied on the issue with the two root causes, the fixed reserve numbers on both RDNA3 arches, the
gfx1100/gfx1151 op-matrix and KLD results, the r702 always-QSA default note (`LLAMA_QSA_DENSE_SHORTCUT=1`), and
the container status; issue closed as completed (`2026-12-30T22:29:39Z`).

**Tree state.**  `~/llama.cpp` on `soar` is on `rdna-boosts` at `1148a3feb` (tree
`83d4804b88b3af870d192335f29a0e58586c98a1`) and clean-built (`build-rocm` rc 0); `fingon` and `halo` checkouts
were synced from the personal fork to `1148a3feb` / tree `83d4804b88b3af870d192335f29a0e58586c98a1` and rebuilt
(`build-rocm` rc 0; `check-shlib-symbols.sh` 16/16; `check-gpu-faults.sh` clean).  No campaign or `wip/` state
changed; `wip/rdna3-residuals/` remains seeded and untouched.

## 261230.014 (r703) -- issue #693: RDNA3/RDNA3.5 QSA3 q4_0 KV graph-cast bloat (fused Q4_0 key pack, no graph casts) and the r697 FA derived-mask LDS overlap with the RDNA3 probability tile (PR #694); release `v20-96585a55b-r703` prepared

**Findings surfaced before the release commit (2026-12-30).** Issue #693 (@zbldr, gfx1101 Qwen4-35B-A3B IQ3_XXS) reported two
regressions vs r674: (1) +4 prefill nodes per QSA layer (main 6308 -> 6348, draft 201 -> 205 / 207 -> 211) and a
n_ctx-linear `sched_reserve` compute-buffer bloat with q4_0 KV (192k: main 428.17 -> 962.77 MiB, draft
423.98/423.98 -> 876.86 MiB); (2) KLD shift vs r674 (reporter RMS Δp 2.052-2.691 % on f16/q4_0).  Bisected to two
independent r692/r697 changes:

* **QSA3 graph casts (r692 I1 QSA3 default ON for RDNA3_0).**  For a KV type with no fused qsa3 pack kernel (`q4_0`
  K/V, or V `q4_0`/`q5_1` beside non-q8_0 K) `qsa3_f16_cast`/`qsa3_f16_natural` materialised
  `ggml_cast(q4_0 -> F32 -> F16)` (+4 nodes per QSA layer) and full-cache F16/F32 tensors in the compute buffer,
  n_ctx-proportional per QSA layer.  The same bloat was active on `halo` (gfx1151: 192k main 967.19 -> 280.79 MiB,
  draft 875.93 -> 423.98 MiB; nodes 6348 -> 6308 main, 179/185 -> 175/181 draft).  Fix: fused
  `qsa3_pack_keys_q4_0_kernel` in `fattn-qsa3.cu` plus direct-view support for Q4_0 K and Q4_0/Q5_1 V beside any
  supported K; `qwen4exp.cpp` keeps the packed path only for fused-pack types with contiguous natural views and
  never materialises a graph cast; `ggml.c` `ggml_flash_attn_qsa_set_packed` op-contract asserts updated.  With the
  fix the reporter shape reserves 428.17 MiB main / 423.98 MiB draft and 6308/201 prefill nodes (identical to r674),
  with QSA3 still enabled.  The new pack is bit-identical to the old graph-cast path at a q4_0 QSA3 point (two-tree
  KLD -0.000010 / 100.000 %, ctx 2560 ub 2048).
* **r697 FA derived-mask LDS overlap (contributor PR #694, @briansp2020).**  The r697 derived-mask preload kept
  `s_tok_lo`/`s_tok_hi`/`s_bounds` at `tile_mask + ncols1*(nbatch_fa + 8)`, which on RDNA3 (`!swz && nstages <= 1`)
  is the probability tile of the scalar VKQ path; a half-visible K/V pair overwrote the ranges and later tiles were
  masked wrong.  The fix places the ranges after `ntile_prob` under `#if defined(RDNA3)` (RDNA3_0 and RDNA3_5; no
  change on RDNA4).  `test-backend-ops -o FLASH_ATTN_EXT` pre-fix 8100/8121 on gfx1100 -> 8141/8141 after (new QSA
  cases included; gfx1151 8141/8141, gfx1201 8205/8205).  At the reporter's wikitext point the fix restores
  bit-identity vs r674 (-0.000010 / 100.000 %, RMS Δp 0.000 %, same-top-p 100.000 %; halo stock-vs-fixed
  0.001 % / 99.980 % because RDNA3_5's row is `nstages > 1`, so the LDS offset is inert there as well as safe).
* **Residual note:** r702's documented I2 always-QSA default on RDNA3 (`LLAMA_QSA_DENSE_SHORTCUT` off) remains a
  separate §46 family switch; `=1` restores the r674/r700 dense-shortcut regime (the r703 KLD bit-identity above is
  measured with `LLAMA_QSA_DENSE_SHORTCUT=1`; r703 default vs r674 reads the r702 I2 family-switch difference
  0.021655 / 93.588 % at the ctx 512 point).

**Fold (no new block/renumber/retirement/`0300` change/TODO).**  Folded with `scripts/fold-into-blocks.py
--fix-whitespace` (last-touch) on r702 (`base` `96585a55b`, old tip `4606b46ef`, new tree
`83d4804b88b3af870d192335f29a0e58586c98a1`, derived tip `1148a3feb`): 5 paths into existing blocks `0004`
(`fattn-mma-f16.cuh`), `0012` (`fattn-qsa3.cu`), `0014` (`ggml.c` op-contract asserts), `0016` (`qwen4exp.cpp`,
`tests/test-backend-ops/attention.cpp`).  No block added/renumbered/retired, no new env/option/`#define`/TODO;
closure 17 within ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 0 moved / 0 new,
whitespace OK, hub churn code-only (1 header), credit 67 handles / 272 rows / 0 debt, numeric register 108 rows.

**Validation (tree `83d4804b88b3af870d192335f29a0e58586c98a1`, derived tip `1148a3feb`, release
`v20-96585a55b-r703`).**  Whole-set builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`);
`check-shlib-symbols.sh` 16/16 all three; `check-gpu-faults.sh` clean both cross-arch boxes; `FLASH_ATTN_QSA`
59/59 (six new packed Q4_0/mixed K/V cases) and `FLASH_ATTN_EXT` 8141/8141 on fingon and halo, 8205/8205 on soar;
`gate-qsa-multiseq-purity.sh` 21/21 PASS halo; KLD vs r674 base -0.000010 / 100.000 % (f16 ctx 512 chunks 20
Qwen4 Swift, `LLAMA_QSA_DENSE_SHORTCUT=1`), q4_0 QSA3 new pack vs old graph cast -0.000010 / 100.000 % (ctx 2560
ub 2048 Qwen4 Swift); performance no regression (interleaved `llama-bench` q4_0 KV, Qwen4): fingon pp512
1011 -> 1041 / 1070 -> 1102, pp2048 1037 -> 1066 / 1095 -> 1128, tg128 113 -> 115 / 115 -> 116 t/s; halo pp512
1020 -> 1059 / 1078 -> 1088, pp2048 1472 -> 1482 / 1490 -> 1505, tg128 58.4-62.9 -> 62.1-63.0 t/s.
`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within
ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 0 moved / 0 new, hub churn code-only,
credit 67 handles / 272 rows / 0 debt, numeric register 108 rows); `check-credit.sh --strict` PASS;
`check-numeric-policy.py` PASS (108 rows).

**Records.**  `patches/README.md` 261230.014; `INVARIANTS.md` r703; `GREEDY-PURITY.md` §154;
`scripts/numeric-defaults.tsv` rows `r703-qsa3-q4_0-fused-pack`, `r703-fa-derived-mask-lds-rdna3`;
`CONTRIBUTORS.md` rows PR #694 (@briansp2020) and issue #693 (@zbldr); `WORKLOG.md` 261230.014.

## 261230.013 (r702) -- release actions: `v20-96585a55b-r702` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Promotion commit `323752eb927d8f20275a75cb020aab8a3ce8d6b3` on `main` (pushed to
`https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `865654e1..323752eb`), tagged annotated
**`v20-96585a55b-r702`** (tag object `7e103ad44be1d0f44819277284d684c32c244b9e`) and pushed; this post-release
record commit follows it on `main`.  `release.json` = `v20-96585a55b-r702` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `115d4012fcba75285ce564fff159e22376ce2bbf`, derived tip
`4606b46ef`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --build --gates --push --yes` (first attempt stopped at
the coherence gate because the default `/llm/models/Qwen3.5/4B/Q8_0/Qwen3.5-4B-Q8_0.gguf` is not on `fingon`; rerun
with `COHERENCE_MODEL=/llm/models/Qwen3.5/9B/Q8_0/Qwen3.5-9B-Q8_0.gguf` after recording the canonical gfx1100
prefill-logit base with `scripts/gate-prefill-logits.sh --record`, which read **-0.000011 / 100.000 %**): strict
21/21 apply at `96585a55b`; applied tree `115d4012fcba75285ce564fff159e22376ce2bbf` == `release.json.tree`; applied
tip `4606b46ef` == `release.json.tip`; build rc 0; `check-shlib-symbols.sh` 16/16; coherence and prefill-logit
gates PASS; force-with-lease push `rdna-boosts` `4331694f2 -> 4606b46ef` to the personal fork only; confirmed by
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
`4606b46ef903063bb19e9cfc244e2afdf0910087` (the commit dates stay author-stamped by the reproducibility contract;
freshness is the ref push, not the landing page).

**GitHub Actions / Release.**  `Release patch set` run 52838589632 success (GitHub Release published at
https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r702 with `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`); `Validate delivery set` runs 52838585954 (`main`
`323752eb`) and 52838589697 (tag `v20-96585a55b-r702`) both success.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r702` tags
(`full-rocm-10.2-v20-96585a55b-r702`, `rocm-10.2-v20-96585a55b-r702`) and module coverage are missing while the
moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls for the
new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports
pushed.  No container image build ran on the primary box.

**Tree state.**  Both `~/llama.cpp` checkouts (`fingon` and `halo`) are clean at `4606b46ef` (tree
`115d4012fcba75285ce564fff159e22376ce2bbf`) and clean-built (`CLEAN=1` rc 0, `check-shlib-symbols.sh` 16/16, GPU
journal clean); `archive/work/rdna4-to-rdna3/` holds the campaign record with `RESOLUTION.md` and
`results/r702-promotion.md`; `wip/rdna3-residuals/` remains seeded and untouched.  Cross-arch gfx1100/gfx1151
validation is covered on this tree; multi-device (`-sm tensor`/`-sm layer` 2+ devices) arms remain delegated/owed
as before.

## 261230.012 (r702) -- `archive/work/rdna4-to-rdna3/` promotion: RDNA3/RDNA3.5 QSA/indexer parity (I2), MoE plumbing (I6) and the RDNA3_5 verify-width row-block rule (I7, `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`); folded into existing blocks `0000`+`0003`+`0007`+`0012`+`0014`+`0016`; release `v20-96585a55b-r702` prepared

**Maintainer decisions / findings surfaced before the release commit (2026-12-30).**  Promoted the three validated
`rdna4-to-rdna3` patches (I2 `2026-12-30-i2-qsa-indexer-rdna3.diff`, I6 `...-i6-moe-plumbing-rdna3.diff`, I7
`...-i7-mmvq-rdna35-verify-rpb5-noq8.diff`); I9 had no new code and its refuted `mmvf-vb` instrument is archived,
not promoted.  The approved kill switch `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` (default ON; `=0` disables the RDNA3_5
verify-width multi-row rule) is catalogued in `DIAGNOSTIC.md` §83 with the pointer in `ENVIRONMENT.md` §83.  Two
findings recorded: (1) the I2 Qwen4 shortcut and fused-indexer family switches miss the absolute numeric limits at
the low-confidence 8192/10 wikitext point (0.013591/94.857 % and 0.013430/94.894 %) but are no worse than their
same-kernel ub256 controls (0.015227/94.554 % / 0.015209/94.545 %, §46 calibration, PASS under
`--allow-control-pass`); because they are over limits they are registered as `exception` rows naming the 2026-12-30
promotion decision and both control numbers (the r692 qsa3 precedent), not silently as `family-switch`; (2) the
r696-recorded halo NemoChonk GSQ near-tie move (`82 chars sha=5c2362c3baa6`) did not reproduce on the folded r702
tree — default and `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` both read `86 chars sha=03538c6bf922`, while `-lv 4` confirms
the default takes the dense q8 decode path and `=0` the filtered path (the path is active; the near-tie simply does
not cross on r702).

**Fold (no new block/renumber/retirement/`0300` change/TODO).**  Folded with `scripts/fold-into-blocks.py
--fix-whitespace` (last-touch, never `recut-chain.py`) on r701 (`base` `96585a55b`, old tip `4331694f2`): 10 paths
into existing blocks `0000` (`mmid.cu`), `0003` (`mmvq-rdna-params.cuh`), `0007` (`topk-moe-body.inc`),
`0012` (`indexer-score.cu`, `topk-moe.cu`, `nemochonk.cpp`), `0014` (`mmvq.cu`), `0016` (`mmq.cu`, `mmq.cuh`,
`qwen4exp.cpp`).  `mmq.cu` was explicitly owned to `0016` (not its last old touch `0012`) so its new
`mmq_rdna3_id_iq_bands` uses sit with the `mmq.cuh` definitions; closure stayed at r701's **17** (within ratchet 32),
block syntax **73** (within 76), rung reconciliation 0 unexplained / 0 moved / 1 new env
(`GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`), whitespace OK.  New tree `115d4012fcba75285ce564fff159e22376ce2bbf`, derived tip
`4606b46ef` (derived via `scripts/make-release.sh --release v20-96585a55b-r702`), release `v20-96585a55b-r702`, 20
official + `0300` = 21 default blocks, 0 optional.

**Promoted changes and evidence.**
1. **I2 Qwen4/Flash-Next QSA/indexer parity (`0012`/`0016`).**  `qwen4exp.cpp`: RDNA3/RDNA3.5 always-QSA prefill
   default (`LLAMA_QSA_DENSE_SHORTCUT=1` restores the shortcut), auto `LLAMA_QSA_SCORE_WMMA` threshold 0 on RDNA3_0
   (`LLAMA_QSA_SCORE_WMMA_MB=N` restores), non-view `ggml_relu` before the reshape so the relu+head_sum fusion
   matches while the allocator still reuses the single-child buffer; `indexer-score.cu` resolves the relu view root
   and keeps the fusion RDNA3_5-only (RDNA3_0 admission reverted, flat/slightly slower); `nemochonk.cpp` admits the
   q8 dense decode/verify indexer on RDNA3/RDNA3_5 (`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` restores filtered).  KLD
   family-switch: shortcut **0.013591 / 94.857 %** vs control **0.015227 / 94.554 %** (base PPL 5.8611, control
   5.8692); fused-indexer **0.013430 / 94.894 %** vs control **0.015209 / 94.545 %** (5.8566/5.8714), both PASS under
   `--allow-control-pass`; halo NemoChonk GSQ q8 decode indexer **0.000494 / 99.531 %** vs control **0.001977 /
   98.124 %** (6.0382/6.0572) PASS absolute.  `LIGHTNING_INDEXER` **374/374** both boxes;
   `gate-qsa-multiseq-purity.sh` **12/12 PASS** both boxes.  Text anchors: fingon Qwen4 default **101 chars
   `0c2176f046ff`** (shortcut=1 `97 01bd36d716b0`, score_wmma=0 `90 705847fd24a5`); halo Qwen4 `705847fd24a5`; halo
   NemoChonk GSQ/MXFP4 default == `GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` == `03538c6bf922`; Glimmer `ffae1bf513fd`;
   Flash-Next `7a8734a9f1a6`.  Numeric rows `r702-i2-qsa-shortcut-rdna3`, `r702-i2-qsa-fused-indexer-rdna3`
   (`exception`), `r702-i2-q8-decode-indexer-rdna3` (`family-switch`).
2. **I6 MoE plumbing on RDNA3_0/RDNA3_5 (`0000`/`0012`/`0016`).**  Routed-compact MMQ admits RDNA3_0
   (`mmq_routed_compact_arch_ok` returns `RDNA3 || RDNA4`) with the IQ bands via `mmq_rdna3_id_iq_bands` (RDNA4 +
   RDNA3_0; RDNA3_5 keeps its plain path); `mm_ids_helper_512_10` admits RDNA3_0; BF16-router 512-expert topk-moe
   verify fold admits RDNA3_0/RDNA3_5 (existing switches `GGML_CUDA_DISABLE_MMQ_ROUTED`,
   `GGML_CUDA_DISABLE_MMID_512`, `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY`, `GGML_CUDA_ROUTER_TOPK`).  Exact: Qwen4 GSQ
   ub256 prefill-logit vs `DISABLE_MMQ_ROUTED=1 DISABLE_MMID_512=1` **-0.000009 / 100.000 %** (base PPL 5.5812);
   halo NemoChonk GSQ ub512 vs all three I6 switches off **0.000002 / 100.000 %** (base 4.4292); `MUL_MAT_ID`
   **1805/1805** both boxes; text anchors identical (halo NemoChonk GSQ verifyoff/topkoff/i6mmqoff all
   `03538c6bf922`).  Numeric row `r702-i6-moe-plumbing-rdna3` (`exact`).
3. **I7 RDNA3_5 verify-width multi-row row-block rule (`0003`/`0014`).**  `mmvq-rdna-params.cuh` applies the
   multi-row rule at `ncols_dst 5..8` for every RDNA3_5 type except `Q8_0`; `mmvq.cu` wires the host-only kill switch
   `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` (default ON; `=0` restores the single-row launch) through
   `calc_rows_per_block_weight_host`, the verify-band `rpb_w` guard, the row-concat matcher and the `launch_ksplit`
   template `rows_per_block=1` agreement; RDNA4/RDNA3_0 untouched.  Width probe Glimmer `P=4096 ub=512 KV=q8_0 RS=0`
   **PASS worst maxdiff 0** with identical W=1..8 arm hashes in both arms; halo `MUL_MAT` **4132/4132**; halo text
   anchors identical default vs `=0` (Qwen4 `705847fd24a5`, NemoChonk GSQ/MXFP4 `03538c6bf922`, Glimmer
   `ffae1bf513fd`, Flash-Next `7a8734a9f1a6`); fingon Qwen4 default == `=0` `0c2176f046ff`; halo `llama-batched-bench
   -npl 1,4,8` npl=8 TG default vs `=0`: Glimmer **88.85/88.79 vs 65.67/65.42 t/s** (~+35 %), NemoChonk GSQ
   **166.47/163.76 vs 160.25/157.64**, npl 1/4 flat; MTP four-axis Qwen4 halo acceptance R **0.48445** / P
   **0.46622** / C **0.58223** / K **0.65070**, draft faster than plain on all four.  Numeric row
   `r702-i7-mmvq-rdna35-verify-rpb` (`exact`); `DIAGNOSTIC.md`/`ENVIRONMENT.md` §83.
4. **I9 closed with no new code.**  Campaign record archived; refuted `2026-12-30-i9-mmvf-vb-gfx11.diff` stays in
   `archive/work/rdna4-to-rdna3/patches/` and is not promoted.

**Validation (tree `115d4012fcba75285ce564fff159e22376ce2bbf`, derived tip `4606b46ef`).**  Whole-set clean
`~/bin/build-llama-rocm` (`CLEAN=1`) rc 0 on both `fingon` (gfx1100) and `halo` (gfx1151);
`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, closure 17 within ratchet 32, block
syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, whitespace OK, hub churn code-only, credit 67
handles / 270 rows / 0 debt, numeric register 106 rows); `check-credit.sh --strict` PASS; `check-gen-docs.sh` OK;
`check-numeric-policy.py` PASS (106 rows); `check-shlib-symbols.sh` 16/16 both boxes; `check-gpu-faults.sh` clean
both boxes; op matrices both boxes `LIGHTNING_INDEXER` 374/374, `MUL_MAT_ID` 1805/1805, `MUL_MAT` 4132/4132;
`gate-qsa-multiseq-purity.sh` 12/12 both boxes; KLD points, width probe, batched-bench, MTP four-axis and text
anchors as above.  `check-offline-tests.sh` not owed (no `common/arg.cpp` option or upstream runtime-policy change).
Gate evidence recorded with `scripts/gate-evidence.sh`; raw evidence in
`archive/work/rdna4-to-rdna3/results/r702-*`.

**Records.**  `archive/work/rdna4-to-rdna3/` (moved whole, no stub, `RESOLUTION.md` + `results/r702-promotion.md`);
`patches/README.md` 261230.012; `INVARIANTS.md` r702; `GREEDY-PURITY.md` §153; `DIAGNOSTIC.md` / `ENVIRONMENT.md`
§83; `scripts/numeric-defaults.tsv` rows `r702-*`; `MANIFESTS.md` current-delivery header + r702 per-block row;
`wip/CAMPAIGNS.md` archived row; `release.json`.  `wip/rdna3-residuals/` left in place (the next campaign's job).

## 261230.011 (r701) -- `archive/work/fa-longkv-prefill/` promotion: RDNA4 FA long-KV prefill (native q8_0 head>256 read + head-512/GQA-8 PP kernel), exact WP4/WP5/WP6 decode, dense Q4_0 VDR-4 family switch at P1; folded into existing blocks `0003`+`0004`+`0006`+`0007`+`0012`+`0014`+`0016`; release `v20-96585a55b-r701` prepared

**Decisions confirmed by the maintainer before the fold (2026-12-30).**  VDR4 promoted at the calibrated P1
family-switch point (not the archived failing ub4 point); a persistent `GGML_CUDA_Q4_0_VDR4` kill switch
(default on, `=0` restores stock VDR-2) approved and documented in `DIAGNOSTIC.md` §7.4 with the shared-section
pointer in `ENVIRONMENT.md` §7.4; WP0 `test-backend-ops` Gemma4 cases kept; WP1.1 stays an unconditional exact
predicate with no new switch.

**Fold (no new block/renumber).**  Rebased the campaign onto delivery r700 (`origin/main` `6bfdaaa8e`, base
`96585a55b`, old tip `d3d092784`) and pre-fold-fixed the stale `pp_attn_q512` geometry comments (`PP2_GROUPS` =
4 row groups / 8 warps, `PP2_BQ` = 8 query tokens) plus the VDR4 kill-switch template plumbing in the campaign
tree.  Preserving last-touch fold with `scripts/fold-into-blocks.py --fix-whitespace` (never
`recut-chain.py`): 14 paths into existing blocks `0003` (`mmvq-vecdot.cuh`), `0004` (`fattn-common.cuh`,
`fattn-prefill-rdna4.cu/.cuh`), `0006` (`tests/test-backend-ops/gemm.cpp`), `0007` (`vecdotq.cuh`), `0012`
(`mm.cu`, `mmvq-ksplit-body.inc`, `mmvq-moe.cu`, `mmvq.cuh`), `0014` (`mmvq.cu`), `0016` (`fattn.cu`,
`ggml-cuda-try-fuse.cu`, `tests/test-backend-ops/attention.cpp`) -> tree
`7ed5b6cbe27d723fe8076ea728c25735cc11c617`, derived tip `4331694f2`, release `v20-96585a55b-r701`, 20 official
+ `0300` = 21 default blocks, 0 optional; no block added/renumbered/retired, `0300` untouched, no CLI
option/`#define`/TODO, one new env var (`GGML_CUDA_Q4_0_VDR4`).  The VDR4 `VDR_Q4_0_Q8_1_MMVQ_DENSE` macro use in
block `0003` was written as the literal `4` so closure stayed at r700's **17** (within ratchet 32) instead of
growing to 18; block syntax 73 within 76; rung reconciliation 0 unexplained / 0 moved / 2 new; hub churn
code-only (2 headers); whitespace OK.  `validate-set.sh` PASS; `check-credit.sh --strict` PASS (67 handles / 270
rows / 0 debt); `check-gen-docs.sh` OK; `check-windows-paths.sh`, `check-windows-portability.sh`,
`check-macro-brace-init.py`, `check-hub-header-churn.py`, `check-numeric-policy.py` (101 rows) PASS;
`gate-optional-build.sh` SKIP (0 optional); `check-offline-tests.sh` PASS (4 environment-exempt); whole-set
clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0; `check-shlib-symbols.sh` 16/16; gate-40 other-config builds
(`GGML_HIP_NO_VMM=ON`, `GGML_HIP_RCCL=OFF`) rc 0.

**Promoted changes and numeric evidence.**
1. **WP1.1 exact native q8_0 prefill read for head > 256 (`0004`/`0016`).**  `ggml_cuda_fa_prefill_stages`
   shared by `launch_fattn` and `ggml_cuda_flash_attn_ext_stage_eligible`; Gemma4 head-512 layers read the raw
   q8_0 cache natively, head <= 256 stays staged.  Calibrated point **0.000000 / 100.000 %** (base PPL 2.1436);
   FA head-512 cases 13/13; deep prefill +6.8..8.5 % at d16384 and +12.3..13.7 % at d65536.  Numeric row
   `r701-fa-prefill-native-q8` (`exact`).
2. **WP2 head-512/GQA-8 dedicated PP kernel `pp_attn_q512` (`0004`).**  Warp-pair D-split, BQ=8, 8 warps /
   256 threads, 57,856 B LDS / 256 VGPR / 0 B scratch, behind existing `GGML_CUDA_PP_ATTN`; op 53.6-61.8 TF at
   kv 16K-65K, Gemma4 deep prefill ahead of Vulkan (+6.4/+8.6 % at d16384, +10.9/+16.8 % at d65536).
   Approved prefill family-switch exception at `--ctx 2048 --chunks 3 --kv q8_0`: base PPL 2.1436, control PPL
   2.1458, candidate **0.007057 / 98.110 %** vs same-kernel ub256 control **0.012379 / 97.198 %**; numeric row
   `r701-fa-pp-attn-head512` (`exception`).
3. **WP4/WP5/WP6 exact decode (`0012`/`0014`/`0016`).**  Flattened MoE Q4_0 lean schedule, single-warp lean
   weighted down+reduction fold, dead `mul_mat_scale_id` skip after the MWR fold, GLU->Q8_1 for `MUL_MAT_ID`
   (mark before the expert-cache stand-down) and for the dense fused gate+up+GEGLU pair publishing the shared
   FFN down's Q8_1.  Candidate with `GGML_CUDA_Q4_0_VDR4=0` vs r700 fallback base `26674a972` at P1 reads
   **0.000000 / 100.000 %** (base PPL 1.5824); WP6 dense ub1 A/B (`GGML_CUDA_FUSE_GLU_Q8_1=0`, base PPL
   17.6185) reads **-0.000000 / 100.000 %**; greedy Gemma4 `761 chars sha=a0d3f5e2fdc5`; width probe PASS
   maxdiff 0; `MUL_MAT` Q4_0 131/131, `MUL_MAT_ID` Q4_0 146/146.  Numeric row `r701-wp5-wp6-decode-exact`
   (`exact`).
4. **WP0 model-shaped op cases (`0006`/`0016`).**  Gemma4 head-512/GQA-8 causal packed/derived + fullmask and
   SWA head-256 `FLASH_ATTN_EXT` cases; Gemma4 Q4_0 dense/MoE and Q6_K lm_head `MUL_MAT`/`MUL_MAT_ID` cases.
5. **WP5 dense Q4_0 VDR-4 (`0003`/`0007`).**  `vec_dot_q4_0_q8_1_dense` one-lane-per-block VDR-4 for RDNA4
   dense Q4_0 (MoE stays VDR-2), host-selected template family switch with approved `GGML_CUDA_Q4_0_VDR4`
   kill switch (`=0` restores stock VDR-2).  Calibrated P1 `--ctx 4096 --chunks 1 --ub 4 --kv q8_0`: base/
   control PPL **1.5824**, true same-kernel control **0.000000 / 100.000 %** (base/control files byte-identical,
   sha256 `5ee74cb7...`; VDR2-off reads 0.000000 / 100.000 %), candidate **0.001863 / 98.730 %** PASS, candidate
   PPL 1.5802; `--ub 2`/`8` identical.  The archived `--ctx 2048 --chunks 2 --ub 4 --kv q8_0` point reads
   **0.003554 / 97.801 %** against a true 0.000000 / 100.000 % control and is documented as a FAIL, never the
   record; secondary passing point `--ctx 2048 --chunks 2 --ub 4 --kv f16` 0.002582 / 98.289 %.  Numeric row
   `r701-q4-0-vdr4-rdna4` (`family-switch`).

**Validation (tree `7ed5b6cbe27d723fe8076ea728c25735cc11c617`, derived tip `4331694f2`, release
`v20-96585a55b-r701`).**  Whole-set clean build rc 0; `validate-set.sh` PASS (strict 21/21 fresh-tarball apply,
tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved
/ 2 new (define `VDR_Q4_0_Q8_1_MMVQ_DENSE` + env `GGML_CUDA_Q4_0_VDR4`), hub churn code-only, credit 67 handles / 270 rows / 0 debt, numeric register 101
rows); `check-credit.sh --strict` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16;
`check-offline-tests.sh` PASS (4 environment-exempt); `gate-optional-build.sh` SKIP; canonical
`gate-prefill-logits.sh` **0.000017 / 99.922 %** (Qwen3.8-27B Q8_0, 40 chunks); WP1.1 exact isolated
(`GGML_CUDA_PP_ATTN=0`) 0.000000 / 100.000 %;
PP head-512 family-switch **0.007057 / 98.110 %** vs control 0.012379 / 97.198 %; exact WP5/WP6 VDR4-off P1
**0.000000 / 100.000 %** vs r700 fallback 26674a972;
WP6 dense GLU->Q8_1 ub1 A/B **-0.000000 / 100.000 %**; VDR4 P1 gate **0.001863 /
98.730 %** PASS (fresh r700 fallback base 26674a972, base/control sha256 `5ee74cb7...`); archived VDR4 ub4 point
still FAIL 0.003554 / 97.801 % (not recorded); `test-backend-ops test -o FLASH_ATTN_EXT` full matrix **8205/8205** PASS;
`MUL_MAT` Q4_0 131/131, `MUL_MAT_ID` Q4_0 146/146, `MUL_MAT` q4_K 231/231, `MUL_MAT_ID` q4_K 181/181; `test-logits-width-probe` Gemma4 and
Qwen3.8-27B PASS maxdiff 0; `gate-mwr-exact.sh` PASS (including scaled-down arm), `gate-lora-fusion.sh` PASS, `gate-moe-nonid-glu.sh` PASS
(gate 79), `gate-glu-inplace.sh` PASS (dense + 2-GPU `-sm tensor` MoE arm on soar), `gate-fusion-alias-copy.sh` PASS,
`gate-norm-rows-alias.sh` PASS; `gate-spec-purity.sh` PASS on soar 3-GPU `-sm tensor` (q8_0 prose `1691
94d1f9071ec4` vs draft identical, bf16 reasoning `2696 9fde951db8b9` identical; all eight four-axis arms PASS;
width probe q8_0/bf16 PASS maxdiff 0); end-to-end Gemma4 `llama-bench` (`p 512,8192`, `d 0,16384,65536`, `n 128`, `-r 2`): ROCm pp512/8192
5522.87/6234.34 @d0, 4252.36/4846.72 @d16384, 2668.72/2932.30 @d65536, tg128 160.94/145.11/125.21 t/s vs
Vulkan 5842.92/6064.79, 3999.93/4459.79, 2398.06/2508.04 and tg 175.40/153.92/127.79 t/s; Qwen3.8-27B cross-model
pp512 1693.29/1508.03 and tg128 33.98/32.27 t/s @d0/d16384; MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M,
`-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes R `9274 87870767ff66`, P
`6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`; `llama-batched-bench -npl 1,4,8` rc 0
(local 1 GPU and soar 3-GPU tensor); greedy Gemma4 **761 chars sha=a0d3f5e2fdc5**, Qwen3.8-27B UD-Q4_K_M
coherent **139 chars sha=ad1333a99867**, coherence Qwen3.5-4B Q8_0 **111 chars sha=7e6229b260f6** (1 GPU and soar 3-GPU `-sm tensor`); gate-40 other-config
builds `GGML_HIP_NO_VMM=ON` and `GGML_HIP_RCCL=OFF` rc 0 with `check-shlib-symbols.sh` 16/16 both; GPU journal
clean.  2-GPU/3-GPU tensor arms were validated on `soar` (coherence, `gate-spec-purity.sh`, 2-GPU
`gate-glu-inplace.sh` MoE arm, 3-GPU `llama-batched-bench`); cross-arch gfx1100/gfx1151 builds/coherence remain owed.
Gate evidence recorded with `scripts/gate-evidence.sh`.

**Records.**  `archive/work/fa-longkv-prefill/` (moved whole, no stub; snapshots/results preserved);
`patches/README.md` 261230.011; `INVARIANTS.md` r701; `GREEDY-PURITY.md` §151/§152; `DIAGNOSTIC.md` /
`ENVIRONMENT.md` §7.4/§8; `scripts/numeric-defaults.tsv` rows `r701-fa-prefill-native-q8`,
`r701-fa-pp-attn-head512`, `r701-wp5-wp6-decode-exact`, `r701-q4-0-vdr4-rdna4`; `MANIFESTS.md` current delivery
header; `wip/CAMPAIGNS.md` archived row; `release.json`.

## 261230.010 (r700) -- PR #690 (`q4k-strips-gfx11-r694`, `@briansp2020`) assessed and DECLINED; retired Q4KW repack approach superseded by Path B, submission archived, ITEMS I8 corrected, no delivery change

**No patch, no release, no `release.json` change, no block/env/TODO change.**  PR #690, filed against the r694 tree
(`35b556206c97` plus PR #688's arena fix), adds `wip/q4k-strips-gfx11-r694/` with a README, logs and one patch
for an opt-in `GGML_CUDA_Q4K_STRIPS=1` in-place repack of large dense Q4_K matrices into 16-row strips on one
RDNA3_0 GPU (`K >= 4096`, `>= 16M` weights, uniform super-block scales/mins only).  It adds an in-memory type
`GGML_TYPE_Q4_K_STRIPS = 144`, new `q4k-strips.cu/.cuh`, a `llama-model.cpp` host hook and mmb/mmvq/norm
hooks, and asserts on non-`MUL_MAT` access.  Its r694 gfx1100 Glimmer + DFlash-2 claims: writing pass -7..-8 %,
pp64 +10 %, pp512/2048/4096 +3 %, tg128 +1 %; not bit-identical to stock below 128 tokens (ub8 KLD 0.000436
vs stock 0.000414); layout from kazuho's MIT `citri-museglimmer15-rx7900xtx`.

**Assessment against r700.**  This is the Q4KW repack mechanism (Path A) that was used in session 4, evaluated
and replaced the same day by Path B (layout-preserving prefill reading the original block layout directly,
stock `T <= 32` decode), and removed before PR #690 was opened (`WORKLOG.md` 261229.028).  Current
`q4kw-rdna4.cuh` has no repack path: r695 promoted Path B for RDNA4 (default ON, `GGML_CUDA_Q4KW=0` kill) and
r696 promoted the gfx11 Q4_K prefill-only Path B port (opt-in default OFF, `GGML_CUDA_Q4KW=1`, gfx1100 prefill
+14.7..15.6 %, gfx1151 +15.3..16.5 %, tg128 parity).  PR #690 re-implements the retired approach on a new
type/path rather than modifying live code.  PR #688's arena fix is already integrated at r700 (block `0014`),
so that dependency is met; the patch is cut against r694 and was not measured against r700 or current gfx11
Q4KW.  Its distinct niche is decode/writing-pass gain on uniform-scale files; re-entry conditions require a
fresh r700 campaign, stock and `GGML_CUDA_Q4KW=1` comparisons, numeric/opt-in evidence, and the kazuho MIT
attribution.

**Outcome.**  PR #690 was answered and CLOSED as not planned; submission preserved whole in
`archive/work/pr-690-q4k-strips-gfx11-r694/` (`README.md`, patch, logs, `RESOLUTION.md`), no `wip/` stub.  The
stale I8 opening paragraph and Oracle text in `wip/rdna4-to-rdna3/ITEMS.md` (which still described the retired
session-4 repack and its port task) were corrected to document Path B as current, Path A as historical, and the
r695/r696 promotions; the stale text was the likely reason the submission mirrored the retired design.

## 261230.009 (r700) -- release actions: `v20-96585a55b-r700` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Promotion commit `8ce2e457fa42524410757d3b979fbafb9e5de73f` on `main` (pushed to
`https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `13974c28..8ce2e457`), tagged annotated
**`v20-96585a55b-r700`** (tag object `184c91226075849d0f6e85577927453c88b68231`) and pushed; this post-release
record commit follows it on `main`.  `release.json` = `v20-96585a55b-r700` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `f2f159bce894043d547a86c224d77160bc9eef59`, derived tip
`d3d092784`, 20 official + `0300` = 21 default blocks, 0 optional).

**PR merge / credit.**  PR #688 merged into `main` (`13974c28`) for the formal merged-PR acknowledgement; the
submission directory moved whole to `archive/work/pr-688-q8-arena-copy-r692/` with `RESOLUTION.md`;
`CONTRIBUTORS.md` carries the `register` row for `@briansp2020`; `wip/CAMPAIGNS.md` carries the archived note;
no stub left in `wip/`.

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --push --yes` (HTTPS origin allowed explicitly:
`ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`): strict 21/21 apply at `96585a55b`; applied tree
`f2f159bce894043d547a86c224d77160bc9eef59` == `release.json.tree`; applied tip `d3d092784` ==
`release.json.tip`; force-with-lease push `rdna-boosts` `23e5d2065 -> d3d092784` to the personal fork only;
confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
`d3d0927844540ffc8f62e4b5a3e1b432aa5f3634`.

**GitHub Actions / Release.**  `Release patch set` run 52783059320 success (GitHub Release published at
https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r700 with `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`); `Validate delivery set` runs 52783058218 (tag
`v20-96585a55b-r700`) and 52783040926 (`main` `8ce2e457`) both success.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r700` tags
(`full-rocm-10.2-v20-96585a55b-r700`, `rocm-10.2-v20-96585a55b-r700`) and module coverage are missing while
the moving tags resolve the previous release's worker build.  The off-host worker watcher on `radiance` polls
for the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once
it reports pushed.  No container image build ran on the primary box.

**Residuals.**  Cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`) builds/coherence were not run (hosts
unavailable per this session); the change is architecture-neutral host-side stream ordering around an existing
`cudaMemcpy` plus a diagnostic minimum.

## 261230.008 (r700) -- PR #688 integrated: Q8_1 arena grow-and-copy waits for its writers and for the copy; folded into block `0014`; release `v20-96585a55b-r700` prepared

**Integration (no new block, no renumber, no CLI option/`#define`/`TODO`; one diagnostic env var).**  Fetched PR
#688 (`briansp2020/wip/q8-arena-copy-r692`), assessed it against r699, merged the PR into `main` (`13974c28`,
formal merged-PR acknowledgement), moved `wip/q8-arena-copy-r692/` whole to
`archive/work/pr-688-q8-arena-copy-r692/` with a `RESOLUTION.md`, and folded
`ggml/src/ggml-cuda/common-context.cuh` with `scripts/fold-into-blocks.py --fix-whitespace` onto the official r699
chain (`base` `96585a55b`, old official tip `025227b3d`, new official tree
`e7a46a9af7ddac250768c27782fdfbcc2da7cc25`), then replayed temporary `0300` unchanged on top to reach tree
`f2f159bce894043d547a86c224d77160bc9eef59` (derived tip `d3d092784`): block `0014` owns the shared header by
last-touch.  No block added/renumbered/retired; patches regenerated with `make-patches.sh`; `release.json` derived
`v20-96585a55b-r700` (20 official + `0300` = 21 default, 0 optional).

**What the PR fixes.**  `q8_1_cache_get()` grows the Q8_1 activation arena with `cudaMemcpy` on the null stream
while the launches writing the cached entries run on non-blocking streams: the copy could read an entry before its
producer finished, and a device-to-device copy may return before it is complete on HIP, so a later launch could
read the new arena too early -- one pass's activations partly wrong with no error.  The patch brackets the copy
with `cudaDeviceSynchronize()` before and after; growth is rare (32 MiB minimum, at least doubling).

**Assessment and reproduction (gfx1201, ROCm 10.2, 3x R9700).**  The mechanism is real and the fix is sound.  On
r699 with the contributor's `logs/debug-start-size.diff` (Glimmer 30B UD-Q4_K_XL, q8_0 KV, P=256, ub=512): at
1 MiB (58 growths) stock `width_purity=FAIL` (flat maxdiff **6.95402**, boundary **1.08475**); at 4 MiB (26
growths) FAIL (**0.669686** / **1.10063**); with both syncs PASS and hashes equal to the default 32 MiB run.  On
this box wait-before alone also passed at both sizes (the after-copy race did not manifest); the contributor's 7900
XTX (ROCm 10.1) measured that it needed both, and both are kept.  At default 32 MiB this tree read 0 growths at
P=256 (their tree had a further repack patch using more of the arena).

**Adaptations made here.**  Rewrote the in-code comment to name both races and the stream-ordering reason; added
the diagnostic minimum `GGML_CUDA_Q8_1_ARENA_MIB` (default 32; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §82) so the path is
deterministically reachable; extended gate 82 `scripts/gate-q8-1-cache-lifetime.sh` with the arena-grow arm (width
probe at 1 MiB and default both PASS, row hashes identical; pre-fix the 1 MiB arm fails).

**Validation on tree `f2f159bce894043d547a86c224d77160bc9eef59` (derived tip `d3d092784`).**  Whole-set clean
`~/bin/build-llama-rocm` (`CLEAN=1`) rc 0; `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply,
tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved /
1 new env, hub churn code-only, credit 67 handles / 269 rows / 0 debt, numeric register 97 rows);
`check-credit.sh --strict` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh`
PASS (4 environment-exempt); `gate-optional-build.sh` SKIP (0 optional); gate 82 **PASS** on local Qwen4
GSQ-RCO-Q4_K_S (PPL 3.7950, hashes `0c07985c4e22`, offset-view 24/24, arena-grow width probe default and 1 MiB
PASS with identical row hashes); gate 85 **PASS** (mixed-layout Q8_1 cache key, DFlash `9c7d38614880`); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, 40 chunks); coherence Qwen3.5-4B Q8_0 `111
chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor); MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU,
`-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp` all axes (R `8910 2410a21f3f75`,
P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`); `llama-batched-bench -npp 16 -ntg 32 -npl
1,4,8` (Qwen3.8-27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0 (TG 31.22 / 134.47 / 218.31 t/s);
`check-gpu-faults.sh --since "2026-12-30 09:15:00"` clean.  Cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`) builds/coherence were
not run (hosts unavailable); the change is architecture-neutral host-side stream ordering around an existing
`cudaMemcpy` plus a diagnostic minimum.

**Records.**  `patches/README.md` 261230.008; `INVARIANTS.md` r700; `CONTRIBUTORS.md` PR #688;
`MANIFESTS.md` r700 row; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §82; `scripts/README.md` gate 82;
`benchmarks/2026-12-30-pr688-q8-arena-copy.md`; `archive/work/pr-688-q8-arena-copy-r692/RESOLUTION.md`;
`wip/CAMPAIGNS.md` archived note.

## 261230.007 (r699) -- release actions: `v20-96585a55b-r699` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Promotion commit `2d14851302c77babaf18e465e0219a448f4ec12d` on `main` (pushed to
`https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `dc5dfdfd..2d148513`), tagged annotated
**`v20-96585a55b-r699`** (tag object `49db43ab83c2ae81603ec5a6f5d2c7c608cee5c6`) and pushed; this post-release
record commit follows it on `main`.  `release.json` = `v20-96585a55b-r699` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `cdcbf074a23b512195f097a2cd8611a6aee6c538`, derived tip
`23e5d2065`, 20 official + `0300` = 21 default blocks, 0 optional).

**PR merge / credit.**  PR #692 merged into `main` (`d46b21ba`) for the formal merged-PR acknowledgement; the
submission directory moved whole to `archive/work/pr-692-park-views-r695/` with `RESOLUTION.md`;
`CONTRIBUTORS.md` carries the `register` row for `@briansp2020`; `wip/CAMPAIGNS.md` carries the archived note;
no stub left in `wip/`.

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --push --yes` (HTTPS origin allowed explicitly:
`ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`): strict 21/21 apply at `96585a55b`; applied tree
`cdcbf074a23b512195f097a2cd8611a6aee6c538` == `release.json.tree`; applied tip `23e5d2065` ==
`release.json.tip`; force-with-lease push `rdna-boosts` `6bf43c317 -> 23e5d2065` to the personal fork only;
confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
`23e5d2065b006e24ebfa31e72b0ad42ce27a5773`.

**GitHub Actions / Release.**  `Release patch set` run 52776065200 success (GitHub Release published at
https://github.com/stew675/llama-cpp-rdna-boosts/releases/tag/v20-96585a55b-r699 with `patches.tar.gz`,
`rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`); `Validate delivery set` runs 52776065227 (tag
`v20-96585a55b-r699`) and 52776059364 (`main` `2d148513`) both success.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r699` tags
(`full-rocm-10.2-v20-96585a55b-r699`, `rocm-10.2-v20-96585a55b-r699`) and module coverage are missing while
the moving tags currently resolve the previous release's worker build.  The off-host worker watcher on
`radiance` polls for the new tag and runs the tag's own `scripts/build-containers.sh --push --prune`; re-run
`--verify-only` once it reports pushed.  No container image build ran on the primary box.

**Residuals.**  Cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`) builds/coherence were not run (hosts
unavailable per this session); the change is host-side Meta-buffer container bookkeeping plus a CPU-only test,
with no architecture-specific code.

## 261230.006 (r699) -- PR #692 integrated: Meta scratch views do NOT rotate the compute containers; folded into blocks `0019` + `0016`; release `v20-96585a55b-r699` prepared

**Integration only (no new block, no renumber, no new env/option/define/TODO).**  Fetched PR #692
(`briansp2020/wip/park-views-r695`), assessed it against r698, merged the PR into `main` (`d46b21ba`, formal
merged-PR acknowledgement), moved `wip/park-views-r695/` whole to `archive/work/pr-692-park-views-r695/` with a
`RESOLUTION.md`, and folded the source changes with `scripts/fold-into-blocks.py --fix-whitespace` onto the
official r698 chain (`base` `96585a55b`, old official tip `8e5ee3251`, new official tree
`d892de266764e9d8639800ba2481df82cf037176`), then replayed `0300` unchanged on top to reach tree
`cdcbf074a23b512195f097a2cd8611a6aee6c538` (derived tip `23e5d2065`): block `0016`
`tests/test-backend-meta-plan.cpp` (new `scratch-view-keeps-graph-views` regression case), block `0019`
`ggml/src/ggml-backend-meta.cpp` (skip the `stc_compute_index` rotation when `g_meta_scratch_views` is set).
No block added/renumbered/retired; patches regenerated with `make-patches.sh`; `release.json` derived
`v20-96585a55b-r699` (20 official + `0300` = 21 default, 0 optional).

**What the PR fixes.**  After a graph compute the Meta buffer's rotating pair reads `index=0, next=1`; a new
graph build rotates `index=next` in `ggml_backend_meta_buffer_init_tensor()` and registers its views in the new
container.  A scratch view created between evals (the KV parking/compaction container of issue #232) is tied to
no graph, yet `init_tensor` still advanced `index` to `next -- losing the live graph's container.  When the next
compute's split uid is renewed (the host-expert identity answer flips on an eviction/stand-down while a graph is
reused), `ggml_backend_meta_graph_compute` resets that same container and resolves its nodes in the empty one,
hitting `ggml/src/ggml-backend-meta.cpp:4806: GGML_ASSERT(bcj.nodes[i])`.  The contributor's Flash-Next
UD-IQ4_XS 2x R9700 server arm (`-sm tensor --n-cpu-moe 48 --host-experts pool -c 262144 -b/-ub 4096` q8_0 KV
4 unified slots) measured 1/2 abort on r695 vs 0/6 with the patch and 2/4 vs 0/4 on their r694 build.

**Reproduction here (deterministic, CPU-only).**  Added the `scratch-view-keeps-graph-views` case to
`tests/test-backend-meta-plan.cpp`: compute a small Meta-over-CPU graph, create and reset one external scratch
view of a tensor in the graph's compute buffer, then compute the same graph again.  On r698 the case aborts at
exactly `ggml/src/ggml-backend-meta.cpp:4806: GGML_ASSERT(bcj.nodes[i]) failed`; with the PR condition it passes
(33/33 cases).  The contributor's exact server arm was not re-run locally (only shard 4 of the shared
UD-IQ4_XS file is present); local server runs with Qwen4 Q4_K_M confirmed parking/compaction moves but could not
force the identity-answer toggle without real slab evictions; the unit test pins the exact container transition.
The PR comment was rewritten to name the actual live-graph/uid-renewal failure state.

**Validation on tree `cdcbf074a23b512195f097a2cd8611a6aee6c538` (derived tip `23e5d2065`).**  Whole-set clean
`~/bin/build-llama-rocm` (`CLEAN=1`) rc 0; `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply,
whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new,
hub churn 0, credit 67 handles / 269 rows / 0 debt, numeric register 97 rows); `check-credit.sh --strict` PASS;
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt,
`test-backend-meta-plan` 33/33); `gate-optional-build.sh` SKIP (0 optional); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor);
`gate-meta-slot.sh` PASS (plain / `draft-mtp` fused / chain all `568 chars sha=50ef4385ff0b`; pre-fix role-slot
control `547 chars sha=a3165603391a`; GPU journal clean); `gate-park-idle-slots.sh` PASS (8 park + 6 unpark
moves, post-concurrency solo compaction, park == lazyoff on A/B/C/D/E, journal clean); MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp`
all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`);
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0; GPU journal
clean since 08:45.  Cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`) builds/coherence were not run (hosts
unavailable); the change is host-side Meta-buffer bookkeeping plus a CPU-only test.

**Records.**  `patches/README.md` 261230.006; `INVARIANTS.md` r699; `CONTRIBUTORS.md` PR #692;
`MANIFESTS.md` r699 row; `benchmarks/2026-12-30-pr692-park-views-meta.md`;
`archive/work/pr-692-park-views-r695/RESOLUTION.md`; `wip/CAMPAIGNS.md` archived note.

## 261230.005 (r698) -- PR #691 (`rdna4-few-row-wmma-fix`, `@tmiland`) assessed and DECLINED; superseded by the r698 Q8_1 cache-key fix, no delivery change

**No patch, no release, no `release.json` change.**  PR #691 was filed against the r692 tree and proposes
returning 0 for RDNA4 in `ggml_cuda_mmq_few_min_ncols()` (with a new `GGML_CUDA_MMQ_FEW_RDNA4=1` escape) to
stop 9..16-token batches producing repeated punctuation on a Qwen4 REAP hybrid model, claiming the RDNA4
few-row WMMA kernel computes wrong results.

**Assessment on the current `v20-96585a55b-r698` tree** (gfx1201, ROCm 10.2, `ROCBLAS_USE_HIPBLASLT=0`): the
actual root cause is already fixed by r698's integrated PR #689 (261230.003) -- the few-row WMMA path keyed
its cached Q8_1 activation as a constant layout although DS4 (Q4_K/Q5_K) and D4 (Q6_K/IQ4_NL) store sums
differently, so a shared `src1` mixing both families read the wrong layout.  `Qwen3.8-27B-UD-Q4_K_M` at the
16-token prompt `The capital of France is the city of` fires `mmq_few_wmma` for `q4_K`/`q5_K`/`q6_K`/`iq4_nl`
and `mmq_few_multi n=2 ncols=16` (census), and reads identical normal text with default and
`GGML_CUDA_RDNA_FEW_WAVES=0`.  `test-backend-ops -o MUL_MAT` on gfx1201 passes `q4_K` 231/231, `q5_K`
162/162, `q6_K` 135/135 and `iq4_nl` 104/104 (includes the few-row `n=3,4,8,9,16` shapes); local Qwen4
`UD-Q4_K_XL`/`Q4_K_M` short prompts are normal on both arms (and the local `UD-Q4_K_XL` 16-token graph does
not reach `mmq_few_wmma` at all).  No kernel arithmetic defect remains on r698, so the proposed guard would
only disable a validated exact RDNA4 matmul band by default and add an undocumented env var.

**Outcome.**  PR #691 CLOSED as not planned with the evidence and re-entry conditions posted; submission
preserved whole in `archive/work/rdna4-few-row-wmma-fix/` (`README.md`, patch, `RESOLUTION.md`), no `wip/` stub.
Re-entry: reproduce on r698+ with the exact model/prompt, the `GGML_CUDA_RDNA_FEW_WAVES_LOG=1 -lv 4` census
proving the few-row path ran, and an op-level failing oracle at n=9..16; then fix the kernel or cut a narrow
guarded change against the current tree with the documented env var and gates.

## 261230.004 (r698) -- release actions: `v20-96585a55b-r698` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed

**Release state.**  Promotion commit `f818a4bc07bf01c7fa45e0a10e9e8c67d7bcab7c` on `main` (pushed to
`https://github.com/stew675/llama-cpp-rdna-boosts.git` fast-forward `b9c72d13..f818a4bc`), tagged annotated
**`v20-96585a55b-r698`** (tag object `1004b7eb656e9e22c34be393a6778fd18014821c`) and pushed; this
post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r698` (base `96585a55b`,
base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308`,
derived tip `6bf43c317`, 20 official + `0300` = 21 default blocks, 0 optional).

**PR merge / credit.**  PR #689 merged into `main` (`473c65b5`) for the formal merged-PR acknowledgement; the
submission directory moved whole to `archive/work/pr-689-two-fixes-r690-r694/` with `RESOLUTION.md`;
`CONTRIBUTORS.md` carries the `register` row for `@briansp2020`.

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --push --yes` (HTTPS origin allowed explicitly:
`ALLOW_REMOTE=https://github.com/stew675/llama.cpp.git`): strict 21/21 apply at `96585a55b`; applied tree
`c30d3940cdb851deff81baa6ac8f6ba10e88c308` == `release.json.tree`; applied tip `6bf43c317` ==
`release.json.tip`; force-with-lease push `rdna-boosts` `1dce914f4 -> 6bf43c317` to the personal fork only;
confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` =
`6bf43c317153632b8512c22b092ed029ac105b7e`.

**GitHub Actions / Release.**  `Release patch set` run 52766359820 success (GitHub Release published);
`Validate delivery set` runs 52766359719 (tag `v20-96585a55b-r698`) and 52766358872 (`main` `f818a4bc`)
both success.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reads
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present`: the immutable `r698` tags
(`full-rocm-10.2-v20-96585a55b-r698`, `rocm-10.2-v20-96585a55b-r698`) and module coverage are missing while
the moving tags currently resolve digest `sha256:2de9213f1684` (the previous release's worker build).  The
off-host worker watcher on `radiance` polls for the new tag and runs the tag's own
`scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports pushed.  No container
image build ran on the primary box.

**Residuals.**  Cross-arch gfx1100 (`fingon`) and gfx1151 (`halo`) builds/coherence were not run (hosts
unavailable per this session); the change is a cache-key/scratch-condition fix plus a host-test `std::exp`
with no architecture-specific code.  Gate 82 was run with the local Qwen4 `GSQ-RCO-Q4_K_S` model because the
script's default `GSQ-RCO-IQ3_XXS` file is not present.  The gate-seqpar prefill-logit OFF base was
re-recorded from the pre-change r697 tree (the cached base was an r688 recording stale after r695/r696).

## 261230.003 (r698) -- PR #689 integrated: few-row WMMA Q8_1 cache key carries the DS layout, 2-rank seqpar gather scratch cap, `std::exp`; folded into blocks `0006` + `0016` + `0019`; release `v20-96585a55b-r698` prepared

**Integration only (no new block, no renumber, no new env/option/define/TODO).**  Fetched PR #689
(`briansp2020/wip/r693-two-fixes-r694`), assessed it against r697 (pre-fix bug reproduced), merged the PR into
`main` (`473c65b5`, formal merged-PR acknowledgement), moved `wip/r693-two-fixes-r694/` whole to
`archive/work/pr-689-two-fixes-r690-r694/` with a `RESOLUTION.md`, and folded the source changes with
`scripts/fold-into-blocks.py --fix-whitespace` onto the r697 chain (`base` `96585a55b`, old tip `1dce914f4`,
new tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308`, derived tip `6bf43c317`): block `0006`
`tests/test-moe-kq-i8-q50-q80.cpp` (`std::expf` -> `std::exp`, 4 sites), block `0016`
`ggml/src/ggml-cuda/mmq-few.cu` (Q8_1 cache key layout = `2 + mmq_few_ds_layout(src0->type)`), block `0019`
`ggml/src/ggml-cuda/ggml-cuda.cu` (single-round all_gather scratch growth only for `n > 2`).  No block
added/renumbered/retired; patches regenerated with `make-patches.sh`; `release.json` derived
`v20-96585a55b-r698` (20 official + `0300` = 21 default, 0 optional).

**What the PR fixes (both reproduce on r697).**  (1) The few-row WMMA path keyed every cached Q8_1 activation
as `layout=2` although the sums are DS4 for Q4_K/Q5_K and D4 for Q6_K/IQ4_NL; a graph mixing both types let
the second launch read the first's layout.  On r697, Qwen3.8-27B Q4_K_M at a 16-token raw
`llama-completion` prompt `The capital of France is the city of` wrote `3333333333333333`; the fixed tree
reads the same normal text as `GGML_CUDA_RDNA_FEW_WAVES=0` (147 chars).  Local Qwen4-35B-A3B Q4_K_M has Q4_K
only on `_exps`, so the contributor's exact Qwen4 file was not the local reproducer (the mechanism is
type-driven).  (2) The 2-rank seqpar all_gather grew the single-round receive scratch to the whole slice
though the default 2-rank F32 gather is the direct-write path and reads none; old buffers retire until
teardown.  On r697, 2x R9700 Flash-Next GSQ-IQ3_XXS `-ub 4096` grew 13.39 -> 53.55 MiB per buffer per device;
the fixed tree stays at 13.39 MiB with the direct-write census intact (the contributor measured 228 MiB/GPU
less and the 260K prompt completing on Flash-Next UD-IQ4_XS; 3 ranks unchanged).  (3) The host test's
non-standard `std::expf` -> `std::exp`.

**Gate additions / base refresh.**  Extended gate 85 `scripts/gate-rdna-verify-step.sh` with the
mixed-layout cache-key arm (Qwen3.8-27B Q4_K_M 16-token raw text default == `GGML_CUDA_RDNA_FEW_WAVES=0`;
stdout compared without stderr timing) and gate 12 `scripts/gate-seqpar.sh` with arm 4b (`-ub 4096` 2-rank
all_gather scratch <= 24 MiB base cap + direct-write census).  Re-recorded the gate-seqpar prefill-logit OFF
base from the pre-change r697 tree (`build=1dce914f4`, base PPL 2.8518) because the cached base dated
2026-12-29 11:56 was an r688 recording (base PPL 2.8502) that r695/r696's default-on prefill changes had made
stale (r698 OFF arm read 0.011507 against it).

**Validation on tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308` (derived tip `6bf43c317`).**  Whole-set clean
`~/bin/build-llama-rocm` (`CLEAN=1`) rc 0; `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply,
whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new,
hub churn 0, credit 67 handles / 268 rows / 0 debt, numeric register 97 rows); `check-credit.sh --strict` PASS;
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt);
`gate-optional-build.sh` SKIP (0 optional); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
`gate-seqpar.sh` PASS (OFF/ON 0.000000 / 100.000 % vs the r697-recorded OFF base, ON==OFF `91ef8940d66e`,
arm 4b max all_gather scratch 13.39 MiB, BF16 wire == round-only control 0.011538 / 96.716 %,
inertness/floor/relaxed-tensor PASS); gate 85 `gate-rdna-verify-step.sh` PASS (mixed-layout cache arm PASS,
census/op matrix/derived reuse/width probe/DFlash `9c7d38614880`); gate 80 `gate-rdna-few-waves.sh` PASS
(q4_K/q5_K/q6_K/iq4_nl op matrix both arms, width probe identical, DFlash `9c7d38614880`); gate 82
`gate-q8-1-cache-lifetime.sh` PASS on local Qwen4 GSQ-RCO-Q4_K_S (PPL 3.7950 +/- 0.40920, two CLI hashes
`0c07985c4e22`, offset-view 24/24); `test-backend-ops -o MUL_MAT` q4_K/q5_K/q6_K/iq4_nl PASS;
`test-moe-kq-i8-q50-q80` PASS; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU
tensor); MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`,
draft-mtp n3 vs none) `none == draft-mtp` all axes R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`,
C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
(Qwen3.8-27B Q8_0, 3-GPU tensor, q8_0 KV) rc 0; GPU journal clean (`--since "2026-12-30 07:00:00"`).
Cross-arch builds/coherence on gfx1100 (`fingon`) and gfx1151 (`halo`) were not run (hosts unavailable).

**Records.**  `patches/README.md` 261230.003; `INVARIANTS.md` r698; `GREEDY-PURITY.md` §150;
`DIAGNOSTIC.md`/`ENVIRONMENT.md` §21; `MANIFESTS.md` r698 row; `CONTRIBUTORS.md` PR #689;
`benchmarks/2026-12-30-pr689-few-row-cache-gather-scratch.md`;
`archive/work/pr-689-two-fixes-r690-r694/RESOLUTION.md`; `scripts/gate-seqpar.sh` arm 4b;
`scripts/gate-rdna-verify-step.sh` mixed-layout arm.

## 261230.002 (r697) -- release actions: `v20-96585a55b-r697` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed, GitHub Release published; container image publish/verify owed (radiance worker build in progress); Gemma4 campaign archived

**Release state.**  Promotion commit `6c9e67f8dec9dbbfed6490812a2e3699cdf874bd` on `main` and
`gemma4-26b-perf-investigation` (pushed to the delivery repo, HTTPS + `gh` auth; branch force-with-lease
`068679fb -> 6c9e67f8`), tagged annotated **`v20-96585a55b-r697`** (tag object
`640df947e0648459d0d4d9ac53cd61d23e8b95b2`) and pushed; `release.json` = `v20-96585a55b-r697` (base
`96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`b8c71b8eebfc65c81845091591bf8d7c2a23c5a3`, derived tip `1dce914f4`, 20 official + `0300` = 21 default
blocks, 0 optional).  GitHub Actions: `Release patch set` run 52750169212 success (GitHub Release published with
`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`); `Validate delivery set` runs
52750152837 (main), 52750162987 (branch) and 52750169181 (tag) all success.

**Personal fork.**  `scripts/fork-refresh.sh --repo ~/llama.cpp --build --gates --push --yes` (HTTPS origin,
same personal fork `stew675/llama.cpp`): strict 21/21 apply at `96585a55b`, applied tree
`b8c71b8eebfc65c81845091591bf8d7c2a23c5a3` == `release.json.tree`, applied tip `1dce914f4` ==
`release.json.tip`, force-with-lease push `rdna-boosts` `a44257902 -> 1dce914f4` to the personal fork only;
confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` and `git ls-remote`
(`1dce914f46cbdb5b468024ae9897d311542c3242`).  Build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate
ran, canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.  Gate evidence recorded on tree
`b8c71b8eebfc65c81845091591bf8d7c2a23c5a3` for validate-set, check-shlib-symbols, check-gen-docs,
check-credit, canonical + calibrated Google/Unsloth gate-prefill-logits, coherence, width-probe, op-matrix,
mtp-four-axis, llama-batched-bench, build-all, check-gpu-faults (session window) and gate-optional-build SKIP.

**Containers (owed).**  The off-host worker watcher on `radiance` picked up the tag at 06:30 and started the
full 11-architecture `build-containers.sh --push --prune` build (log
`~/.cache/rdna-containers/build-v20-96585a55b-r697.log`).  It was still building when this session wrapped
(~90 min expected), so `scripts/build-containers.sh --verify-only` still reports the r697 immutable tags and
module coverage missing (moving tags still resolve the previous release); re-run `--verify-only` once the
worker reports pushed.  No full container image build ran on the primary box.

**Campaign archived.**  Moved `wip/gemma4-26b-perf/` whole to `archive/work/gemma4-26b-perf/` (no stub;
snapshots `gemma4-26b-perf.patch`, `exact-combo-r695.patch`, `exact-decode-r695.patch`, README/HANDOVER
preserved); `wip/CAMPAIGNS.md` updated with the archived note and the open row removed; current-doc path
references repointed to `archive/work/gemma4-26b-perf/`.  `archive/work/fa-longkv-prefill/` remains parked and
untouched (its historical relative link to `../gemma4-26b-perf/README.md` was left as-is per the direction not
to modify that campaign).

**Open findings / residuals.**  Deep head-512 long-KV prefill gap vs Vulkan (~50 % at d65536 on the exact
`Q_in_reg=true` row) remains a structural follow-up parked in `archive/work/fa-longkv-prefill/` (no new `TODO` filed
without approval).  The non-exact prototype fast head-512 FA row and dense split-K `nwarps` were rejected and
would need an opt-in or a maintainer numeric exception.  Multi-device Gemma4 arms were not run this session
(1-GPU arm used); cross-arch gfx1100/gfx1151 execution remains delegated as before.

## 261230.001 (r697) -- `archive/work/gemma4-26b-perf/` promotion: exact Gemma4 26B-A4B QAT RDNA4 fixes (FA derived-mask preload/tile skip, dense Q4_0 rpb=8, MoE Q4_0 RDNA4 rows-abreast + exact VDR-2 lean decode) folded into existing blocks `0004` + `0012` + `0014`; release `v20-96585a55b-r697` prepared

**Rebase and promotion only (no new block, no renumber, no new env/option/define/TODO).**  Fetched fresh
`origin/main` (HTTPS + `gh` auth; SSH publickey still fails) and found **r696** already on `origin/main` on the
same upstream base `96585a55b` (`v20-96585a55b-r696`, tree `481d50543e0e91e83045d4ad649e5815958977f1`, derived
tip `a44257902`); the next revision by numeric tag suffix was **r697** (read with
`git tag --list 'v*-r*' | sed 's/.*-r//' | sort -n | tail -1`, never `sort -V`).  Rebased
`gemma4-26b-perf-investigation` onto `origin/main` `3ccb6647`, preserving all seven campaign commits and
resolving `wip/CAMPAIGNS.md` conflicts by keeping the r696 `rdna4-to-rdna3` row plus the Gemma4 campaign row.
The exact candidate snapshot `archive/work/gemma4-26b-perf/exact-decode-r695.patch` (sha256
`7f3e3c6706590c881a2e4cb1e742bd4e9fc66f14410bc7850bb0358b5761a928`) applied cleanly to r696 (tree
`b8c71b8eebfc65c81845091591bf8d7c2a23c5a3`).  The r695 calibrated in-domain bases were **not** re-recorded:
the upstream base is unchanged, r696's changes are elsewhere/inert on the Gemma4 path, and the candidate read
0.000000 / 100.000 % on the Google prefill and decode-width ub8 points and -0.000000 / 100.000 % on the moved
Unsloth path before folding.  Folder: `scripts/fold-into-blocks.py --fix-whitespace` onto the r696 chain (base
`96585a55b`, old tip `a44257902`, new tree `b8c71b8eebfc65c81845091591bf8d7c2a23c5a3`, derived tip
`1dce914f4`) -> `0004` `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `0012` `ggml/src/ggml-cuda/mmvq-moe.cu`,
`0014` `ggml/src/ggml-cuda/mmvq.cu`; no block added/renumbered/retired.

**What shipped (all exact / bit-identical; no numeric exception).**  (1) **FA derived-mask preload/tile skip
(`0004`, `fattn-mma-f16.cuh`)** — per-CTA shared `tok_lo`/`tok_hi`, `int2 cell_pos`, and per-query-tile
all-visible/all-masked skip; the shared preload/bounds run **after** `Q_B` is loaded and synced because for
the baseline head-512 `Q_in_reg=true` row `tile_K` aliases `tile_Q` and the mask tail lies inside the `tile_Q`
allocation (pre-fix KLD 0.011733 / 97.198 %).  The baseline head-512 row is kept; the non-exact fast row is
not carried.  (2) **Dense Q4_0 large-row decode (`0014`, `mmvq.cu`)** — `GGML_TYPE_Q4_0` joins the exact
`ncols_dst == 1` two-row path; `nrows_x % 8 == 0 && nrows_x >= 8*GGML_MMVQ_RDNA4_WEIGHT_MIN_BLOCKS` selects
rpb=8 (Gemma4 attn_q/k/v 8192+ row concat), else rpb=2; rows keep their one-warp arithmetic.  (3) **MoE Q4_0
RDNA4 decode (`0012`, `mmvq-moe.cu`)** — `rows_abreast` enabled on RDNA4 (`RDNA2 || RDNA4`) plus the exact
VDR-2 lean kernel `mul_mat_vec_q_moe_q4_0_lean<2,false|true>` for resident F32 no-fusion gate_up and
`red_dst`-fold down decode, generic kernel retained for cold/CPU-pool/shared/fusion cases.  No new env var,
CLI option, `#define` or `TODO`; `0300` unchanged.

**Validation on folded tree `b8c71b8eebfc65c81845091591bf8d7c2a23c5a3` (derived tip `1dce914f4`, release
`v20-96585a55b-r697`).**  Whole-set clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0; `scripts/validate-set.sh`
PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax
73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67 handles / 267 rows / 0 debt, numeric
register 97 rows); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` PASS;
`gate-optional-build.sh` SKIP (0 optional); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
calibrated Google in-domain prefill **0.000000 / 100.000 %** (base PPL 2.1436) and decode-width ub8
**-0.000000 / 100.000 %** (base PPL 1.4458); Unsloth moved path (`--allow-base-mismatch`) prefill/decode
**-0.000000 / 100.000 %**; `test-backend-ops` Q4_0 `MUL_MAT` **131/131**, `MUL_MAT_ID` **146/146**;
`FLASH_ATTN_EXT` derived **47/47**, `hsk=512,hsv=512` **73/73**; `test-logits-width-probe` (Gemma4 Google,
`KV=q8_0`, P=32 ub=512) **width_purity=PASS, worst maxdiff 0** (flat + boundary); greedy Google `149 chars
sha=f6d00647c9c7` (identical to r695) and coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`; MTP
four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`,
`ROCBLAS_USE_HIPBLASLT=0`, draft-mtp n3 vs none): `none == draft-mtp` all axes R `8910 2410a21f3f75`
(113.1 -> 208.2 t/s), P `5910 4ee8cc6513e5` (110.5 -> 194.6), C `12666 cc067c8ccfd9` (112.9 -> 232.4), K
`2167 5ebd156073f6` (113.6 -> 254.9); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0,
1 GPU, q8_0 KV, `-c 2048 -b 2048 -ub 512`) rc 0 (TG 18.98/72.60/131.03 t/s); GPU journal clean over the
session window (`check-gpu-faults.sh --since "2026-12-30 06:00:00"`; the 2026-12-29 10:39 fault is the known
pre-existing rejected r691 3-rank direct-gather trial, not this tree).

**Fresh Google Q4_0 `llama-bench` range vs Vulkan reference (same command, `-r 2`, `-fa 1 -d
0,4096,16384,65536 -p 512,8192 -n 1024 -b 4096 -ub 2048 -ctk/-ctv q8_0`; ROCm `HIP_VISIBLE_DEVICES=0
ROCBLAS_USE_HIPBLASLT=0`, Vulkan `GGML_VK_VISIBLE_DEVICES=1`).**  ROCm pp512/pp8192 = **5137.90/5024.91** d0,
**3902.09/4145.31** d4096, **2620.59/2769.16** d16384, **1123.59/1153.26** d65536 t/s; tg1024 =
**142.86/135.25/129.22/112.01** t/s.  Vulkan pp512/pp8192 = 5372.31/5644.08, 4355.06/5093.32, 3694.60/4131.46,
2170.31/2312.84 t/s; tg = 168.96/155.08/146.03/124.78 t/s.  ROCm vs Vulkan gaps: pp512 -4.4 %, pp8192 -11.0 %,
tg d0 -15.5 %; d4096 -10.4 % / -18.6 % / -12.8 %; d16384 -29.1 % / -33.0 % / -11.5 %; d65536 -48.2 % /
-50.1 % / -10.2 %.  This still beats the r695 baseline at every point (campaign record: pp8192 d0/d4096/d16384/
d65536 4317.2/3616.1/2412.9/1061.9 -> 5044.8/4154.8/2740.0/1146.8; tg d0/d4096/d16384/d65536
136.54/126.61/124.75/109.90 -> 142.85/135.31/129.25/111.92); the deep head-512 long-KV gap remains the
structural follow-up parked in `archive/work/fa-longkv-prefill/` (untouched).  Non-exact fast FA row / dense split-K
`nwarps` were rejected and would need opt-in or a maintainer numeric exception.

**Records.**  `patches/README.md` 261230.001; `scripts/numeric-defaults.tsv` row `r697-gemma4-exact`;
`INVARIANTS.md` r697; `GREEDY-PURITY.md` §149; `MANIFESTS.md` current release + r697 row; `WORKLOG.md`
261230.001 (day roll-over 2026-12-29 archived at `archive/worklog/WORKLOG-20261229.md`); campaign archived at
`archive/work/gemma4-26b-perf/` (post-release).


## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
