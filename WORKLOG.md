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






## 261223.012 (r609) -- release actions: tag/push, GitHub Release assets and workflow validation, fork refresh; container publish left on the radiance worker

**Release.**  `release.json` records `v20-6a72ead81-r609` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0`, derived tip `1498f8c70` — unchanged from r608; gate/records only).  Release commit `cf38ce8bae8f8247672bb08f64b5a16d6a7f7b4d` on `main` tagged annotated `v20-6a72ead81-r609` (tag object `fd36acb8609dbc34d8ae6a5c21ef8d3270cae018`) and pushed to `origin main` + tag.  Tag-triggered `Release patch set` (run `51365343313`) and both `Validate delivery set` runs (`51365343183`, `51365338082`) completed `success`.  GitHub Release `v20-6a72ead81-r609` published the four assets (`patches.tar.gz` 3521116 B, `rdna-boosts-all.patch` 11881109 B, `release.json` 3352 B, `SHA256SUMS` 3026 B), not a draft.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0` match, applied tip `1498f8c70` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` reported everything up to date, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts` reads `1498f8c70978e10cd8f7c5aff7a6ed6b742df304` with tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0`.

**Containers (owed).**  The radiance worker watcher was still on `v20-6a72ead81-r607` at release time and is not being waited on for this tag (maintainer decision); `scripts/build-containers.sh --verify-only` remains owed once the worker catches up to `v20-6a72ead81-r609`.  No container build was run on the primary box.

## 261223.011 (r609) -- TODO #488 closed: `gate-park-idle-slots` post-concurrency oracle corrected to the documented fresh solo follow-up (`cache_prompt=false`, park E == lazyoff E); release `v20-6a72ead81-r609` prepared (gate + records only, tree unchanged)

**Finding.**  `TODO` #488's `E != E1` failure is a gate-oracle defect, not a compaction defect.  The concurrent phase runs E1 on slot 0 and E2 on slot 1 together, so E1's prompt/checkpoint is computed under concurrent batch/layout arithmetic (`GREEDY-PURITY.md` §38); the follow-up E (sent with `cache_prompt=true`) restored E1's checkpoint at `n_past = prompt_len - 4`, re-evaluated the last 4 tokens solo and decoded solo.  That is a different arithmetic path from E1's own continuation even when compaction does nothing: reproduced on the r608 tree (`071ffe97fc628b00663be7c620d7cb696eb1f8d0`, gfx1201, ROCm 10.2.0, pins `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load`) where `E != E1` (E1 458 chars vs E 441) and the `parkoff` arm (`LLAMA_SERVER_PARK_IDLE_SLOTS=0`, no `seq_compact` at all) also reads `E != E1`; cross-arm E1 differs between `park` and `lazyoff` for the same reason.  The script had drifted from its own header and `MANIFESTS.md` gate 12, which both specify the fresh solo follow-up `cache_prompt=off` compared against `lazyoff`.

**Fix (gate + records only).**  `scripts/gate-park-idle-slots.sh` now sends E with `cache_prompt=false` and requires park `E == lazyoff E`, alongside the traced post-concurrency `seq_compact`; the comments and header record why `E == E1` is deliberately not an oracle.  `MANIFESTS.md` gate 12 and `scripts/README.md` updated to match; `INVARIANTS.md` r609 records the fact.  No delivery patch, block, env var, option or tree moved.

**Verification (r608 tree, local gfx1201 / ROCm 10.2.0, pins above).**  `./scripts/gate-park-idle-slots.sh` **PASS**: 8 park / 6 unpark moves, 1 declined fallback transition, 2 post-concurrency compaction moves (traced after the concurrent phase), A-D park == lazyoff on 96 tokens each, park `E == lazyoff E` on 96 tokens (fresh solo follow-up), GPU journal clean; log `~/.cache/rdna-boosts/gate-r609.log`; `gate-evidence.sh` PASS row recorded on tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0`.  `scripts/make-release.sh --release v20-6a72ead81-r609` derived the unchanged tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0` / tip `1498f8c70`; `scripts/validate-set.sh` **OK** (strict 21/21, tree match, 0 optional, rung 0 unexplained, closure within ratchet, credit 0 debt, check 14 OK).  No tag, push, fork refresh or container publish was done (authorization stop).

**Records.**  `scripts/gate-park-idle-slots.sh`; `MANIFESTS.md` gate 12; `scripts/README.md`; `INVARIANTS.md` r609; `TODO.md` #488 retired; `release.json` `v20-6a72ead81-r609` (tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0`, tip `1498f8c70`, same patch tree as r608).

## 261223.010 (r608) -- TODO #484 / D407 resolved: upstream `9eb67f8fe` sparse-tile FA measured and enabled on RDNA3/4 and CDNA1 (blocks `0000` + `0016`); release `v20-6a72ead81-r608` prepared (not tagged/pushed)

**Decision and change.**  D407's owed op-level/FA-matrix measurement was funded and **the upstream sparse-tile path WINS on all three AMD families**, so the delivery's GCN-only compile-time invariant is retired: `fattn.cu` and `fattn-tile.cuh` now carry upstream `9eb67f8fe`'s HIP-only dispatch (predicate, declaration, launcher, kernel-body `NO_DEVICE_CODE` guard over GCN/CDNA/RDNA2/RDNA3/RDNA4, best-kernel block).  The `ggml_cuda_flash_attn_ext_tile_shall_use_sparse` symbol is now present in the gfx1201/gfx1100/gfx1151 `.so`, and the r388/T-50 rule is updated in place (`INVARIANTS.md` r608).

**Measurement.**  `test-backend-ops -o FLASH_ATTN_EXT` (per device, ROCm 10.2.0): **8024/8024** gfx1201, **7968/7968** gfx1100 (`fingon`), **7968/7968** gfx1151 (`halo`), **0 FAIL** on each.  `test-backend-ops perf -o FLASH_ATTN_EXT -p 'n_kv_max=[1-9]'` baseline r607 vs candidate (43 matched cases/box): the F16 sparse arm is flat in `n_kv` while dense scales with it — 256/12 `kv=65536, n_kv_max=2048, nb=1` **323.59 → 23.50 us (13.77x)** gfx1201, **212.45 → 25.50 (8.33x)** gfx1100, **573.87 → 28.59 (20.07x)** gfx1151; `kv=32768 nb=16` 2.47x/17.37x/14.83x; `hsk=512 kv=32768 nb=1` 4.48x/3.37x/21.76x; `hsk=576 MLA kv=32768` 3.83x/3.72x/9.30x.  Boundary losses are recorded in `benchmarks/2026-12-23-rdna-sparse-tile-fa.md` (gfx1201 hsk=576/512 `kv=4096` 0.85x; gfx1100 hsk=256 `kv=4096` 0.90x and q4_0 there 0.95x).

**Three corrections found along the way (implemented in the same change).**  (1) **F16-only kernel pair restored** in `ggml_cuda_flash_attn_ext_tile_may_use_sparse`: the delivery port had widened upstream's predicate; on RDNA that instantiated a BF16 sparse tile kernel which fails its own `static_assert` at compile time, and it sent quantized caches through a whole-cache F16 conversion (q8_0/q4_0 sparse-hint decode 1.7x slower at `kv=4096`, 1.2x at `kv=16384`, where dense reads natively).  F8_E4M3/F32/BF16-without-native-MMA still reach the arm via the F16 instance (`ggml_cuda_fattn_tile_type`).  (2) The widened predicate had also left two latent defects: the V native dequant branch in `flash_attn_tile_iter` ignored `use_sparse` and dequantized the staged F16 buffer as q8_0 (`ERR ~0.999`), and `ggml_cuda_flash_attn_ext_get_alloc_size` did not reserve the forced F16 scratch (GPU page fault on the large prefill).  Both are unreachable under the restored F16-only predicate; the `!use_sparse` V guard is kept as hardening.  (3) **Decode/verify band uniformity** (`GREEDY-PURITY.md` §127): upstream's RDNA4 heuristic branch `2*n_kv_max <= n_kv < 4*n_kv_max → Q->ne[1]*n_kv_max <= n_kv` and the best-kernel quantized `Q->ne[1] > 2` test are width-keyed and split W=1/2 decode from W=4..8 verify; both now evaluate `n_q_band = Q->ne[1] <= 8 ? 1 : Q->ne[1]` (prefill keeps its width), and the GCN `Q->ne[1] == 1` terms use the same value.

**Reach.**  Only the DeepSeek-4/4.1, Kimi-K3.1, GLM-5-Next and HY-V4-Flash builders set `n_kv_max > 0`; no such GGUF is held on this fleet, so every validated model takes the same kernels as r607: canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (base PPL 5.9322), coherence 4B n24 `111 chars sha=7e6229b260f6` (gfx1201 and gfx1151), gfx1100 9B n24 `116 chars sha=0fcee4c7c9cb`.  `scripts/numeric-defaults.tsv` gains `r608-sparse-tile-fa` (family-switch: inert on validated models, sparse-hint models take the sparse family, op matrix is the oracle).

**Change and release preparation.**  Patches amended in place (no full recut churn): block `0000` (`fattn-tile.cuh`) and block `0016` (`fattn.cu`), replayed by fixup + autosquash from base `6a72ead81`; no block added, renumbered or retired; tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0`, derived tip `1498f8c70`, `release.json` `v20-6a72ead81-r608` (20 official + 1 temporary = 21 default blocks, 0 optional).  `scripts/validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 moved / 0 new, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK).  No tag, push or fork-branch refresh was done (authorization stop).

**Validation on tree `071ffe97fc628b00663be7c620d7cb696eb1f8d0` (local gfx1201 / ROCm 10.2 unless noted).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `FLASH_ATTN_EXT` matrix 8024/8024 gfx1201, 7968/7968 gfx1100 and gfx1151; sparse perf A/B all three arches as above; cross-arch builds rc 0 on gfx1100 (`fingon`, 9B coherence `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B coherence `111 chars sha=7e6229b260f6`); GPU journal clean on all three boxes.

**Records.**  `benchmarks/2026-12-23-rdna-sparse-tile-fa.md`; `INVARIANTS.md` r608 (+ r388 supersede note); `GREEDY-PURITY.md` §127; `archive/work/upstream-rebase-261220/DECISIONS.md` D407; `scripts/numeric-defaults.tsv`; `TODO.md` #484 retired; blocks `0000` + `0016`; release `v20-6a72ead81-r608` prepared.

## 261223.007 (r607) -- TODO #489 + #490 closed: a pending broken take-over promise declines graph capture so the repair never runs inside a ROCm capture (block 0016); the pre-fix r506 control is provisioned for gate 68

**Why this revision.**  `TODO` #489 and #490 were the two remaining r579 REPORTED gate defects.  #489 was a genuine delivery defect in the MoE take-over repair path under graph capture; #490 was a missing negative-control binary for the MoE-cache CLI gate.

**Item 1 -- TODO #489, `gate-moe-promise` `fault` arm capture abort.**  Reproduced on the r606 build: `MOE_EXPERT_TAKEOVER_FAULT=1` breaks the identity take-over's promise during scheduler staging (its slab eviction clears the table's arena/remap), and the consumer's `moe_cache_repair_copy` then ran INSIDE the CUDA/HIP graph capture of that split.  The repair fill used the shared bounce ring; `bounce_acquire_shared_locked` called `hipEventQuery` on an entry whose event had just been recorded in the capturing stream, which returns `operation not permitted on an event last recorded in a capturing stream`, and the code treated that error as "drained", reused the transient host buffer, and left the capture poisoned -- the next copy/kernel launch died with `operation failed due to a previous error during capture` (exit 134).  Even a successful capture of that fill would bake a transient bounce buffer into a replayed graph.  Fixed in block `0016` (`moe-expert-cache.h`, `moe-expert-cache.cu`, `ggml-cuda.cu`): `moe_cache_capture_safe(device, cgraph)` inspects the graph's pending take-over promises and returns false only when a promised table in THIS cgraph is no longer servable in place (identity arena or published remap), so `graph_compatible` declines capture and the graph runs directly, performing the repair outside any capture.  Healthy promises (identity or remap) keep graph capture on: the `seq` arm still captures and reads `stale=2304`/`2256`, the `fault` arm now reads `broken=240 repaired=240 stale=0` with the byte-identical text `c16ca3874bc2` on repeated runs (full gate PASS twice + fault-only PASS twice, no capture abort).  No new block, env var, option or default.

**Item 2 -- TODO #490, `gate-moe-cache-cli` F control provisioned.**  Rebuilt the pinned pre-r507 control from tag `v19-8e821c729-r506`'s patch set at base `8e821c729` in a scratch checkout (`UI=0 BUILD_DIR=build-r506 ~/bin/build-llama-rocm`; version build `13055`, commit `c9ea36152`) and provisioned it at `~/.cache/rdna-boosts/pre-fix-r506/` (the gate's default `PREFIX_BIN`; `llama-cli` plus its `$ORIGIN` libraries).  `scripts/gate-moe-cache-cli.sh --keep` now **PASS** with all 32 checks green, including `F0` (pre-fix binary aborts exit 134 on the reporter's shape with `GGML_ASSERT(id >= 0 && id < n_expert) failed`) and `F1` (the same shape on the fixed build reads the default text `110 chars sha=461ca8cd0e88`).

**Change and release preparation.**  Patches regenerated from the amended canonical chain at base `6a72ead81`: block `0016` only, no block added, renumbered or retired; tree `4d53c430473edd9fe70f2f9a2c99f6cf9d761f4a`, derived tip `cd7d04936`, `release.json` `v20-6a72ead81-r607` (20 official + 1 temporary = 21 default blocks, 0 optional).  `scripts/validate-set.sh` PASS (strict 21/21, tree match, rung 21 -> 21 with 0 unexplained, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK).  No tag, push or fork-branch refresh was done (authorization stop).

**Validation on tree `4d53c430473edd9fe70f2f9a2c99f6cf9d761f4a` (local gfx1201 / ROCm 10.2 unless noted).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-promise.sh` **PASS** (`seq` `broken=0 repaired=0 stale=2304/2256`, `fault` `broken=240 repaired=240 stale=0` `595 chars sha=c16ca3874bc2` repeated); `gate-moe-cache-cli.sh` **PASS 32/32** including F0/F1; `gate-moe-residency-repro.sh --quick` **PASS** (4/4 claim `86b796d314e3`, rows-host 4/4, pressure/trigger agree, evictions 9176, acceptance 0.68836); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` (local 3-GPU tensor and `halo`); cross-arch builds rc 0 on gfx1100 (`fingon`, 9B n24 `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B n24 `111 chars sha=7e6229b260f6`); GPU journal clean.

**Records.**  `patches/README.md` 261223.007 / r607; `INVARIANTS.md` r607; `DIAGNOSTIC.md` §1.2; `MANIFESTS.md` gate 34; `scripts/README.md` gate 34/68; `scripts/gate-moe-cache-cli.sh` header; `TODO.md` #489/#490 retired; block `0016`; release `v20-6a72ead81-r607` prepared.

## 261223.006 (r606) -- release actions: tag/push, GitHub Release assets and workflow validation, fork refresh, container publish verified on radiance

**Release.**  `release.json` records `v20-6a72ead81-r606` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `e9999c5826c43aeb955f3aa0ed3dbcd5992af6ed`, derived tip `83670acf8`).  Release commit `7115c641` on `main` tagged annotated `v20-6a72ead81-r606` (tag object `1d219d1cdf5aa127a7944417201a72d19b505e19`) and pushed to `origin main` + tag.  Tag-triggered `Release patch set` (run `51326317824`) and both `Validate delivery set` runs (`51326317927` tag, `51326315433` main) completed `success`.  GitHub Release `v20-6a72ead81-r606` published `patches.tar.gz` (sha256 `b27e005e48deb4bf6720eabba357863e762bcba12659713dacf0e9c92cd7bdbb`), `rdna-boosts-all.patch` (`95b3a3c8bf825b419e8d55f4555fa205c723064ba59aeeb60d1a47e348b718c1`), `release.json` (`8d4c1e972bd52244de91966a3bb836e2576dd5c13d1aadb8d0638242763d06de`) and `SHA256SUMS` (`e91921cd00d006e41487ce567b823787d2cdb57d159ad81e16158e4980e2b55a`); the downloaded `release.json` equals the commit's and piped `patches.tar.gz` checks all pass `sha256sum -c SHA256SUMS`.

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `e9999c5826c43aeb955f3aa0ed3dbcd5992af6ed` match, applied tip `83670acf8` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS **0.000000 / 100.000 %** (build `83670acf8`) with GPU journal clean; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `83670acf8d419b37eb86cb92ece3cdb2e8be6d5e` (`gh api` reads the same); `~/llama.cpp` clean on `rdna-boosts` @ `83670acf8` (tree `e9999c5826c43aeb955f3aa0ed3dbcd5992af6ed`).

**Containers (radiance worker).**  The tag watcher picked up `v20-6a72ead81-r606` at `2026-12-23T06:00:02-06:00` and started the tag's own `scripts/build-containers.sh --push --prune --force` (log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r606.log`); it reported pushed at `2026-12-23T06:04:41-06:00` (`last-built=v20-6a72ead81-r606`).  `scripts/build-containers.sh --verify-only` on `radiance` **PASS**: all 6 tags (`full-rocm-10.2`, `full-rocm-10.2-6a72ead81`, `full-rocm-10.2-v20-6a72ead81-r606`, `rocm-10.2`, `rocm-10.2-v20-6a72ead81-r606`, `latest`) resolve at `sha256:a274e395451d`, the module covers `gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201`, and every moving tag carries this release.  No full container build was run on the primary box.

**Final state.**  `TODO` #486 and #487 are retired (rows and detail sections removed); `v20-6a72ead81-r606` is tagged, the GitHub Release assets and workflows are green, the fork `rdna-boosts` branch carries `83670acf8`, and the container images are published and verified.  Delivery tree clean after this record commit on `main` (tag remains on `7115c641`).

## 261223.005 (r606) -- TODO #486 + #487 closed: the fused-op probe compares against the weight layer's placement unit (block `0012`); `gate-spec-draft-window` accepts a recovered idle-slot retry; release `v20-6a72ead81-r606` prepared (not tagged/pushed)

**Why this revision.**  `TODO` #486 and #487 were the two r579 REPORTED gate defects.  #486 is fixed in the delivery source (the r427 kill-switch positive control is non-vacuous again); #487 was diagnosed (the warning is the server's expected lazy-idle-slot eviction retry) and the gate's hard grep oracle now accepts only a warning the server recovers from in the same log.

**Item 1 -- TODO #486, fused-op probe device comparison.**  `llama_context::resolve_fused_ops()` compared the Flash-Attention device against `model.dev_layer(node.il)`, which under `LLAMA_LAYER_WEIGHTS=0` is the cache slot's own placement unit.  A looping architecture with shared weights (`inkling2_loop`, `nanbeige`, `metis16`) has one placement unit per WEIGHT layer: on Inkling-2-Mini Q8_0 two devices `-sm layer` under the kill switch, slot 25's cache and FA sit on ROCm1 while its weights live on ROCm0, and the old comparison saw `dev_layer[25] == ROCm1` and missed the mismatch.  Block `0012`'s `src/llama-context.cpp` hunk now uses `model.dev_layer(model.layer_weights(node.il))`; the kill-switch arm logs 1 cross-device warning (`layer 25 is assigned to device ROCm0 but Flash Attention is assigned to device ROCm1`) and stands FA down, while the fixed arm keeps 0 warnings and FA enabled.  Under the fixed placement `dev_layer[layer_weights(il)] == dev_layer[il]`, so the delivered default is unchanged.  `scripts/gate-loop-layer-split.sh` PASS: A 24 slots / model buffers 13861 vs 12190 MiB (87 %) and kill-switch 25581 vs 469 MiB (1 %); B 0 warnings fixed with FA enabled, 1 warning kill-switch; C `-ngl 13` = `13/25`; D default and `-ts 13,12` both 275 chars `fe87a07d9a32` across 2 repeats (kill-switch 269 chars `95d4cec16c80`); E GPU journal clean.

**Item 2 -- TODO #487, `gate-spec-draft-window` warning.**  Reproduced with `-lv 4` logs on the 2-slot 8192-cell unified-cache shape: at step E/F slot 0 re-prefills its 5246-token prompt while slot 1 still holds 5277 tokens resident, so `decode()` returns 1 at `init_batch: failed to prepare attention ubatches` and logs `failed to find a memory slot for batch of size 2048`; the server immediately prints `srv try_clear_id: making room in the KV cache: saving and clearing idle slot 1 with 5277 tokens`, saves and clears slot 1, and retries successfully -- all 6 steps answer with byte-identical `win == win0` text.  This is the expected lazy-idle-slots default recovery, not a scheduler regression, so the library log level is unchanged.  The gate's oracle now accepts a target warning only when the next 20 lines contain the idle-slot save/clear (`making room in the KV cache` / `purging slot`), prints one INFO per arm, still FAILS a standalone warning (the #264/#297 failure mode), and keeps the strict check on the one-slot mtmd arms.  Full gate PASS on the new build: win/win0 INFO 1 recovered warning each, cache 3072 cells, 6/6 text identity, mtmd 300-token image on the ring fallback with win == win0 (135 chars), all 6 auto/default policy arms, GPU journal clean.

**Change and release preparation.**  Patches regenerated from the amended canonical chain at base `6a72ead81` (block `0012` only; no block added, renumbered or retired): tree `e9999c5826c43aeb955f3aa0ed3dbcd5992af6ed`, derived tip `83670acf8`, `release.json` `v20-6a72ead81-r606` (20 official + 1 temporary = 21 default blocks).  `scripts/validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, rung reconciliation 21 -> 21 with 0 unexplained, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK).  No tag, push or fork-branch refresh was done here.

**Validation on tree `e9999c5826c43aeb955f3aa0ed3dbcd5992af6ed` (local gfx1201 / ROCm 10.2 unless noted).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-loop-layer-split.sh` **PASS** (above); `gate-spec-draft-window.sh` **PASS** (above); coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` (local 3-GPU tensor and `halo`); cross-arch builds rc 0 on gfx1100 (`fingon`, 9B n24 `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B n24 `111 chars sha=7e6229b260f6`); GPU journal clean.

**Records.**  `patches/README.md` 261223.005; `INVARIANTS.md` r606; `scripts/gate-spec-draft-window.sh`; `scripts/README.md`; `TODO.md` #486/#487 retired; block `0012`; release `v20-6a72ead81-r606` prepared.

## 261223.004 (r605) -- release actions: tag/push, GitHub Release assets and workflow validation, fork refresh; container build started on the radiance watcher

**Release.**  `release.json` records `v20-6a72ead81-r605` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `022b5305453e587d8095cf1bb26bfac32976ea43`, derived tip `084a30d24`).  Release commit `cc190b44` on `main` tagged annotated `v20-6a72ead81-r605` (tag object `4600398209fc23b2f1ca22033a52005a8b501be9`) and pushed to `origin main` + tag.  Tag-triggered `Release patch set` (run `51316638187`) and both `Validate delivery set` runs (`51316638516` tag, `51316635422` main) completed `success`.  GitHub Release `v20-6a72ead81-r605` published `patches.tar.gz` (sha256 `42cb39f63b3f5ee1d6fafe685684bf490c6a472b9aaa5c90dc0cb0751d1b877e`), `rdna-boosts-all.patch` (`51b90cd3ef0b01469c0d17ea33385019e76091c9895dd1a81614d86c197cb46b`), `release.json` (`8ddc41932cf0b06cb2d7b97938fb6caf0307d7cebfce507ae09e5bbf2bebb19d`) and `SHA256SUMS` (`f43a565009c8b7b54ec900312c6ba71887d558e430bb5d72ddb167140c800e85`); downloaded asset `release.json` equals the commit's, and `SHA256SUMS` matches the packaged patch set.

**Fork refresh.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree `022b5305453e587d8095cf1bb26bfac32976ea43` match, applied tip `084a30d24` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS **0.000000 / 100.000 %** (build `084a30d24`) with GPU journal clean; force-with-lease push to `git@github.com:stew675/llama.cpp.git` at `084a30d24eaddf7a0231e3edc94f5ff170d1e429` (`gh api` reads the same); `~/llama.cpp` clean on `rdna-boosts` @ `084a30d24`.

**Containers (radiance worker).**  The tag watcher picked up `v20-6a72ead81-r605` at `2026-12-23T05:10:02-06:00` and started the tag's own `scripts/build-containers.sh --push --prune --force` (log `/home/stew675/.cache/rdna-containers/build-v20-6a72ead81-r605.log`); it reported pushed at `2026-12-23T05:15:40-06:00` (`last-built=v20-6a72ead81-r605`).  `scripts/build-containers.sh --verify-only` on `radiance` **PASS**: all 6 tags (`full-rocm-10.2`, `full-rocm-10.2-6a72ead81`, `full-rocm-10.2-v20-6a72ead81-r605`, `rocm-10.2`, `rocm-10.2-v20-6a72ead81-r605`, `latest`) resolve at `sha256:0c01e0814d80`, the module covers `gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201`, and every moving tag carries this release.  No full container build was run on the primary box.

**Final state.**  `TODO` #483 and #485 are retired (rows and detail sections removed); `v20-6a72ead81-r605` is tagged, the GitHub Release assets and workflows are green, and the fork `rdna-boosts` branch carries `084a30d24`.  `~/llama.cpp` clean on `rdna-boosts` @ `084a30d24` (tree `022b5305453e587d8095cf1bb26bfac32976ea43`); delivery tree clean after this record commit on `main` (tag remains on `cc190b44`).

## 261223.003 -- TODO #483 + #485 closed: adopt upstream `79513e8fb` qwen4exp attention-output-gate view (blocks 0007 + 0012); `gate-ffn-even-split` anchors re-recorded as a re-base re-baseline; release `v20-6a72ead81-r605` prepared (not tagged/pushed)

**Item 2 — TODO #483 (D403 follow-up), op-level A/B and adoption.**  Swapped ONLY the `llama_model_qwen4exp::graph::build_layer_attn` attention-output-gate hunk (upstream `79513e8fb` / `b1a7b2a9a`: drop `ggml_cont_2d`; `sigmoid` reads the strided gate view; `reshape_3d` before the `mul` and `reshape_2d` after) against the delivery graph (`ggml_cont_2d` + 2-D `mul`).  Op-level (`GGML_CUDA_OP_TIMING=1 -lv 4`, Qwen4-35B-A3B Q4_K_M, `-ncmoe 44 -c 8192 -b 8192 -ub 8192 -f prompts/prose-rdna-boosts.txt -n 2`, pins `ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_HEATMAP=load`): at the 5251-token prefill width the delivery arm executes 10 `CONT gate_reshaped` copies (0.726–0.771 ms each; gate entries 12.456 ms over 690 nodes) while the swapped arm has 10 gate entries (6.482 ms over 680 nodes; -10 launches, -5.974 ms); T=13 0.199 -> 0.092 ms; T=4 0.093 = 0.093 ms; T=2 0.103 -> 0.093 ms; T=1 decode 0.071 vs 0.072 ms with 172 nodes both (the decode gate is fused to one kernel in both arms).  End-to-end `llama-bench -p 512,2048 -n 128 -r 5` (2 interleaved rounds) is neutral-to-small-win prefill inside noise and flat decode (delivery 3155.84/3207.90/96.61 then 3247.77/3295.76/96.74 vs swapped 3235.66/3248.37/96.48 then 3253.81/3257.25/97.16 t/s).  Same-seed greedy Qwen4 Q4_K_M prose (n=64, seed 42) `254 chars sha=b1878693a1fe` identical; Qwen4 MTP target arm (3-GPU tensor, `-p "The capital of France is" -n 16`, pins above) `88 chars sha=21760620d4ab` identical with and without `-md mtp-Qwen4-35B-A3B-Q4_0.gguf --spec-type draft-mtp`; prefill-logit point (`--ctx 512 --chunks 4 --ub 512 --extra "-ncmoe 44"`, base recorded from delivery build PPL 5.5294) reads **-0.000000 / 100.000 %** on the swapped build.  **Decision: adopt upstream's hunk** — bit-identical on both oracles, removes the prefill `CONT` copy, decode fusion stays one kernel via the generic `UNARY + MUL -> Q8_1` arm, restores upstream graph shape.  Folded into existing owning blocks: block `0007` no longer adds `gate = ggml_cont_2d`, block `0012` no longer removes the upstream `reshape_3d`/`reshape_2d` lines (no block added/renumbered/retired; no_mem and MTP head unchanged).  `scripts/numeric-defaults.tsv` gains exact row `r605-qwen4exp-gate-view`; D403 updated in `archive/work/upstream-rebase-261220/DECISIONS.md`; TODO #483 retired.

**Item 1 — TODO #485, `gate-ffn-even-split` anchors.**  Re-ran the gate's exact 2-device Flash-Next arms with pins on reference trees: r512 on pre-r546 base `8e821c729` reproduces the r485 anchors `26b5705fa653` / `499b43e3d185`; r545 (same base, last old-base release) keeps default `26b5705fa653` while opt-in is `248118c66f6b` (r514–r541 default-on dense-prefill changes); r578 on base `c4b6890f8` and the r579 pre-fix tree `3784507d3` both read `bb750d655dde` / `f9165b1a6bb7`; current r605 reads the same pair.  The only diff `3784507d3..075df07d` is the multi-add fusion alias fix (`ggml-cuda-try-fuse.cu`), so the alias fix is ruled out; the move is the expected re-base re-baseline.  `scripts/gate-ffn-even-split.sh` now records `EXPECT_DEFAULT=bb750d655dde` / `EXPECT_TAG=f9165b1a6bb7` with the anchor history; `scripts/README.md` updated; gate **PASS** on tree `022b5305` (mechanism, four spellings, refusal/discovery, 3-device `a2cdef23588f`, journal clean).  TODO #485 retired.

**Change and release preparation.**  Patches regenerated from the amended canonical chain at base `6a72ead81`: tree `022b5305453e587d8095cf1bb26bfac32976ea43`, derived tip `084a30d24`, `release.json` `v20-6a72ead81-r605` (20 official + 1 temporary).  No tag, push or fork-branch refresh was done (AGENTS authorization stop).  `~/llama.cpp` clean on `rdna-boosts` @ `084a30d24`; `~/llama-recut-d403` and `~/llama-recut` scratch repos remain outside the delivery.

**Validation on tree `022b5305453e587d8095cf1bb26bfac32976ea43` (local gfx1201 / ROCm 10.2).**  `scripts/validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 0 moved / 0 new, closure 4 within ratchet 32, block syntax 63, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; qwen4exp gate-view point **-0.000000 / 100.000 %**; `gate-ffn-even-split.sh` **PASS**; cross-arch builds rc 0 on gfx1100 (`fingon`, 9B coherence `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`halo`, 4B coherence `111 chars sha=7e6229b260f6`); GPU journal clean.

**Records.**  `patches/README.md` 261223.003; `benchmarks/2026-12-23-qwen4exp-gate-view-ab.md`; `benchmarks/2026-12-23-ffn-even-anchor-rebaseline.md`; `INVARIANTS.md` r605; `archive/work/upstream-rebase-261220/DECISIONS.md` D403; `scripts/numeric-defaults.tsv`; `scripts/gate-ffn-even-split.sh`; `scripts/README.md`; `TODO.md` #483/#485 retired; `release.json` `v20-6a72ead81-r605`.

## 261223.009 -- `archive/work/moe-static-hot-tier/` RETIRED to `archive/work/` on the maintainer's decision; prototype branch removed; back on clean `main`
**Retirement.**  Following the 261223.008 Stage 1 measurement (negative on the available 1-GPU
short-arena shape: hit rate 94.75 → 93.89 → 92.89 % at 10/20 % pinned, H2D traffic up, generation
-0.6..-1.5 %, TTFT flat on the long prompt, slab stand-downs losing pinned slots), the maintainer decided
to retire the campaign.  `wip/moe-static-hot-tier/` moved whole to
[`archive/work/moe-static-hot-tier/`](archive/work/moe-static-hot-tier/README.md) (no stub), with a new
[`RESOLUTION.md`](archive/work/moe-static-hot-tier/RESOLUTION.md) recording why: static per-expert pinning
loses to adaptive LFRU at equal residency (r74 reproduced on r604), TTFT cannot improve from moving pins
inside the same slot budget (long ubatch routes most experts; saved zero-copy bytes identical), the
delivery already ships heat-based L1 sizing/seeding (r595) and zero-copy L1 (r599), and the only positive
recorded mechanism is the earlier band-resident retention store on storage-backed fills.  The
`wip/CAMPAIGNS.md` row was removed and an archive note added; stale references in adjacent archive/work
records now point at `archive/work/moe-static-hot-tier/`.  The prototype branch in `~/llama.cpp`
(`wip/pinned-vram-experts`, commit `d3673364b`) was deleted and the checkout returned to clean
`rdna-boosts` (`0cf1bb8f3`); the portable patch remains archived.  No delivery patch, `release.json`, tag,
or `TODO` changed (docs/WIP only; no `validate-set.sh` owed).

## 261223.008 -- `archive/work/moe-static-hot-tier/` (was `wip/`): Stage 1 per-expert pinned VRAM mode implemented and measured (1 GPU) — NEGATIVE, not promoted; portable patch recorded

**What was built (WIP only).**  `~/llama.cpp` branch `wip/pinned-vram-experts` (`d3673364b`, cut from r604 `0cf1bb8f3`) adds `--pinned-vram-experts N` (default 0, env `MOE_EXPERT_PINNED_PCT`; `MOE_EXPERT_PINNED_RANK=decode` diagnostic) and Stage 1 pinning in `ggml-cuda/moe-expert-cache.cu`: global top-N% unique trunk `(layer, expert)` tuples ranked by **combined** historical heat (`t.heat`, MTP/PLE excluded), same per-layer set across roles/device slices, pinned into the highest slots in decreasing heat order, non-provisional, skipped by the LFRU victim scan, skipped by the shrink paths, re-seeded on a slab-drop re-arm; census prints selected/resident/standdown evictions.  **Not Stage 2** (tables still live in the slab arena; no anonymous allocation or second base).  Portable patch: `archive/work/moe-static-hot-tier/pinned-vram-experts-stage1.patch` (611 lines, sha256 `2b5498a1ce328510b5e35e10d99323b5520ee03403b7598960584e6425672d64`).  No delivery patch, `release.json`, tag or `TODO` changed.

**Measured (current box has 1 × R9700 + iGPU; Flash-Next GSQ-RCO-IQ3_S, -ncmoe 48, 1 device, auto arena 23 380.6 MiB = 49.8 % residency, heat prior pinned).**  Short prompt (5 246 tok, 1 000 gen, `-ub 2048`): text `sha=2cd569093daa` identical at 0/10/20 %; Prompt 1423.7 / 1386.3 / 1374.0 t/s, Gen 61.0 / 60.7 / 60.2 t/s; hit 94.75 → 94.60 (2 %) → 94.36 (5 %) → 93.89 (10 %) → 92.89 (20 %); H2D traffic 50 972 → 59 276 (10 %) → 68 972 (20 %) MiB; decode-rank arms worse still (93.58/92.49).  Long prompt (`prompts/long-context-70k.txt`, 58 742 in-run tokens, 2 000 gen, `-ub 2048`, `MOE_HOST_POOL_STAGE_BULK=2` pinned): text `sha=cfe571108bdb` identical; Prompt 1720.9 / 1655.5 / 1704.0 t/s (flat within ~4 % noise), Gen 52.2 / 51.8 / 51.4 t/s; census pin0 vs pin10 hit 91.82 → 89.83 %, cold 6.77 → 8.64 %, H2D 157 706 → 195 479 MiB, pinned 7 371 slots/4 811 MiB, **standdown evictions 1 141** (27/144 tables stood down at first prefill and re-seeded).  `MOE_HOST_POOL_STAGE_BULK` auto derivation straddled its 50 GB/s threshold on one unpinned arm (49.1 vs 51.2 GB/s), so the hybrid form was pinned for the definitive A/B.  GPU journal `check-gpu-faults.sh --since "2 hours ago"` clean.

**Reading.**  Static per-expert pinning at 2–20 % of the full expert universe loses to the adaptive LFRU arena at equal residency (the r74 finding reproduced on r604); on a 49.8 % arena 10 % of pairs occupy 20 % of the slots and displace adaptive hot slots, and combined top-10 % covers only 32.9 % of decode mass.  TTFT cannot improve from moving pinned experts inside the same slot budget: a long ubatch routes most experts, so zero-copy L1 skips the same number of resident experts (saved bytes identical 583 164 vs 583 815 MiB); only extra VRAM or a narrower used set changes TTFT.  Stage 1 also still loses pinned tables to the slab boundary (Stage 2 anonymous arenas would prevent that but remove table arenas from slab reclaim).  Recommendation recorded: do not promote Stage 1; campaign held for a maintainer decision (close, or test Stage 2 only on a shape with spare VRAM — 2/3-GPU unavailable here).  Records: `archive/work/moe-static-hot-tier/RESULTS-2026-12-23-1gpu-pinned.md`, `archive/work/moe-static-hot-tier/README.md` header, `wip/CAMPAIGNS.md` archive note; docs/WIP only (no `validate-set.sh` owed).

## 261223.002 -- `gate-hc-fusions.sh` stale local anchor re-recorded (`2913056a7b48`); meta anchor unchanged (`f346d80be400`); gate PASS on both split states with the memory-cap options

**Baseline update.**  `scripts/gate-hc-fusions.sh`'s `fusedmixer/local` anchor row was stale since the r566 record (`01e567764365`), while every local arm on the r604 tree reads `446 chars sha=2913056a7b48`; the `fusedmixer/meta` row was verified still current (`438 chars sha=f346d80be400`).  The script now records the local row as `2913056a7b48` and the anchor-history note records how it was derived.  The gate was re-run to completion on both split states with the Flash-Next 100 GB memory-cap `EXTRA_ARGS` (`--load-mode dio --lazy-mode on --lazy-size 2048 -ncmoe 48 --limit-host-experts mirror --fit off`, correctness arms only, not a timing/performance basis):
- local (`/tmp/gate-hc-local2.log`): **PASS** — all arms `446 2913056a7b48`, split state `local`, censuses `band320-rows-exact` / `band320-unfused`, pipelining `0 0 0 0 0 0`, shared-expert fold `l_last-1 l_last-47`, long-prompt gatemix `mode=1/2 i8_exact=95` Q8_0, post+rms `279 fused=1`, GPU journal clean;
- meta (`-sm tensor`, `/tmp/gate-hc-meta.log`): **PASS** — all arms `438 f346d80be400`, split state `meta`, same censuses, long-prompt gatemix `mode=1/2 i8_exact=1`, post+rms `834 fused=1`, GPU journal clean.

**Scope.**  The change is gate-baseline/comment-only (`scripts/gate-hc-fusions.sh`) + this record; no delivery patch, `release.json` or tag changed.  The other open stale-gate item (`TODO` #485, `gate-ffn-even-split` anchors) is untouched and remains open.

## 261223.001 -- r604 follow-up: `--lazy-size` + host-expert options prevent the Flash-Next OOM in `gate-hc-fusions.sh`; all arms now run (only the pre-existing stale reference anchor fails)

**What was tested.**  The r604 validation note for `gate-hc-fusions.sh` recorded an OOM on the 100 GB `STEW675-IQ4_NL` Flash-Next default model when its single-device long-prompt arms ran.  Re-ran the gate with the lazy/host-expert memory caps in `EXTRA_ARGS` (correctness gate only; no performance benchmark):
`-ngl 99 -fa on --load-mode dio --lazy-mode on --lazy-size 2048 -ncmoe 48 --limit-host-experts mirror --fit off`
(the CLI option is `-ncmoe` / `--n-cpu-moe`, not `--num-cpu-moe`).  The model loads and runs on one R9700 (quick `llama-cli` smoke rc 0, `Prompt: 55.7 t/s | Generation: 24.7 t/s`), and the full gate runs to the end with no OOM.

**Result (`/tmp/gate-hc-lazy.log`, tree `0cf1bb8f3` / r604).**  Every arm executes:
- split state `local`, `defaults == ops_no_post` (`dsv4_hc_post auto=OFF`), all nine text arms read `446 chars sha=2913056a7b48`;
- `census` `band320-rows-exact`, `census_off` `band320-unfused`; pipelining `pipe=0 0 0 0 0 0`; shared-expert fold census `l_last-1 l_last-47`;
- long-prompt `hc_gate_mix` census: `mode=0` silent, `mode=1` `i8_exact=95` Q8_0, `mode=2` `i8_exact=95` Q8_0;
- `DSV4_HC_POST -> RMS_NORM -> MUL`: `on` 279 `fused=1` lines, `off` silent; GPU journal clean.
The sole FAIL is the gate's recorded reference anchor (`01e567764365` from r566) vs the current `2913056a7b48`, with **all** arms (including `chain_chain`) reading the current hash — a pre-existing stale anchor row, not caused by r604's gatemix change (the same hash was seen without the lazy options) and not an OOM or an arm divergence.  The options are a memory-cap configuration for correctness runs, not a performance-consistency benchmark basis.

**Records.**  `WORKLOG.md` 261223.001 (this entry, after the 2026-12-22 roll-over to `archive/worklog/WORKLOG-20261222.md`); no delivery patch, `release.json`, or tag changed.  `gate-hc-fusions.sh` remains as shipped in r604.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
