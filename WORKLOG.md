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

## 261221.038 (r589) -- release actions: tag/push, fork refresh, gate evidence ledger recorded, PR #588 commented/closed; container worker still on r588 (r589 queued)

**Release.**  `release.json` records `v20-6a72ead81-r589` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `02583055faddabba762c6cfd6025ef18a80206bc`, derived tip `9bb833378`).  Release commit `0e0d1723` (block `0012` PR #588 fold + docs + archived submission + benchmark + gate script adjustments) tagged annotated `v20-6a72ead81-r589` (tag object `cc34201e`) and pushed to `origin main` + tag (`0e0d17233a328753a738147debc5a472ac06d9a0`).

**Verification on the shipped tree.**  `validate-set.sh` PASS (strict 21/21, tree match `02583055faddabba762c6cfd6025ef18a80206bc`, 0 optional, rung 0 unexplained / 3 new env vars, closure 3 within ratchet 32, block syntax 63, hub churn 0, credit 62 handles / 184 rows / 0 debt, Windows portability/paths/macro-brace/tree hygiene clean); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `gate-optional-build.sh` SKIP (0 optional); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6`, Qwen3.8-27B UD-Q4_K_XL `116 chars sha=e4d13878fef4` (both == r588), 35B-A3B host-expert `150 chars sha=4ac3a523160f`; canonical `gate-prefill-logits.sh` PASS **0.000017 / 99.922 %**; `gate-host-expert-text.sh --quick` PASS 2/2 `334 chars sha=bd6b7b26eac9`; `gate-host-pool.sh` **60/60**; `gate-host-read-transport.sh` **30/30** (default model, `NGEN=200`, `pinned tier: X MiB held`); `check-gpu-faults.sh` clean.  Gate-evidence rows recorded on tree `02583055faddabba762c6cfd6025ef18a80206bc` for `gate-host-pool`, `gate-prefill-logits`, `gate-host-expert-text`, `gate-host-read-transport`, `check-shlib-symbols`, `check-gen-docs`, `check-offline-tests` (`gate-evidence.sh check` all PASS).

**Personal fork refreshed and pushed.**  `fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree match, applied tip `9bb833378` == `release.json.tip`, whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS **0.000017 / 99.922 %** (build `9bb833378`), GPU journal clean; force-with-lease push of `rdna-boosts` to `git@github.com:stew675/llama.cpp.git` at `9bb833378b6e1228736170d5eff3e3ef7dcdb597` (tree `02583055faddabba762c6cfd6025ef18a80206bc`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same.  `~/llama.cpp` left clean on `rdna-boosts` @ `9bb833378`.

**PR #588.**  Commented and closed the PR recording the r589 promotion, credit, the block `0012` placement, the corrected `g_pinned_tier_bytes` claim (old monotone counter was deliberate; now live held), the docs split, the Linux measurement, and that Linux multi-device span-ring hand-over is owed on a 2+ GPU box.

**Containers (owed).**  The `radiance` worker was still finishing the r588 11-architecture build (61 % at 01:16 elapsed) when r589 was tagged; the watcher logs `another watcher/build is running; skipping` and will pick `v20-6a72ead81-r589` after r588 completes.  Local `scripts/build-containers.sh --verify-only` at tag time read **3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present** (the three r589 tags absent, moving tags still carrying the previous digest).  **Owed:** once the worker completes r589, run `scripts/build-containers.sh --verify-only` and confirm all 6 tags resolve and the module covers the 11 arches (the worker's exit/push is not proof).

## 261221.037 (r589 prep) -- PR #588 assessed and folded into block `0012`: shared per-device MoE bounce ring, portable cross-device span ring, live pinned-tier census; Linux measurements show the memory and time win

**PR #588 assessment.**  The submission (base r578/r583) folds at the **last-toucher block `0012`**, not its named block `0008` (the patch does not apply at the `0008` rung; `0012` is clean and `0013`-`0300` replayed with no conflicts; no block added/renumbered).  Its core idea **does benefit Linux**: on Qwen3.6-35B-A3B Q4_K_M (`-ncmoe 32 -lme 4`, 2 GiB arena, 1x R9700 gfx1201) the default shared per-device bounce ring cut the ring **192.3 -> 7.4 MiB** (317 -> 9 entries), pinned tier **4702.6 -> 4515.8 MiB**, and improved prompt 1615-1628 -> 1656-1690 t/s and generation 52.2-53.1 -> 56.2-57.0 t/s with byte-identical text (`588 chars sha=03dbf8ec17b8`); with `MOE_HOST_POOL_STAGE_SPAN=0` the bounce ring went **991.0 -> 26.2 MiB** (32 entries, 41 waits) and still won (1784 vs 1711 prompt / 59.2 vs 55.5 gen).  On Qwen3.5-122B-A10B UD-Q4_K_XL (`-ncmoe 48 -lme 4`, 2 GiB arena): bounce **1322.6 -> 22.1 MiB**, pinned tier **6515.3 -> 5217.3 MiB (`-1.27 GiB`)**, text identical (`558 chars sha=fe50cb709b03`), generation **6.2 -> 8.5 t/s**; the span ring is unchanged on one device (32 entries, 1260.5 MiB) — the shared span ring is a 2+-GPU saving and its cross-device hand-over is the contributor's 2x R9700 Windows arm, **unmeasured on Linux here** (one R9700 + filtered iGPU), owed on a real multi-GPU box.  Stress arms `BOUNCE_SLOTS=1` (1 entry, 0.8 MiB, 3540 reuses, 2835 waits 145 ms), `PIN_FAULT=late` and `STAGE_SPAN=0` all read the same text.

**Corrections and adjustments made in the fold.**  (1) The PR's `g_pinned_tier_bytes` "subtraction leak" claim was wrong: the old counter was deliberately monotone (`allocated in total` = how big the tier got); it is now deliberately **live held** (`pinned_tier_release` on regrow/free; report `pinned tier: X MiB held`) and `scripts/gate-host-read-transport.sh` matches `held`, with the code comment/`INVARIANTS.md` corrected.  (2) `MOE_HOST_POOL_BOUNCE_SLOTS` is a tuning value, so it moved to `ENVIRONMENT.md` §1.2.1 while the two default-on kill switches sit in `DIAGNOSTIC.md` §1.2.1.  (3) The old uncapped per-table-ring comment was scoped to `MOE_HOST_POOL_SHARED_BOUNCE=0` (the shared default's cap 32 measured neutral-to-faster).  (4) `scripts/gate-host-pool.sh`'s `pinlate` checks now accept the shared ring's zero-`FAILED fills` latch shape (the pre-latch shared entries serve every table; the latch line, `8341` pre-latch pool fills and identical text are the non-vacuity); the gate reads **60/60**.

**Validation (Linux gfx1201 / ROCm 10.2, tree `02583055faddabba762c6cfd6025ef18a80206bc`, derived tip `9bb833378`).**  Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, rung 0 unexplained / 3 new env vars, closure 3/32, block syntax 63, hub churn 0, credit OK, Windows/macro-brace/tree checks OK); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt); `gate-optional-build.sh` SKIP; coherence Qwen3.5-4B `111 chars sha=7e6229b260f6`, Qwen3.8-27B UD-Q4_K_XL `116 chars sha=e4d13878fef4` (both == r588), 35B-A3B host-expert `150 chars sha=4ac3a523160f`; `gate-prefill-logits.sh` canonical PASS **0.000017 / 99.922 %**; `gate-host-expert-text.sh --quick` PASS 2/2 `334 chars sha=bd6b7b26eac9`; `gate-host-pool.sh` **60/60**; `gate-host-read-transport.sh` **30/30 PASS** (default model, `NGEN=200`) with the updated `held` assertion; GPU journal clean.

**Records.**  `patches/README.md` 261221.037; `INVARIANTS.md` r589; `CONTRIBUTORS.md` PR #588 register row (@zhq445078388); `benchmarks/2026-12-21-pr588-shared-bounce-span-ring.md`; archived submission `archive/work/moe-host-pool-shared-bounce-span-ring-r588/`; `DIAGNOSTIC.md` §1.2.1; `ENVIRONMENT.md` §1.2.1; `scripts/gate-host-pool.sh`; `scripts/gate-host-read-transport.sh`; blocks `0012`; `release.json` `v20-6a72ead81-r589` (tree `02583055faddabba762c6cfd6025ef18a80206bc`, derived tip `9bb833378`).

## 261221.036 (r588) -- release actions: tag/push, fork refresh, block 0000 FA head-256 WMMA fix shipped, TODO #491 filed, PR #576 response posted; container worker build in progress

**Release.**  `release.json` records `v20-6a72ead81-r588` (base `6a72ead81`, 20 official + 1 temporary = 21 default blocks, tree `af68f2fc7ec2830421549b21eae6431437dbd6d5`, derived tip `a45d6d954`).  Release commit `a53e5e34` (block `0000` FA diagonal-path fix + permanent `tests/test-fa-causal.cpp` + TODO #491 + docs) tagged annotated `v20-6a72ead81-r588` (tag object `977947bd`) and pushed to `origin main` + tag (`a53e5e3499d6033f4f0b573f84536b870d2ecfdd`).

**Verification on the shipped tree.**  `validate-set.sh` PASS (strict 21/21, tree match `af68f2fc7ec2830421549b21eae6431437dbd6d5`, 0 optional, rung 0 unexplained/new, closure 3 within ratchet 32, block syntax 63, hub churn 0, credit 62 handles/183 rows/0 debt, Windows portability/paths/macro-brace/tree hygiene clean).  `fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree match, applied tip `a45d6d954` == `release.json.tip`, whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS **0.000000 / 100.000 %** (build `a45d6d954`), GPU journal clean.  `build-containers.sh --check-module --force` covers all 11 image arches; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt).  FA-specific validation on gfx1100/gfx1151 and local gfx1201 is recorded in `patches/README.md` 261221.035 / `INVARIANTS.md` r588 / `wip/fa-rdna3-head256-noncausal/README.md`.

**Personal fork refreshed and pushed.**  Force-with-lease push of `rdna-boosts` to `git@github.com:stew675/llama.cpp.git` at `a45d6d95407979c8e1abee8c1200fd550b86bc50` (tree `af68f2fc7ec2830421549b21eae6431437dbd6d5`); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads the same.  `~/llama.cpp` left clean on `rdna-boosts` @ `a45d6d954`.

**TODO #491.**  Filed with maintainer approval for the pre-existing gfx1151 default `test-recurrent-state-depth` failures (7 cases `n_rs_seq=1..7, rollback=n_rs_seq`, max diff ~0.149–0.164; caused by the #589 reference-band width1↔2 switch on that arch/model, unchanged pre/post the FA fix; `EXACT_BAND=all` passes 0 on gfx1151 and default passes 0 on gfx1100).  Next free handle is `#492`.

**PR #576 response.**  Posted https://github.com/stew675/llama-cpp-rdna-boosts/pull/576#issuecomment-7937444069 explaining the FA root cause and block `0000` fix, the gfx1100 (`EXACT_BAND=all` + default PASS 0) and gfx1151 (`EXACT_BAND=all` PASS 0; default 7 failures -> TODO #491) results, and asking the submitter to rebase onto r588 and re-run their remaining corrections.  The residual 40 gfx1100/gfx1151 failures with `EXACT_BAND=all` are gone on r588.

**Containers (in progress).**  The `radiance` worker watcher picked up `v20-6a72ead81-r588` automatically and started `build-v20-6a72ead81-r588.log` at 22:42 (`build-containers.sh --push --prune --force`, 11-architecture full build).  Per the maintainer's instruction we did not wait for the multi-arch build to finish; at handoff `last-built` still read `v20-6a72ead81-r587`.  **Owed:** once the worker completes, run `scripts/build-containers.sh --verify-only` and confirm all 6 tags for `v20-6a72ead81-r588` resolve and the module covers the 11 arches (the worker's exit/push is not proof).

## 261221.035 (wip) -- FA head-256 WMMA non-causality fixed on RDNA3/RDNA3_5: mask-selected scalar VKQ diagonal path, folded into block 0000 on the r587 base

**Fix (block `0000`, `ggml/src/ggml-cuda/fattn-mma-f16.cuh`, `#if defined(RDNA3)`).**  A warp iteration whose staged mask tile leaves any key pair half-visible for a query column of that warp's tile takes an out-of-line scalar VKQ path (`flash_attn_ext_f16_vkq_scalar_h2/_f`, updating `VKQ_C` in place; probabilities staged as a half tile after `tile_mask` with `nbytes_shared_prob` added); full-live and fully-dead iterations keep WMMA and the existing dead-row V-zeroing stays.  Helpers are `__noinline__` (~68 MB code growth vs +285 MB inlined).  No new env knob.

**Second defect fixed during validation.**  The first implementation selected scalar from the **softmax probabilities** (mixed zero/non-zero B half2).  That made the whole 8-token warp tile's arithmetic depend on another query column's underflowed half-weight: on gfx1100/gfx1151 the model probe at widths `>= 32` changed rows from `8*floor((n-1)/8)` (n=32 row 24 on, max diff 0.119) when only the last token changed; forcing scalar everywhere or selecting from the **mask** cleared it.  The shipped test is mask-only and data-independent.  Permanent model-free regression test `tests/test-fa-causal.cpp` (block `0000`, `tests/CMakeLists.txt`): head 256/128, GQA 6, nt 10/16/32 same-prefix/last-token independence + repeat identity + underflow path-flip case; skips without GPU/IGPU.  The old probability-based build fails the underflow head-256 rows 24..30; the mask-only build passes, and pre-fix fails the causal cases head-256 nt10/16/32 + head-128 nt10/16.

**Validation (fixed).**  Extended `LLAMA_TEST_RS_PROBE=1` widths 2..64: 63/63 clean (max diff 0, repeat 0) on gfx1100 (`fingon`, Qwen3.8-27B GSQ-RCO IQ3_S) and gfx1151 (`halo`, Qwen3.8-27B UD-Q4_K_XL); local gfx1201 clean; standalone `repro/` rows 0..8 bit-identical on both remotes; `test-fa-causal` PASS on all three; `test-backend-ops -o FLASH_ATTN_EXT` 7967/7967 on both remotes.  Prefill-logit KLD fixed vs pre-fix (`--chunks 40`, pin `ROCBLAS_USE_HIPBLASLT=0`, bases recorded from pre-fix lib): gfx1100 **0.000544 / 99.049 %** PASS; gfx1151 **0.000581 / 98.922 %** PASS.  `test-recurrent-state-depth`: gfx1100 default + `EXACT_BAND=all` total failures 0, gfx1151 `EXACT_BAND=all` 0; gfx1151 **default** still has 7 pre-existing failures (`n_rs_seq=1..7, rollback=n_rs_seq`, max diff 0.148797..0.163889) unchanged pre/post, the #589 reference-band width1<->2 kernel switch on that arch/model, **not** this FA bug — report before promoting #589.  Head-256 prefill win preserved on gfx1100 `llama-bench` (`ROCBLAS_USE_HIPBLASLT=0`, f16 KV, `-fa on`, `-r 2`): fixed pp512/2048/32768 1193.4 / 1182.7 / 991.5 t/s vs tile 1182.5 / 1160.2 / 862.2 (+15.0 % WMMA at pp32768) and pre-fix 1202.2 / 1198.4 / 1032.9 (~-4 % scalar diagonal cost at depth).

**Fold on r587 (pushed after the work started).**  Fetched origin/main `f853102d` (r587) and rebased the two FA wip commits onto it (their WORKLOG entry renumbered from .026 to .034 to avoid the kv-window .026 collision).  Rebuilt a clean canonical tree at `6a72ead81` from the r587 patches, amended **block `0000` only** with `fattn-mma-f16.cuh`, `tests/test-fa-causal.cpp` and the `tests/CMakeLists.txt` line, replayed `0001..0300`, regenerated `patches/` and `rdna-boosts-all.patch`.  `validate-set.sh` PASS on a **temporary manifest** (r587 base, tree `af68f2fc7ec2830421549b21eae6431437dbd6d5`, derived tip `a45d6d954`; strict 21/21, rung 0 unexplained/new, closure within ratchet, hub churn 0, credit OK, windows/macro-brace clean); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 env-exempt); `check-windows-paths.sh` safe.  `release.json` was intentionally not updated in the fold commit; maintainer sign-off followed and r588 was cut in `261221.036`.  The gfx1151 default reference-band issue is filed as `TODO.md` #491.  Records: `patches/README.md` 261221.035; `INVARIANTS.md` r588; `wip/fa-rdna3-head256-noncausal/README.md`; `wip/CAMPAIGNS.md`.


## 261221.034 (wip) -- FA head-256 WMMA non-causality root-caused: gfx11 signed-zero leak on partially masked key pairs; fix decision recorded

**Root cause.**  The RDNA3/RDNA3_5 FA WMMA non-causality is the pre-existing gfx11 f16-accumulator **signed-zero
leak** on a **partially masked key pair**, not a WMMA fragment-layout/key-pair bug.  On `fingon` (gfx1100, 27B
GSQ-RCO IQ3_S, head 256, GQA 6, f16 KV, `n=10`), the first full-attention layer's output rows `0..7` are
bit-identical between the toks and alt runs; row `8` changes only in heads `6`/`23` and only 10 of 6144
elements, by one f16 ULP (`0.000453`/`0.000983`), then grows over the 65 layers to the ~0.2 logit probe diff.
Input isolation at that layer: changing only Q row 9 or K cell 9 changes nothing in row 8; changing only V cell
9 reproduces it, and the result depends only on the **sign** of each V9 element, not its magnitude (`0/+1/+100`
identical; `-0/-1/-100` identical and different).  The tile kernel (`GGML_CUDA_FA_WMMA_256=0`) makes rows 0..8
independent of V9 sign.

**Mechanism.**  The existing signed-zero workaround in `fattn-mma-f16.cuh` zeroes V rows masked (`-inf`) for
every query column of the block (`dead`).  At a causal diagonal the key pair `(2m, 2m+1)` is not dead: key
`2m+1` is masked for query `2m` but visible to query `2m+1` in the same tile.  Its P half2 for query `2m` is
`(P[2m], +0.0)` and the V half2 is `(V[2m], V[2m+1])`; on gfx11 a negative masked V element produces `+0.0 * V
= -0.0` and perturbs the f16 accumulator, while a positive one (`+0.0`) does not.  Both-halves-zero pairs (past
the diagonal) and both-live pairs do not leak, which is why only the odd token leaks into the previous even row.
`test-backend-ops` passes causal cases at NMSE ~8e-8 because the leak is a sub-ULP accumulator perturbation; a
deep hybrid model amplifies it.  The fix cannot zero V per query inside one WMMA (the V fragment is shared by
all 16 query columns); options are a scalar/ALU VKQ path for the partially masked (diagonal) KV iteration, or a
measured temporary stand-down.

**Recorded / state.**  `wip/fa-rdna3-head256-noncausal/README.md` updated with root cause and evidence;
`wip/fa-rdna3-head256-noncausal/repro/` holds the standalone single-op reproducer (`fa_repro.cpp` plus the
gzipped layer-0 Q/K/V dumps) that reproduces the exact row-8 ULP change on gfx1100; `wip/CAMPAIGNS.md` row
updated.  Both remote trees restored clean.  Nothing in `patches/` changed; no release action.  **Decision (maintainer, 2026-12-21):** implement option 1 (the kernel diagonal-path fix) rather than the
temporary RDNA3/RDNA3_5 heads>128 WMMA stand-down; the same partial-mask signed-zero leak is latent for
head<=128 WMMA too and the dead-row guard does not cover it.  The kernel work starts in a fresh session from
this checkpoint.
## 261221.033 (r587) -- block 0014 amendment: the KV stage fill moves to a direct ROCr/HSA SDMA async copy (default on, `LLAMA_KV_STAGE_HSA=0` restores HIP); lossless, +33-37 % decode at depth

Promoted the `wip/kv-window-parity` finding into **block `0014` only** (maintainer approval 2026-12-21; no new/renumbered block, no promotion/release of the campaign's kv-stream reference).

- **Why:** the shipped stage's HIP `copy_stream()` fill was exposed (240K/90112: shipped 58-62 t/s vs 103.9 resident; 29.4 ms copy/step, only ~27 % hidden).  Allowing graph capture was not a fix: the fast captured rates in `261221.030` were **lossy** (the first fill of each capture/chunk skipped its consumed wait).  A capture-start fork event makes capture byte-identical to resident (`b8f6…`/`292b…`/`742b…`) but slower — `rocprofv3` shows HIP graph capture lowers each H2D `cudaMemcpyAsync` to a GPU `__amd_rocclr_copyBuffer` kernel on the compute streams (120 stream 2 + 56 stream 3 per generation), so the capture path cannot overlap the copy on SDMA.
- **Fix (Linux HIP only, block `0014`, `ggml-cuda.cu`):** the fill issues K+V as one `hsa_signal_t` batch through `hsa_amd_memory_async_copy_on_engine` (on this box mask `0x3`, selected engine `0x2`); the slot's previous reader is ordered by host `cudaEventSynchronize` of its existing consumed event and the consumer host-waits the HSA signal before the FA launch (GPU keeps executing queued compute).  Falls back with one WARN to the HIP path if agents/engine are unavailable; `LLAMA_KV_STAGE_HSA=0` is the kill switch/A-B arm; non-Linux/non-HIP builds keep the old path.
- **Matched frozen-sidecar Qwen3.6 Q4_K_M + DFlash2 n7, q8_0 KV, `-ncmoe 22`, 128 tok (all hashes equal resident/shipped):** 96K/90112 110.5 -> **113.26** (resident 119.22); 96K/16384 80.26 -> **107.06** (kill switch 79.14, resident 119.22); 160K/90112 73.06 -> **97.76** (resident 106.83); 240K/90112 61.94 (earlier 58.34) -> **84.82** (resident 103.90).  Hashes: `b8f6b90a9b72fff4`, `292bd77eaf8117c1`, `742b396ae616f9dd`.
- **Gate:** `scripts/gate-kv-residency.sh` gained **stage arms** (`sref` `LLAMA_KV_STAGE=0` == `shsa` default == `ship` `LLAMA_KV_STAGE_HSA=0` on Qwen3.6 Q4_K_M 70K/`--kv-window 4096`; `staged N>0`/`faults 0` in both stage arms, HSA engine line only on default) — window+stage PASS (with `SELFTEST_HOLD_VACUOUS_ARCHS=gfx1201` for the pre-existing driver hold-off PASS); multi-device pool arms fail only because this box has one guardable GPU (iGPU filtered), so a real >=2-GPU `-sm layer` arm is owed.  `gate-prefill-logits.sh` **0.000017 / 99.922 %** (unchanged); `gate-state-pipe.sh` PASS; manual 70K/`--kv-window 4096` text arms all `96 chars sha=21855420f42b`; `validate-set.sh` strict 21/21 tree `ec4b49712c861298375e5a5d4556868c08fc94c1`; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-windows-portability.sh` OK.
- **Docs/records:** `patches/README.md` block `0014` r587 note + stats, `INVARIANTS.md` r587, `DIAGNOSTIC.md` §17.0 (`LLAMA_KV_STAGE_HSA`), `ENVIRONMENT.md` §17.0 prose, `benchmarks/2026-12-21-kv-stage-hsa.md`; patches `0014`/`0015`/`0016`/`0019` and `rdna-boosts-all.patch` regenerated, `release.json` updated (tree `ec4b49712c86…`, tip `e1c8ee3d4`).  Fork working tree restored clean; the scratch prototype patch stays in `wip/kv-window-parity/hsa-stage-scratch.patch` (never applied to `patches/`).

## 261221.032 (wip) -- kv-window-parity: direct HSA/SDMA async-copy stage fills close most of the overlap gap, bit-identical at 96K/160K/240K

Acted on 261221.031's finding by replacing the direct-dispatch KV stage fills' HIP `copy_stream()` `cudaMemcpyAsync` with direct ROCr/HSA SDMA async copies in scratch (`LLAMA_KV_STAGE_HSA=1`, `hsa_amd_memory_async_copy_on_engine` on engine 0x1, K+V batched on one `hsa_signal_t`).  Fill waits for the slot's previous reader via its existing HIP `ev_consumed[slot]` event (host `cudaEventSynchronize`), and the consumer host-waits on the HSA signal before the FA launch (the GPU keeps executing already-queued compute).  Captured graphs stay disabled for the stage as shipped; no delivery patch changed; prototype saved as `wip/kv-window-parity/hsa-stage-scratch.patch` and the fork tree restored clean.

Matched frozen-sidecar Qwen3.6 Q4_K_M + DFlash2 n7, q8_0 KV, `-ncmoe 22`, 128 tok (all hashes equal resident):

| depth / window | shipped direct | direct HSA | resident | hash |
|---|---:|---:|---:|---|
| 96K / 90112 | 110.5 clean | **113.26** | 119.22 | `b8f6…` |
| 96K / 16384 | **80.26** | **107.31** | **119.22** | `b8f6b90a9b72fff4` |
| 160K / 90112 | **73.06** | **97.76** | **106.83** | `292bd77eaf8117c1` |
| 240K / 90112 | **61.94** (earlier 58.34) | **84.82** | **103.90** | `742b396ae616f9dd` |

So the direct HSA copy path is lossless and recovers ~34-37 % decode over shipped direct (still below resident/kv-stream at deep spill and requiring validation on multi-device/gfx1100/gfx1151 + full gate ladder before any promotion).  Report to maintainer before any delivery change; limits: single-device prototype, debug census not adapted, env-gated scratch only.

**Records:** `wip/kv-window-parity/results/RESULTS.md` (261221.032 section), `wip/kv-window-parity/hsa-stage-scratch.patch`, `results/diag-dflash*-hsa.jsonl`, logs under `results/logs/`.

## 261221.031 (wip) -- kv-window-parity: captured-graph KV stage made lossless (cap-start fork), but HIP graph capture turns H2D fills into GPU copy kernels; capture is not the overlap fix, direct HSA async copy is

Continuing 261221.030: the fast captured rates there were from the **lossy** path (hashes differed) and are not a valid performance baseline.

- **Correctness bug found and fixed in scratch:** the first `ggml_cuda_kv_stage_fill` of every capture/chunk skips its consumed-slot wait (`consumed_in_cap` is false), so the copy stream is not forked into the capture and that fill runs outside the graph.  Recording a scratch `ev_cap_start` event on the compute stream after each `cudaStreamBeginCapture` and making that first fill wait on it forks the copy stream correctly.  With the fix, captured output is byte-identical to shipped/resident: 96K DFlash `b8f6b90a9b72fff4`/683, 160K `292bd77eaf8117c1`/599, 240K text_len 590 draft 83/297 (no-spec 96K `c55486ec2e85ac8c`).  No-serve and sync-mode controls also match; per-layer events, chunks, slots, alias/hostalloc do not change the hash.
- **Why the lossless capture is not faster:** `rocprofv3 --kernel-trace` shows HIP graph capture lowers every `cudaMemcpyAsync` H2D KV fill into a GPU **copy kernel** (`__amd_rocclr_copyBuffer`, 120 on stream 2 + 56 on stream 3, 0.604 ms each at 70k/window 4096), whereas direct execution uses real H2D MEMORY_COPY on the copy stream.  A `hipGraphAddMemcpyNode1D` probe lowers the same way.  So the captured stage serializes copies onto the GPU compute path instead of overlapping them on SDMA.
- **Matched `--kv-window 16384` at 96K DFlash (frozen sidecar, 128 tok):** resident 119.22 t/s; shipped direct 80.26; lossless captured 74.77 (1-chunk 75.34, slots4 74.29, hostalloc 74.76, alias 75.30); per-layer direct 80.87.  `-ncmoe 0`: shipped 70.67, captured 76.19 (capture helps only once host-expert traffic is gone).  At 160K/90112 lossless capture 73.61 vs direct nograph 73.06 vs resident 106.83; at 240K/90112 lossless capture 48.06 vs shipped direct 58.34.
- **Next:** drop captured graphs as the overlap route and fix **direct-dispatch** overlap: the stage's HIP `copy_stream()` + cross-stream events expose the fill; kv-stream's direct ROCr/HSA async copies + host-polled ready/consumed flags + copier/publisher threads are the mechanism to port.  Scratch fork edits reverted; no delivery patch changed.

**Records:** `wip/kv-window-parity/results/RESULTS.md` (261221.031 section), `results/diag-*.jsonl`, logs under `results/logs/`; traces not committed.

## 261221.030 (wip) -- kv-window-parity: stage overlap is lost because it declines CUDA graph capture; captured path reaches 94 t/s at 240K but changes greedy text (not shippable yet)

Followed up why the stage hides only ~27% of its 29.4 ms/step fill at 240K.

- `rocprofv3` trace of the staged decode (server+DFlash, depth 68,492, window 4096: smallest context where decode
  reaches the native/stage-capable kernel; 16 tokens in 316.6 ms = 45.63 t/s): kernel busy 192.7 ms (61 %),
  H2D busy 95.7 ms, overlap **49.2 ms = 51.4 % of copy hidden**, 46.5 ms exposed.  Fills start right after an
  attention kernel completes but ~half of each 0.60 ms K/V fill runs in a kernel-idle gap.
- Root cause of the gap: after the first fill the stage **declines CUDA graph capture**
  (`ggml_cuda_kv_stage_graphs_declined()`; a 27B-dense measurement made that look free on that shape).  Here the
  target graph then runs direct every step: `graphs reused` 6 (stage) vs 39-40 (resident/kv-stream).  Resident
  `GGML_CUDA_DISABLE_GRAPHS=1` at 160K reads 96.93 vs 106.83 t/s (-9 %), so direct dispatch alone is not all of
  it, but direct dispatch + HIP stream-event fill scheduling leaves the copy exposed.
- Diagnostic scratch-only edit (temporary env `LLAMA_KV_STAGE_GRAPH=1`, reverted immediately; NOT delivery):
  allowing the target graph to capture changes 96K 89.91 -> **120.94 t/s**, 160K ~73-80 -> **103.17** (resident
  106.83), 240K **58.34 -> 94.21** (resident 103.90, kv-stream 90.13).  Captured stage hides the I/O and beats
  kv-stream at 240K.
- **Quality blocker:** captured stage changes greedy text on this config: 96K hash `b8f6b90a9b72fff4` (default)
  vs `4dad5b9415a82525` (captured); 160K captured `5358c6163c565a32` vs resident nograph `292bd77eaf8117c1`
  (text_len/acceptance differ too).  So the captured copy/event/slot path (or DFlash target-feature interaction)
  has a correctness bug/race and cannot ship until it is byte-identical to resident.  Next: isolate the mismatch
  (no-spec/MTP vs DFlash; disable DFlash draft capture while keeping target capture; verify slot/copy event
  ordering in captured replay), then fix the capture path (or the direct-dispatch overlap) and run the full
  text/KLD/gate ladder.  No delivery patch changed; fork working tree restored.

**Records:** `wip/kv-window-parity/results/RESULTS.md` (graph-capture section; raw JSONL copied), logs under
`results/logs/`; trace CSV not committed.

## 261221.029 (wip) -- kv-window-parity: matched frozen-sidecar 240K A/B — kv-stream does NOT transfer less; it hides the copy, our stage exposes ~73 % of it; its kernel is slower than stock

Matched frozen-sidecar run at 240K (sha256 `6a24b9ae...`, read-only via `MOE_EXPERT_HEATMAP_DIR`, fresh single
request, Q4_K_M, q8_0 KV, `-ncmoe 22 -b 2048 -ub 512 --fit off --kv-window 90112` vs `--kv-stream --kv-resident-mib 1024`,
DFlash2 n7, 128 tokens, no probe/-lv):

| arm | prefill | decode | step | transfer/step | acceptance |
|---|---:|---:|---:|---|---|
| resident `--kv-window 0` | 1542.6 t/s | **103.90 t/s** | 27.6 ms | 0 | 83/297 mean 2.89 |
| window 90112 stage on | 1472.6 | **58.34** | 49.1 ms | **1.484 GiB** | 83/297 mean 2.89 |
| kv-stream 1024 MiB | 1167.5 | **90.13** | 33.2 ms | **1.406 GiB** (66,417,786,880 B / 44 decode ub) | 85/290 mean 3.02 |

- **Not transferring less**: 1.406 GiB vs 1.484 GiB is only 5.3% and is fully explained by kv-stream's larger
  resident set (1024 MiB / 98,560 tokens vs 935 MiB / 90,112 cells; spill 138,586 vs 147,034 cells).  At matched
  budget the volumes are equal.
- **Our staging does not hide the I/O**: debug-no-probe census at 240K shows 146,492 rows = 152.00 MiB/layer,
  1.484 GiB/step, fill rate **54.2 GB/s** under load => 29.4 ms copy/step; resident compute 27.6 ms; window step
  49.1 ms (full overlap would be ~29 ms).  Only ~7-8 ms of 29.4 ms is hidden (~27%), ~21 ms exposed; compute
  wait exposure is ~0 so it is not the consumer wait — the copy engine is not working during compute.
- **kv-stream is not computing faster**: at 160K frozen sidecar, delivery resident `--kv-window 0` 106.83 t/s
  (25.3 ms/step) vs kv-stream all-resident (`--kv-resident-mib 2800`, 0 streamed bytes) 83.90 t/s (31.9 ms/step)
  — its paged decode path is ~26% slower than stock (and changes greedy text).  Its streaming step 33.2 ms with
  27.9 ms of copy at 54 GB/s is essentially max(compute, copy): fully overlapped.
- **Not a second SDMA engine on this box**: only engine 0x1 is available; forcing kv-stream to
  `GGML_CUDA_COPY_ENGINE_SDMA=1` reads 90.24 t/s and identical bytes (its init warns HIP also uses 0x1).  Its
  advantage is the direct HSA async-copy submission + host-polled ready/consumed flags + copier/publisher threads
  (no HIP stream/event ordering), vs our stage's HIP `copy_stream()` + cross-stream events.  Raw `thp` H2D
  overlaps a burn kernel in isolation (copykindprobe 55.9 GB/s, wall 4.83 vs burn 4.76 ms; stagewait_probe 256 MiB
  H2D with compute-event wait wall 4.84 vs burn 4.71 ms), so the backing/raw DMA is not the defect.  Next:
  isolate other HIP `copy_stream()` users in-graph (host-expert staging in `ggml-cuda-moe-cache-hooks.cu` /
  `moe_cache_stage_table` also submits there) and/or prototype a direct HSA/ROCr fill for the stage.
- `LLAMA_KV_STAGE_SLOTS=4 LLAMA_KV_STAGE_AHEAD=1`: 160K 79.65 t/s, 240K 57.98 t/s — no deep gain.
- Scratch-only instrumentation (`LLAMA_KV_STREAM_STATS`) added to `~/llama-kvs/src/llama-kv-stream.cpp` to count
  streamed bytes; never in the delivery.  Raw JSONL/logs in `wip/kv-window-parity/results/`.

## 261221.028 (wip) -- kv-window-parity: configuration/protocol audit; runme `-ncmoe 48` and `--kv-window 9112`; stage probe distorts rate; freeze heat-map sidecar

Continued the `kv-window-parity` investigation after the 261221.027 CPU-load root cause.  Three result-changing
findings:

1. **The Q4_K_M `runme` was misconfigured for the discrete box**: it has `--kv-window 9112` (9,112 cells ~95 MiB,
   almost certainly a missing zero for 90,112 ~935 MiB) and `-ncmoe 48 -lme mirror` (48 > 40 trunk layers, so all
   18,662 MiB of Q4 experts are host-resident across 120 tensors, contradicting the file's own "NO -ncmoe" comment).
   Exact runme flags + `--kv-window 90112` at 240K read pp 1759.2 / tg **48.24**; replacing `-ncmoe 48 -lme mirror`
   with `-ncmoe 0` read pp 1772.5 / tg **55.13** (+14.3 % decode, same draft counts 136/81 and text length 563).
2. **The heat-map sidecar is a shared mutable input**: the maintainer's runme rewrite at 17:40 changed
   `Qwen3.6-35B-A3B-UD-Q4_K_M.moe-heatmap`; `MOE_EXPERT_HEATMAP=load` only prevents the current process writing,
   not another process.  On the current sidecar (sha256 `6a24b9ae...`) a fresh 96K arm reads tg 110.50 (clean
   default) vs 94.8 in the old phase-1 depth-grown run (~17 %).  Freeze a copy/read-only sidecar for every A/B.
3. **`GGML_CUDA_FA_STAGE_PROBE=1` is not rate-safe**: on the same fresh 96K arm, clean default = 110.50 t/s,
   debug+probe = 87.63 t/s; the probe also caused the step-9 pause/slowdown first misread as a graph/load-mode
   interaction.  Its 160K rate rows are mechanism-only.  Probe-free 160K graph-off read 73.06; probe-free 240K
   clean default 58.34, graphs-off 58.38, dio 58.92; `LLAMA_KV_STAGE_ALIAS=1` 100.41 vs clean 110.50;
   `-ncmoe 0` 90.96 vs clean 110.50 at 96K (all-GPU is slower, so host experts are not the copy-contention
   cause); `LLAMA_KV_STAGE=0` 115.22 at 96K (stage costs ~4 % at shallow spill through declined graph capture).
   No config flag tested closes the deep-spill residual; the window-vs-kv-stream 240K pair must be remeasured on
   a frozen sidecar with no probe.  No delivery patch changed.

**Records:** `wip/kv-window-parity/results/RESULTS.md` (configuration audit section + raw JSONL copied in),
`wip/kv-window-parity/README.md` (audit note); raw JSONL `results/q36-fresh-*.jsonl`, `results/q36-userrunme*.jsonl`.

## 261221.027 (wip) -- CPU-load root cause: input-embedding CPU split + OpenMP spin at `-ub 512`; host experts are on GPU

**Corrects `WORKLOG.md` 261221.026 (itself a wrong correction of 261221.024).**  The 12-core CPU load in
the Qwen3.6 server arms is real, but it is **not** host experts on CPU: `GGML_SCHED_DEBUG=2` shows every
host-expert `MUL_MAT_ID` on `ROCm0` (weights in `ROCm_HostMap`/pinned host pool).  The CPU graph is only
`token_embd.weight` (`CPU_Mapped`; `LLAMA_DEVICE_INPUT` defaults off): `GET_ROWS` x2 + `DUP` + `SET_ROWS`.
At `-ub 512` those 4 MiB tensors exceed `ggml_backend_cpu_graph_n_threads()`'s 16 MiB tiny-graph bound, so
the split runs on all 12 OpenMP threads; the next ubatch arrives inside OpenMP's 200 ms active wait, so the
workers spin continuously through prefill.  Continuous `/proc` sampling shows 12 server threads at ~1 core
each (~9-12 busy cores).  Controls (17k-token prompt): default `-t 12` 4667 t/s / ~9.3 busy cores;
`LLAMA_DEVICE_INPUT=1` 4705 t/s / **~0.95 busy cores**; `-t 1` 3438 t/s / 0.77 core.  The maintainer's
`Qwen3.6 .../runme` (`--ubatch-size 8192`) has the same mechanism but the longer ubatch interval sleeps the
workers between regions, which is why its CPU load is mild.  The 261221.026 measurement missed the OpenMP
workers because it sampled an end-point snapshot rather than sampling continuously.  Decode at verify widths
runs the tiny CPU split on 1 thread; the 240K Qwen3.6 decode gap vs kv-stream therefore remains a separate
GPU/transport problem.  Next A/B arms will pin `LLAMA_DEVICE_INPUT=1` (and/or use the runme's `-ub 8192`) to
remove the CPU artifact from both arms; the delivery heuristic/OpenMP interaction is reported to the
maintainer as a candidate fix (not silently changed here).

**Records:** `wip/kv-window-parity/results/RESULTS.md` (CPU caveat rewritten); `wip/kv-window-parity/README.md`.

## 261221.026 (wip) -- correction: the Qwen3.6 arms do not hammer the CPU; the 12-core load was the reference build

**Correction to `WORKLOG.md` 261221.024.**  The claim that the Qwen3.6 arms use 12 CPU threads for 22
`-ncmoe` layers was wrong.  A `GGML_SCHED_DEBUG=2` dump shows all host-expert `MUL_MAT_ID` nodes assigned
to `ROCm0` (weights in the pinned `ROCm_HostMap`/host-pool buffers); the only CPU split is the `GET_ROWS`
embedding lookup on `token_embd.weight` (`CPU_Mapped`, `LLAMA_DEVICE_INPUT` defaults off) plus tiny
DUP/SET_ROWS nodes.  Measured with `/proc/<pid>/task/*/stat`: 0.0 cores idle and **~0.99 cores average**
over a 115k-token prefill + decode on both the r585 window build and the PR kv-stream reference build.
The 12-14 core full load seen during the session was the scratch reference build's `JOBS=14` compile
(`~/bin/build-llama-rocm` in `~/llama-kvs`), not inference.  The ~10 % run-to-run spread on the Qwen3.6
host-expert shape remains, so interleaved rounds are still owed; no benchmark result changes.

**Records:** `wip/kv-window-parity/results/RESULTS.md` (caveat corrected); `wip/kv-window-parity/README.md`.

## 261221.025 -- FA head-256 WMMA non-causality on RDNA3/RDNA3_5 root-caused; fix campaign opened

**Finding.**  While taking up the FA fix from the PR #576 review, a fresh-context no-rollback probe on `fingon` (gfx1100, Qwen3.8-27B GSQ-RCO IQ3_S, head 256 GQA 6 f16 KV) showed the pre-existing `BEST_FATTN_KERNEL_MMA_F16` / `AMD_WMMA_256B_AVAILABLE` path makes an odd token `2k+1` leak into the previous even query row `2k` for every `n>=9` (e.g. n=10 tok3->row2, tok5->row4, tok9->row8; with only the last token changed, failures at n=10,12,14,16 and every even n=20..64, first differing row n-2).  `LLAMA_KQ_MASK_DERIVED=0` does not clear it; `GGML_CUDA_FA_WMMA_256=0` (tile kernel) reads 0 at every width 2..64.  Deterministic, not a race/near-tie.  It is not the #576/#589 rollback.

**Implication.**  `#589`'s same-width reference is sound; it was exposing this delivery bug.  Fixing it is a real head-256 WMMA preservation win over standing the path down on RDNA3/RDNA3_5.  Swapping only `get_i`/`get_j` in the RDNA3 mask-add branch is wrong (breaks row 0).  The pairing points at the KQ_C/V/half2-probability key-pair layout or the RDNA3 mask path; a safe fallback is to stand down WMMA for heads >128 on RDNA3/RDNA3_5 (keeps <=128 WMMA, loses head-256 prefill win), pending maintainer call.

**Recorded.**  `wip/fa-rdna3-head256-noncausal/README.md` (repro, controls, candidate look sites, ccache warning: use `CCACHE_DISABLE=1` for kernel A/B there); `wip/CAMPAIGNS.md` row.  Nothing in `patches/` changed; no release action.

## 261221.024 (wip) -- `kv-window-parity` phase 1: real deep-spill gap at matched budget, Qwen3.8 q4_0 stage-dead, PR AVX-512 build break

**Matched A/B on this R9700 32 GB box (gfx1201/ROCm 10.2).**  Built PR #598's six patches on r583 in scratch worktree
`~/llama-kvs` (no delivery tree touched) and ran fresh-server depth arms sequentially.  Qwen3.6-35B-A3B UD-Q4_K_M +
DFlash2 Q8_0, `-c 262144 -t 12 -ncmoe 22 -ctk/ctv q8_0`, DFlash n7, `MOE_EXPERT_HEATMAP=load`, `-b 2048 -ub 512`:
with ~equal resident KV (window 90,112 cells ≈933 MiB vs kv-stream `--kv-resident-mib 1024`), at 240K kv-stream reads
**97.3 t/s** (resident 98.3), while `--kv-window 90112` reads **62.0** with the stage and **61.7** with
`LLAMA_KV_STAGE=0`; resident/window text lengths and DFlash acceptance match exactly, kv-stream's text differs as its
kernel arithmetic does.  The PR's Qwen3.8 `--kv-window auto` comparison is memory-confounded (45,152 cells = 794 MiB
vs 1,600 MiB decode budget), and on its q4_0 arm our KV stage never enters (`begin 0`, `RING 0 slots 0 MiB`) because
the default delivery FA pair list has no `q4_0-q4_0` while the PR adds native q4_0 paged kernels and its kit pins
`GGML_CUDA_FA_STAGE_MAX_MB=1`.  Stage census on Qwen3.6 confirms it really runs at 163840 (`staged 109/110`, 54 GB/s
fill, 0.014 ms wait exposure, `bad 0`), so the 240K gap is not a wait-exposure failure; copy-engine/PCIe contention
with the host-expert/CPU path (HIP `copy_stream()` vs PR's separate ROCr SDMA engine) is the leading hypothesis.
The Qwen3.6 arms hammer the CPU (12 threads for 22 `-ncmoe` layers; load average 3-6 is the test itself), so the shape
has ~10 % run-to-run spread and repeats must be interleaved; the preliminary unpinned runs (before the heatmap pin,
which changed `.moe-heatmap`) are quarantined under `results/prelim-unpinned/`.  **PR defect found:** the six patches
do not compile on this Zen5/AVX-512 box (`ggml-cpu/ops.cpp` `ggml_v_expf(__m256)` vs `vec.h` AVX-512-only overload);
the scratch reference build uses a local CPU-path wrapper only.  Sent a follow-up comment on PR #598.  No delivery patch
changed; no gates owed.

**Records:** `wip/kv-window-parity/README.md`; `wip/kv-window-parity/results/RESULTS.md` (plus raw JSONL/logs and
`tools/depth_bench.py`); `wip/CAMPAIGNS.md`; PR #598 follow-up comment.  Record rebased onto r586 (PR #573 Windows
MoE heat-map persistence; no effect on these arms).

## 261221.023 (wip) -- rejected PR #598 as a delivery change; opened `wip/kv-window-parity/` to close the `--kv-window` gap

**Assessment of PR #598 (`wip/kv-stream`).**  The contributor resubmitted `--kv-stream` with a head-to-head against our
`--kv-window`, but the submitted record does not support promotion: the `auto` comparison is not memory-matched (Qwen3.8
`--kv-window auto` got 45,152 cells = 794.4 MiB resident and left 2,531 MiB free while kv-stream got 1,600 MiB resident
and left 1,789 MiB; Qwen3.6 auto 23,844 cells = 247.6 MiB / 3,441 MiB free vs 1,024 MiB / 1,632 MiB), the eval kit pins
non-default settings for every arm (`GGML_CUDA_FA_STAGE_MAX_MB=1`, `GGML_CUDA_MMB_CACHE=0`, `GGML_MOE_HOST_OFFLOAD=0`,
`MOE_HOST_TIER=tensor`, `MOE_EXPERT_CACHE_MIB=0`, `LLAMA_RS_REPLAY=1`, `LLAMA_SPEC_NGRAM_MOD_BAND_CLAMP=0`, HSA/queue
variables), speed was measured on r580 rather than the submitted r583/r585 tree, and kv-stream changes greedy text
because its paged kernels' arithmetic differs (the PR's contiguous-cache paged-kernel control reproduces kv-stream's
text), so its 188/192 and 190/192 agreement figures are not a purity/KLD result.  It is not precision reduction: both
Qwen3.8 arms used q4_0 K/V and both Qwen3.6 arms q8_0 K/V.  Its own `--kv-window 90112` Qwen3.6 arm leaves the
genuine signal: level at 16K, +3 % at 96K, +7 % at 160K, +50 % at 240K at near-equal spill.  Eligibility (head 256,
-fa on, uniform K/V, one sequence/unified, q8_0/q4_0 pairs, refuses `--kv-window`/`--kv-attendance-pool`) is narrower
than the window, and no multi-device or RDNA3/RDNA3.5 arms were run.  PR rejected as-is with a review comment naming
the required corrections.

**Campaign opened.**  [`wip/kv-window-parity/`](wip/kv-window-parity/README.md) uses PR #598 as an A/B reference to
close our weak spots quality-first (lossless, byte-identical window).  Ranked leads: our stage declines the 9..33
verify-width class the PR's ngram-mod arm runs; q4_0 kernel coverage plus `GGML_CUDA_FA_STAGE_MAX_MB=1` on the Qwen3.8
arm; `--fit`'s ~1-1.7 GiB free-VRAM shortfall; and deep-spill transport overlap (copy stream vs dedicated SDMA, ring
depth, graph-capture decline).  First actions: matched-memory A/B on r585, default vs PR env, stage census, `--fit`
accounting check, then isolate the 240K residual on the local Qwen3.8-27B and Qwen3.6-35B-A3B models.

**Records:** `wip/kv-window-parity/README.md`; `wip/CAMPAIGNS.md`; PR #598 review comment.

## 261221.022 -- PR #576 follow-up: gfx1100/gfx1151 failure root-caused to pre-existing FA head-256 WMMA non-causality on RDNA3/RDNA3.5

**What changed.**  Re-investigated the gfx1100/gfx1151 `test-recurrent-state-depth` failure on `fingon` with the PR's no-rollback probe (`LLAMA_TEST_RS_PROBE=1`).  On gfx1100, Qwen3.8-27B GSQ-RCO IQ3_S (head 256, GQA 6, f16 KV), changing only the last token of an `n`-token batch changes a shared row at `n=10,12,14,16,20,22,24` (first differing row always `n-2`, max diff ~0.20, repeat 0).  `-fa off` and `GGML_CUDA_FA_WMMA_256=0` give 0 at every width (2..24): the pre-existing `BEST_FATTN_KERNEL_MMA_F16` head-256 WMMA path (`AMD_WMMA_256B_AVAILABLE`) is non-causal on RDNA3/RDNA3_5, and the `#589` same-width reference correctly exposes it.  The failure is **not** a rollback bug in `#576`/`#589`.

**Response correction.**  Posted follow-ups on PR #576 (`#issuecomment-7928929937`) and PR #589 (`#issuecomment-7928929972`), with the probe commands and the two control arms, stating that we will handle the RDNA3/RDNA3.5 FA bug on our hardware.  Retracted the WIP-packaging rejection point (WIP submission is the intended contributor-credit flow), and took ownership of the `ENVIRONMENT.md` stale `-30 %` row / arch-list fix in the fold.

**Outstanding.**  Fix the FA head-256 WMMA non-causality on gfx1100/gfx1151 (kernel fix or a measured temporary stand-down), then re-run the `#589` test default + `all` on both boxes.  `archive/work/ngram-v2-replay-r579/RESOLUTION.md` updated; nothing in `patches/` changed.

## 261221.021 -- PR #576 revision re-reviewed on r586; still not accepted for release promotion (gfx1100/gfx1151 test failures)

**What was assessed.**  PR #576 revision (`@katalystnord`, head `ba9b8d13e`, branch `wip/ngram-v2-replay-r579`, stacked on test-only PR #589) on the current release `v20-6a72ead81-r586` plus remote validation on gfx1100 (`fingon`) and gfx1151 (`halo`).  `#589` + `0001`-`0004` apply cleanly with `git am --whitespace=error` on r586 and build `all` rc 0.

**What reproduced on gfx1201.**  Verify-only keep fix holds: Qwen3.8-27B GSQ-RCO IQ3_S, `-b 120 -ub 120`, `--spec-type ngram-v2 --spec-ngram-v2-n-match 256` (zero drafts), `LLAMA_NGRAM_V2_REPLAY=1` reads 380 chars `sha=0f3b2dea126b` == plain.  `test-recurrent-state-depth` default and `LLAMA_TEST_RS_EXACT_BAND=all` PASS (0 failures).  On r586 the edit-script prompt still differs with ngram-v2 replay off: plain 1222 chars `33d1d0b2535b` vs replay-off 1258 `3fd33ae70177` (591/343 drafts), replay-on matches plain; ngram-mod replay 1265 `8053e8e34c5a`.

**Why not accepted for promotion.**  (1) On gfx1100 (`fingon`, 27B GSQ-RCO IQ3_S) and gfx1151 (`halo`, 27B UD-Q4_K_XL), the `#589` test on their r584 carrier trees plus `#589` + `0001`-`0004` fails: gfx1100 default FAIL 40 and `EXACT_BAND=all` FAIL 40 (n_rs_seq 8..15, max diff 0.244505); gfx1151 default FAIL (also n_rs_seq 1..7) and `all` FAIL 40 (n_rs_seq 8..15, max diff 0.223519).  Residual 40 are rollbacks whose parity matches `n_rs_seq`.  This lands on the "still fails" side of the `#589` README's own `all` diagnostic, and `{8,32}` misses lower switch points on gfx1151.  (2) README claims are r578-era and untraced on r579/r586; ngram-v2 replay-off edit difference is still unexplained.  (3) `ENVIRONMENT.md` §3 keeps the retracted -30 % opt-in justification while the README retracts it, and its replay-arch list omits NEMOCHONK.  (4) Still WIP-only: no block fold, CONTRIBUTORS rows, patches/README, INVARIANTS, WORKLOG or release.json changes; multi-device/KDA/prefill-logit/MTP arms unrun.

**Response and records.**  Replied on PR #576 ([`#issuecomment-7928424238`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/576#issuecomment-7928424238)) and on PR #589 ([`#issuecomment-7928425789`](https://github.com/stew675/llama-cpp-rdna-boosts/pull/589#issuecomment-7928425789)); PR left open.  `archive/work/ngram-v2-replay-r579/RESOLUTION.md`; `WORKLOG.md` 261221.021.  Nothing in `patches/` changed; no block, gate, knob or release moved.

## 261221.020 (r586) -- release actions: tag/push, fork refresh, container publish verified, PR #573 split reply

**What was published.**  Delivery `main` release commit `da41c82816c0673f95bb89e970c13e341b84633e` with annotated tag `v20-6a72ead81-r586` (tag object `ca9f30d3aa62aa6d77bc9a9250d2fc49a41c3207`); `main` and the tag pushed to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  `release.json` records `v20-6a72ead81-r586`, base `6a72ead81`, derived tip `1a7ef939d`, tree `31de09c32e4d041e8395a8c5c64d2e4c9a50531d`, 20 official + 1 temporary = 21 default, 0 optional.

**Verification on the shipped tree.**  `validate-set.sh` PASS (strict 21/21, tree match, 0 optional, rung 0 unexplained, closure 3 within ratchet 32, syntax 63, hub churn 0, credit 62 handles/183 rows/0 debt, portability/macro/header/hygiene OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module --force` covers the 11 image arches; coherence Qwen3.5-4B Q8_0 1 GPU `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (build `1a7ef939d`); `gate-host-pool.sh` **61/61** (incl. KLD `pinlate`); `gate-moe-residency-repro.sh` PASS (8/8 `86b796d314e3`, controls agree); Linux POSIX heat-map write/load roundtrip saved and loaded 72 entries with identical `47 chars sha=49bf8044ec4b`; `check-windows-portability.sh` and `check-windows-paths.sh` clean; GPU journal clean.  The `_WIN32` runtime/build arms remain the contributor's (Windows 11 + R9700).

**Personal fork refreshed and pushed.**  `fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `6a72ead81`, tree match `31de09c32e4d...`, applied tip `1a7ef939d` == `release.json.tip`, whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS `0.000000 / 100.000 %` (build `1a7ef939d`), GPU journal clean; force-with-lease pushed `1a7ef939d8b6be35a21e8e90e00e58239c12c3ed` to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `1a7ef939d8b6be35a21e8e90e00e58239c12c3ed`.

**Containers.**  Worker watcher triggered for `v20-6a72ead81-r586` (`FORCE_TAG=v20-6a72ead81-r586 ~/bin/rdna-container-watch.sh` on `radiance`; log `~/.cache/rdna-containers/build-v20-6a72ead81-r586.log`, started 15:34:04 -06:00, pushed 15:39:36 -06:00).  Local `scripts/build-containers.sh --verify-only` exited 0: all 6 tags resolve at `sha256:e1ff12f516a2` (`full-rocm-10.2`, `full-rocm-10.2-6a72ead81`, `full-rocm-10.2-v20-6a72ead81-r586`, `rocm-10.2`, `rocm-10.2-v20-6a72ead81-r586`, `latest`) and the module covers `gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201`.

**PR #573 split reply.**  Replied on PR #573 (`https://github.com/stew675/llama-cpp-rdna-boosts/pull/573#issuecomment-7927497115`) recording that patch 0002 was promoted and credited, that the Windows `MOE_EXPERT_SEED=lazy` default was not taken (`eager` remains the default on every platform), and asking for patch 0001 to be resubmitted separately with the Linux validation, planner tests, shadow-state shortfall fix, optimality-claim correction and census fix.

**Records:** `WORKLOG.md` 261221.019/.020; `release.json` v20-6a72ead81-r586; `patches/` block `0012`; `patches/README.md` 261221.019; `INVARIANTS.md` r586; `CONTRIBUTORS.md`; `DIAGNOSTIC.md` §1.2; `ENVIRONMENT.md` §1.2; `archive/work/win32-moe-heatmap-persistence-r586/`.

## 261221.019 (r586 prep) -- PR #573 patch 0002 only: Windows MoE heat-map persistence folded into block 0012 (no Windows seed-default change)

**What changed.** PR #573 bundled two independent patches.  Only patch 0002's heat-map persistence was promoted; patch 0001 (L1 marginal-mass layer sizing and decode/MTP routing dedup) remains unmerged for separate resubmission because it changes the default Linux path and its review found unincluded planner tests, a re-arm shadow-state shortfall issue and overbroad optimality/contract claims.  In block `0012` (`ggml/src/ggml-cuda/moe-expert-cache.cu`), the `mht1` records, `heat_map_save_locked`, `heat_map_load_locked` and `heat_map_open_locked` are no longer fenced out on `_WIN32`.  New `heat_file_readonly` / `heat_file_write_atomic` helpers keep the POSIX staged `tmp` + `fsync` + `rename` behaviour and add the Win32 contract (`GetFileAttributesA` read-only freeze; `CreateFileA` -> `WriteFile` -> `FlushFileBuffers` -> `MoveFileExA(MOVEFILE_REPLACE_EXISTING + MOVEFILE_WRITE_THROUGH)`).  `heat_map_open_locked` handles Windows path separators and adds `MOE_EXPERT_HEATMAP_WIN32` (default `1`) plus the explicit `MOE_EXPERT_HEATMAP_DIR` path; Windows has no cache-directory fallback when the model directory is unwritable, and the docs now say so.

**Not taken (maintainer decision).**  The PR's `parse_env` hunk flipping the Windows default of `MOE_EXPERT_SEED` from `eager` to `lazy` was omitted.  `MOE_EXPERT_SEED` remains `eager` by default on every platform; opting into the heat map includes its eager startup seeding, and a user who does not want that can disable the heat map or set `MOE_EXPERT_SEED=lazy`/`auto` explicitly.  The helper comment also no longer claims full POSIX contract parity for the missing Windows cache-directory fallback.

**Block placement.**  Folded into block `0012`, the last toucher of the heat-map save/load/open line contexts (the patch applies cleanly there and not at block `0008`'s rung); no block added or renumbered.  `validate-set.sh` PASS (strict 21/21, tree `31de09c32e4d041e8395a8c5c64d2e4c9a50531d`, rung 0 unexplained/new, closure 3 within ratchet 32, block syntax 63, hub churn 0, credit OK).

**Verification (Linux gfx1201/ROCm 10.2, tree `31de09c32e4d...`).**  Whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module --force` covers all 11 image arches; coherence Qwen3.5-4B Q8_0 1 GPU `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` **61/61** (incl. the KLD `pinlate` arm); `gate-moe-residency-repro.sh` PASS (8/8 `86b796d314e3`, controls agree); Linux POSIX heat-map roundtrip on a temp symlinked Qwen3.6-35B-A3B Q4_K_M `-ncmoe 24`: write saved 72 entries, read-only `load` loaded 72 entries, both text `47 chars sha=49bf8044ec4b`; `check-windows-portability.sh` and `check-windows-paths.sh` clean; GPU journal clean.  The `_WIN32`-only runtime/build arms remain the contributor's (Windows 11 + R9700); there is no Windows runner here.

**Records:** `WORKLOG.md` 261221.019/.020; blocks `0012`; `release.json` v20-6a72ead81-r586 (tip `1a7ef939d`, tree `31de09c32e4d041e8395a8c5c64d2e4c9a50531d`); `patches/README.md` 261221.019; `INVARIANTS.md` r586; `CONTRIBUTORS.md` PR #573 row; `DIAGNOSTIC.md` §1.2; `ENVIRONMENT.md` §1.2; `archive/work/win32-moe-heatmap-persistence-r586/`.

## 261221.017 (r585 prep) -- PR #572 Windows validation follow-ups: Win32 reader fixes and a warning-free patch series

**What prompted it.** PR #572 was already integrated in r581, and the contributor's r583 Windows 11 + 1x/2x R9700 validation passed every functional arm (0 fallbacks/0 errors, bit-exact 128-token greedy output `SHA-256 6374904e7d90`, KLD 0.000000 / same-top-p 100.000 %). Their report also listed five defects in the shipped unified `llama_lazy_reader` (`src/llama-lazy-reader.cpp`, blocks `0000`/`0012`) and asked for the follow-up fixes.

**The five fixes (block `0012`, plus the CMake guard line in `0000`).**
- `tests/CMakeLists.txt` (`0000`): move `llama_build_and_test(test-lazy-reader.cpp)` under the existing `if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)` guard, matching the other internal-symbol unit tests (`llama_lazy_reader` is not `LLAMA_API`, so the Windows shared build failed to link).
- `VirtualLock` arena pin: raise the process working-set minimum via `GetProcessWorkingSetSize`/`SetProcessWorkingSetSize` (the `src/llama-mmap.cpp` retry pattern) before `VirtualLock`; without it every bounded Windows run logged `could not pin ... continuing pageable`, even for 0.17 MiB arenas.
- Overlapped I/O race: `win_read_at()` now creates a dedicated manual-reset event per call and assigns it to `OVERLAPPED::hEvent` (closed before return). Shared `FILE_FLAG_OVERLAPPED` handles with `hEvent == NULL` let concurrent `ReadFile`/`GetOverlappedResult` calls wake on another gather thread's completion when the gather fan-out exceeds `win_handles.size()` (`LLAMA_LAZY_IO_THREADS` below the PLE thread ceiling or `LLAMA_PLE_THREADS > 16`).
- Near-EOF short read: break the direct read loop on a short read (`got < chunk` on Win32) and on a short read once `need` bytes are available on POSIX (`get >= need || r < req`). Win32 had only stopped on `got == 0` and the POSIX path on `r == 0`, so a sector-rounded read crossing EOF issued a follow-up read at an unaligned offset: `ERROR_INVALID_PARAMETER`/`EINVAL` and a silent permanent buffered fallback. The POSIX half was confirmed on this box: the pre-fix `test-lazy-reader` logged `pread failed at offset 1699830` and fell back at row 9999; the test now asserts `fallbacks() == 0` and `unbuffered()` after the near-EOF row.
- Minor Win32 parity: `win_open()` sets `FILE_FLAG_RANDOM_ACCESS` on both direct and buffered handles, and an owned `cfg.fd` is recorded in `fd_buf` and closed by `close_fds()` with `_close()` on Windows (`win_owns_handles` stays false for the borrowed `_get_osfhandle` handle).

**Patch-series hygiene (`git am` warning-free).** Seven `new blank line at EOF` warnings came from trailing blank lines in intermediate rung stubs/files that later blocks rewrite away (`common-rdna-dev.cuh`, `fattn-rdna.cuh`, `gated_delta_net_chunked_bf16.cu`, `ggml-cuda-instrument.cuh`, `fattn-tile-gqa6-fold.cuh`, `src/llama-kv-region.cpp`). The intermediate rung trees now omit those trailing blanks (`blocks 0000`, `0001`, `0003`, `0012` ranges) while the tip tree stays byte-identical `dcb0a85849f99618bbb7260b30459cad55c05a2f`; a fresh `git am` of all 21 patches reads 0 warnings. No block added or renumbered; `check-rung-file-sets` is 0 unexplained / 0 new.

**Verification (Linux gfx1201/ROCm 10.2, tree `dcb0a85849f9`).** `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained/new, closure 3 within ratchet 32, block syntax 63, credit 62 handles/181 rows/0 debt, hub churn 0, portability/macro/header/hygiene OK); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 optional); `build-containers.sh --check-module --force` covers all 11 image arches; coherence Qwen3.5-4B Q8_0 1 GPU `111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 % (base gfx1201 ROCm 10.2); `test-lazy-reader` PASS with the new no-fallback assertion; GPU fault journal clean. Remote carrier trees (same 3-file delta on r584 tree `c66b4121`) built `all` rc 0 and passed `test-lazy-reader` on gfx1100 (`fingon`) and gfx1151 (`halo`). The `_WIN32` branch of `src/llama-lazy-reader.cpp` parses under the Windows-target syntax check (`-D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only`, rc 0, 0 diagnostics); the contributor's Windows 11 + R9700 re-test remains theirs.

**Records:** `WORKLOG.md` 261221.017/.018; `release.json` v20-6a72ead81-r585 (tip `287fb4495`, tree `dcb0a85849f99618bbb7260b30459cad55c05a2f`); blocks `0000` + `0012`; `patches/README.md` 261221.017; `INVARIANTS.md` r585; `CONTRIBUTORS.md` PR #572 follow-up row.

## 261221.016 (r584) -- release actions: tag/push, fork refresh, container publish verified, issue #592 answered and closed

**What was published.**  Delivery `main` release commit `bfb80ba5` with annotated tag `v20-6a72ead81-r584` (tag object `2e8ee33d81d8f78a7170f5a1419ea659ff38d938`); `main` and the tag pushed to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  `release.json` records release `v20-6a72ead81-r584`, base `6a72ead81`, derived tip `e02fdd77c`, tree `c66b4121efffc0724ba2bbae68e40d321e570e42`, 20 official + 1 temporary = 21 default, 0 optional.

**Verification on the shipped tree.**  `fork-refresh.sh --build --gates --yes`: strict 21/21 apply at base `6a72ead81`, tree match, applied tip `e02fdd77c` == `release.json.tip`, whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS `0.000000 / 100.000 %` (build `e02fdd77c`), GPU journal clean.  `validate-set.sh` PASS (strict 21/21, tree match, 0 optional, rung 0 unexplained after the two ownership rows, closure within ratchet, syntax 63, hub churn 0, credit OK, portability/macro/header/hygiene OK).  Remote cross-arch carrier trees `c66b4121` built `all` rc 0 on gfx1100 (`fingon`) and gfx1151 (`halo`), with width probe PASS (fingon Qwen3.8-27B Q4_K_M P=256, halo Qwen3.5-9B Q6_K P=256, flat+boundary), `MUL_MAT` 484/484 on both, and greedy text `96 chars sha=6541eadb9041` on Qwen3.5-4B-Q8_0 on both.

**Personal fork refreshed.**  `fork-refresh.sh --push --yes`: applied tip `e02fdd77c8f4b5a36d8b80546510b22eb8213936`, force-with-lease pushed to `git@github.com:stew675/llama.cpp.git`, `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `e02fdd77c8f4b5a36d8b80546510b22eb8213936`.  The working fork branch `fix-592` remains at `b6f74208e` (tree `c66b4121...`).

**Containers.**  `radiance` worker watcher triggered for `v20-6a72ead81-r584`; build log `~/.cache/rdna-containers/build-v20-6a72ead81-r584.log`, `last-built` updated to `v20-6a72ead81-r584`.  Local `scripts/build-containers.sh --verify-only` exited 0: all 6 tags resolve at `sha256:3cec77206263` (`full-rocm-10.2`, `full-rocm-10.2-6a72ead81`, `full-rocm-10.2-v20-6a72ead81-r584`, `rocm-10.2`, `rocm-10.2-v20-6a72ead81-r584`, `latest`) and the module covers `gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201`.

**Reporter reply and closure.**  Replied to issue #592 (`https://github.com/stew675/llama-cpp-rdna-boosts/issues/592#issuecomment-7924590579`) without em dashes, naming the three fixes, measurements, and the refreshed fork and container images; closed issue #592.  Campaign record moved from `wip/issue-592/` to `archive/work/issue-592/`.

**Records:** `WORKLOG.md` 261221.015/.016; `release.json` v20-6a72ead81-r584; `patches/` blocks `0003`/`0007`/`0012`; `INVARIANTS.md` r584; `patches/README.md` 261221.015; `CONTRIBUTORS.md`; `benchmarks/2026-12-21-issue-592-glimmer-dflash2.md`; `archive/work/issue-592/`.

## 261221.015 (r584 prep) -- issue #592: Glimmer 1.5 30B + DFlash2 residual W=16 gap attributed and fixed (pair fusion bypassed the restored few-row arm)

**Third cause found.**  The two handover fixes (`9926eae4f` iSWA derived-mask reuse, `853dcf006` restored RDNA few-row WMMA for W=9..16) left a residual pp16 gap (342 vs base 368 t/s).  Profiling `llama-bench -p 16 -r 2` with rocprof showed the 19968-row and 256/1024-row Q4_K matmuls (ffn gate/up and K/V) still on `mul_mat_q`; `ggml_cuda_mul_mat_q_pair_try_fuse()` merged consecutive dense `MUL_MAT`s sharing src1 and called `ggml_cuda_mul_mat_q` twice, bypassing `ggml_cuda_should_use_mmq_few()`.  A fix commit (`b6f74208e`) makes the dense pair matcher decline when either node is few-row-claimed; paired with the handover fixes, target pp16 recovered to 360.7-363.2 t/s (base 368.0-368.4, r583 342.8-343.1), pp16@d4096 334.2-337.8 (base 342.8-346.6), and reporter quick decode 67.8-68.2 t/s vs base 68.7 (from 41-52 t/s).  `GGML_CUDA_FA_KV_NATIVE=0` moved the draft timer but total eval stayed within noise (1831 vs 1839 ms), so the native q8_0 default was kept.

**Verification (gfx1201/ROCm 10.2).**  Width purity W=1..8 PASS worst maxdiff 0 on Glimmer Q4_K_XL P=256 and Qwen3.8-27B Q4_K_M P=512 (flat+boundary); `test-backend-ops test -o MUL_MAT -p 'type_a=(q4_K|q5_K|q6_K|iq4_nl)'` 484/484; same-seed greedy text identical to base on Glimmer target plain and `draft-dflash2 n_max 15` (235 chars sha256 `14b7cfe8060b...`) and Qwen3.8-27B Q4_K_M (`59ae16a5382d...`); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0/bf16 3-device tensor); canonical `validate-set.sh` PASS on the re-cut tree (`c66b4121efffc0724ba2bbae68e40d321e570e42`, strict 21/21, closure within ratchet, syntax 63, hub churn 0, credit OK).  Remote cross-arch: gfx1100 (`fingon`) and gfx1151 (`halo`) carrier trees set to `c66b4121...`, both built `all` rc 0; `test-logits-width-probe` PASS worst maxdiff 0 (fingon Qwen3.8-27B Q4_K_M P=256, halo Qwen3.5-9B Q6_K P=256, flat+boundary); `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl 484/484 on both; greedy text `96 chars sha=6541eadb9041` on Qwen3.5-4B-Q8_0 both boxes.

**Re-cut and records.**  Re-derived line ownership with `scripts/recut-chain.py` (`src/llama-graph.{cpp,h}` -> `0012`, `mmq-few.cu`/`quantize.{cu,cuh}` -> `0007`, `mmq.cu` -> `0003`); two r583->r584 ownership decision rows added to `FILE-SET-RETIREMENTS.tsv`; `patches/` + `rdna-boosts-all.patch` regenerated; `release.json` records `v20-6a72ead81-r584` tip `e02fdd77c` tree `c66b4121...`.  Docs updated: `DIAGNOSTIC.md` §34/§37, `ENVIRONMENT.md` §34/§37, `patches/README.md` 261221.015, `INVARIANTS.md` r584, `CONTRIBUTORS.md` @ozrix84 report row, `benchmarks/2026-12-21-issue-592-glimmer-dflash2.md`.

**Records:** `WORKLOG.md` 261221.015; `patches/` blocks `0003`/`0007`/`0012`; `release.json` v20-6a72ead81-r584; `patches/FILE-SET-RETIREMENTS.tsv`; `benchmarks/2026-12-21-issue-592-glimmer-dflash2.md`.

## 261221.014 (wip) -- opened `archive/work/issue-592/`: Glimmer 1.5 30B + DFlash2 verify/draft slowdown (issue #592)

**What was found.** On gfx1201/ROCm 10.2 with the reporter's exact files (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`), r583 reproduced the slowdown against upstream `6a72ead81` (and `~/lemonade/llama-cli`).  Two delivery causes were isolated: (1) `llm_graph_input_kq_derived::can_reuse()` rejected iSWA wrappers (`llama_kv_cache_iswa_context` / hybrid-iSWA / DSA-iSWA), so every verify/draft step rebuilt the graph (`graphs reused = 1` vs ~150); (2) r531 deleted upstream's RDNA few-row WMMA path, and at W=n_max+1=16 the Q4_K dense matmuls (including the 202048-row shared output) read 145.3 us/run against base's 97.8 us (1.49x slower) at `m=4096,k=14336`.  Both are fixed in the working fork branch `~/llama.cpp` `fix-592` (`9926eae4f`, `853dcf006`): iSWA subcache resolution for derived-mask reuse, and upstream few-row WMMA restored **only for the 9..16-column class** (W=1..8 stays on MMVQ to preserve the purity band).  Op-level Q4_K n=16 now reads 83.95 us; decode went from ~41-52 t/s to ~62.3 t/s against base's ~68.5 t/s, leaving a residual ~9% decode / ~17% verify gap not yet attributed (target-only pp16 342 vs 368 t/s; tested toggles did not recover it).  Nothing added to `patches/` yet; handover state, diff patch, logs and scripts are in `archive/work/issue-592/`.  Docs §34 (`DIAGNOSTIC.md`/`ENVIRONMENT.md`) still describe the r531 removal and must be updated when promoted; recut owners are block `0012` (`src/llama-graph.{cpp,h}`) and block `0007` (`mmq-few.cu`, `quantize.{cu,cuh}`).

**Records:** `archive/work/issue-592/README.md` (+ `fix-592-worktree-2commits.patch`, `logs/`, `scripts/`); `wip/CAMPAIGNS.md`; `~/llama.cpp` branch `fix-592` @ `853dcf006`.

## 261221.013 (r583) -- release actions: tag/push, fork refresh, prefill-logit A/B, container publish

**What was published.**  Delivery `main` release commit `3a1ada760adf3eedb0ca585ff5ac13973065844f` with annotated tag `v20-6a72ead81-r583` (tag object `1742c44ad5f60310a06181181951cefbc9ac5f67`); `main` and the tag pushed to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  `release.json` records release `v20-6a72ead81-r583`, base `6a72ead81`, derived tip `a6cfdf590`, tree `e8b1862381ebce8365e5ed7c783f55545df4c259`, 20 official + 1 temporary = 21 default, 0 optional.

**Verification on the shipped tree.**  `fork-refresh.sh --build --gates --yes`: strict 21/21 apply at base `6a72ead81`, tree match, applied tip `a6cfdf590` == `release.json.tip`, whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS `0.000000 / 100.000 %`.  Targeted family-switch prefill-logit gate on the changed GQA-16 prefill path (`gate-prefill-logits.sh --record --ab "GGML_HIP_FA_GQA16_WMMA=0" --family-switch --model Muse-Glimmer-1.5-30B-Q8_0 --kv q8_0 --ctx 512 --chunks 4 --pin ROCBLAS_USE_HIPBLASLT=0`): mean KLD **0.000719 / same-top-p 99.118 %** against its `=0` arm (same-kernel `-ub 256` control 0.000752 / 98.627 %), base PPL 5.9488, GPU journal clean.  `validate-set.sh` PASS (strict 21/21, tree match, 0 optional, rung 0 unexplained, closure 2/32, block syntax 74, hub churn 0, credit OK, portability/macro/header/hygiene OK).  Prefill-logit base files recorded under `~/.cache/rdna-boosts/gates/`.

**Personal fork refreshed.**  `fork-refresh.sh --push --yes`: applied tip `a6cfdf590d75da022e3bc5ab964acfad15093f67`, force-with-lease pushed to `git@github.com:stew675/llama.cpp.git`, `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `a6cfdf590d75da022e3bc5ab964acfad15093f67`.

**Containers.**  `radiance` worker watcher triggered for `v20-6a72ead81-r583` (`FORCE_TAG=v20-6a72ead81-r583 ~/bin/rdna-container-watch.sh`, log `~/.cache/rdna-containers/build-v20-6a72ead81-r583.log`); verification follows in the release reply record if the worker had not finished when this entry was written.

**Reporter reply and issue closure.**  Replied to issue #595 and issue #596 without em dashes, explaining the fixes and shipping status, and closed both.

**Records:** `WORKLOG.md` 261221.012/.013; `release.json` v20-6a72ead81-r583; `patches/` blocks `0004`/`0007`/`0012`/`0014`/`0016`; `INVARIANTS.md` r583; `CONTRIBUTORS.md`; `benchmarks/2026-12-21-issues-595-596-gqa16-iq3s.md`.

## 261221.012 (r583) -- issues #595 + #596: RDNA4 head-128 GQA-16 prefill WMMA (fixed from submitted decode/verify dispatch) and RDNA4 IQ3_S MMVQ LDS grid + dequantize-once

**What changed.**  Issue #595 (contributor @PavelStoyan0v, standalone patch `4d5eee027`): head-128 GQA-16 RDNA4 WMMA with `ncols2 = 16` for `f16-f16`, `q8_0-q8_0`, `q4_0-q4_0`, `q8_0-q4_0`.  **Fixed from the submission:** the submitted `ggml_cuda_get_best_fattn_kernel` branch selected it for decode/verify when `K->ne[1] >= 2048 || Q->ne[1] > 8`; on gfx1201 that arm measured slower than the existing tile/band path (`test-backend-ops perf` q8_0 kv=2048/8192/32768 nb=1: 33.0/71.4/100.2 us against 11.3/26.3/80.6 us) and its width-dependent `ncols1` (1/2/4) + query-width-dependent stream-k tile count broke `GREEDY-PURITY.md` §36 width purity.  The shipped path is **prefill-only (`Q > 8`)**; decode/verify is untouched.  `GGML_HIP_FA_GQA16_WMMA` is `auto` (default = the measured `q8_0-q8_0` prefill row, Muse Glimmer pp512/pp2048 ~+0.3-0.4 %, kernel +0.3-0.9 %; f16/q4_0 prefill measured ~0.5-1 % slower and are not default), `1` forces f16/q4_0/mixed, `0` disables.  `generate_cu_files.py` now emits 128/128 `ncols2=16` for the four dispatch pairs (all three `ncols1`), the 12 instance files carry the cases, and `fattn.cu` carries the policy helpers, `ncols2_max` arm, `case 16:` and prefill gate.  Issue #596 (contributor @PavelStoyan0v, standalone patch `279dbfe48`): RDNA4 `mmvq-ksplit-body.inc` stages `iq3s_grid[512]` into 2 KiB LDS once per workgroup and hoists `block_iq3_s` decode (`qs`, `qh`, `signs`, `scales`, `d`, grid lookups) out of the `ncols_dst` loop for primary and fused gate matrices.  Arithmetic is unchanged.

**Block placement (no new/renumbered block).**  Manual replay of the existing block chain, preserving all other block trees: `0004` = `tests/test-backend-ops/attention.cpp` + the 12 template instance cases; `0007` = `tests/test-backend-ops/fusion.cpp` new IQ3_S decode/verify/fused-gate cases; `0012` = `mmvq-ksplit-body.inc` IQ3_S fast path (current last-toucher; file created by `0007`); `0014` = `generate_cu_files.py` generator update (last-toucher); `0016` = `fattn.cu` dispatch/helpers (last-toucher of every hunk context).  `release.json` records `v20-6a72ead81-r583`, derived tip `a6cfdf590`, tree `e8b1862381ebce8365e5ed7c783f55545df4c259`; `patches/` regenerated (21 default, 0 optional).

**Verification (gfx1201/ROCm 10.2, 3x R9700).**  `test-backend-ops -o FLASH_ATTN_EXT -p 'hsk=128,hsv=128,nh=2,nr23=[16,1]'` 24/24 default and 24/24 with `GGML_HIP_FA_GQA16_WMMA=1` (f16/q8_0/q4_0, nb 1/3/8/32, kv 512/2048); `MUL_MAT` IQ3_S 61/61, `MUL_MAT_ID` IQ3_S 27/27, `MUL_MAT_FUSION` IQ3_S 13/13; IQ3_S greedy text identical base vs patched (`163 chars sha=e3cacbbc5036` on Qwen3.8-27B UD-IQ3_S); llama-bench Qwen3.8-27B UD-IQ3_S pp1 31.00 -> 34.69 t/s (+12 %), pp8 155.07 -> 223.43 (+44 %), pp2048 flat, tg128 38.20 -> 38.47 (+0.7 %).  `validate-set.sh` PASS (strict 21/21, tree match, 0 optional, rung 0 unexplained, closure within ratchet, hub churn 0, credit OK, portability/macro/header/hygiene OK).  Canonical prefill-logit gate remains on the unchanged default path; the GQA-16 prefill path is a family switch and was measured separately on Muse Glimmer q8_0/f16/q4_0 (record `benchmarks/2026-12-21-issues-595-596-gqa16-iq3s.md`).

**Docs/credit.**  `DIAGNOSTIC.md` §8 and `ENVIRONMENT.md` §8 rows for `GGML_HIP_FA_GQA16_WMMA`; `patches/README.md` 261221.012 amendment; `INVARIANTS.md` r583; `CONTRIBUTORS.md` register rows for @PavelStoyan0v on issues #595 and #596; `benchmarks/2026-12-21-issues-595-596-gqa16-iq3s.md`.

**Records:** `WORKLOG.md` 261221.012; `patches/` (blocks `0004`/`0007`/`0012`/`0014`/`0016` and regenerated set); `release.json` v20-6a72ead81-r583; `INVARIANTS.md` r583; `patches/README.md` 261221.012; `DIAGNOSTIC.md` §8; `ENVIRONMENT.md` §8; `CONTRIBUTORS.md`; `benchmarks/2026-12-21-issues-595-596-gqa16-iq3s.md`.

## 261221.011 (r582) -- issue #591: Windows windowed load falls back instead of aborting on the Linux-only `LLAMA_LOAD_ANON_MLOCK` arm

**What changed.**  Block `0000` (`src/llama-model-loader.cpp`): `llama_load_anon_supported()` (`__linux__`) is decided once at the top of `load_all_data()`, before the async upload ring is declined; a requested/explicit arm off Linux logs one WARN and leaves the ring available, and a `llama_load_anon_alloc()` `nullptr` in the staged branch logs one WARN and falls through to the normal `read_buf` staging buffer instead of throwing `failed to allocate a N-byte anon staging buffer`.  Block `0014` (`common/common.cpp`): the windowed-run implication of `LLAMA_LOAD_ANON_MLOCK=1` is guarded by `#if defined(__linux__)`, so Windows/macOS keep the normal staging path; explicit `0`/`1` still wins, and explicit `1` off Linux reaches the loader fallback.  No block added or renumbered (maintainer policy: amend existing layers); the fix was folded into blocks `0000` and `0014` by replaying the existing block chain and applying the two file diffs at their owning rungs, preserving all other block trees.  Tip tree `9a48ab081d3190fce5a9f6051a01c158b4b87565` equals the working fix tree; `release.json` now records `v20-6a72ead81-r582`, derived tip `17080802e`.

**Docs/record corrections.**  `ENVIRONMENT.md` §17.0 and `DIAGNOSTIC.md` §17.0 now state the Linux-only scope and the fallback.  `patches/README.md` gained the 261221.011 amendment and corrected the r421 attribution drift (loader arm is block `0000`, windowed implication is block `0014`, not block `0012`).  `CONTRIBUTORS.md` registers @noctrex (issue #591: failure chain, diagnosis and fallback suggestion).

**Reproduction/verification (Linux gfx1201/ROCm 10.2).**  Two temporary failure builds on the shipped tree reproduced both new branches on Qwen3.5-4B Q8_0 `--load-mode none --kv-window 128` with `LLAMA_LOAD_ANON_MLOCK=1` (forced-unsupported: WARN `LLAMA_LOAD_ANON_MLOCK is Linux-only; using the normal staging path`, rc 0; forced-null allocator: WARN `failed to allocate a 675430400-byte anon staging buffer; using the normal staging path`, rc 0); the source was restored and the canonical tree rebuilt, and `llama-cli --version` reports build `17080802e`.  Default mapped, windowed non-mapped, and `LLAMA_LOAD_ANON_MLOCK=0` windowed arms all read `100 chars sha=1c5d32ac537d`.  `scripts/validate-set.sh` PASS (strict 21/21, tree match, 0 optional, rung 0 unexplained, closure 2/32, block syntax 74, hub churn 0, credit OK, portability/macro/header/hygiene OK); `check-windows-portability.sh --self-test` PASS; `llama-model-loader.cpp` parses under the Windows target flags (`-D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only`, rc 0).  `fork-refresh.sh --build --gates --yes` built canonical tip `17080802e`, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit PASS `0.000000 / 100.000 %`.  `gate-kv-residency.sh --window-only` window arms all PASS (wref/wres/wspill all `be904e86f248`); its provider selftest0 quota hazard arm is a pre-existing FAIL on this gfx1201 driver (unrelated to the loader change).  No Windows runner here: the reporter's Windows 11 + gfx1100 arm remains theirs.

**Records:** `WORKLOG.md` 261221.011; `patches/` (blocks `0000` + `0014` and the regenerated set); `release.json` v20-6a72ead81-r582; `INVARIANTS.md` r582; `patches/README.md` 261221.011; `ENVIRONMENT.md` §17.0; `DIAGNOSTIC.md` §17.0; `CONTRIBUTORS.md`.

## 261221.010 (PR #572 reply) -- r581 unified load/lazy manager reported to the contributor; Windows validation handed back for their PR follow-up

Replied to PR #572 (`https://github.com/stew675/llama-cpp-rdna-boosts/pull/572#issuecomment-7919772503`) recording that the unified redesign shipped in `v20-6a72ead81-r581` with the PR's Win32 DirectIO engine and unused-mapping release kept and credited (`@zhq445078388` / `yikuaier <445078388@qq.com>`), the old private reader / `LLAMA_LAZY_DIRECT_IO` / `LLAMA_LAZY_BUF_MB` / `mlock`/`mlockr` retired, and the two narrowed decisions (single marked-table guard; `auto` narrowed to buffered/mapping with explicit `dio` unbuffered).  Windows DirectIO compile/run and Windows 11 + R9700 hardware validation remain with the contributor on that PR; the PR is kept open for those results.  No code or patch change.

**Records:** `WORKLOG.md` 261221.010; PR #572 comment `https://github.com/stew675/llama-cpp-rdna-boosts/pull/572#issuecomment-7919772503`.

## 261221.009 (r581) -- release actions: tag/push, fork refresh, container publish verified

**What was published.**  Delivery `main` release commit **`6454297d7e03283b10cfcabc4d867d07e61afaaf`** with annotated tag
**`v20-6a72ead81-r581`** (tag object `1982149e497b5c8d28cc397c33b238308e0b4faa`; tag message `rdna-boosts v20-6a72ead81-r581`); `main` and the tag
pushed to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  `release.json` records
`release=v20-6a72ead81-r581`, base `6a72ead81`, base_tree `ad1374cb99ebff22069537737abc469c39f47fc1`, derived tip
`8fbfd9baa`, tree `5ffb48c06defe9c53c1036c64e7fbb460ef2f992`, 20 official + 1 temporary = 21 default, 0 optional;
`validate-set.sh` PASS on that tree.

**Personal fork `rdna-boosts` refreshed and pushed.**  `scripts/fork-refresh.sh --build --gates --push --yes`:
strict 21/21 apply at base `6a72ead81`, tree match `5ffb48c`, applied tip `8fbfd9baa` == `release.json.tip`,
whole-set build rc 0, `check-shlib-symbols.sh` 16/16, coherence gate ran, canonical prefill-logit gate PASS
`0.000000 / 100.000 %` (build `8fbfd9baa`), force-with-lease push to `git@github.com:stew675/llama.cpp.git`;
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`8fbfd9baaaae2461f36f7cfd7f5c9d454c668f5c` (the full `.tip` commit).  `~/llama.cpp` is left at base detached with the
`rdna-boosts` branch at the fork tip; the working branch `load-lazy-mode-unification` remains at `164f0e86a`.

**Containers.**  The `radiance` worker watcher was triggered for `v20-6a72ead81-r581` at 09:51:56 and finished at
09:57:15 (`build-v20-6a72ead81-r581.log`, `last-built=v20-6a72ead81-r581`).  Local
`scripts/build-containers.sh --verify-only` exited 0: all 6 tags resolve at `sha256:df02da51a919`
(`full-rocm-10.2`, `full-rocm-10.2-6a72ead81`, `full-rocm-10.2-v20-6a72ead81-r581`, `rocm-10.2`,
`rocm-10.2-v20-6a72ead81-r581`, `latest`) and the shipped collective module
`f0c9ab4d9ed9d919bf8e0912d34f050d45c73ab79973f0cd1c6f7872b1a13791` covers every image architecture
(`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).  Record:
`~/.cache/rdna-boosts/evidence-logs/build-containers-verify-r581.log`; gate-evidence row `build-containers-verify`
on tree `5ffb48c06defe9c53c1036c64e7fbb460ef2f992`.

**Contributor/hardware obligations left open (not claimed as run).**  Real Windows DirectIO compile/run and the
contributor's Windows 11 + R9700 arms (PR #572, `@zhq445078388` / `yikuaier <445078388@qq.com>`) remain theirs; the
unported-arch gate arm in `scripts/gate-lazy-mode.sh` awaits a local gemma4/deepseek41/hy_v4_flash GGUF.

**Records:** `WORKLOG.md` 261221.008/.009; `release.json` v20-6a72ead81-r581; `patches/`; `scripts/gate-lazy-mode.sh`;
`archive/work/load-lazy-mode-unification/`; `CONTRIBUTORS.md`.

## 261221.008 (r581) -- unified load/lazy mode manager folded into the existing layer blocks (Option A), docs/credit, lazy-mode gate and release prep

**Block shape and cut (maintainer-approved Option A: amend existing blocks, no new/renumbered block).**  The
working-chain review fixes were committed on `load-lazy-mode-unification` (`164f0e86a`), the full
`6a72ead81..164f0e86a` change was folded into the existing layer blocks by `scripts/recut-chain.py` (line
ownership only; re-cut tip tree equals input tree `5ffb48c06defe9c53c1036c64e7fbb460ef2f992`), and `patches/` was
regenerated with `scripts/make-patches.sh` (20 official `0000`-`0019` + temporary `0300` = 21 default; no optional).
`release.json` now records `release=v20-6a72ead81-r581`, base `6a72ead81`, derived tip `8fbfd9baa`, tree
`5ffb48c06defe9c53c1036c64e7fbb460ef2f992`.  The single-table guard and the narrowed `--load-mode auto`
(buffered page-cache reads / mapped unbounded; explicit `dio` unbuffered) are the shipped decisions; no `TODO` item
was opened or closed.  `patches/FILE-SET-RETIREMENTS.tsv` carries the decision rows for the retired
`src/llama-loader-mlock.cpp`, `LLAMA_LAZY_MLOCK_RESERVE_MIB`, `LLAMA_LAZY_BUF_MB` and `LLAMA_LAZY_READER_POSIX`
plus the re-cut ownership rows.

**Docs, records, credit, stale comments.**  `ENVIRONMENT.md` §4/§19 (new `LLAMA_LAZY_SIZE_MIB` /
`LLAMA_LAZY_THRESHOLD_MIB` / `LLAMA_LAZY_IO_THREADS`, removed the old buffer/reserve rows, manager transport
narrowing); `DIAGNOSTIC.md` §4/§19 (`LLAMA_PLE_NOPREFETCH`, `LLAMA_LAZY_READER_STATS`, manager transport note);
`INVARIANTS.md` r434 updated and new r581 appended; `MANIFESTS.md` old `mlock`/`mlockr` and `LLAMA_LAZY_BUF_MB`
references updated/marked historical; `COMMUNITY-CONFIG.md`; `patches/README.md` new 261221.008 amendment and stale
wording; `CONTRIBUTORS.md` PR #572 register row for `@zhq445078388` (`yikuaier <445078388@qq.com>`, Win32 DirectIO
engine + mapping release); `scripts/check-windows-portability.sh` stale `LLAMA_LAZY_READER_POSIX` comments removed;
the campaign moved to `archive/work/load-lazy-mode-unification/` (no `wip/` stub) with `wip/CAMPAIGNS.md` updated.

**Gates and evidence (tree `5ffb48c06defe9c53c1036c64e7fbb460ef2f992`, gfx1201/ROCm 10.2, 3x R9700).**
`scripts/validate-set.sh` PASS (strict 21/21 apply/tree, 0 optional, rung 0 unexplained after rows, closure 2/32,
block syntax 74/76, hub churn OK, portability/macro/header/hygiene/credit OK).  `test-lazy-reader` all passed,
`test-arg-parser` all OK, `test-llama-archs -a qwen4exp` 6/6.  `check-gen-docs.sh` OK; `check-windows-paths.sh`
safe (6664 paths); `check-macro-brace-init.py` clean (23 added); `check-credit.sh` OK; `check-offline-tests.sh` PASS
(4 environment-exempt) recorded on this tree in the campaign README; `gate-ple-advise-once.sh` 13/13 recorded on
this tree.  `check-shlib-symbols.sh` PASS on the default build (16/16), `GGML_HIP_NO_VMM=ON` (10/10) and
`GGML_HIP_RCCL=OFF` (10/10).  New `scripts/gate-lazy-mode.sh` PASS 55/55 on Qwen4-35B-A3B Q8_0 and Qwen3.8
Flash-Next IQ3_XXS: all mode/transport/cap/decline/precedence/pageable arms text-identical (`6eb2f35ba14d` /
`7a8734a9f1a6`), long eviction arms (`e64371bf5323` / `e54b0fc74df2`) with evictions/drops > 0 and 0
fallbacks/errors, long budget 4194304 B, bounded budget 67108864 B; the unported-arch arm SKIPPED (no local
gemma4/deepseek41/hy_v4_flash GGUF) and is not claimed.  `gate-prefill-logits.sh` on Qwen4 3-device layer, bounded
manager vs `--lazy-mode off`: mean KLD `-0.000000` / same-top-p `100.000 %` PASS (base PPL 7.9928, base recorded
from the off arm, pins `MOE_EXPERT_HEATMAP=load` + `ROCBLAS_USE_HIPBLASLT=0`).  Idle-box lookahead seam timing
(Qwen4 35B-A3B Q8_0, `--lazy-mode on --lazy-size 64`, prompt 5246 tokens, 2 interleaved pairs): default
4175.3 / 4179.1 t/s vs `LLAMA_PLE_NOPREFETCH=1` 3722.6 / 3710.5 t/s (lookahead active and faster).

**Remaining, contributor/hardware-owned (not claimed here).**  Real Windows DirectIO compile/run and the
contributor's Windows 11 + R9700 arms (PR #572) remain theirs; the unported-arch gate arm awaits a local
gemma4/deepseek41/hy_v4_flash GGUF.  Release actions (tag/push, fork refresh, container worker verification) are
recorded in `WORKLOG.md` 261221.009.

**Records:** `patches/` (all 21 regenerated), `release.json`, `patches/FILE-SET-RETIREMENTS.tsv`,
`patches/README.md` 261221.008, `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §4/§19, `INVARIANTS.md` r434/r581,
`MANIFESTS.md`, `COMMUNITY-CONFIG.md`, `CONTRIBUTORS.md`, `scripts/gate-lazy-mode.sh`, `scripts/README.md`,
`archive/work/load-lazy-mode-unification/`, `wip/CAMPAIGNS.md`.

## 261221.007 (wip) -- opened `wip/nemochonk-tensor-split/`: detailed plan for true `-sm tensor` support

**What was created.**  A new OPEN `wip/` campaign (`README.md`, `PLAN.md`, `TENSORS.md`) scoping true tensor-split
support for `LLM_ARCH_NEMOCHONK` (Nano/Flash plus the separate MTP draft), with no large-tensor mirroring
shortcut and no `-sm relaxed-tensor` dependency.  Current state reproduced on the r580 tree: 3-device
`-sm tensor` on `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL` fails at model load with
`LLAMA_SPLIT_MODE_TENSOR not implemented for architecture 'nemochonk'`; `-sm layer` remains the workaround
(recorded 3-GPU decode/MTP anchor `48a3f7167b7e`).  The plan records the householder GDN layouts
(`[r=3][heads][dim]` for `wk`/`wv`/`ssm_beta`, `ssm_conv1d` channels `16896`, head granularities 128/64),
the missing `ssm_out.weight` fallbacks, the replay caches and replay `cache_r_l` repeated-segment-group
decision, the Meta backend work (segmented split state through `MUL_MAT`, split-axis `CONCAT`, `RESHAPE`/
`VIEW`/`TRANSPOSE`, `GATED_DELTA_NET`), the single-KV-head attention path, and the full validation/gate
matrix.  Nothing in `patches/`, no block proposed, no TODO handle taken; promotion needs maintainer approval.

**Records:** `WORKLOG.md` 261221.007; `wip/nemochonk-tensor-split/{README,PLAN,TENSORS}.md`; `wip/CAMPAIGNS.md`.

## 261221.006 (r580) -- release actions, fork refresh, container publish verified, issue #583 answered and closed

**What was published.** Delivery `main` release commit `f283baeb0dc18df0879d391c1f36ebb998b333f6` with annotated
tag **`v20-6a72ead81-r580`** (tag object on `f283baeb`; tag message `rdna-boosts v20-6a72ead81-r580`); `main` and
the tag pushed to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  `release.json` records
`release=v20-6a72ead81-r580`, base `6a72ead81`, base_tree `ad1374cb99ebff22069537737abc469c39f47fc1`, derived tip
`08a0c5e7e`, tree `04d551ac6e93d52387353c3383454b1747de5fc2`, 20 official + 1 temporary = 21 default, 0 optional;
`validate-set.sh` PASS on that tree.  Personal fork `rdna-boosts` refreshed with
`scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `6a72ead81`, tree match `04d551ac`, applied tip
`08a0c5e7e` == `release.json.tip`, force-with-lease pushed to `git@github.com:stew675/llama.cpp.git`;
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads
`08a0c5e7ec899dd11553f0d11edee6178a05bf07`.  `~/llama.cpp` is left clean on `rdna-boosts` @ `08a0c5e7e` (tree
`04d551ac`).  Cross-arch workspaces `fingon` (gfx1100) and `halo` (gfx1151) carry carrier commits at tree
`04d551ac` and built rc 0 (halo 4B coherent `7e6229b260f6`).

**Containers.** The `radiance` worker watcher was triggered for `v20-6a72ead81-r580` at 05:34:19 and finished
at 05:38:38 (`build-v20-6a72ead81-r580.log`, `last-built=v20-6a72ead81-r580`).  Local
`scripts/build-containers.sh --verify-only` returned exit 0: all 6 tags for the release resolve at
`sha256:a06fe42cbeaa` (`full-rocm-10.2`, `full-rocm-10.2-6a72ead81`, `full-rocm-10.2-v20-6a72ead81-r580`,
`rocm-10.2`, `rocm-10.2-v20-6a72ead81-r580`, `latest`) and the shipped collective module covers every image
architecture (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).
Record: `~/.cache/rdna-boosts/issue-583-repro/container-verify.log`; gate-evidence row
`build-containers-verify` on tree `04d551ac`.

**Issue.** Issue #583 (`@Radu0120`) answered with the root cause, the fix, the reproduction, the gate and the
release/fork references (reply contains no emdash characters), and closed as fixed.

**Final state.** Delivery `main` = `origin/main` at this follow-up commit (tag `v20-6a72ead81-r580` on
`f283baeb`), `release.json` tree `04d551ac`, `~/llama.cpp` clean on `rdna-boosts` @ `08a0c5e7e`, fork
`rdna-boosts` = `08a0c5e7e`, container tags resolve on `v20-6a72ead81-r580`, issue #583 closed.  `TODO.md`
unchanged; next free handle remains `#491`.

**Records:** `WORKLOG.md` 261221.006; `release.json`; `INVARIANTS.md` r580; gate evidence tree `04d551ac`.

## 261221.005 (r580) -- issue #583: DFlash aligns a non-M-RoPE image embedding batch; gate vision arms; release v20-6a72ead81-r580

**What changed.** `common/speculative_impl_draft_dflash::process()` (`common/speculative.cpp`, block `0013`)
skipped `spec_draft_align_cache()` for every embedding batch on the assumption that an embedding batch is
always a pinned M-RoPE image.  Muse-Glimmer 1.5's image rows are not M-RoPE-pinned (they get consecutive
positions), so when a reused prompt's first newly ingested draft batch was that image chunk the stale
draft-cache prefix was never dropped/trimmed and the strict batch check rejected it (`inconsistent sequence
positions`, `llama_process(ctx_dft) failed rc=-1` -> `failed to process mtmd chunk`, HTTP 500).  The fix
computes the pinned predicate (`has_embeddings && n_rows > 1 && first_pos == last_pos`) once per sequence and
shares it between the alignment loop and the ingestion loop: every batch that will be ingested is aligned,
only a multi-row pinned M-RoPE image keeps its forward jump, and a single embedding row is aligned normally.
No new knob, no default or arithmetic change; MTP path untouched.

**Reproduced.** gfx1201/ROCm 10.2, 3 x R9700 `-sm tensor`, `Muse-Glimmer-1.5-30B-Q8_0.gguf` +
`dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` + `mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf`, `-fa on -c 16384 -np 1
-b 2048 -ub 2048 --ctx-checkpoints 0 --spec-type draft-dflash --spec-draft-n-max 5`.  Two slot-0 requests
(`cache_prompt: true`): turn 1 a 3650-token text prefix; turn 2 the same prefix + `tools/mtmd/test-1.jpeg`
(374 image tokens at prompt `[3642, 4016)`, straddling `prompt 5883 - window 2048 = 3835`) + ~1800-token text
tail (`cache_n 3641`).  Pre-fix request 2 answered HTTP 500 `failed to process mtmd chunk` with `X = 3640`,
`Y = 3835`; post-fix both turns answer with `spec_draft_align_cache: draft cache of sequence 0 dropped its
stale prefix (pos_max = 3640, the batch starts at 3835) - ok`.

**Gate.** `scripts/gate-spec-reuse-window.sh` gained two VISION arms (`vision`/`vision0`, tail on and
`LLAMA_DFLASH_INGEST_TAIL=0`) using the same two-turn shape on Glimmer 1.5 + DFlash (`VISION_*` env,
defaults on this box, `--no-vision` to skip).  HARD: both turns answer, no `inconsistent sequence positions` /
`failed to process speculative batch` / `failed to process mtmd chunk` / abort, the image chunk really
decoded, `cache_n > 0`, `img_idx <= boundary < img_idx + n_img` (or the arm is vacuous), and tail == no-tail
text on both turns.  Full gate PASS: four token arms unchanged (strict/mrope × tail on/off, all turns
tail==no-tail), vision arms `[3642, 4016)` straddles 3835, `cache_n 3641`, `vision` == `vision0` on T1/T2
(92 chars each), GPU journal clean.

**Final-tree verification (tree `04d551ac6e93d52387353c3383454b1747de5fc2`).** `validate-set.sh` PASS (strict
21/21, tree match, credit 0, rung reconciliation 21->21 blocks / 0 unexplained, closure 0, hub churn 0);
whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` ok; coherence 4B Q8_0
`7e6229b260f6`; `gate-prefill-logits.sh` `0.000000 / 100.000 %`; `gate-spec-purity.sh --no-probe` PASS
(plain == draft-mtp both caches + four axes, 3-device tensor); `gate-spec-draft-window.sh` all text/mtmd/
auto-policy checks PASS with the known benign `failed to find a memory slot for batch of size 2048` warning
(TODO #487, REPORTED); `gate-spec-reuse-window.sh` PASS; `check-gpu-faults.sh` kernel journal clean since
2026-12-21 05:10:00.  Cross-arch: gfx1100 (`fingon`) and gfx1151 (`halo`) built tree `04d551ac` rc 0;
halo 4B Q8_0 greedy `7e6229b260f6` == local, fingon 9B Q8_0 greedy `0fcee4c7c9cb` (116 chars).

**Release.** Block `0013` amended (fixup + autosquash replay of `0014`-`0019`/`0300`; no block added,
renumbered or removed).  Patches regenerated from canonical chain at `6a72ead81`; `release.json` derived
tip `08a0c5e7e`, tree `04d551ac6e93d52387353c3383454b1747de5fc2`, release `v20-6a72ead81-r580`.
Docs: `patches/README.md` block `0013`, `MANIFESTS.md` block-12 r580 row, `GREEDY-PURITY.md` §53,
`scripts/README.md`, `CONTRIBUTORS.md` (@Radu0120 issue #583), `INVARIANTS.md` r580,
`archive/work/issue-583-dflash-vision-ingest/README.md`.  Gate evidence recorded on tree `04d551ac`.

**Records:** `WORKLOG.md` 261221.005; `INVARIANTS.md` r580; `patches/0013-*`; `release.json`;
`archive/work/issue-583-dflash-vision-ingest/`; gate evidence `~/.cache/rdna-boosts/evidence/04d551ac*`.

## 261221.004 (r579 follow-up) -- filed the r579 reported gate exceptions into TODO

**What changed.** Per the maintainer's instruction, the r579 REPORTED/known gate exceptions are now tracked in
`TODO.md` instead of living only in gate-evidence notes: `#485` (`gate-ffn-even-split` stale 2-device
Flash-Next anchors `bb750d655dde`/`f9165b1a6bb7` vs `26b5705fa653`/`499b43e3d185`; re-record/confirm),
`#486` (`gate-loop-layer-split` section B positive control prints no cross-device FA warning on `6a72ead81`
while placement/text PASS), `#487` (`gate-spec-draft-window` logs `failed to find a memory slot for batch of
size 2048` while all text/mtmd/auto checks PASS), `#488` (`gate-park-idle-slots` `E != E1` pre-existing
failure on this box), `#489` (`gate-moe-promise` intermittent `fault` arm HIP capture abort, `INVARIANTS.md`
r562 item 4 / #386 class), and `#490` (`gate-moe-cache-cli` F pre-fix control SKIP / missing
`~/.cache/rdna-boosts/pre-fix-r506/llama-cli`).  Next free handle incremented to `#491`.  `test-tokenizers-ggml-vocabs`
(git-lfs pointers) remains the documented environment-exempt fact, not a TODO item.

**Records:** `TODO.md` `#485`-`#490` + index rows + detail sections; `WORKLOG.md` 261221.004.

## 261221.003 (r579) -- container publish verified on radiance; final state

**Container verification.** The off-host `radiance` worker watcher (refreshed copy of `scripts/container-watch.sh`)
fetched tag `v20-6a72ead81-r579`, built and pushed the ROCm 10.2 image (`build-v20-6a72ead81-r579.log`), and set
`last-built=v20-6a72ead81-r579` at 04:01:45; `scripts/build-containers.sh --verify-only` on the worker returned
exit 0: all 6 tags for the release resolve at `sha256:f7af95036c69` (`full-rocm-10.2`,
`full-rocm-10.2-6a72ead81`, `full-rocm-10.2-v20-6a72ead81-r579`, `rocm-10.2`,
`rocm-10.2-v20-6a72ead81-r579`, `latest`) and the shipped collective module
`/app/libggml-multi-ar.so` covers every image architecture (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150
gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).  Record: `~/.cache/rdna-boosts/r579-logs-new/container-verify.log`.

**Final exit state.** Delivery repo `main` = `origin/main` (release commit `ffc09dd2` plus the trailing records
commits), tag `v20-6a72ead81-r579` on `ffc09dd2`, `release.json.release` == tag, `validate-set.sh` PASS on final
tree `075df07d`; `~/llama.cpp` clean on `rdna-boosts` @ `f1b11d019` (tree `075df07d`; `master` =
`rebase-261220/up` = `6a72ead81`; `rebase-261220/carry` = `f99141965`, tree `075df07d`; no MERGE_HEAD or
CHERRY_PICK_HEAD); personal fork `rdna-boosts` = `f1b11d019`; container tags resolve and carry the full 11-arch
module.  TODO #483/#484 open; next free handle #485.

**Records:** `WORKLOG.md` 261221.003; `wip/upstream-rebase-261220/{HANDOFF,LEDGER}.md`; `wip/CAMPAIGNS.md`.

## 261221.002 (r579) -- release actions: release.json v20-6a72ead81-r579, main merge/push, tag, fork rdna-boosts refresh, container worker publish started

**What was published.** Release commit `ffc09dd277a4f274efde5d034ffec34d00cc8051` on delivery `main`
(fast-forward merge of `rebase-261220`), `release.json.release=v20-6a72ead81-r579`, base `6a72ead81`,
base_tree `ad1374cb99ebff22069537737abc469c39f47fc1`, derived tip `f1b11d0194c16c72946da2136fa3dec71abfa7ec`,
tree `075df07dfd9a080c06ada295992aed934ce84937`, 20 official blocks + 1 temporary (`0300`) = 21 default, 0
optional.  Annotated tag **`v20-6a72ead81-r579`** (tag object `57cbd8cbe2f90c1eb248159309044ac022dab403`)
was placed on `ffc09dd2` and pushed; `origin/main` and `origin/rebase-261220` both at `ffc09dd2`;
`validate-set.sh` PASS on the final tree.  The personal fork's `rdna-boosts` branch was refreshed with
`scripts/fork-refresh.sh --push` (checked out base `6a72ead81`, strict 21/21 apply, tree match `075df07d`, tip
`f1b11d019`, force-with-lease pushed to `git@github.com:stew675/llama.cpp.git`); `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `f1b11d0194c16c72946da2136fa3dec71abfa7ec`.
`~/llama.cpp` was left clean on `rdna-boosts` @ `f1b11d019` (tree `075df07d`) by `fork-refresh.sh`; `master` =
`rebase-261220/up` = `6a72ead81`; `rebase-261220/carry` = `f99141965` (tree `075df07d`).

**Container images.** Per policy the ROCm 10.2-only images are built/pushed off-host by the `radiance` worker
watcher; the installed watcher was refreshed from `main` and triggered at 02:27 (worker fetched the new tag and
started `build-containers.sh --push --prune --force` from the tag); at 03:00 it was in progress (per-arch
`libggml-hip-*.so` modules built for gfx1030/gfx1100/gfx1101; build log
`~/.cache/rdna-containers/build-v20-6a72ead81-r579.log`).  `scripts/build-containers.sh --verify-only` must be
run after the worker reports the push; do not quote a tag query alone.

**Records.** `WORKLOG.md` 261221.001/.002; `wip/upstream-rebase-261220/{HANDOFF,LEDGER,DECISIONS}.md`;
`wip/CAMPAIGNS.md`; `TODO.md` #483/#484; `INVARIANTS.md` r579; `release.json`; `patches/0011-*`.

## 261221.001 (r579) -- promotion gate ladder, in-flight addmul fusion alias fix + final re-cut, TODO follow-ups

**What changed.** The r578->r579 rebase campaign (`wip/upstream-rebase-261220/`, final snapshot `6a72ead81`,
176 commits carried) was promoted after a full final-tree gate pass.  One in-flight correctness defect was
found by `gate-lora-fusion.sh` on the final tree: the multi-(ADD/MUL) fusion in
`ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu` fused a chain of consecutive ADDs/MULs without checking whether the
final output buffer overlapped a source buffer.  With a LoRA adapter the extra adapter ADD turns
`(projection + adapter) + residual` into a 2-node chain whose adapter operand can land inside the residual
output buffer (the allocator reuses the dead operand's range), so the fused kernel read/wrote overlapping
memory and produced a nondeterministic answer (12-run spread read `75c2d6395ed3` / `e6545c583b85` /
`f292ce14a938` / `d03477eae6a0` / `fe967e92321a`; the unfused chain was stable `fe967e92321a`).  The fix
adds `ggml_cuda_check_fusion_memory_ranges(cgraph, i, n_fuse, out_nodes, 1)` before launching the fused
ADD/MUL chain; an overlapping chain now falls through to the unfused nodes.  Verified: `gate-lora-fusion.sh`
PASS 3/3 + 12/12 stable `fe967e92321a` (decode and prefill) with no-LoRA unchanged `faad90258a16`.  The fix
was folded into block `0011` in the set chain (never hand-editing committed patches), the chain rebuilt at
base `6a72ead81`, patches/release.json regenerated by `make-patches.sh`/`make-release.sh`:
carry tip `f99141965c9c3de3c7d06f1285c29b5582f5440a`, tree
`075df07dfd9a080c06ada295992aed934ce84937`; set tip `f1b11d0194c16c72946da2136fa3dec71abfa7ec` (tree
`075df07d` == carry).  `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, credit 0,
rung 0 unexplained, syntax 61<=76).  Carry/set old-tree tip `3784507d3` / tree `9e8d095f` is superseded by
the fix and is not shipped.

**Final-tree gates on `075df07d` (gfx1201 local, ROCm 10.2).** `~/bin/build-llama-rocm` all ok;
coherence `1c5d32ac537d`; `gate-prefill-logits.sh` PASS `0.000000 / 100.000 %` against the existing base (not
re-recorded); FA `7999/7999`, MUL_MAT `3136/3136`, MUL_MAT_FUSION `2096/2096`, MUL_MAT_ID `1793/1793`,
iq2_s `49/49` (x3 devices, 4/4 backends); width probe RS=0 P=256/508 maxdiff 0 PASS; `gate-tq.sh` 18/18;
MTP four-axis R/P/C/K at `-n 3000` 27B Q8_0 3-device tensor bf16: plain == draft text on all four
(`820e827811c2` / `6585e386608` / `b9b213788728` / `a87c4318b649`), acceptance
`0.52564/0.80888/0.87616/0.99200`, draft faster every axis; `llama-batched-bench -npl 1,4,8` dense 27B
UD-Q4_K_XL q8_0 TG `28.37/97.99/153.82 t/s` (delivery arm); `gate-mtp-dev-rows` PASS, `gate-mtp-hnorm` PASS
(text `f2de5215c00a`, acceptance grouped `0.64973` vs whole-width `0.62971`), `gate-spec-purity` PASS,
`gate-spec-width-band` PASS (4-slot x1.175 cut to 3), `gate-ckpt-reuse`/`gate-rs-empty-copy`/`gate-state-pipe`
PASS; qwen4exp MTP sidecar `21760620d4ab`, NemoChonk Q8_K_XL decode/MTP `48a3f7167b7e`;
`gate-hc-fusions` PASS (all 10 arms `f346d80be400`, up census `band320-rows-exact`, post+rms 834 fused=1),
`gate-ple-conv` PASS, `gate-qsa-multiseq-purity` PASS both Qwen4 Q8_0 and Flash-Next GSQ-RCO-IQ3_XXS (21/21 each),
`gate-meta-slot` PASS, `gate-gdn-epi` PASS (`GPU_MERGED=0,1,2`), `gate-qwen4exp-quant-coherence` PASS,
`test-fusion-gate-beta-multiseq` 77/77; server gates `gate-kv-admit` + `--self-test`, `gate-cache-ram`,
`gate-prefill-fairness` + `--self-test`, `gate-prefill-duty`, `gate-server-text-reuse` 20/20,
`gate-prefill-progress` PASS; `gate-host-pool` 61/61 PASS, `gate-kv-residency` PASS, `gate-kv-window-split`
PASS, `gate-spec-reuse-window` PASS, `gate-gather-mask` 10/10, `gate-inkling-decode` PASS,
`gate-norm-rows-alias`/`gate-grid-stall-pad`/`gate-glu-inplace`/`gate-fusion-alias-copy`/`gate-lora-fusion`
PASS, `gate-embeddings` 4/4, `gate-model-scan` 19/19, `gate-fast-topk-penalties` PASS,
`build-containers.sh --check-module --force` PASS (11 arches), `check-shlib-symbols` 16/16,
`check-offline-tests` PASS, `test-mtmd-model` 99 OK, `test-mtmd-impl` 32/932, `test-chat`, `test-batch-alloc`,
`test-arg-parser`, `test-server-component` 83/587, `test-llama-archs` qwen4exp 6/6/quark 4/4/gptneox 5/5/
inkling2 4/4, ctest tokenizer/unicode/chat 21/22 (`test-tokenizers-ggml-vocabs` git-lfs exempt REPORTED).
Cross-arch on the new tree: fingon gfx1100 and halo gfx1151 synced to `f99141965` / tree `075df07d`, rebuilt
all ok, 9B Q8_0 greedy `aa6691ba9089`, width probe RS=0 PASS, FA `7943/7943`, MUL_MAT q8_0 `137/137`.

**REPORTED / known exceptions (no release blocker).** `gate-park-idle-slots` A-D + compaction PASS with the
documented pre-existing `E != E1` failure; `gate-moe-promise` `seq` PASS with the pre-existing intermittent
fault-arm HIP capture abort (`INVARIANTS.md` r562 item 4 / `TODO` #386 class); `gate-moe-cache-cli` A-E PASS
with F SKIP (exit 3, no pre-fix binary at `~/.cache/rdna-boosts/pre-fix-r506`); `gate-spec-draft-window` 6/6
text arms, multimodal ring and auto policy PASS, but logs the benign `failed to find a memory slot for batch
of size 2048` warning (requests answered, `steps.json` errors null); `gate-loop-layer-split` sections A/C/D
PASS with section B's kill-switch positive control printing no cross-device FA warning on this base (stale
control, not a placement failure); `gate-ffn-even-split` mechanism + four spellings + inertness PASS with the
default/opt-in 2-device Flash-Next text moved to `bb750d655dde` / `f9165b1a6bb7` (stale r485 anchors
`26b5705fa653` / `499b43e3d185`; re-record owed).  All evidence is recorded with `gate-evidence.sh` against
tree `075df07dfd9a080c06ada295992aed934ce84937`.

**TODO follow-ups (maintainer pre-approved for this task).** `TODO.md` gains `#483` (D403: op-level A/B of
upstream `79513e8fb` strided attention-output-gate hunk on qwen4exp, measurement owed; delivery graph kept)
and `#484` (D407: upstream `9eb67f8fe` sparse-tile FA enablement on RDNA3/4/CDNA vs delivery GCN-only
r401/D109 invariant, maintainer decision/measurement open); next free handle `#485`.  `DECISIONS.md` records
the r579 promotion outcomes (D403/D407 unchanged/OPEN, TODO pointers added).

**Records:** `TODO.md` `#483`/`#484`; `wip/upstream-rebase-261220/DECISIONS.md`; `wip/upstream-rebase-261220/LEDGER.md`
(r579 section); `patches/0011-*`; `release.json`; `gate-evidence` rows on tree `075df07d`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
