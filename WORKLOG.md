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

## 261225.008 (r633) -- release actions: tag/push, fork refresh; container publish on the radiance worker owed

**Release actions.**  Release commit `465c75b6eafb62a14b9d11479b0b9f7126127fee` on `main` tagged annotated `v20-9c6a37dab-r633` (`git ls-remote origin refs/tags/v20-9c6a37dab-r633` -> `2164b7a1f7fa5ca7ff96945184808e3eafe80202`, tag object for `465c75b6`) and pushed to `origin main` + tag (`origin/main` -> `465c75b6`).  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `07cd7a97e32c7e92e18aa5bcc6c72382027f9385` match, applied tip `f725d04d9` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms `f725d04d9e624e19d5e267cc25afe2e12611b9fc`).

**PR reply.**  Contributor PR #636 answered with the verification, broader-arch findings, adaptations and release pointers and closed as completed (integrated, not merged).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r633` (missing `full-rocm-10.2-v20-9c6a37dab-r633`, `rocm-10.2-v20-9c6a37dab-r633` and module coverage; moving tags still on digest `854a444ff9e0`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.007 (r633) -- PR #636 integrated (blocks `0001` + `0007`): RDNA few-waves matmul occupancy for RDNA3/3.5/4, Q4_K MMVQ kept RDNA3_0-only; release `v20-9c6a37dab-r633` prepared

**Assessment (contributor PR #636, `@Radu0120`, base r628).**  The mechanism is sound: `amdgpu_waves_per_eu` changes only VGPR/occupancy codegen, the arithmetic is unchanged, and both submitted patches applied cleanly to r632.  Reproduced on Linux ROCm 10.2 gfx1100 (`fingon`): Glimmer 1.5 30B Q4_K_XL `llama-bench -p 1,2,4,6,8,9,12,16`: pp2..pp8 +3.4/+3.2/+8.1/+10.8 % and pp9/12/16 +16.5/+15.3/+15.3 %; width probe P=4096 ub=512 KV=iq4_nl on/off identical arm hashes; `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl on/off all pass; Glimmer + DFlash2 `--spec-draft-n-max 15` greedy text and acceptance identical on/off (`918 chars sha=9c7d38614880`, acceptance `1.00000 (89/89)`, mean len 15.83).

**Broader applicability investigated.**  The 9..16-column few-row WMMA occupancy limit wins on RDNA3_5 and RDNA4 too with the same 9/6 limits: gfx1151 (`halo`) pp9/12/16 110.76/146.53/193.38 vs 97.30/128.88/170.18 t/s (+13.8/+13.7/+13.6 %), gfx1201 (`primary`) 247.96/325.49/418.40 vs 215.29/283.18/364.76 t/s (+15.2/+14.9/+14.7 %); Q5_K_M, Q6_K and IQ4_NL also gain or stay neutral at pp9/16 on both, and pp1..8 is flat (WMMA starts at 9 columns).  **Adaptation / claim correction:** the Q4_K MMVQ 6-wave arm is RDNA3_0-only.  A naive guard broadening exposed a latent bug in the submission (it hardcoded `MMVQ_PARAMETERS_RDNA3_0` for the rows-per-block lookup while the launch used the active device table, corrupting grids and failing the gfx1201 width probe); fixed to read the active table, and measured on gfx1151/gfx1201 W=1..8 the 6-wave arm regressed 2-8 %, so it is gated by `ggml_cuda_rdna3_0_few_waves()` and stays RDNA3_0-only.  The switch is renamed `GGML_CUDA_RDNA_FEW_WAVES` (covers RDNA3/3.5/4) and a presence-only `GGML_CUDA_RDNA_FEW_WAVES_LOG` census is added because the selection is value-neutral.

**Placement/adaptations.**  No block added, renumbered or retired.  Block `0001` carries the helper/census in `common-rdna-host.cuh`; block `0007` carries `mul_mat_q_few_wmma_wide` (a COPY so the <=8-column kernel's codegen is untouched), `mul_mat_vec_q_ksplit_wide` (RDNA3_0 only), the dispatch and trace in `mmq-few.cu`/`mmvq.cu`; block messages record r633/PR #636.  Added gate **80** `scripts/gate-rdna-few-waves.sh`, numeric register row `r633-rdna-few-waves`, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §66, `patches/README.md` 261225.007, `INVARIANTS.md` r633, `CONTRIBUTORS.md` (`@Radu0120`, `register`), archive `archive/work/pr-636-gfx1100-few-waves-r628/` and `benchmarks/2026-12-25-pr636-rdna-few-waves.md`.

**Validation (tree `07cd7a97e32c7e92e18aa5bcc6c72382027f9385`, derived tip `f725d04d9`, release `v20-9c6a37dab-r633`).**  Gate 80 **PASS** on gfx1201 (default `rdna-few-waves: mmq_few_wmma type=q4_K max_waves=9`, kill switch silent, `MUL_MAT` 174/116/96/98 both arms, width probe identical, DFlash `9c7d38614880`, GPU journal clean); reaching prefill-logit A/B vs `GGML_CUDA_RDNA_FEW_WAVES=0` **0.000000 / 100.000 %** (base PPL 10.5448); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `validate-set.sh` PASS; whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; cross-arch final builds/probe/op/DFlash on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journal clean.

**Records.**  `release.json` `v20-9c6a37dab-r633` (base `9c6a37dab`, 20 official + 1 temporary = 21 default, tree `07cd7a97e32c7e92e18aa5bcc6c72382027f9385`, derived tip `f725d04d9`); `patches/0001-...patch` and `patches/0007-...patch` amended, all patches/flags regenerated, `rdna-boosts-all.patch`; docs and records above; blocks `0001` + `0007`.

## 261225.006 (r632) -- release actions: tag/push, fork refresh; container publish on the radiance worker owed

**Release actions.**  Release commit `b2700749` on `main` tagged annotated `v20-9c6a37dab-r632` and pushed to `origin main` + tag (`git ls-remote origin refs/tags/v20-9c6a37dab-r632` -> `37a96bb3b5d...`, tag object for commit `b2700749`).  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `4c925912ef959e8c7d46f21feed03486f260be7d` match, applied tip `a6cfc1e9f` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms `a6cfc1e9f6f162bd202a00ada94a5a21044ff98c`).

**PR reply.**  Contributor PR #637 answered with the verification, claim correction and adaptations at https://github.com/stew675/llama-cpp-rdna-boosts/pull/637#issuecomment-8064194806 and closed as completed (integrated, not merged).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r632` (missing `full-rocm-10.2-v20-9c6a37dab-r632`, `rocm-10.2-v20-9c6a37dab-r632` and module coverage; moving tags still present).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.005 (r632) -- PR #637 integrated (block 0019): slab-inactive pipeline staging depth capped against live free-VRAM headroom; release `v20-9c6a37dab-r632` prepared

**Assessment (contributor PR #637, `@zhq445078388`, base r628).**  The mechanism is sound and the submitted `ggml-backend.cpp` patch applied cleanly to the r631 tree and compiled on Linux ROCm 10.2.  **Claim correction:** the submission says a `3 x 850 MiB = 2,550 MiB` non-slab staging allocation was being attempted on `0.0 MiB` free VRAM.  Since r572 the backend's `optional_alloc_within_free_cap()` floor (`GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB`, default 768 MiB, auto-raised by `GGML_CUDA_LOW_FREE_MIB + 256` / `GGML_CUDA_MIN_FREE_MIB`) already refused that allocation on every HIP build with an inactive slab, so no 2.55 GiB ring was allocated; what remained was the scheduler treating `fr == 0 && tot > 0` as unknown and planning depth 3, then retrying futile `stage_buffer()` fills on every host-weight split.  The PR aligns the scheduler's non-slab depth decision with that same live-headroom floor ladder, degrades cleanly to depth 0 (serial/gather) when headroom cannot fit one buffer, re-enables on recovery, and re-caps/releases dropped slots when a held ring's `pipe_size` grows.  Slab-active devices return before any live memory query (bit-identical).  The contributor's Windows 11 / 2x R9700 WDDM arms (MUL_MAT_ID 1793/1793, MOE_SELFTEST 180/180, 0-ULP text parity, P1/P2 near-identical throughput) remain theirs.

**Fix (block `0019` only; new kill switch `GGML_SCHED_PIPE_WDDM_CAP`, default on; no new block/option/define/numeric change).**  `ggml/src/ggml-backend.cpp`: `sched_pipe_wddm_cap_enabled()`, `sched_pipe_wddm_min_free_bytes()` (mirrors the CUDA/HIP optional-allocation floor ladder), `sched_pipe_min_free_vram()` (counts a known `0` with non-zero total when the cap is on, minimum across GPU/ACCEL backends, META excluded because it reports a summed figure), `sched_pipe_free_vram_tier()`, `sched_pipe_cap_depth_for_free_vram()` (caps against `(min_free - floor) / (pipe_size + 512)`, with a `SIZE_MAX - 512` overflow guard); `sched_pipe_choose_bufs()` applies the cap on the non-slab fallback path and logs a transition once per scheduler (`pipe_cap_logged_legacy/chosen`); `ggml_backend_sched_pipe_begin()` degrades to depth 0 (`pipe_n_buf = 0`, `pipe_n_host = 0`) when `nb <= 0`, re-evaluates while unheld, and when a held ring's `pipe_size` grows re-caps and releases dropped slots via `stage_release`; `compute_split` guards `pipe_n_buf > 0`.  **Adaptation:** the growth-while-held re-cap now requires `sched_pipe_wddm_cap_enabled()`, so `GGML_SCHED_PIPE_WDDM_CAP=0` restores the exact pre-patch path (the submission left the growth re-cap active under the kill switch).  `DIAGNOSTIC.md` §31 documents the kill switch; `scripts/gate-stage-keepup.sh` gains section **H** (slab-inactive `GGML_CUDA_SLAB=0` + partial cache: uncapped stages `78 host-weight split(s), 1 buffer(s) of 288.0 MiB`; forced `GGML_CUDA_OPTIONAL_ALLOC_MIN_FREE_MIB=30000` caps `1 -> 0` with `falling back to serial/gather path` and no staging census; `GGML_SCHED_PIPE_WDDM_CAP=0` restores the legacy staging census while `optional device allocation refused` shows the pre-existing floor still refusing the fill; all three arms read one text `49bf8044ec4b`).

**Validation (tree `4c925912ef959e8c7d46f21feed03486f260be7d`, derived tip `a6cfc1e9f`, release `v20-9c6a37dab-r632`).**  `scripts/gate-stage-keepup.sh` **PASS A-H** on gfx1201 / ROCm 10.2 (section A-C text `bfe4242c6a53`, D/E layer depth-3 `78 host-weight split(s), 3 buffer(s)` text `4c86f56df048`, F pair floor/text `bfe4242c6a53`, G `set=468 served=468 declined=0` text `e2dde701fc04`, H text `49bf8044ec4b`).  `scripts/gate-host-pool.sh` **60/60** (text `156 chars sha=83d058e8af9c`, KLD `0.000000 / 100.000 %`).  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (device 1 against the same base with `--allow-base-mismatch` also **0.000000 / 100.000 %**).  `gate-two-lane-prefill.sh` **15/15** (engaged text `86b7f9b5aa80`).  `test-backend-ops -o MUL_MAT_ID` **1793/1793**; `MOE_EXPERT_CACHE_SELFTEST=1 -o ADD` **180/180**.  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, Windows portability, macro brace-init, credit 0 debt, rung 0 unexplained / 0 moved / 1 new env (`GGML_SCHED_PIPE_WDDM_CAP`), hub churn 0, system headers, tree hygiene, closure 9 within ratchet 32, syntax 74 within ratchet 76, numeric policy OK); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt); `test-kv-cache` PASS; `gate-optional-build.sh` SKIP (0 artifacts); coherence 4B Q8_0 `100 chars sha=1c5d32ac537d` on 1 GPU and 3-GPU tensor; GPU journal clean.  Cross-arch: gfx1100 (`fingon`) whole-set `all` build rc 0, coherence 9B Q8_0 `101 chars sha=aa6691ba9089`; gfx1151 (`halo`) whole-set `all` build rc 0, coherence 4B Q8_0 `100 chars sha=1c5d32ac537d`.

**Records.**  `release.json` `v20-9c6a37dab-r632` (base `9c6a37dab`, 20 official + 1 temporary = 21 default, tree `4c925912ef959e8c7d46f21feed03486f260be7d`, derived tip `a6cfc1e9f`); `patches/0019-...patch` (amended block message r632) and `patches/0300-...patch` (tip metadata), `rdna-boosts-all.patch`; `patches/README.md` 261225.005; `INVARIANTS.md` r632; `CONTRIBUTORS.md` (`@zhq445078388`, PR #637, `register`); `DIAGNOSTIC.md` §31; `MANIFESTS.md` gate 10; `scripts/README.md`; `scripts/gate-stage-keepup.sh`; `benchmarks/2026-12-25-pr637-sched-pipe-cap.md`; `archive/work/pr-637-sched-pipe-wddm-cap-r628/`; block `0019`.

## 261225.004 (r631) -- release actions: tag/push, fork refresh; container publish on the radiance worker owed

**Release actions.**  Release commit `c8966766` on `main` tagged annotated `v20-9c6a37dab-r631` and pushed to `origin main` + tag (`git ls-remote origin refs/tags/v20-9c6a37dab-r631` -> `93a1f4d7c7d465e0dfefe8026404de99628e9725`).  Tag-triggered `Release patch set` and both `Validate delivery set` runs were `in_progress` at record time.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `42078957f5d2e2ed31a034f92b5c5f887795e000` match, applied tip `a83ac4f17` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms branch tip `a83ac4f174507dff829a3a07137260d5d2909bfb` and tree `42078957f5d2e2ed31a034f92b5c5f887795e000`).

**PR reply.**  Contributor PR #634 answered with the verification, adaptations and release/tree pointers at https://github.com/stew675/llama-cpp-rdna-boosts/pull/634#issuecomment-8063590498 and closed as completed (integrated, not merged).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r631` (moving tags still on digest `44dc477c4ab2`; immutable `full-rocm-10.2-v20-9c6a37dab-r631`, `rocm-10.2-v20-9c6a37dab-r631` and module coverage pending).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.003 (r631) -- PR #634 integrated (block 0014): windowed KV slot restore slides the window, commits the padded steady footprint and reserves a slide unit; release `v20-9c6a37dab-r631` prepared

**Finding and assessment (contributor PR #634, `@briansp2020`).**  The PR's reproduction and diagnosis are sound: with `--kv-window`, a slot/state restore (`state_read_data`) writes a sequence whose extent is past the resident window, and the spill boundary was advanced only by a batch `apply()`, so the restore mapped the whole restored extent into new VRAM.  At the VRAM limit (the slab/pools have taken the free bytes) the mapping is refused and the range guard refuses the writes, leaving the restored sequence with unwritten cells and different replies.  Reproduced here on the current r630 build (stock `bin-r630`): Linux gfx1201 / ROCm 10.2, 4B Q8_0, `llama-server -c 32768 --kv-window 8192 -ctk q8_0 -ctv q8_0 -fa on -np 1 --cache-ram 0 --slot-save-path ...`, a 24 392-token slot saved in one server and restored into a fresh one while a ctypes HIP holder left 64 MiB free VRAM: pre-fix logged **14 refused writes / 28 error lines**, restore 5.20 s; the fixed build logged **0 refused writes**, restore 0.18 s, and the restored prefix answered byte-identically to a no-window fresh prefill (`605ada875848`, restored request evaluated 19 tokens vs 24 392 reference prompt tokens).  The PR is accepted; its submission directory is archived under `archive/work/pr-634-kv-window-restore-r626/`.

**Fix (block `0014` only; no new env var, option, define, block or numeric change).**  `src/llama-kv-cache.cpp`: `state_read_data` computes the parked-aware used extent over all streams and calls `grow_regions(min(GGML_PAD(used, 256), cells.size()), used)` before the writes, exactly as the next batch's `apply()` would.  `ggml/src/ggml-cuda/ggml-cuda.cu`: `init_tensor` commits the steady footprint W + the graph's n_kv pad (`LLAMA_KV_N_PAD_MIN`; `LLAMA_KV_N_PAD_PREFILL`, default 8192 on a multi-device split) + one map unit of grid rounding, clamped to the tensor's own stream extent; `grow_cells` retakes the reserve and starts a mirror fill no higher than the segment's `valid` prefix; the `LLAMA_KV_REGION_DEBUG` grow line also logs a slide whose mapped total did not change (a pre-committed flip changes only `mapped_host`).  `ggml/src/ggml-cuda/ggml-cuda-vmm-region.{cu,h}`: `ggml_cuda_vmm_region_prepare_window` pre-takes both staging scratches and a one-map-unit slide reserve per device; `ggml_cuda_vmm_region_reserve_retake` retries it; `vmm_map` still tries the quarantine hold first, spends the reserve only when the hold or a device `cuMemCreate` fails, retries once and retakes it after the hold's destructor; the reserve is refcounted per device and released with the last windowed region; `<atomic>/<mutex>` move to block `0014` (block `0016` keeps `<set>/<utility>`).  The submission's `kv_region_stage_note_write` helper was dropped: r630's region-write invalidation already covers restore writes, and the batch note-write contract is for `set_rows` graph batches.  Adaptations: current `grow_regions` signature, adaptive multi-device pad, reserve refcount/cleanup, debug host-slide line, and gate coverage.  No block added/renumbered/retired; closure/syntax unchanged.

**New gate coverage (`scripts/gate-kv-residency.sh`, r631).**  Window-restore arms (`rref`/`rrestore`, `PROMPT_RESTORE`, `RESTORE_RESERVE_MIB` default 64, `RESTORE_PORT` default 8099; script now sources `scripts/rocmlib.sh` for the holder's HIP library): 4B Q8_0 `-c 32768 --kv-window 8192` q8_0 KV, a 100000-B slice of `prompts/long-context-70k.txt` (~24.4k tokens) saved via `/slots/0?action=save`, restored in a fresh windowed server after warmup and erase while a ctypes HIP holder consumes free VRAM minus 64 MiB; asserts holder >1024 MiB, restored >=16384 tokens, `WINDOWED KV ENABLED` once, 0 `refusing the access`/`could not be committed`/`outside the KV region`/`refusing to flip`, restored request prompt_n <=512 (cache hit) against >=16384 for the no-window reference, and identical greedy hash.  `MANIFESTS.md` gate 19 / per-block row and `scripts/README.md` updated.

**Validation (tree `42078957f5d2e2ed31a034f92b5c5f887795e000`, derived tip `a83ac4f17`, release `v20-9c6a37dab-r631`).**  `scripts/gate-kv-window-split.sh` **PASS** (3/2/1-device, uneven split, MTP, c=1048576 and fit arms; the padded 8192 multi-device commit fits every arm).  `scripts/gate-kv-residency.sh --window-only` **PASS** gfx1201: selftest, window arms `wref == wres == wspill be904e86f248` (wspill host 64 MiB after the debug fix), restore arm held 27546 MiB / restored 24392 tokens / ref `605ada875848` == restored `605ada875848` / 0 refused writes, stage arms `865b41ce941e`, sstale request 1 `10cb3f2e2d08` / request 2 `840dcf2d9f8c`, faults 0, journal clean.  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, Windows portability, macro brace-init, credit 0 debt, rung 0 unexplained / 0 moved / 2 new env mentions in the block scan, hub churn 0, system headers, tree hygiene, closure 9 within ratchet 32, syntax 74 within ratchet 76, numeric policy OK); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `test-kv-cache` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence 4B 3-GPU tensor `100 chars sha=1c5d32ac537d` (A/B equal to r630).  Cross-arch: gfx1100 (`fingon`) whole-set `all` build rc 0, `test-kv-cache` PASS, coherence 9B Q8_0 `116 chars sha=0fcee4c7c9cb` == r630, and `scripts/gate-kv-residency.sh --window-only` **PASS** with `MODEL_WIN=Qwen3.5-9B-Q8_0` (4B absent there): restore arm held 15732 MiB / restored 24392 tokens / ref `6cdf9720a759` == restored / 0 refused writes, window arms `cc364f167028`, stage `865b41ce941e`, sstale request 2 `81eb31796938`, faults 0, journal clean; gfx1151 (`halo`) whole-set `all` build rc 0, `test-kv-cache` PASS, coherence 4B `111 chars sha=7e6229b260f6` == r630 (the VRAM-holder gate was not run on `halo`: APU shared pool, and the 27B IQ3_S stage-server model is absent there).

**Records.**  `release.json` `v20-9c6a37dab-r631` (base `9c6a37dab`, 20 official + 1 temporary = 21 default, tree `42078957f5d2e2ed31a034f92b5c5f887795e000`, derived tip `a83ac4f17`); `patches/0014-...patch` (amended block message r631), `patches/0015..0300` (line offsets from the amended 0014), `rdna-boosts-all.patch`; `patches/README.md` 261225.003; `INVARIANTS.md` r631; `CONTRIBUTORS.md` (`@briansp2020`, PR #634, `register`); `MANIFESTS.md` gate 19 + per-block row; `scripts/README.md`; `scripts/gate-kv-residency.sh`; `benchmarks/2026-12-25-pr634-kv-window-restore.md`; `archive/work/pr-634-kv-window-restore-r626/`; block `0014`.

## 261225.002 (r630) -- release actions: tag/push, fork refresh, issue #635 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `b6c222c0d5a00262e7705e241c99f595535d818b` on `main` tagged annotated `v20-9c6a37dab-r630` and pushed to `origin main` + tag.  Tag-triggered `Release patch set` and both `Validate delivery set` runs were `in_progress` at record time.  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `3c2be40b3f838608a71f650c6da267d0659b1bf7` match, applied tip `4d5c4245b` == `release.json.tip`, whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, coherence and canonical prefill-logit `0.000000 / 100.000 %` PASS, and force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms branch tip `4d5c4245bec5412d9f325e04d640ce2b5cc5e458` and tree `3c2be40b3f838608a71f650c6da267d0659b1bf7`).  Issue #635 answered (without em dashes) at https://github.com/stew675/llama-cpp-rdna-boosts/issues/635#issuecomment-8058185738 and closed as completed.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` after the tag reported `4 missing, 0 stale, 0 module-coverage, 0 unverifiable, 2/6 present` for `v20-9c6a37dab-r630` (moving tags still on the r629 digest; immutable `full-rocm-10.2-9c6a37dab`, `full-rocm-10.2-v20-9c6a37dab-r630`, `rocm-10.2-v20-9c6a37dab-r630` and module coverage pending).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.001 (r630) -- issue #635 fixed (block 0014): invalidate the overlapped KV stage mirror when a batch rewrites spilled cells; release `v20-9c6a37dab-r630` prepared (not tagged/pushed)

**Finding (GitHub issue #635, `@katalystnord`).**  With `--kv-window`, a second long prompt in the same server could be answered from the first prompt's bytes.  Reproduced pre-fix here on Linux gfx1201 / ROCm 10.2, Qwen3.8-27B UD-IQ3_S, 1 GPU, `-c 32768 --kv-window 2048 -ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 512`, one `llama-server`, two greedy `/completion` requests with `cache_prompt: false` (10 280 then 10 261 prompt tokens, the second prompt's lighthouse code `willow-57` vs the first's `cedar-41`): pre-fix default answered `cedar-41` while `LLAMA_KV_STAGE=0` answered `willow-57`; after the fix both answer `willow-57`.  The overlapped stage's pinned mirror was filled only on a spill-boundary advance and never invalidated when a batch rewrote a cell inside the already-spilled prefix; `ggml_cuda_kv_stage_dirty()` existed but had no caller, and `grow_cells` cleared `dirty` after the first tensor, so the other tensors' existing prefixes were never refreshed.  `set_rows` batch writes, tensor setters/memsets, `clear`, stream copies and the K-shift graph all bypassed invalidation.

**Fix (block `0014` only; no new env var, option, define or block).**  `llama_kv_cache_context::apply()` passes the batch's lowest written cell (`first_written`) into `grow_regions`; a new stage `note_write` hook compares it per region tensor against `first_cell * nb1 < lead_bytes`.  A hit marks the mirror dirty, bumps its content generation and sets `kv_stage_batch_writes_spill`, so `grow_cells` skips the fill, `stage_begin` declines and reads the region in place (no slot is served), and the next clean batch refreshes the whole mirror to each tensor's current `lead_bytes` before filling.  `ggml_cuda_kv_stage_mirror_refresh()` now sizes/copies to `lead_bytes` (covering bytes spilled while dirty), honours `LLAMA_KV_STAGE_MIRROR_FAULT`, and `grow_cells` clears `dirty` only after all tensors succeed.  Region tensor writes (`set_tensor`, `set_tensor_2d`, `memset_tensor`), region `clear`, region `cpy_tensor`, and the K-shift graph input (`set_input_k_shift` via a `dirty_buffer` hook) mark the mirror dirty; the Meta (row-split) path is skipped because the stage is declined there.

**New gate coverage (`scripts/gate-kv-residency.sh`, r630).**  The stage section now also runs the stage across TWO REQUESTS on the reporter's model (`MODEL_STAGE_SERVER`, default Qwen3.8-27B UD-IQ3_S; `sstale_ref` = `LLAMA_KV_STAGE=0`, `sstale_res` = default + `LLAMA_KV_STAGE_DEBUG=1 LLAMA_KV_STAGE_VERIFY=1`): both requests must equal `sstale_ref`, the two prompts must have different answers, both must be past the 2048-cell window, and `sstale_res` must show `staged N>0`, `faults 0`, `bad 0`, clean GPU journal.

**Validation (tree `3c2be40b3f838608a71f650c6da267d0659b1bf7`, derived tip `4d5c4245b`, release `v20-9c6a37dab-r630`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, Windows portability, macro brace-init, credit 0 debt, rung 0 unexplained / 0 moved / 0 new, hub churn 0, system headers, tree hygiene, closure 9 within ratchet 32, syntax 74 within ratchet 76, numeric policy OK); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `test-kv-cache` PASS; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; coherence Qwen3.5-4B Q8_0 3-GPU tensor `111 chars sha=7e6229b260f6`; `gate-kv-residency.sh --window-only` **PASS** on gfx1201 (selftest + window arms, stage arms `sref == shsa == ship 865b41ce941e`, new sstale request 1 `10cb3f2e2d08` / request 2 `840dcf2d9f8c` ref == stage, `staged N>0`, `faults 0`, `bad 0`, GPU journal clean).  Cross-arch: gfx1100 (`fingon`) build rc 0 and `gate-kv-residency.sh --window-only` **PASS** (same stage 70k hash `865b41ce941e`; sstale request 1 `10cb3f2e2d08`, request 2 `81eb31796938` ref == stage, `staged N>0`, `faults 0`, `bad 0`, journal clean); gfx1151 (`halo`) build rc 0, `test-kv-cache` PASS, coherence 4B Q8_0 `7e6229b260f6` (the reporter's 27B model is not present on `halo`, so its two-request stage arm was not run there).

**Records.**  `release.json` `v20-9c6a37dab-r630` (base `9c6a37dab`, 20 official + 1 temporary = 21 default, tree `3c2be40b3f838608a71f650c6da267d0659b1bf7`, derived tip `4d5c4245b`); `patches/README.md` 261225.001; `INVARIANTS.md` r630; `CONTRIBUTORS.md` (`@katalystnord`, issue #635, `register`); `scripts/README.md` / `MANIFESTS.md` gate notes; `benchmarks/2026-12-25-issue635-kv-stage.md`; `archive/worklog/WORKLOG-20261224.md` (2026-12-24 roll-over); block `0014`.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
