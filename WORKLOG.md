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

## 261225.039 (campaign `wip/nemochonk-prefill`) -- NemoChonk prefill campaign seeded on new branch; baseline, P1 sparse attention, P2 filtered indexer, P3 expert batching, P4 MXFP4 expert kernel, P5 GDP, P6/P7 overhead and closeout

**Campaign seeded.** Created branch `wip/nemochonk-prefill` from `main` and added a self-contained WIP campaign under `wip/nemochonk-prefill/` (`README.md`, `PLAN.md`, `HANDOVER.md`), with a row in `wip/CAMPAIGNS.md`.  No `patches/` artifact, option, default or release file changed; this is docs/WIP only, so no delivery gate is owed.

**Baseline recorded from local R9700 / ROCm 10.2 measurements on the Q8_K_XL model** (54 GiB: 47.92 GB MXFP4 routed experts, BF16/F32 dense trunk; 28 MoE layers, 32 GDP layers, 8 DSA/MQA layers top_k 2048): `pp8192` 1,919 t/s at `-ub 2048` -> **2,789 t/s** at `-ub 8192`; `pp32768` 1,748 -> **2,480 t/s**; `ROCBLAS_USE_HIPBLASLT=0` pin drops `pp8192 -ub 8192` to 1,412 t/s (393 dense BF16 tensors / 7.9 GiB on the exact-order FP32-FMA path; `GGML_CUDA_MMB_BF16_LEGACY=1` 2,728 t/s is lossy diagnostic only); `GGML_CUDA_GDN_CHUNKED=0` 1,341 and `GGML_CUDA_GDN_CHUNKED_BF16=0` 1,271; `GGML_CUDA_DISABLE_MMQ_ROUTED=1` 1,409.  Long-context 131K/297K baseline and per-op profile are STEP 0.

**Plan priorities.** P0 baseline/instruments/censuses (no code); P1 true sparse top-k attention (stop dense `[n_kv,T]` mask + dense FA over all KV cells; `kv_rows` currently excluded for NemoChonk); P2 exact filtered indexer + ordered top-k (stop full `[n_kv,T]` score rows); P3 expert batching / large-ub or layer-major prompt-pass amortisation + copy overlap; P4 RDNA4 tiled MXFP4 grouped expert kernel (exact MMB MXFP4 is RDNA3.5-only); P5 GDP rectangular state/fused projections/conv/Householder-3 chunk; P6 remaining dense/shared/wide-residual overhead; P7 long-context residency tuning and closeout.  Independent work only; no external engine source code used or referenced.  Record: `wip/nemochonk-prefill/{README,PLAN,HANDOVER}.md`.

## 261225.038 (r646) -- local Podman cleanup: prune stale external buildah working containers and their pinned intermediate images

**Context.**  `main` was fast-forwarded from `0c6b6600` to r646 (`d507e253`) before this change.  The manual
cleanup on `radiance` (2026-12-25) removed 107 stale external buildah working containers (Nov/Dec) and 86 old
images, reclaiming ~44 GiB (container overlay 181 GiB -> 137 GiB; `/home` available 518 -> 561 GiB).  The
root cause was that every `podman build` leaves ~22 external buildah working containers behind
(`podman ps -a --external`, names ending `-working-container[-N]`), which pin old build-stage images; plain
`podman image prune -f` only removes untagged leaves and silently skipped those pinned intermediates, so the
old `--prune` path appeared to succeed while disk grew.

**Changes (no patch artifact or release change; the existing r646 tag predates this commit).**

- New `scripts/cleanup-podman.py`: skips if another podman/buildah build is active (scans `/proc` for
  `podman build`, `buildah bud|run|commit`, or `buildah-oci-runtime`); removes stale external
  `-working-container` containers; removes every unused untagged image child-before-parent with `podman rmi -i`
  (never `-f`), keeping tagged images and every image referenced by a remaining container.  `--dry-run`
  prints the plan; cleanup errors are warnings (the push already succeeded); the base images and ccache store
  are untouched.
- `scripts/build-containers.sh`: `--prune` now calls `cleanup-podman.py` on Podman after untagging the built
  `$IMAGE` tags and before the existing `image prune -f`; the prune comment names the stale-container leak.
- `CONTAINERS.md` Cleanup section and `scripts/README.md` rows for `build-containers.sh` and
  `cleanup-podman.py` updated.

**Checks.**  `python3 -m py_compile scripts/cleanup-podman.py`, `bash -n scripts/build-containers.sh`;
`cleanup-podman.py --dry-run` on the live host correctly skipped with the active r645 build running; a
fake-engine test verified stale working containers are removed, non-working-container external containers
are preserved along with their referenced images, tagged images and their dependency closure are kept, the
leaf->parent removal order is used, and `--dry-run` issues no `rm`/`rmi`; `git diff --check` clean.  No patch
or `release.json` change, so `validate-set.sh`/release gates are not owed and no new release is created.

## 261225.037 (r646) -- release actions: tag/push, fork refresh, PR #651 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `188ed7f3` on `main` tagged annotated `v20-9c6a37dab-r646`
(`git ls-remote origin refs/tags/v20-9c6a37dab-r646` -> `84fe5069dd7eb6232fedbe7157575d27192f480e`)
and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base
`9c6a37dab`, tree `6cc48f23d5198bdef67a78c743e401f9415978cf` match, applied tip `980a905a3` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api
repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip
`980a905a383c93b2d935a4969fe62cf16c3f335d` and tree
`6cc48f23d5198bdef67a78c743e401f9415978cf`.

**PR reply.**  Contributor PR #651 answered with the assessment, integration adaptations, Linux
validation and release pointers, and closed as completed (integrated, not merged):
https://github.com/stew675/llama-cpp-rdna-boosts/pull/651#issuecomment-8083983463

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r646` (missing
`full-rocm-10.2-v20-9c6a37dab-r646`, `rocm-10.2-v20-9c6a37dab-r646` and module coverage; moving tags
still on digest `a2a6852bb596`).  The off-host radiance worker (`scripts/container-watch.sh`) builds
them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.036 (r646) -- PR #651 integrated (blocks `0007` + `0011` + `0013`): RDNA4 router + shared-expert-down co-launch extended to Q5_0/IQ4_NL down, BF16 routers and T=1..4; release `v20-9c6a37dab-r646` prepared

**Assessment (contributor PR #651, `@zhq445078388`, base r635).**  Sound, exact extension of the RDNA4
router + shared-expert-down co-launch (PR #608).  `GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN` now admits
`Q5_0`/`IQ4_NL` down weights, `BF16` routers and `T=1..4` token columns, strictly on `n_experts == 512`
(256-expert models remain inert); one-warp down launches (`Q5_0`, `IQ4_NL`, long-K `Q8_0`) pack 8
logical down blocks per 256-thread block (one per warp, barrier-free `if constexpr (nwarps > 1)` body
with a per-warp block-bounds guard) and the combined grid takes one returning pad block when
`ggml_cuda_grid_stall_pad()` fires.  New default-ON kill switch
`GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT=0` restores `{Q8_0 down, F32 router, T==4, 512 experts}`; the
parent `_SHEXP_DOWN=0` / `ROUTER_TOPK=0` still stand the co-launch down.  The change is bit-identical
(same kernels, one launch): the contributor's Windows 2x R9700 shadow comparator read `down 0, router 0`
on all four new regimes and their arms remain theirs.

**Placement / adaptations.**  Based on main after the upstream worker commit `0c6b6600` (builder
system changes pulled in; `scripts/README.md` auto-merged, record ids shifted to `.036`/`.037`).  No
block added, renumbered or retired: block `0007` carries the `mmvq-ksplit-body.inc` `nwarps == 1`
`tid`/barrier changes; block `0011` carries `ggml-cuda-try-fuse.cu`'s extended matcher, `mmvq.cu`'s
type-templated co-launch kernel / 1-warp packing / check mode / pad call, and the new
`tests/test-router-shexp-plan.cpp`; block `0013` registers the test in `tests/CMakeLists.txt` beside
`test-moe-kq` (the r645 CMake context was adapted).  `DIAGNOSTIC.md` §7.4 gains
`GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT` and the expanded `_SHEXP_DOWN` row; numeric register row
`r646-router-shexp-ext` (exact, base PPL 4.2916); `scripts/gate-router-topk.sh` (gate **76**) extended
with the Q4_K_XL legacy arm (`--n-cpu-moe 42`) and a GSQ-RCO-IQ3_S BF16/IQ4_NL/T=1..4 arm
(`--n-cpu-moe 24`); `scripts/README.md` and `MANIFESTS.md` updated; submission archived under
`archive/work/pr-651-router-shexp-ext-r635/` (+ `RESOLUTION.md`), benchmark record
`benchmarks/2026-12-25-pr651-router-shexp-ext.md`, `CONTRIBUTORS.md` row (`@zhq445078388`, PR #651,
`register`), `patches/README.md` 261225.036, `INVARIANTS.md` r646.

**Validation (tree `6cc48f23d5198bdef67a78c743e401f9415978cf`, derived tip `980a905a3`, release
`v20-9c6a37dab-r646`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match,
checksums/counts, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained / 1 new env
`GGML_CUDA_ROUTER_TOPK_SHEXP_DOWN_EXT`, hub churn 0, numeric register 35 rows, credit 65 handles / 237
rows / 0 debt, Windows/header/hygiene clean); whole-set `all` build rc 0 on gfx1201 / ROCm 10.2;
`test-router-shexp-plan` PASS (5760 admission + 120 block-partition checks) and `--falsify` RC=1;
hardware shadow comparator (`GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1 GGML_CUDA_DISABLE_GRAPHS=1`) `down 0,
router 0` on both devices for GSQ-RCO-IQ3_S (MTP-3 T=1..4 and No-MTP T=1) and Q4_K_XL (MTP-3 T=1..4),
1000 co-launched / 0 declined; extended gate **76 PASS** (Qwen3.6 256-expert inert `80343937fde1`;
Q4_K_XL default == `EXT=0` == `SHEXP_DOWN=0` == `ROUTER_TOPK=0` `f737928faaaa`; GSQ-RCO-IQ3_S default
== `EXT=0` == `SHEXP_DOWN=0` == `ROUTER_TOPK=0` `6f4198bf28fe`, T=4/T=1 BF16 folds, extension
co-launch fires by default and both switches stand it down, check 0 mismatched words per device; GPU
journal clean); `gate-prefill-logits.sh` canonical **0.000000 / 100.000 %**; Qwen3.6 `--ub 4` A/B vs
`GGML_CUDA_ROUTER_TOPK=0` **0.000000 / 100.000 %** (base PPL 5.1495); extension reaching point
GSQ-RCO-IQ3_S 2 devices `-sm tensor -ncmoe 24` ctx128/chunks4/ub4 vs `EXT=0` **0.000000 / 100.000 %**
(base PPL 4.2916); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (q8_0 `7faa30b876f7` + bf16
`9fde951db8b9`, 3-device tensor); MTP Protocol A on Qwen3.6 UD-Q4_K_M 1 GPU (`-n 3000`, bf16 KV,
`draft-mtp n3`) `none == draft-mtp` all axes R `9274 87870767ff66`, P `6827 10f14bdc5bbc`,
C `12881 46a0796cda57`, K `2173 b99f18798b64` (identical to r603); `llama-batched-bench -npl 1,4,8`
rc 0; coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), Qwen3.6 Q8_0 3-GPU
layer `399 chars sha=d589ad909b67`; `gate-grid-stall-pad.sh` PASS (120 `router_topk_moe` pads, pad ==
pad0, journal clean); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS; `check-offline-tests.sh`
PASS (4 environment-exempt, new CTest included); `check-gpu-faults.sh` clean.  Performance on 2x R9700
GSQ-RCO-IQ3_S `-sm tensor -ncmoe 24` MTP-3 n=128: default mean **62.73** vs `SHEXP_DOWN=0` **62.10**
t/s (**+1.0 %**, 3 interleaved reps); `llama-bench` tg128 default 56.41/56.34 vs off 55.76/56.29
(noisy positive); Q4_K_XL MTP-3 flat within noise (31.7/31.8 vs `EXT=0` 31.9/32.0).  Cross-arch:
gfx1100 (`fingon`) whole-set `all` build rc 0 on tree `6cc48f23...`, host plan UT PASS/falsify,
coherence 9B `116 chars sha=0fcee4c7c9cb` default == `EXT=0`; gfx1151 (`halo`) whole-set `all` build rc
0, host plan UT PASS/falsify, coherence 4B `111 chars sha=7e6229b260f6` default == `EXT=0` (both
arches inert).  The contributor's Q5_0 shared-expert-down model has no local equivalent file; their
Windows arm remains theirs and local GSQ-RCO-IQ3_S/Q4_K_XL cover IQ4_NL/Q8_0 down and BF16/F32 routers.

## 261225.035 (r645) -- container-build worker fixes: immutable tag export, superseded-build abort, held `CI_LOCK`, private validation worktree, 80G ccache, pip retries

**Diagnosis (radiance, 2026-12-25).**  Container builds were taking 2h10m-2h17m and the worker was five
releases behind (`last-built` r640 while r645 was building).  `ccache` was working, not broken: builds whose
tree barely moved hit 99.94-99.95 % (r632/r635/r639, 10-16 min); the long builds were 16.2-16.3 % hit
(r636/r638/r640) or 4.9 % (r642) because a release changed hub headers (`fattn-mma-f16.cuh`, `fattn-common.cuh`,
`fattn-tile.cuh`, `ggml.c`) and invalidated most of the ~3,654 compile calls.  The container cache was pinned at
`20.0 / 20.0 GB (99.91 %)` (19 GB on disk, 65 cleanups in r640) because one eleven-arch object set is ~18.6 GiB,
so it could retain only the last tree.  Four separate faults compounded it: (1) the watcher ran build scripts
from the shared delivery checkout, so at 18:21 a concurrent checkout/pull to `main` changed `release.json` from
r641's tree `e442d7e0` to the r642-prep tree `109c8c1e` mid-apply and r641 failed in 84 s; (2) the validation
cron's `flock -n "$CI_LOCK" true` released the lock immediately, so at 21:00:01 validation and the 21:00:04
container watcher both started and validation held all 16 cores for 40+ min (the installed `~/bin` validator was
also a stale October copy still running the retired per-block ladder); (3) the watcher ran a superseded build to
completion rather than picking up a newer tag (r642 burned 136m51s while r643-r645 queued); (4) r642 then failed in
the final `full` stage on a `files.pythonhosted.org` `pip` read timeout after compiling the image.

**Changes (no patch, `release.json` or tag change; no new release).**

- `scripts/container-watch.sh`: resolve the tag to its commit and export it with `git archive` into a private
  `$STATE_DIR/src-<tag>.*` tree (removed on exit / abort) and run that tree's `build-containers.sh`; it never
  checks out the shared delivery repo.  While a build runs, re-fetch tags every `SUPERSEDE_POLL` s (default 60)
  and abort the build's process group (`set -m`) as soon as a newer release tag exists, logging the supersede
  without recording a failure or filing an issue (`SUPERSEDE_ABORT`, default 1; defaults to 0 for `FORCE_TAG`
  unless set explicitly).  Updated the `--prune`/ccache comment.
- `scripts/validate-gpu.sh`: hold the container watcher's `CI_LOCK` for the whole run (`exec 8>"$CI_LOCK"` +
  `flock -n 8`) so a validation run and a container build cannot start in the same minute; materialise the rev in
  a private `git worktree add --detach` under `$RUN/delivery` and run scripts/gates from it, leaving the shared
  delivery checkout untouched (worktree removed by an EXIT trap).
- `.devops/rdna-rocm.Dockerfile`: `CCACHE_MAXSIZE` 20G -> **80G** (several eleven-arch tree sets); the final
  `full` stage's python install now uses `pip --retries 10 --timeout 120` inside a bounded 4-attempt retry loop.
- `CONTAINERS.md` and `scripts/README.md`: current-state text for the export/abort behaviour, held validator
  lock, private validator worktree, 80G cache and pip retries; added the `~/bin/rdna-validate-gpu.sh` reinstall
  line beside the watcher copy.

**Checks.**  `bash -n` on both edited scripts; Dockerfile `RUN` block `sh -n`; an isolated fake-repo/fake-remote
watcher test verified the exported tree, abort-on-newer-tag (process group terminated, no `last-built`, no
`failed-*`, no export left) and a normal success run; a private worktree at `origin/main` ran
`check-rung-file-sets.py` clean (0 unexplained) and was removed; `git diff --check` clean.  No patch artifact
changed, so `validate-set.sh`/release gates are not owed.  Refreshed the installed `~/bin/rdna-container-watch.sh`
and `~/bin/rdna-validate-gpu.sh` copies on radiance so the next cron passes use the fixed scripts.

## 261225.034 (r645) -- release actions: tag/push, fork refresh, PR #649 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `5d32b43e` on `main` tagged annotated `v20-9c6a37dab-r645`
(`git ls-remote origin refs/tags/v20-9c6a37dab-r645` -> `56192b19008bd7522972de67f5f32e1b76d4f38f`) and
pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base
`9c6a37dab`, tree `cd119120c10d797ff2220a0c9b42c5d0b7c74718` match, applied tip `92a01033c` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api
repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip `92a01033ca57fb8da4a283069c20b25530fda5dd`
and tree `cd119120c10d797ff2220a0c9b42c5d0b7c74718`.

**PR reply.**  Contributor PR #649 answered with the assessment, integration adaptations, Linux
validation and release pointers, and closed as completed (integrated, not merged):
https://github.com/stew675/llama-cpp-rdna-boosts/pull/649#issuecomment-8082501827

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r645` (missing
`full-rocm-10.2-v20-9c6a37dab-r645`, `rocm-10.2-v20-9c6a37dab-r645` and module coverage; moving tags
still on digest `a2a6852bb596`).  The off-host radiance worker (`scripts/container-watch.sh`) builds
them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.033 (r645) -- PR #649 integrated (blocks `0006` + `0012` + `0013`): exact INT8-WMMA routed Q5_0 / Q8_0 experts; release `v20-9c6a37dab-r645` prepared

**Assessment (contributor PR #649, `@zhq445078388`, base r635).**  Sound, exact extension of the RDNA4
exact INT8-WMMA routed-expert path (`mmq-moe-kq-f16.cu`): `Q5_0` (22 B/block, signed 5-bit code + `qh`,
2-byte aligned odd/even loads) and `Q8_0` (34 B/block) join the 128-K `mkqi_iq128_*` kernels for
standalone `MUL_MAT_ID` and the fused gate+up+SwiGLU triple at J=32/J=64.  The dequant emits exact signed
int8 codes and the per-32 half scale, and accumulates in MMQ's order `((float) iacc * ws) * yda`; the Q5_0
`qh` lane selection, odd-block 22/34 B offset arithmetic and Q8_0 scale indexing all match canonical ggml.
`mkqf_weight_aligned` additionally requires `nb[1]`/`nb[2]` multiples of `ggml_type_size` (block-aligned row
stride).  Default ON on RDNA4 behind `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` (also honours `GGML_CUDA_MOE_KQ_F16_GLU=0`
and `GGML_CUDA_MOE_KQ_F16_J64=0`), inert on gfx1100/gfx1151 and non-HIP; no hub header touched.

**Placement / adaptations.**  Patch applied cleanly on the r644 tree (`git apply --whitespace=error`).
Folded into existing blocks, no block added/renumbered/retired: block `0006` carries the kernel, the routed
`Q5_0`/`Q8_0` `test-backend-ops` cases (`gemm.cpp`, `fusion.cpp`: 8 experts / 4 used, broadcast and per-slot
`src1`, skipped slots, J=32/J=64) and the standalone CPU host oracle `tests/test-moe-kq-i8-q50-q80.cpp`; block
`0012` carries the `mmq.cu` call-site comment updates naming Q5_0/Q8_0; block `0013` registers the host test
in `tests/CMakeLists.txt` beside `test-mtp-helpers` (where the submission placed it).  Added `DIAGNOSTIC.md`
§53 row/bullet, `ENVIRONMENT.md` §53 pointer, `CONTRIBUTORS.md` row (`@zhq445078388`, PR #649, `register`),
numeric rows `r645-moe-kq-i8-q80` / `r645-moe-kq-i8-q50` (exact), `MANIFESTS.md` per-block row,
`patches/README.md` 261225.033, `INVARIANTS.md` r645, benchmark record
`benchmarks/2026-12-25-pr649-moe-kq-i8-q50-q80.md` and archived submission
`archive/work/pr-649-moe-kq-i8-q50-q80-r635/` (`RESOLUTION.md`).  The PR's Qwen3.8-Flash-Next Q4_K_M file is
not local; reaching points were Qwen3.6-35B-A3B Q8_0 (all routed experts Q8_0) and a Q5_0 requant of Ling
3.0 tiny (`llama-quantize --allow-requantize --pure ... Q5_0`, sha256 `d7b36ee4d365...b1ec291`) placed at
`/llm/models/Ling/3.0-tiny/Q5_0/`.

**Validation (tree `cd119120c10d797ff2220a0c9b42c5d0b7c74718`, derived tip `92a01033c`, release
`v20-9c6a37dab-r645`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match,
checksums/counts, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained, hub churn 0,
numeric register 34 rows, checks 10-14 clean); whole-set `all` build rc 0 on gfx1201 / ROCm 10.2;
`test-moe-kq-i8-q50-q80` PASS and `--falsify` RC=1; `test-backend-ops -b ROCm0 -o MUL_MAT_ID` **1805/1805**
and `-o MUL_MAT_FUSION` **2113/2113**; prefill-logit A/B against both the pre-change r644 base and the
same-binary `GGML_CUDA_MOE_KQ_I8_Q50_Q80=0` arm **0.000000 / 100.000 %** on Qwen3.6-35B-A3B Q8_0 (3 devices
`-sm layer`, ctx 512 / 4 chunks / ub 512, base PPL 5.1403) and Ling Q5_0 (1 device, base PPL 13.1209, pin
`ROCBLAS_USE_HIPBLASLT=0`); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `MOE_KQ_CENSUS`
non-vacuous and switch-suppressed (Qwen3.6 Q8_0 `f16=28/28/22 f16_declined=0 f16_glu=14/14/11` over 3 devices,
`=0` `f16=0 f16_declined=28/28/22 f16_glu=0`; Ling Q5_0 `f16=44 f16_glu=22`, `F16_GLU=0` `f16_glu=0`);
coherence unchanged from r644 (`d589ad909b67` Qwen3.6 Q8_0 3-GPU layer, `a033fe7a03f7` Ling Q5_0); MTP
`none == draft-mtp == off` (`84b2eff89485`, acceptance 0.71233); `llama-batched-bench -npl 1,4,8` TG neutral;
`llama-bench -p 2048 -n 0 -r 3 -ub 512` **+8.8 %** Ling Q5_0 (11065.38 vs 10171.04 t/s) and **+7.0 %**
Qwen3.6 Q8_0 3-GPU layer (4915.15 vs 4593.51 t/s); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS;
`check-credit.sh` PASS (65 handles / 236 rows / 0 debt); `check-offline-tests.sh` PASS (4 environment-exempt);
cross-arch gfx1100 (`fingon`) whole-set `all` build rc 0, host oracle PASS/falsify, coherence 9B
`9adcfd3b3464` default == `=0`; gfx1151 (`halo`) whole-set `all` build rc 0, host oracle PASS/falsify,
coherence 4B `fc101fa708d3` default == `=0` (both arches inert).

## 261225.032 (r644) -- release actions: tag/push, fork refresh, PR #648 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `913d2209` on `main` tagged annotated `v20-9c6a37dab-r644`
(`git ls-remote origin refs/tags/v20-9c6a37dab-r644` -> `ae35029a7390182bd331901d4ec4102098ce1248`) and
pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base
`9c6a37dab`, tree `9fb31398b55bbca427550f899860226bde93f4b8` match, applied tip `a20a3e4ed` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api
repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip `a20a3e4edc739d31f848e33670e9df171e172ae4`
and tree `9fb31398b55bbca427550f899860226bde93f4b8`.

**PR reply.**  Contributor PR #648 answered with the assessment, integration adaptations, Linux
validation and release pointers, and closed as completed (integrated, not merged):
https://github.com/stew675/llama-cpp-rdna-boosts/pull/648#issuecomment-8081798064

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r644` (missing
`full-rocm-10.2-v20-9c6a37dab-r644`, `rocm-10.2-v20-9c6a37dab-r644` and module coverage; moving tags
still on digest `a2a6852bb596`).  The off-host radiance worker (`scripts/container-watch.sh`) builds
them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.031 (r644) -- PR #648 integrated (blocks `0000` + `0004` + `0007` + `0012`): V3 derived KQ mask for non-unified multi-stream KV caches; release `v20-9c6a37dab-r644` prepared

**Assessment (contributor PR #648, `@zhq445078388`, base r635).**  Sound, exact mechanism: non-unified
multi-stream KV caches (`-np > 1` without `--kv-unified`) previously forced V3 derived KQ masks off
(`n_stream == 1`), keeping the dense `n_kv x n_tps` F16 kq mask in the compute reserve (e.g. the
submission's 131K `-np 2` 712.87 -> 431.84 MiB on gfx1201).  The PR derives one compact
`cell_pos`/`tok_lo`/`tok_hi` descriptor per stream, selects it in the MMA/tile FA kernels with
`kq_derived_t::for_sequence()` and a per-stream kq-block bitmap, and gates the predicate on the active
contiguous `sinfo` stream range matching `get_n_stream()`, equal tokens per stream with `n_tps > 8`,
one sequence per stream in increasing stream order and degenerate 2-D ext.  `LLAMA_KQ_MASK_DERIVED_MULTISTREAM`
(default ON, `=0` kill switch) restores the old gate everywhere; the `DENSE_ONLY` causal adjustment
matches the packed fill.  The submission's Windows R9700 arms remain theirs.

**Adaptations / placement.**  Combined with r640 PR #644's derived-bitmap reuse (the PR was cut on
r635): the reuse key now carries `n_streams`/`n_d_streams` and the total per-stream word count; the
FA launch uses grid `(n_blocks, n_streams, 1)` and a per-stream kernel bitmap.  Folded by layer/line
ownership into existing blocks `0000` (FA kernel/header/inline predicate helper), `0004` (reuse
state/function, GQA-6 fold, RDNA4 prefill guard), `0007` (`ggml_flash_attn_ext_add_kq_derived`
stream-dimension asserts) and `0012` (llama-kv-mask predicate/fill, graph/context/resolve wiring,
standalone host test + CMake entry); no block added, renumbered or retired.  Registered
`tests/test-kq-derived-multistream.cpp` in `tests/CMakeLists.txt` (closing the submission's `F-6`);
kept `F-1` small `n_tps <= 8` slack fallback, `F-2` pre-existing DSpark/DFlash `block_uniform` SWA
gap (draft-quality only) and `F-4` 1D CPU derived reference as documented limitations.  Added gate
**89** `scripts/gate-kq-mask-derived-multistream.sh`, `DIAGNOSTIC.md` §8 row, numeric register row
`r644-kq-derived-multistream`, `CONTRIBUTORS.md` (`@zhq445078388`, PR #648, `register`), benchmark
record `benchmarks/2026-12-25-pr648-kq-derived-multistream.md`, archived submission
`archive/work/pr-648-kq-mask-derived-multistream-r635/` (`RESOLUTION.md`), `patches/README.md` 261225.031
and `INVARIANTS.md` r644.

**Validation (tree `9fb31398b55bbca427550f899860226bde93f4b8`, derived tip `a20a3e4ed`, release
`v20-9c6a37dab-r644`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match,
checksums/counts, closure 9 within ratchet 32, syntax 74 within 76, rung 0 unexplained / 3 new, hub churn
code-only on `common-context.cuh`/`fattn-common.cuh`/`fattn-mma-f16.cuh`, Windows/macro-brace/system-header/
hygiene clean, numeric register 32 rows, credit 235 rows / 0 debt); whole-set `all` build rc 0 on
gfx1201 / ROCm 10.2; `gate-prefill-logits.sh --record --ab "LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0"
--model Qwen3.5-4B-Q8_0 --ctx 128 --chunks 4 --ub 128 --extra "-np 2"` **-0.000001 / 100.000 %**
(base PPL 11.0015); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (base PPL unchanged);
`test-backend-ops -o FLASH_ATTN_EXT` **8047/8047 PASS** and `-p derived=1` PASS; gate **89** **PASS**
(host oracle + falsify; server `-np 2 --no-kv-unified -c 4096 -ub 512` default resolves multi-stream
derived, kill switch logs the old multi-stream disable, ROCm0 compute buffer **56.16 vs 58.34 MiB**, two
concurrent same-seed greedy completions byte-identical, GPU journal clean); gate **85** **PASS** on
gfx1201 (derived reuse census `FA_KQ_DERIVED_CENSUS calls=8 built=1 reused=7` with reuse key extended,
kill switch declines every call, `MUL_MAT q4_K` and derived `FLASH_ATTN_EXT` op matrix both arms, width
probe identical hashes, DFlash `9c7d38614880` identical); `check-shlib-symbols.sh` 16/16 PASS;
`check-gen-docs.sh` PASS; `check-offline-tests.sh` PASS (4 environment-exempt); `check-credit.sh` PASS;
coherence Qwen3.5-4B Q8_0 1-GPU and 3-GPU `-sm tensor` `100 chars sha=1c5d32ac537d`.

## 261225.030 (r643) -- validation, release actions (tag/push, fork refresh), issue #653 reply/close; container publish on the radiance worker owed

**Validation (tree `cd2f2eeb625f57f1f9899ff8e5d1bfd5172f1122`, derived tip `13c40ae26`, release `v20-9c6a37dab-r643`).** `scripts/validate-set.sh` **PASS** (strict 21/21 fresh-tarball apply, tree match, closure 9 within ratchet 32, block syntax 74 within 76, rung 0 unexplained, hub churn 0, numeric policy 31 rows, credit 0 debt); whole-set `all` build rc 0 on gfx1201 / ROCm 10.2; `scripts/gate-moe-devremap-partial.sh` (gate **88**) PASS on gfx1201 (`16c01822b96f`, `submirror_hits=43 submirror_repairs=443 submirror_fallbacks=0`, all four arms one hash) and gfx1100 (`fingon`, `ed72c371ab6f`, `submirror_repairs=440`); `scripts/gate-host-pool.sh` **60/60 PASS** (`ref 156 chars sha=83d058e8af9c`); `scripts/gate-moe-residency-repro.sh --quick` **PASS** (claim 4/4 + rows-host 4/4 `86b796d314e3`, pressure/trigger agree, `evictions=9152`, acceptance `0.68836`); `scripts/gate-moe-promise.sh --seq-only` **PASS** (`broken=0 repaired=0 stale=2598`, S1/S2 29/29 tokens byte-identical); canonical `scripts/gate-prefill-logits.sh` **0.000000 / 100.000 %** (base PPL unchanged); `scripts/check-shlib-symbols.sh` 16/16; `scripts/check-gen-docs.sh` PASS; `scripts/check-credit.sh` PASS (65 handles / 234 rows / 0 debt). Cross-arch: gfx1100 (`fingon`) fix build + gate 88 PASS and draft 158.2/160.7 t/s vs pre-fix 154.1; gfx1151 (`halo`) whole-set `all` build rc 0, coherence 4B Q8_0 400 chars `sha=fc101fa708d3`. `scripts/check-offline-tests.sh`: all delivery-required tests passed; `test-download-model` failed on a HuggingFace download timeout (300 s) and its dependents `test-llama-context-model`/`test-thread-safety` were Not Run; the four environment-exempt tests (git-lfs/jinja2/torch) remain reported as exempt -- the three failures are network/environment, not a policy mismatch.

**Release actions.** Release commit `9168469d` on `main` tagged annotated `v20-9c6a37dab-r643` (tag ref `eabaed44928327fee646389357ea0a7d4ad06550`) and pushed to `origin main` + tag. `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `cd2f2eeb625f57f1f9899ff8e5d1bfd5172f1122` match, applied tip `13c40ae26` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip `13c40ae260550b642dc5223cd6a69236953202ea` and tree `cd2f2eeb625f57f1f9899ff8e5d1bfd5172f1122`.

**Issue #653.** Replied to `@zbldr` without em dashes with the reproduced mechanism (partial pinned-master sync-free mirror devmap + cold-UVA one-call-late host reads, amplified under MTP verify batches; not the #640 slab/plain fallback or GATHER transport), the block `0008`+`0012` current-routing sub-mirror repair fix, the measured width-1/draft recovery on gfx1201 and gfx1100, the gate 88 and release pointers, the separate compute-buffer accounting note, and closed the issue as completed.

**Containers (owed).** `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r643` (missing `full-rocm-10.2-v20-9c6a37dab-r643`, `rocm-10.2-v20-9c6a37dab-r643` and module coverage; moving tags still on digest `a2a6852bb596`). The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.029 (r643) -- issue #653 fixed (blocks `0008` + `0012`): a PARTIAL pinned-master MoE table repairs misses on the CURRENT routing via the sub-mirror path instead of cold-reading them a call late; release `v20-9c6a37dab-r643` prepared

**Finding (GitHub issue #653, `@zbldr`).**  On a 16 GiB `gfx1101` card with `--moe-cache-mib 576`, `-ncmoe 7 --host-experts pinned` and `--spec-type draft-mtp --spec-draft-n-max 3`, the bounded plain no-slab raw-arena path read -18..-22 % decode against a temporary same-binary route to upstream `ClassLRU` (the delivery leaves upstream dormant; the route was an A/B control only).  The reporter inferred the plain fallback / GATHER transport, but the carrier is `GGML_MOE_DEVREMAP` with cold UVA on a partial pinned host master: the async mirror map encodes every non-resident expert as a cold ID one call BEFORE the residency policy sees the current routing, so an admission-rejected miss is read in place from the pinned host master over PCIe inside the MoE kernel a call late, and a multi-token MTP verify batch multiplies that host read across token warps while promotion lags another call.  `GGML_MOE_DEVREMAP=0` or `MOE_EXPERT_CACHE_COLD_UVA=0` removes the cliff; the #640 slab/plain fallback and `transport_decide` GATHER are not the carrier.  The secondary +359 MiB compute-buffer observation is the delivery cache's scheduler-side host-table input copies vs upstream `llama_moe_cache`'s borrowed compute banks; it is not the speed carrier and is unchanged here.

**Fix (blocks `0008` + `0012`; no block added/renumbered, no new env/option/define; arithmetic unchanged).**  Block `0008` adds `devremap_pinned_partial_repair_locked()` (`table_cold_ok(t) && t.slots < t.n_experts`) and `devremap_submirror_job_locked()`, routes the partial pinned master through the sub-mirror predicate, and excludes it from the async mirror condition.  Block `0012` uses the sub-mirror job predicate in `devremap_prep_locked`/`moe_cache_remap_dev` (and sibling batching), and `devremap_submirror_repair_batch` now emits the pinned cold ID (`slots + expert`) for an admission-rejected miss after running the policy on the CURRENT routing; admitted misses are filled before the GEMM.  A covering host pool keeps the async mirror path and a full identity table keeps in-place serving.  `GGML_MOE_DEVREMAP=0` and `GGML_MOE_DEVREMAP_SUBMIRROR=0` restore the eager path; `MOE_EXPERT_CACHE_COLD_UVA=0` restores fill-every-miss.

**Measured (gfx1201 / ROCm 10.2, Qwen4-35B-A3B UD-IQ4_XS embedded MTP, `-c 8192 -ctk q4_0 -ctv q4_0 -fa on -ngl 99 -ncmoe 7 --host-experts pinned --moe-cache-mib 576`, plain no-slab fallback).**  Pre-fix width-1 decode (`--spec-type none`) 47.2 t/s vs `GGML_MOE_DEVREMAP=0` 76.1 vs temporary upstream-ClassLRU control 77.8; fixed 75.5.  Pre-fix draft `n_max 3` 125.8-126.4 t/s; fixed 127.0-128.2; ClassLRU control 129.5.  On gfx1100 (`fingon`, exact Qwen4-35B-A3B GSQ-RCO-IQ3_XXS shape): pre-fix draft 154.1, fixed 158.2 (n=128) / 160.7 (n=512), ClassLRU control 160.0 / 164.3; width-1 fix 122.8 vs pre-fix 123.4.  Gate **88** `scripts/gate-moe-devremap-partial.sh` PASS on gfx1201 (default/submirror-off/devremap-off/cold-off all `16c01822b96f`, `submirror_repairs=443`, fallbacks 0) and gfx1100 (`ed72c371ab6f`, `submirror_repairs=440`).

**Records / validation.**  Gate **88** added; `DIAGNOSTIC.md` §1.2 rows updated; `MANIFESTS.md` gate 88; `scripts/README.md`; `CONTRIBUTORS.md` (`@zbldr` issue #653 `register`); `INVARIANTS.md` r643; `benchmarks/2026-12-25-issue653-devremap-partial.md`; `patches/README.md` 261225.029.  Whole-set build/gates and release actions recorded in 261225.030.

## 261225.028 (r642) -- link PR #645 implementation into the reopened `wip/moe-cpu-overlap/` campaign; docs-only update

**What changed.**  The `wip/moe-cpu-overlap/` campaign is now linked as the active owner of PR #645's
implementation and follow-up work: its `README.md` gains an implementation-status section with the PR,
release tree/tip, blocks `0001`/`0012`/`0016`, `MOE_CPU_MISS_POOL` default-off switch, gate 87, docs
§69, `GREEDY-PURITY.md` §130, numeric row, benchmark and archived submission links; milestones O0-O4 and
the open questions are updated with what PR #645 covers and what remains open.  `wip/CAMPAIGNS.md`'s
campaign row and the retired-campaign note record the reopening (the original refutation remains in
`archive/work/moe-cpu-overlap/`), `DIAGNOSTIC.md` §1.2's stale "arm does not exist" sentence now points
at `ENVIRONMENT.md` §69, `patches/README.md` links the campaign, and `benchmarks/README.md` gains the
PR #645 assessment entry.  Docs-only change: no patch artifact, no release.json, no gate run owed.

## 261225.027 (r642) -- release actions: tag/push, fork refresh, PR #645 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `a8a1a4c9` on `main` tagged annotated `v20-9c6a37dab-r642` (`git ls-remote origin refs/tags/v20-9c6a37dab-r642` -> `e8361b93b5bc39e35434899769f136acbb0acfc9`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `963235beaf1575c7381f72df42a633e616219c54` match, applied tip `66a9fa776` == `release.json.tip`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip `66a9fa776a64bd3c32e7421ff79d5cb597664277` and tree `963235beaf1575c7381f72df42a633e616219c54`.

**PR reply.**  Contributor PR #645 answered with the detailed assessment (real-text win vs synthetic regression, auto-calibration findings, graph/fault/concurrency hazards, default-off decision, the requested auto-policy direction and remaining `wip/moe-cpu-overlap/` work) and closed as completed (integrated, not merged): https://github.com/stew675/llama-cpp-rdna-boosts/pull/645#issuecomment-8080015894

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r642` (missing `full-rocm-10.2-v20-9c6a37dab-r642`, `rocm-10.2-v20-9c6a37dab-r642` and module coverage; moving tags still present on digest `a2a6852bb596`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.026 (r642) -- PR #645 integrated (blocks `0001` + `0012` + `0016`): CPU-miss MoE expert pool lands OPT-IN, DEFAULT OFF; release `v20-9c6a37dab-r642` prepared

**Assessment (contributor PR #645, `@zhq445078388`, base r635).**  A real new mechanism: pure-C++17
planner/lock-free worker ring/AVX2+scalar quantized dot kernels (`moe-cpu-pool-plan.h`,
`moe-cpu-pool-kernels.h`, `moe-cpu-pool.{h,cu}`), a `< 64 KiB` mapped host doorbell page, per-table
`cpu_ids` delegation in the expert cache, GPU-side `devremap` L2-miss partitioning, fused
`glu_q8`/`red_dst` delegation on `n_tok=1`, and an online PCIe/CPU calibrator; unit test
`tests/test-moe-cpu-pool.cpp`.  Patches applied cleanly to the r642 tree and built on Linux gfx1201.
Measured on gfx1201 / ROCm 10.2, Qwen3.6-35B-A3B UD-Q4_K_M, `-ncmoe 40`, 1024 MiB arena, 1024-token
greedy `prompts/code-python.txt`: `MOE_CPU_MISS_POOL=0` 36.9 t/s TG / 3915 chars
`sha=f319c7f8056b`; opt-in active 44.9 t/s (+21.7 %) / 3805 chars `sha=a3ca4c8b15f5` (greedy
divergence accepted while active).  Arena sweep on the same text: 2/4/8 GiB neutral (45.6/45.6,
57.9/57.8, 76.2/75.5 t/s).  **Findings:** (1) active CPU/GPU arithmetic is intentionally not
greedy-identical — opt-in prefill-logit point ctx128/chunks4/ub8 vs off reads KLD 0.001368 / 98.413 %
(base PPL 7.7226); (2) the auto calibrator is not promotion-safe: it can consume all 4 update windows
during prefill while `avg_rows > batch_dma_max_rows` blocks the DMA stand-down, then freezes a bad
share; it measures batch CPU GB/s not wall-step latency; the host dispatcher parks in `wait_for(5 ms)`
while the GPU spin-waits; synthetic random-token `llama-bench -p 512 -n 1024` regressed -26 %
(off ~50 vs auto 36.8 t/s) and repeated identically with `-v` read 57.9 vs 36.8 (updates 3 vs 1);
explicit `pcie_frac` 0.95 -> 52.1, 0.80 -> 33.2, 0.20 -> 36.8, 0.0 -> 36.8; (3) code-audit risks
recorded in `INVARIANTS.md` r642: captured graphs bake `pcie_frac`/masks with no invalidation on
dormancy/stand-down/fault, a timeout/fault zeroes delegated rows in the current token, one doorbell
page per device is not reentrant across streams/contexts, CPU host-pool reads are not fenced against
pool eviction.  **Maintainer decision (2026-12-25):** accept the mechanism as an **opt-in, default
OFF** implementation of the `wip/moe-cpu-overlap/` direction; greedy purity is intentionally not
guaranteed while active; invite the submitter to pursue the auto-policy oracle (periodic CPU/GPU
sampling or startup CPU benchmark with a GPU-time threshold) and the remaining campaign/graph/fault
work in follow-up PRs.

**Adaptations / placement.**  No block added, renumbered or retired.  Block `0001` carries the new
files + `tests/test-moe-cpu-pool.cpp`/`tests/CMakeLists.txt`; block `0012` carries the
`moe-expert-cache.{cu,h}` and `mmvq-moe.cu` wiring (the r642 engine layer); block `0016` carries the
`ggml-cuda.cu` graph-pass lifecycle hooks.  Default changed to OFF in `moe_cpu_pool_parse_config`
(unset/`0` inert; `auto`/`1` enables); removed the unused `moe_cpu_pool_arena_active` helper and
renamed `cv_work_`/`workers_`/`worker_loop` to keep closure at 9; added a GCC `fp-contract=off` pragma
around the kernels (the CPU-only GCC build failed the test's AVX2-vs-scalar 0-ULP assertion until
contraction matched clang).  Closure 9 within ratchet 32; block syntax 74 within 76; rung 0
unexplained / 13 new; hub churn 0; numeric register 31 rows; credit 233 rows / 0 debt.

**Gate / records.**  Gate **87** `scripts/gate-moe-cpu-pool.sh`: default and `MOE_CPU_MISS_POOL=0`
arms silent and one greedy hash; opt-in `MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2`
arms, runs batches/jobs > 0 with `gpu_timeouts=0 gpu_overflows=0`, exits 0 with non-empty text
(divergence expected), GPU journal clean; discrete-GPU only (dormant on APU/GTT).  Records:
`patches/README.md` 261225.026; `INVARIANTS.md` r642; `GREEDY-PURITY.md` §130;
`ENVIRONMENT.md`/`DIAGNOSTIC.md` §69; `MANIFESTS.md` gate 87; `scripts/README.md`;
`CONTRIBUTORS.md` (`@zhq445078388`, PR #645, `register`); `scripts/numeric-defaults.tsv`
`r642-moe-cpu-miss-pool` (opt-in, KLD 0.001368 / 98.413 %, base PPL 7.7226);
`benchmarks/2026-12-25-pr645-moe-cpu-miss-pool.md`;
`archive/work/pr-645-moe-cpu-miss-pool-r635/` (`README.md`, patches, `RESOLUTION.md`);
`wip/CAMPAIGNS.md` + `wip/moe-cpu-overlap/README.md` status/remaining-work update.

**Validation (tree `963235beaf1575c7381f72df42a633e616219c54`, derived tip `66a9fa776`, release
`v20-9c6a37dab-r642`).** `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree
match, checksums/counts, closure 9 within ratchet 32, syntax 74 within 76, rung 0 unexplained,
hub churn 0, numeric policy OK, credit 0 debt, Windows/macro-brace/system-header/tree-hygiene
clean); whole-set `all` build rc 0 on gfx1201 / ROCm 10.2; `test-moe-cpu-pool` PASS; gate **87**
PASS on gfx1201 (default/off silent hash `e378db26a5fb`; opt-in armed, batches/jobs > 0,
timeouts/overflows 0) and on gfx1100 (`fingon`: default/off `0cc705e2ff62`, opt-in armed and
`e378db26a5fb` — divergence expected); `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16;
`check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; opt-in prefill-logit A/B 0.001368 / 98.413 %; coherence Qwen3.5-4B Q8_0
100 chars `1c5d32ac537d` on 1 GPU and 3-GPU `-sm tensor`; cross-arch: gfx1100 (`fingon`) build rc 0,
gate 87 PASS, coherence 9B Q8_0 101 chars `aa6691ba9089`; gfx1151 (`halo`, APU) build rc 0,
`test-moe-cpu-pool` PASS, coherence 4B 100 chars `1c5d32ac537d` (gate 87 is discrete-only: the pool
is dormant on the integrated/GTT arena, halo has no `UD-Q4_K_M` file).  GPU journal clean over the
local gate 87 arms.  *(Note: one parallel gate-87 + prefill-logit run on gfx1201 aborted the gate's
explicit-off arm under GPU contention; re-run alone PASS; gates are never run in parallel.)*

## 261225.025 (r642, untagged) -- whitespace cleanup of apply warnings across blocks 0000/0001/0003/0006/0012; release `v20-9c6a37dab-r642` prepared for the next PR (no tag)

**What changed.**  Removed the trailing-whitespace and new-blank-line-at-EOF additions that made `git am` warn in five older blocks: `common-rdna-dev.cuh`, `fattn-rdna.cuh`, `gated_delta_net_chunked_bf16.cu`, `ggml-cuda-instrument.cuh` (0000); `common-rdna-host.cuh`, `ggml-cuda-instrument.cuh` (0001); `fattn-tile-gqa6-fold.cuh`, `quantize-unpack.cuh` (0003); `topk-moe.cu` (0006); `src/llama-kv-region.cpp` (0012).  The intermediate rungs were cleaned in place; the final tree differs from r641 only by the trailing space removed from one blank line in `ggml/src/ggml-cuda/quantize-unpack.cuh`.  The PR #647 added lines introduced none of these warnings.

**Validation / records.**  `scripts/make-patches.sh` regenerated the 21 patches and `rdna-boosts-all.patch`; `scripts/make-release.sh --release v20-9c6a37dab-r642` derived tree `109c8c1ec363abaa9f2010b35a396603c5cadc75` and tip `34a258656`; `scripts/validate-set.sh` PASS (strict 21/21, tree match, closure 9 within ratchet 32, syntax 74 within 76, rung 0 unexplained, credit 0 debt); a fresh `scripts/apply-all.sh` at `9c6a37dab` now emits **zero** whitespace / blank-line-at-EOF warnings.  Fork `rdna-boosts` refreshed and force-with-lease pushed to `34a258656028d9cb48d05384016299c284b23876` (tree `109c8c...`), `gh api` confirmed.  **No tag was cut**: `v20-9c6a37dab-r641` remains the last tag (old tree); the next PR picks up this tree and will be released as `v20-9c6a37dab-r642`.

## 261225.024 (r641) -- release actions: tag/push, fork refresh, PR #647 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `a1c04eb44884166de7b518d06be1975201fdd862` on `main` tagged annotated `v20-9c6a37dab-r641` (`git ls-remote origin refs/tags/v20-9c6a37dab-r641` -> `662e941ba7e80e3749c520e8d2733d3885206bff`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `e442d7e0471545b9507a96eae3b81db015035fbd` match, applied tip `5d8b508e0` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip `5d8b508e0c3c43024c0a6efc925c47a464ed70ae` and tree `e442d7e0471545b9507a96eae3b81db015035fbd`.

**PR reply.**  Contributor PR #647 answered with the assessment, adaptations and release pointers (integrated, not merged) and closed as completed.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r641` (missing `full-rocm-10.2-v20-9c6a37dab-r641`, `rocm-10.2-v20-9c6a37dab-r641` and module coverage; moving tags still present on digest `da04135cb72b`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.023 (r641) -- PR #647 integrated (blocks `0012` + `0018`): `--mmproj-host-weights` keeps the multimodal projector's large weights in host memory while the GPU encodes; release `v20-9c6a37dab-r641` prepared

**Assessment (contributor PR #647, `@Radu0120`, base r636).**  Two commits, sound and exact: (1) generic scheduler-owner controls
`ggml_backend_sched_set_stage_min_tokens` (skips the 512 MiB link-calibration probe, which Windows does not return, issue #97)
and `ggml_backend_sched_set_offload_all` (keeps supported host-weight ops on the device at any batch size, so small encoder
batches do not mix CPU/GPU rounding); (2) `--mmproj-host-weights` / `LLAMA_ARG_MMPROJ_HOST_WEIGHTS` (`--no-mmproj-host-weights`
off form; `host_weights` in `mtmd_context_params`): projector weight tensors >= 256 KiB go to the device's pinned host buffer
type (`ggml_backend_dev_host_buffer_type`), norms/biases stay on the device so layer norms remain fused, and host weights count
as system memory in `mtmd_get_memory_usage`.  Off by default: full GPU offload is faster when VRAM is available and a small
projector's upload buffers can cost more VRAM than its weights; with `--no-mmproj-offload` the flag is a no-op.

**Adaptations.** (1) Scheduler settings are applied only when host weights are active (the submission set them unconditionally
in `mtmd_backends`), so the default path is provably inert. (2) `model.buf` is null-guarded when every projector tensor is large.
(3) Wired `tools/mtmd/debug/mtmd-debug.cpp` and `tools/tts/tts.cpp` in addition to `tools/server/server-context.cpp` and
`tools/mtmd/mtmd-cli.cpp` (TTS is in `mmproj_examples`). (4) Two `-lv 4` censuses added: `load_tensors: ... <N> MiB in <K> large
weight tensors kept in <...Host> (uploaded by the scheduler)` and `mtmd_context: host weights enabled on ... (integrated|discrete):
...`; host weights counted under the CPU device in `mem_weights`; read path checks `ggml_backend_buffer_is_host(cur->buffer)`.
(5) Renamed the private `mtmd_model::buf_host` to `host_weights_buf` to keep block closure at 9 inversions (the name collided
with earlier-block locals/params). (6) Regenerated `tools/{cli,server}/README.md`, added `docs/multimodal.md` text, docs
`ENVIRONMENT.md`/`DIAGNOSTIC.md` §68, gate **86** `scripts/gate-mmproj-host-weights.sh`; no numeric register row (opt-in and
exact relocation). The submission's Windows ROCm 10.3a / 7900 XTX arms remain theirs; the noted `gemma4.cpp:654` unrelated abort
was not evaluated here.

**Placement / gate / records.** No block added, renumbered or retired. Block `0012` carries `ggml/include/ggml-backend.h` +
`ggml/src/ggml-backend.cpp`; block `0018` carries `common/{common.h,arg.cpp}`, `docs/multimodal.md`, `tools/mtmd/*`,
`tools/mtmd/debug/mtmd-debug.cpp`, `tools/tts/tts.cpp`, `tools/server/server-context.cpp` and generated docs. Closure 9 within
ratchet 32; block syntax 74 within 76; rung 0 unexplained / 2 new options; hub churn code-only on `ggml/include/ggml-backend.h`
(22 tokens) and `common/common.h` (5 tokens), predicted dirty-object sum 343. `CONTRIBUTORS.md` (`@Radu0120`, PR #647,
`register`); `patches/README.md` 261225.023; `INVARIANTS.md` r641; `MANIFESTS.md` gate 86; `scripts/README.md`;
`benchmarks/2026-12-25-pr647-mmproj-host-weights.md`; `archive/work/pr-647-mmproj-host-weights-r636/` (submission preserved,
`RESOLUTION.md`).

**Validation (tree `e442d7e0471545b9507a96eae3b81db015035fbd`, derived tip `5d8b508e0`, release `v20-9c6a37dab-r641`).**
`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, closure 9 within ratchet 32,
syntax 74 within 76, rung 0 unexplained / 2 new, hub churn code-only on `ggml-backend.h`/`common.h`, numeric policy, credit 0
debt, Windows/macro-brace/system-header/hygiene clean); whole-set `all` build rc 0 on gfx1201 / ROCm 10.2; `check-gen-docs.sh`
PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %** (base PPL unchanged); gate **86** `scripts/gate-mmproj-host-weights.sh` PASS on gfx1201 (Qwen3.5-4B Q8_0 +
mmproj-F16: `640.00 MiB in 101` large tensors, text `3eafbf033c41`), gfx1100 (`fingon`, Qwen3.8-27B Q4_K_M + mmproj-F16: `883.05
MiB in 113`, text `dbe591bcbc7f`) and gfx1151 (`halo`, Qwen3.6-35B-A3B Q4_K_M + mmproj-F16: `856.05 MiB in 113`, text
`03568950baad`; integrated GPU reads the host buffer directly); default/host/explicit-off/env/CPU-inert arms read one greedy
text, server `/health` arm passes, GPU journal clean; cross-arch builds rc 0. `--no-faults` was used on the remote gate runs; the
local gate arm checked the journal clean.

## 261225.022 (r640) -- release actions: tag/push, fork refresh, PR #644 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `6d3f100275100de0af24e9b54d50cc481540e6d8` on `main` tagged annotated `v20-9c6a37dab-r640` (`git ls-remote origin refs/tags/v20-9c6a37dab-r640` -> `6aef9ce6a843fcaf88a36aecb9441c4d1d778abf`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `29558b77bd7032a38f22fb6b9913974f3274fecf` match, applied tip `a419d6869` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip `a419d6869b0022e28e3acf2a6ba21617bb79d19e` and tree `29558b77bd7032a38f22fb6b9913974f3274fecf`.

**PR reply.**  Contributor PR #644 answered with the assessment, adaptations and release pointers (integrated, not merged) and closed as completed.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r640` (missing `full-rocm-10.2-v20-9c6a37dab-r640`, `rocm-10.2-v20-9c6a37dab-r640` and module coverage; moving tags still present on digest `da04135cb72b`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.021 (r640) -- PR #644 integrated (blocks `0004` + `0007` + `0011` + `0012`): RDNA3_0 verify-step matmul savings (few-row WMMA multi launch, Q4_K MMVQ repacked activation at 7..8 columns) and all-arch derived FA kq bitmap reuse; release `v20-9c6a37dab-r640` prepared

**Assessment (contributor PR #644, `@Radu0120`, base r637).** Three bit-identical savings, all default on: (1) neighbouring dense MUL_MATs sharing src1 at 9..16 columns run as one wide few-row WMMA launch with src1 quantized once (`GGML_CUDA_MMQ_FEW_MULTI=0`, RDNA3_0; also off with `GGML_CUDA_RDNA_FEW_WAVES=0`); (2) Q4_K MMVQ at 7..8 columns on large RDNA3_0 matrices repacks the activation once per graph into `block_q8_1x2_half` records (2x16 values, scales and scale-times-sum) and runs a 1-warp 4-rows/block ksplit kernel (`GGML_CUDA_MMVQ_X2_HALF=0`, also off with `GGML_CUDA_RDNA_FEW_WAVES=0`); (3) the derived FA kq bitmap is built once per mask per graph evaluation and shared by the layers on all arches (`GGML_CUDA_FA_KQ_DERIVED_REUSE=0`). The submission applied cleanly to r639. Reproduced on Linux ROCm 10.2: gfx1100 (`fingon`) `llama-bench` pp7 256.96 vs 242.17, pp8 284.50 vs 280.12, pp9 309.47 vs 290.13, pp12 407.16 vs 383.00, pp16 511.45 vs 501.03 t/s (default vs all three off; pp1..6 flat; noisy 5-rep run, direction matches 3-7 %); width probe identical hashes; `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl 185/185 + 116/116 + 96/96 + 98/98 on/off; DFlash2 `n_max 15` greedy text `9c7d38614880` identical on/off and per switch; prefill-logit A/B vs `GGML_CUDA_MMQ_FEW_MULTI=0` -0.000001 / 100.000 % and vs `GGML_CUDA_MMVQ_X2_HALF=0` -0.000000 / 100.000 % (Glimmer, ctx64 ch4 ub16/ub8, pin `ROCBLAS_USE_HIPBLASLT=0`). gfx1201: derived census `calls=8 built=1 reused=7`, `FLASH_ATTN_EXT` 8047/8047, derived=1 34/34, prefill-logit A/B vs `GGML_CUDA_FA_KQ_DERIVED_REUSE=0` 0.000000 / 100.000 %, canonical 0.000000 / 100.000 %. gfx1151 (`halo`): derived census identical, gate 85 PASS. The submission's Windows ROCm 10.3a arms remain theirs. **Adaptations:** censuses added (`rdna-few-waves: mmq_few_multi`, `mmvq_q4k_x2_half`, `FA_KQ_DERIVED_CENSUS`); the multi-MUL_MAT try-fuse gains node/weight-view/memory-range checks (`ggml_cuda_check_fusion_memory_ranges`) and output shape/stride validation; the Q8_1 cache `layout` field and dispatch hunk are in block `0012` (owns `allow_q8_1_cache` and the cache identity rules), the kernel/struct/tests in `0007`, derived reuse in `0004`, the try-fuse hook in `0011`; RDNA3_0 scope kept (a gfx1201 trial of the multi launch read pp9/pp16 189/356 vs 237/398 t/s, not a win; the Q4_K x2_half kernel is tied to the RDNA3_0 table).

**Placement / gate / records.** No block added, renumbered or retired; closure 9 within ratchet 32; block syntax 74 within 76; rung 0 unexplained / 4 new (3 env vars + `MMVQ_KSPLIT_Y_X2_HALF`). Added gate **85** `scripts/gate-rdna-verify-step.sh` (census/controls/inertness, derived census on/off, `MUL_MAT q4_K` + derived `FLASH_ATTN_EXT` op matrix, width probe, DFlash text, GPU journal); numeric register rows `r640-mmq-few-multi`, `r640-mmvq-x2-half`, `r640-fa-kq-derived-reuse`; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §67 and §66 census note; `patches/README.md` 261225.021; `INVARIANTS.md` r640; `CONTRIBUTORS.md` (`@Radu0120`, PR #644, `register`); `benchmarks/2026-12-25-pr644-rdna-verify-step.md`; `archive/work/pr-644-rdna3-verify-step-r637/`.

**Validation (tree `29558b77bd7032a38f22fb6b9913974f3274fecf`, derived tip `a419d6869`, release `v20-9c6a37dab-r640`).** `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, closure 9 within ratchet 32, syntax 74 within 76, rung 0 unexplained / 4 new, hub churn code-only on `common-context.cuh`/`fattn-common.cuh`/`vecdotq.cuh`, numeric policy, credit 0 debt, Windows/header/hygiene clean); whole-set `all` build rc 0 on gfx1201 / ROCm 10.2; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); gate **85** PASS on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); gate **80** PASS on gfx1201; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `test-backend-ops -o MUL_MAT` q4_K/q5_K/q6_K/iq4_nl on/off, `FLASH_ATTN_EXT` 8047/8047 and derived=1 34/34; coherence Qwen3.5-4B Q8_0 100 chars `1c5d32ac537d` on 1 GPU and 3-GPU `-sm tensor`; cross-arch: gfx1100 build rc 0, gate 85 PASS, coherence 9B Q8_0 101 chars `aa6691ba9089`; gfx1151 build rc 0, gate 85 PASS, coherence 4B 100 chars `1c5d32ac537d`; GPU journals clean.

## 261225.020 (r639) -- release actions: tag/push, fork refresh; issue #650 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `cd38a184` on `main` tagged annotated `v20-9c6a37dab-r639` (`git ls-remote origin refs/tags/v20-9c6a37dab-r639` -> `8b3131f8adebf2df2047836f3df0124e17d7b5a3`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `98301c8aaa5174c3e5ee51f045304b56def2d2ba` match, applied tip `5396acbce` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip `5396acbce0e7bee53cdaa13e7e731cf578b4afa7`.

**Issue #650.**  Answered `@zbldr` without em dashes and closed as completed: root cause confirmed (r581 unified PLE manager used per-row O_DIRECT for unbounded `--load-mode dio`, bypassing the page cache; r567's private PLE reader used buffered pread), fixed in block `0012` so an unbounded manager stays on buffered page-cache reads while a bounded `--lazy-size N > 0` pool keeps the unbuffered hard read bound; r639 tree read pp1024 1621.32 / tg32 67.62 t/s on halo full Qwen4 IQ3_S vs r638 855.34 / 56.48 and r578 1629.79 / 67.71; local canonical gates green and validate-set PASS.

**Containers (owed).**  The off-host radiance worker (`scripts/container-watch.sh`) builds the r639 images from the pushed tag; `scripts/build-containers.sh --verify-only` is the post-worker check.

## 261225.019 (r639) -- issue #650 fixed (block `0012`): the unbounded unified PLE manager uses buffered page-cache reads under `--load-mode dio`; only a bounded pool (`--lazy-size N > 0`) takes the unbuffered hard read bound; release `v20-9c6a37dab-r639` prepared

**Finding (GitHub issue #650, `@zbldr`).**  On gfx1101 (`RX 7800 XT`), Qwen4-35B-A3B GSQ-RCO-IQ3_XXS/IQ3_S at `-ncmoe 0 -fa 1 --load-mode dio` read pp4164 1,006.62 t/s / tg128 81.43 t/s on r631-r637 against r567's 1,835.63 / 108.53 (-45.2 % / -25.0 %).  Reproduced on `halo` (gfx1151) with the full 26 GiB Qwen4-35B-A3B GSQ-RCO-IQ3_S (`llama-bench -p 1024 -n 32 -r 1 -ngl 99 -fa 1 -ncmoe 0 -lm dio`): r578 **1629.79 / 67.71 t/s**, r634 build **855.34 / 56.48 t/s** (-47.5 % prefill / -16.6 % decode).  Root cause is NOT the HOP-4/HOP-5 MMQ layout: r581's unified PLE manager mapped `--load-mode dio` to `transport::direct` for every run, so the default unbounded manager (`--lazy-mode auto`, 11 GiB PLE table > 4 GiB threshold, `--lazy-size 0`) did a per-row O_DIRECT random read for each PLE row (84k misses, 0 hits), bypassing the page cache; r567's private PLE reader always used buffered `pread`.  The regression is host-side and thus common to every GPU arch, exposed only when `--load-mode dio` is requested (the reporter's reproducer does).
**Fix (block `0012` only; no new env var/option/define/block; arithmetic unchanged).**  `src/llama-model-loader.cpp`: `tr_for(budget)` returns `transport::direct` only when `loader_load_mode == LLAMA_LOAD_MODE_DIRECT_IO && budget > 0`; an unbounded store has no cap to defend and stays on `transport::buffered` (all `make_reader` calls use `tr_for`).  A bounded store (`--lazy-size N > 0 --load-mode dio`) keeps the documented unbuffered hard read bound.  `scripts/gate-lazy-mode.sh` now expects unbounded `dio` buffered and adds `dio_bounded` (`--lazy-mode on --load-mode dio --lazy-size 64` -> `bounded.*transport unbuffered`, budget 67108864).  Docs `ENVIRONMENT.md` §4/§19, `DIAGNOSTIC.md` §19, `INVARIANTS.md` r581 amended + new r639; `CONTRIBUTORS.md` `@zbldr` issue #650 register; `patches/README.md` 261225.019.
**Measured (halo gfx1151, full Qwen4-35B-A3B GSQ-RCO-IQ3_S, `-ncmoe 0 -fa 1 --load-mode dio` unless noted).**  Fixed tree: pp1024 **1621.32 t/s**, tg32 **67.62 t/s** (r578 1629.79 / 67.71; pre-fix r634 855.34 / 56.48).  Bounded dio (`llama-cli -lv 4 --lazy-mode on --lazy-size 64 --load-mode dio`): `unified PLE manager active ... bounded, budget 55 MiB, transport unbuffered, pinned`; unbounded dio census `unbounded, budget unbounded, transport buffered`.
**Validation.**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree `98301c8aaa5174c3e5ee51f045304b56def2d2ba`, derived tip `5396acbce`, closure 9 within ratchet 32, syntax 74 within 76, hub churn 0, rung 0 unexplained / 0 new, numeric policy OK, credit 0 debt); whole-set `all` build rc 0 on gfx1201 / ROCm 10.2; `check-shlib-symbols.sh` 16/16 PASS; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (base PPL unchanged); `scripts/gate-lazy-mode.sh` bash -n OK and targeted census/text arms PASS: unbounded dio logs `unified PLE manager active for per_layer_token_embd.weight: unbounded, budget unbounded, transport buffered, pageable`, bounded `--lazy-mode on --lazy-size 64 --load-mode dio` logs `bounded, budget 55 MiB, transport unbuffered, pinned`; `llama-cli --seed 42 --temp 0` Qwen4-35B-A3B IQ3_S dio vs buffered reads one greedy output (`52 chars sha=5df033ae3f1f`); halo fix A/B above.  Cross-arch: gfx1151 `halo` full Qwen4-35B-A3B GSQ-RCO-IQ3_S with the blocked loader fix read pp1024 1621.32 / tg32 67.62 t/s (r578 1629.79 / 67.71, pre-fix 855.34 / 56.48); local gfx1201 build/gates green; gfx1100 `fingon` build of the r639 tree not re-run (host-side loader-only change; r634 carrier tree built).

## 261225.018 (r638) -- release actions: tag/push, fork refresh; container publish on the radiance worker owed

**Release actions.**  Release commit `da8b38e9` on `main` tagged annotated `v20-9c6a37dab-r638` (`git ls-remote origin refs/tags/v20-9c6a37dab-r638` -> `95df899c66e49c064f50a7565cc7484d3768daa7`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `e479d8147877c2fb2f0be05aff11dc3ea8a1fc11` match, applied tip `c03e3458a` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git`; `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms tip `c03e3458a6cbe77db0c08b266f23a942718a4baa` and tree `e479d8147877c2fb2f0be05aff11dc3ea8a1fc11`.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r638` (missing `full-rocm-10.2-v20-9c6a37dab-r638`, `rocm-10.2-v20-9c6a37dab-r638` and module coverage; moving tags still on digest `6c607dc2f3fc`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

**Cross-arch note.**  gfx1100 (`fingon`) whole-set build rc 0, gate 84 PASS, coherence 9B `0fcee4c7c9cb`; gfx1151 (`halo`) source synced and build was still in progress when this entry was written (RDNA3_0-only paths are gated by `GGML_CUDA_CC_IS_RDNA3_0`; no gfx1151 execution path changed).

## 261225.017 (r638) -- PR #646 integrated (blocks `0012` + `0014` + `0016`): RDNA3_0 head-128 GQA-16 q8_0 attention (prefill `Q>=192`, decode/verify `Q<=8`) and DFlash-2 conv one-launch fusion; release `v20-9c6a37dab-r638` prepared

**Assessment (contributor PR #646, `@briansp2020`, base r630).**  Two independent changes: a RDNA3_0-only WMMA FA kernel for head 128 / GQA 16 / q8_0 K/V (prefill `n_q>=192`, decode/verify `n_q<=8` with `K->ne[1]>=64`, packed and derived masks, f32 accumulation; `GGML_CUDA_PP_ATTN_RDNA3=0` off, `GGML_CUDA_DEC_ATTN_RDNA3=0` decode only) and a one-launch DFlash-2 dynamic convolution fusion (`GGML_CUDA_FUSE_DFLASH_CONV`, default RDNA3_0, `=1` every device).  **Claim corrections / adaptations:** (1) packed-mask path ignored finite F16 mask biases (treated any non-`-inf` as zero bias): `test-backend-ops -o FLASH_ATTN_EXT` failed 6 decode cases (`ERR 0.27..0.39`); fixed by adding the mask value as log2-unit score bias (shuffle from key lane); now 7991/7991 with 5 added prefill/derived/multi-stream cases in `tests/test-backend-ops/attention.cpp`; (2) decode key-part split halved `n_parts` from `K->ne[1]` and broke width purity at the padded KV extent boundary (`test-logits-width-probe` P=4096 boundary `maxdiff 0.2251` between W=1..4 and W=5..8); fixed with a fixed 96-part stride (`tile t -> part t % 96`) and active-prefix launch/combine — width probe PASS (maxdiff 0), `pp2048` 1211.33 vs 1170.19 t/s (+3.5 %) and `tg64` 47.18 vs 46.82 (+0.8 %); (3) DFlash matcher was written against the pre-#35371 CONT/reshape graph (never matched r630+); rewritten for the current direct `VIEW_2D`/strided coefficient graph without a copy, exact operations/order/rounding; gfx1100 default ON trace fires 20 convs/step, plain == draft default == draft `FUSE_DFLASH_CONV=0` (`305 chars sha=82db501c54ab`), acceptance `0.80392 (41/51)`; (4) added KV-staging exclusion and `ggml_cuda_kv_is_windowed` (block `0014`).

**Numeric points (gfx1100, Glimmer Q4_K_XL, q8_0 KV).**  Prefill `gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_PP_ATTN_RDNA3=0" --ctx 2048 --chunks 1 --ub 1024`: base PPL 6.2969 / control 6.2939, KLD **0.000417 / same-top-p 98.827 %** (control 0.000420 / 98.827 %).  Decode `--ab "GGML_CUDA_DEC_ATTN_RDNA3=0 GGML_CUDA_PP_ATTN_RDNA3=0" --ctx 512 --chunks 1 --ub 8`: base PPL 4.7927 / control 4.7874, KLD **0.000439 / 98.824 %** (control 0.000517 / 98.824 %).  Both registered in `scripts/numeric-defaults.tsv` (`r638-pp-attn-rdna3`, `r638-dec-attn-rdna3`).

**Integration / gate.**  No block added, renumbered or retired: `0012` the `build_dflash2_conv` hidden expansion, `0014` `ggml_cuda_kv_is_windowed`, `0016` new attention/DFlash files, `fattn.cu` dispatch/stage exclusion, `ggml-cuda.cu` include/alloc dep, try-fuse hook and tests.  Added gate **84** `scripts/gate-rdna3-gqa16-attn.sh` (PASS on gfx1100 and gfx1201) and `MANIFESTS.md`/`scripts/README.md` rows; documented the three switches in `DIAGNOSTIC.md` §8 / `ENVIRONMENT.md` §8; `CONTRIBUTORS.md` `@briansp2020` (`register`); archived `archive/work/pr-646-rdna3-gqa16-attn-dflash-conv-r630/`; benchmark `benchmarks/2026-12-25-pr646-rdna3-gqa16-attn-dflash-conv.md`.

**Validation (tree `e479d8147877c2fb2f0be05aff11dc3ea8a1fc11`, derived tip `c03e3458a`, release `v20-9c6a37dab-r638`).**  `scripts/validate-set.sh` PASS (strict 21/21, tree match, closure 9 within 32, syntax 74 within 76, rung 0 unexplained / 6 new env mentions, hub churn code-only `common-context.cuh`, numeric policy OK with 27 rows); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** on gfx1201; gate **84** PASS gfx1100 (`fingon`) and gfx1201; `test-backend-ops -o FLASH_ATTN_EXT` **7991/7991** on gfx1100; `test-logits-width-probe` KV=q8_0 P=4096 PASS; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 coherence 9B `116 chars sha=0fcee4c7c9cb`; GPU journal clean over gate arm; gfx1151 cross-arch build/coherence not completed before handoff (source shared files synced, RDNA3_0 paths gated off).

## 261225.016 (r637) -- release actions: tag/push, fork refresh; issue #641 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `2e1f1359` on `main` tagged annotated `v20-9c6a37dab-r637` (`git ls-remote origin refs/tags/v20-9c6a37dab-r637` -> `8513dbaf8c721dfe9746f148ebeba099ccb4078b`, tag object for `2e1f1359`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `ffbbd6f19862ce0ee0020b3222ae52c6a1605611` match, applied tip `795825b6c` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms `795825b6c3c8f778b770698484dc20a442c07be0` and tree `ffbbd6f19862ce0ee0020b3222ae52c6a1605611`).

**Issue #641.**  Answered `@DanoPTT` without em dashes at https://github.com/stew675/llama-cpp-rdna-boosts/issues/641#issuecomment-8071473812 and closed as completed: root cause confirmed (r619 merge stages both up and gate tables in one split while the slab unit was sized from one table), fixed in block `0012` by pair-aware `max_host_expert_split_bytes` and per-input tail reserve, merge stays default on and staged pair-fused; validation and gate 83 PASS recorded.  The reporter was asked to re-test on r637 with the default merge and drop the `GGML_SCHED_PREFILL_MOE_MERGE=0` workaround.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r637` (missing `full-rocm-10.2-v20-9c6a37dab-r637`, `rocm-10.2-v20-9c6a37dab-r637` and module coverage; moving tags still on digest `a25552aed980`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.015 (r637) -- issue #641 fixed (block `0012`): size the slab H2D transport unit from the largest host-expert split set (single table or merged up+gate pair); release `v20-9c6a37dab-r637` prepared

**Finding (GitHub issue #641, `@DanoPTT`).**  On a single R9700 with host experts, Qwen3.8-Flash-Next UD-IQ4_XS prefill was 12-18 % slower on r631 than r579 at `-ub 8192`; `GGML_SCHED_PREFILL_MOE_MERGE=0` recovered most or all of it.  The default starts logged both `transport region exhausted: ...` and `h2d_stage_buffer: ... a ... MiB pipeline buffer exceeds the transport region's per-slot capacity ...`; the merge-off and r579 starts logged neither.  Root cause: r619's prefill MoE up+gate split merge stages BOTH same-layer host tables in one scheduler split, while the slab transport unit was still `llama_model::max_host_expert_slice_bytes()` (largest single table per device).  The merged pipeline buffer exceeded `region / depth`; `h2d_stage_buffer` served slot 0 at its real (oversized) length, consuming the region, so slot 1 was refused and every merged split fell back to the scheduler's serial whole-table upload.  Reproduced on gfx1201 / ROCm 10.2 with Qwen3.6-35B-A3B UD-Q4_K_M (the reporter's UD-IQ4_XS tree is incomplete here), 1 GPU, `-ncmoe 40 --load-mode mmap -c 16384 -ub 8192 -b 8192 -fa on -ctk q8_0 -ctv q8_0 --cache-ram 0`, `MOE_EXPERT_CACHE_MIB=4096`, a 10502-token prompt (two ubatches): pre-fix unit 210 MiB, region 448 MiB / 2 slots, merged pipeline buffer 288 MiB -> the exact two warnings (`transport region exhausted: 290.0 of 448.0 MiB in use, this slot wants 290.0 MiB (slots=2)` and `a 288 MiB pipeline buffer exceeds ... per-slot capacity (224 MiB = 448.0 MiB region / 2 buffer(s))`), prompt eval 3686.07 t/s.

**Fix (block `0012` only; no new env var, option, define or block; arithmetic unchanged).**  Added `llama_model::max_host_expert_split_bytes(bool merge_up_gate)` returning the max of `max_host_expert_slice_bytes()` and each layer's host `ffn_gate_exps` + `ffn_up_exps` per-device slice sum (the meta split-state rule shared with staging; `merge_up_gate=false` when `GGML_SCHED_PREFILL_MOE_MERGE=0` keeps legacy single-table sizing).  `llama_context` publishes that as the transport unit and reserves 2048 B per staged input (4096 B for a merged pair), so the region request is `largest split set x depth` and the per-slot capacity holds the merged pipeline buffer.  Merged splits stay staged and pair-fused; single-table shapes are unchanged.

**Measured (gfx1201 / ROCm 10.2, same shape).**  Fixed default: transport buffer 288 MiB, region request 576 MiB -> 2 buffers, 78 host-weight splits in 2 buffers of 288.0 MiB, zero refusal warnings, `prefill MoE fusions ... pair=0/78` (staged pair fusion active), prompt eval 4573.22 t/s vs pre-fix 3686.07 t/s (+24.1 %); fixed merge-on 4599.80 vs fixed merge-off 4398.69 (+4.6 %, pair fusion restored).  Greedy text identical default vs `GGML_SCHED_PREFILL_MOE_MERGE=0` (`7b48d530a2a9`, `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`).

**New gate (gate 83, `scripts/gate-prefill-merge-transport.sh`).**  Two-ubatch prompt on Qwen3.6-35B-A3B UD-Q4_K_M, partial arena 4096 MiB, 1 GPU: the mechanism arm must log no `transport region exhausted` / `per-slot capacity` refusal, print a non-empty `pipeline staging: ... host-weight split` line, report `transport buffer:` unit >= the merged pipeline buffer size, show `prefill MoE fusions ... pair=<in>/<staged>` with staged > 0, and have no `stage_buffer returned NULL`; default == merge-off greedy hash; GPU journal clean.  Pre-fix fails the capacity/unit checks; PASS on gfx1201 and gfx1100 (`fingon`, `7b48d530a2a9`).

**Validation (tree `ffbbd6f19862ce0ee0020b3222ae52c6a1605611`, derived tip `795825b6c`, release `v20-9c6a37dab-r637`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, closure 9 within ratchet 32, syntax 74 within 76, hub churn code-only `src/llama-model.h`, rung 0 unexplained / 0 moved / 0 new, Windows portability/macro-brace/system-header/hygiene/numeric-policy/credit clean); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `gate-prefill-logits.sh` canonical **0.000000 / 100.000 %**; gate **83** PASS gfx1201 and gfx1100 (`fingon`); `gate-stage-keepup.sh` sections E+G PASS (`set=468 served=468 declined=0`, text `4c86f56df048` / `e2dde701fc04`); `gate-host-pool.sh` **60/60** (text `83d058e8af9c`, KLD `0.000000 / 100.000 %`); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 + rows-host 4/4 `86b796d314e3`, acceptance 0.68836); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; GPU journal clean.  Cross-arch: gfx1100 (`fingon`) build rc 0, coherence 9B Q8_0 `116 chars sha=0fcee4c7c9cb`; gfx1151 (`halo`, APU where the slab/MoE cache is disabled) build rc 0, coherence 4B Q8_0 `111 chars sha=7e6229b260f6` (gate 83 is discrete-GPU only: no slab staging is reachable there).

**Records.**  `release.json` `v20-9c6a37dab-r637` (base `9c6a37dab`, 20 official + 1 temporary = 21 default, tree `ffbbd6f19862ce0ee0020b3222ae52c6a1605611`, derived tip `795825b6c`); block `0012` amended, patches and `rdna-boosts-all.patch` regenerated; `scripts/gate-prefill-merge-transport.sh`; `patches/README.md` 261225.015; `INVARIANTS.md` r637; `MANIFESTS.md` gate 83; `scripts/README.md`; `CONTRIBUTORS.md` (`@DanoPTT`, issue #641, `register`); `benchmarks/2026-12-25-issue641-prefill-merge-transport.md`.

## 261225.014 (r636) -- release actions: tag/push, fork refresh; issue #642 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `5dd67fa9fa9f56297d3b761822d5030b01c479da` on `main` (rebased on top of the pushed r635 `870e8def` / tag `v20-9c6a37dab-r635`) tagged annotated `v20-9c6a37dab-r636` (`git ls-remote origin refs/tags/v20-9c6a37dab-r636` -> `360b24fc30b4713e3a68a22f270a2f1a648bffc6`, tag object for `5dd67fa9`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `449e0810368ff821f606d187b3f68bdddec130db` match, applied tip `0dc07792a` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms `0dc07792a56c8437740f044f5703b7c7a93f5140`).

**Issue #642.**  Answered `@zbldr` without em dashes at https://github.com/stew675/llama-cpp-rdna-boosts/issues/642#issuecomment-8070015256 and closed as completed: root cause confirmed (stack-local `src1_slice` from the MUL_MAT_ID fallback entering `q8_1_cache`), fixed in block `0012` by an explicit `allow_q8_1_cache` opt-out taking the uncached pool-scratch path and by storing root/root_data at insertion; upstream `llama_moe_cache`/ClassLRU remains dormant.  The title's gfx1101-vs-r567 throughput comparison had no numbers and no gfx1101 is available here; the reporter was asked to re-measure on r636 and post the two `llama-bench` commands and numbers if it persists.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r636` (missing `full-rocm-10.2-v20-9c6a37dab-r636`, `rocm-10.2-v20-9c6a37dab-r636` and module coverage; moving tags still on digest `a25552aed980`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.013 (r636) -- issue #642 fixed (block `0012`): stack-local MUL_MAT_ID fallback views bypass the Q8_1 activation cache; cache entries store root identity at insertion; release `v20-9c6a37dab-r636` prepared

**Finding (GitHub issue #642, `@zbldr`).**  On `v20-9c6a37dab-r631` both `llama-server` and `llama-perplexity` SIGSEGV on the first forward pass with Qwen4-35B-A3B GSQ-RCO-IQ3_XXS (`-c 1024 --chunks 1 -b 4096 -ub 512 -fa on -ngl 99 -ncmoe 7 -ctk q4_0 -ctv q4_0 --host-experts pinned --load-mode dio -t 6`).  Reproduced on gfx1201 / ROCm 10.2 exactly: `llama-perplexity` exits 139 in `ggml_backend_cuda_context::q8_1_cache_invalidate_written()` on the first forward pass.  Root cause: the `MUL_MAT_ID` sort/scatter fallback in `ggml/src/ggml-cuda/mm.cu` constructs stack-local per-expert `src0_slice`/`src1_slice`/`dst_slice` over transient pool buffers and calls the dense `ggml_cuda_mul_mat()` dispatcher; a dense MMVQ launch registered `src1_slice` (and its transient `src1_sorted` data pointer) in `ctx.q8_1_cache`.  The inserting node is skipped via `old_count`, so a later graph node's invalidation walks the dead stack slot's `view_src` and faults; the same shape also carried a pointer-ABA false-hit risk across two `MUL_MAT_ID` nodes.  Upstream `llama_moe_cache`/`ClassLRU` is unrelated and remains dormant (the reporter's run uses the delivery arena).  The issue title also notes a gfx1101 throughput regression vs r567; no gfx1101 is available here and the body carried no numbers, so that comparison remains the reporter's to re-measure on r636.

**Fix (block `0012` only; no block/env/option addition; arithmetic unchanged).**
* `ggml_cuda_mul_mat()` and `ggml_cuda_mul_mat_vec_q()` take `allow_q8_1_cache` (default `true`).  The mm.cu fallback passes `false`; the mmvq launcher then skips the fusion producer Q8_1 publish and quantizes `src1` into a local `ggml_cuda_pool_alloc<char>` scratch (the pre-cache upstream pattern) instead of calling `q8_1_cache_get()`, so transient stack tensors never enter the cache or grow the cache arena.  The BF16-via-F32 recursive call forwards the flag.
* `common-context.cuh`: `q8_1_cache_entry` resolves and stores `root` and `root_data` at insertion time while the caller's tensor is live; `q8_1_cache_invalidate_written()` compares the stored identities (`e.src1`, `e.root`, `e.data`, `e.root_data`) and never dereferences a cached `ggml_tensor *`.
* Audited other stack-local `ggml_tensor` callers (`hyperconn.cu` base copy, `ggml-cuda-try-fuse.cu` fused add/mul node): neither reaches `q8_1_cache_get`.

**Gate and validation (tree `449e0810368ff821f606d187b3f68bdddec130db`, derived tip `0dc07792a`, release `v20-9c6a37dab-r636`).**  Added gate **82** `scripts/gate-q8-1-cache-lifetime.sh`: reporter perplexity shape exits 0 with `Final estimate: PPL = 3.9573 +/- 0.43671`, clean log and clean GPU journal; two fresh same-seed CLI starts read one hash `0874ba95f458`; pre-fix exits 139.  `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, closure 9 within ratchet 32, syntax 74 within ratchet 76, hub churn code-only `common-context.cuh`, rung 0 unexplained / 0 moved / 0 new, Windows portability/macro-brace/system-header/hygiene/numeric-policy/credit clean); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `test-backend-ops -o MUL_MAT_ID` **1793/1793**; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %** PASS (base PPL unchanged); `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9665, acceptance 0.68836); `gate-host-pool.sh` **60/60** (text `156 chars sha=83d058e8af9c`, KLD 0.000000 / 100.000 %); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; GPU journal clean.  Cross-arch: gfx1100 (`fingon`) build rc 0, coherence 9B Q8_0 `116 chars sha=0fcee4c7c9cb`; gfx1151 (`halo`) build rc 0, coherence 4B Q8_0 `111 chars sha=7e6229b260f6`.  (The repository tip this r636 tree builds on was rebased onto the pushed r635 `v20-9c6a37dab-r635` before cutting.)

**Records.**  `release.json` `v20-9c6a37dab-r636` (base `9c6a37dab`, 20 official + 1 temporary = 21 default, tree `449e0810368ff821f606d187b3f68bdddec130db`, derived tip `0dc07792a`); block `0012` amended, patches and `rdna-boosts-all.patch` regenerated; `scripts/gate-q8-1-cache-lifetime.sh`; `patches/README.md` 261225.013; `INVARIANTS.md` r636; `MANIFESTS.md` gate 82; `scripts/README.md`; `CONTRIBUTORS.md` (`@zbldr`, issue #642, `register`).

## 261225.012 (r635) -- release actions: tag/push, fork refresh, PR #639 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `97a7a529` on `main` tagged annotated `v20-9c6a37dab-r635` (`git ls-remote origin refs/tags/v20-9c6a37dab-r635` -> `713093aa8c235f7c5b93f96c0083fa613b00b8f7`, tag object for `97a7a529`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e` match, applied tip `0c9afaa15` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git` (`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` confirms `0c9afaa154ff24d9983267a8b9677119e0df9c15`).

**PR reply.**  Contributor PR #639 answered with the assessment, claim corrections, adaptations and release/record pointers at https://github.com/stew675/llama-cpp-rdna-boosts/pull/639#issuecomment-8069429782 and closed as completed (integrated, not merged).

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r635` (missing `full-rocm-10.2-v20-9c6a37dab-r635`, `rocm-10.2-v20-9c6a37dab-r635` and module coverage; moving tags still on digest `d39ccb280ee0`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.011 (r635) -- PR #639 integrated (block 0013): adaptive draft depth (3/7) for probabilistic DFlash2, default on single device/`-sm layer` and off under a Meta tensor split; release `v20-9c6a37dab-r635` prepared

**Assessment (contributor PR #639, `@mjohanning99`, base r630).**  The mechanism is sound: probabilistic DFlash2 only (`--spec-draft-sampling probabilistic`, finite `temp > 0`, `--spec-draft-n-max 7`), depth 3 or 7 chosen **before** sampling each block from a per-sequence recent-acceptance score (`+2` for `n_accepted >= 3`, `-1` for `n_accepted <= 1`, clamp `[0, 6]`, short while `< 3`, reset in `begin()`), never from the current block's draws, so rejection sampling remains unbiased; greedy drafting is untouched.  The submission applied cleanly on r634.  **Claim corrections:** (1) it compared adaptive against fixed 3 and native, not against the default fixed 7: on gfx1201 1 GPU Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M (sampled temp 1, seed 42, `-n 512`, 2 reps mean t/s) adaptive reads 89.05 vs fixed 7 68.15 on `code-reasoning-mixed` (**+30.7 %**) and 80.45 fixed 3, recall 133.4 vs 132.3 (96.15), code 140.05 vs 141.2 (98.35), reasoning 110.2 vs 112.9 (-2.4 %, 90.85), prose 50.55 vs 51.25 (-1.4 % at this seed; earlier seed 43/N 1024 read +7.4 % and seed 42/N 256 +1.2 %); (2) two widths do **not** avoid graph-cache churn under a Meta tensor split: 3-GPU `-sm tensor` reads 42 graph reallocs adaptive vs 15 fixed 7 (prose 75.95 vs 81.05 = -6.3 %, code 218.8 vs 226.1 = -3.2 %), matching `LLAMA_DFLASH2_P_CUM`'s reasoning, so the default is off there; (3) the submission's per-sequence width corrupts a mixed-depth `draft()` batch (DFlash2 reshapes `tokens_per_block = n_tokens / n_blocks` equal blocks, `split_equal()` splits a mixed verify batch at the shorter sequence, `TODO #234`); (4) n_max 15 with the same thresholds measured -9.1 % code / -3.0 % prose vs fixed 15, so the `n_max == 7` guard is kept; (5) `LLAMA_DFLASH2_P_CUM` is default-on, not the opt-in convention the submission cited.

**Integration (block `0013` only; no block added, renumbered or retired; no CLI option or generated-doc change).**  `common/speculative.cpp`: `common_dflash2_adaptive_enabled()` (unset = on, `0` = kill switch, explicit non-zero overrides; default off when the target model has a Meta device), DFlash2 `depth_score` + `accept()` feedback + `begin()` reset, and a shared per-call width (short only when every drafting sequence is adapt-eligible and at the short score; single-sequence behaviour identical to the submission).  Documented `LLAMA_DFLASH2_ADAPTIVE` in `DIAGNOSTIC.md` §3 + `ENVIRONMENT.md` §3; gate **81** `scripts/gate-dflash2-adaptive.sh` (census default logs depth 3 and 7 / `=0` silent, greedy DFlash2 `n_max 7` text identical `178f9fae450f`, sampled mixed-phase >= 1.05x kill switch, 3-GPU tensor default off / `=1` on, 2-slot concurrent sampled server smoke, GPU journal clean); `CONTRIBUTORS.md` (`@mjohanning99`, PR #639, `register`), `patches/README.md` 261225.011, `MANIFESTS.md` gate 81, `scripts/README.md`, `INVARIANTS.md` r635, `benchmarks/2026-12-25-pr639-dflash2-adaptive.md`, archived submission `archive/work/pr-639-dflash2-adaptive-r630/`.

**Validation (tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`, derived tip `0c9afaa15`, release `v20-9c6a37dab-r635`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, closure 9 within ratchet 32, hub churn 0, rung 0 unexplained / 1 new env (`LLAMA_DFLASH2_ADAPTIVE`), credit 0 debt, Windows portability/macro-brace/system-header/tree-hygiene/numeric-policy clean); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-credit.sh` PASS (226 rows, 0 debt); `gate-optional-build.sh` SKIP (0 artifacts); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; gate **81** **PASS** on gfx1201 (default logs depth 3 and 7, `=0` silent, greedy `178f9fae450f`, sampled mixed 89.3 vs 67.8 t/s = **1.317x**, tensor split default silent / `=1` logs depth 3 and 7, two-slot smoke code 253/prose 179 chars both 64 predicted with draft acceptance 28/36, no abort, journal clean); `gate-spec-purity.sh --no-probe` PASS (q8_0 prose `7faa30b876f7`, bf16 reasoning `9fde951db8b9`, all four axes on both caches 3-device tensor); `gate-spec-hybrid-arbiter.sh` PASS 12/12; `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 + rows-host 4/4 `86b796d314e3`, evictions 9153, acceptance 0.68836); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` on Qwen3.8-27B Q8_0 3-GPU tensor rc 0 (TG 33.58 / 138.99 / 239.32 t/s); GPU journal clean over the gates.  **Finding (pre-existing, not caused by this change):** `scripts/gate-spec-align.sh`'s host-expert `ncmoe` recovery check (`RECOVER=1.10`) is borderline on this box: the full final-tree run passed every 2/3-GPU, mixed-drafter, split-count and single-slot-purity check (2 GPU 123.2 -> 160.1 t/s +30 %, 3 GPU 118.6 -> 165.7 +40 %, mixed inert 116.8 -> 117.1, n_seq1 `b8775233a93a`, ncmoe split 20+1 -> 1+2) but read 174.1 -> 180.8 (+4 %) on ncmoe; ncmoe-only reruns read +2.0 % / +6.5 %, and the **r634 baseline binary** reads 165.8 -> 182.4 (+10.0 %, 182.4/165.8 = 1.1001 but reported below the 1.10 check) with the same 21+1 -> 1+2 alignment.  This change does not touch the greedy `draft-mtp-adaptive` path the ncmoe arm drives; recorded as a gate-timing finding for the maintainer, no gate changed here.  Cross-arch: gfx1100 (`fingon`) and gfx1151 (`halo`) whole-set `all` builds rc 0, tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`, coherence 9B `116 chars sha=0fcee4c7c9cb` and 4B `111 chars sha=7e6229b260f6` unchanged, gate 81 smoke PASS on both (census / kill switch / greedy / two-slot; halo 1.436x over kill switch, fingon neutral 0.995x on the mixed prompt with `MIN_GAIN=0.95`, tensor arm skipped as single-device).

**Records.**  `release.json` `v20-9c6a37dab-r635` (base `9c6a37dab`, 20 official + 1 temporary = 21 default, tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`, derived tip `0c9afaa15`); `patches/0013-...patch` amended and all patches/`rdna-boosts-all.patch` regenerated; block `0013`; docs and records above.

## 261225.010 (r634) -- release actions: tag/push, fork refresh; issue #640 answered and closed; container publish on the radiance worker owed

**Release actions.**  Release commit `8f7503ca` on `main` tagged annotated `v20-9c6a37dab-r634` (`git ls-remote origin refs/tags/v20-9c6a37dab-r634` -> `a3e19d87ced1c5485f50d56fe888af97416f0637`, tag object for `8f7503ca`) and pushed to `origin main` + tag.  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at base `9c6a37dab`, tree `54ca39daef3c8c36f81af644d20f2fcec894f24d` match, applied tip `620b3f9cb` == `release.json.tip`, force-with-lease push to `git@github.com:stew675/llama.cpp.git`.

**Issue #640.**  Answered `@zbldr` without em dashes and closed as completed: the delivery arena now supports sub-2048 MiB budgets down to 64 MiB/device, `--moe-cache-mib 576` / `MOE_EXPERT_CACHE_MIB=576` run (the slab floor follows an explicit small budget; if the slab still cannot fit it, the run takes the bounded plain no-slab path), upstream stays dormant, and `--kv-window N` is the recommended VRAM-pressure lever on tight cards.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-9c6a37dab-r634` (missing `full-rocm-10.2-v20-9c6a37dab-r634`, `rocm-10.2-v20-9c6a37dab-r634` and module coverage; moving tags still on digest `8a10094f7dc6`).  The off-host radiance worker (`scripts/container-watch.sh`) builds them from the pushed tag; re-run `--verify-only` after the worker reports.

## 261225.009 (r634) -- issue #640 fixed (blocks `0012` + `0017` + `0019`): sub-2048 MiB MoE-cache budgets start at a 64 MiB/device technical minimum; explicit small budgets drive the slab floor and fall back to the bounded plain no-slab raw arena when the slab cannot fit; `--moe-cache-fit` leaves upstream `llama_moe_cache` dormant

**Finding (GitHub issue #640, `@zbldr`).**  On a 16 GiB `gfx1101` card with a long context the delivery's arena was unusable below the hard 2048 MiB/device floor: `--moe-cache-mib 576` aborted in `resolve_total_locked()`, while `MOE_EXPERT_CACHE_MIB=0 --moe-cache-mib 576` disabled BOTH engines (the explicit per-device env wins and the total is dropped) and there was no delivery path to upstream's `ClassLRU`.  Reproduced here on gfx1201/ROCm 10.2: stock `--moe-cache-mib 576` exits 134 with the exact `below the 2048 MiB/device` abort; the pre-fix gate 68 `control-neg` still fails on the #494 shape.  A second 2048 gate sits in the slab (`GGML_CUDA_SLAB_MIN_ARENA_MIB`), and on a tight card the slab's 1.5 GiB headroom plus the wide-prefill work growth can leave the cache well below its requested budget or decline the slab entirely.  Incidental finding fixed in the same change: `--moe-cache-fit` still wrote `params.moe_cache_size` (upstream `llama_moe_cache`'s only construction gate), re-arming upstream alongside the delivery arena and overriding an explicit delivery env budget.

**Fix (issue #640, blocks `0012` + `0017` + `0019`; no upstream path restored, no new block/env/option).**
* `moe-expert-cache.cu` / `.h`: `MOE_EXPERT_CACHE_MIN_MIB_PER_DEV` is now a 64 MiB/device technical minimum (the old 2048 MiB "useful arena" abort is gone); explicit per-device and translated-total budgets in `[64, 2048)` run through the arena's existing small-budget paths.  `moe_cache_explicit_small_budget()` identifies an explicit bounded budget <= 2048 MiB/device.
* `ggml-cuda-slab.cu` / `ggml-cuda-vmm.h`: `ggml_cuda_slab_min_arena_bytes()` follows an explicit small cache budget (per-device `MOE_EXPERT_CACHE_MIB` or `MOE_EXPERT_CACHE_MIB_TOTAL / visible_devices`) unless `GGML_CUDA_SLAB_MIN_ARENA_MIB` is set explicitly, and the slab init requires 2x that budget of mapped arena space so the first wide prefill cannot immediately evict most of a small cache; if the slab still cannot host an explicit small budget, `ggml_cuda_slab_plain_fallback_begin()` disarms it and the run uses the plain no-slab bounded raw-arena path (`moe_cache_explicit_small_budget()` gate).  AUTO keeps the issue #136 streaming fallback (cache disabled, never a raw arena); a live slab on another device leaves the global path alone.
* `ggml-cuda.cu`: the slab-decline branches take the explicit-small-budget plain fallback with a WARN naming `GGML_CUDA_SLAB=0` / `--kv-window`; AUTO keeps `moe_cache_disable_streaming()`.
* `common/common.cpp`: `common_moe_cache_fit()` no longer leaves `params.moe_cache_size` set — `--moe-cache-fit`'s placement/load-mode/threads/ubatch choices still apply, the cache size goes to the delivery arena's auto or explicit env budget, upstream `llama_moe_cache` stays dormant, and an explicit delivery env budget is preserved.
* `common/arg.cpp` (block `0017`) and regenerated CLI/completion/server docs (block `0019`): help names the 64 MiB/device minimum and recommends `--kv-window N` on tight VRAM.

**Measured (gfx1201 / ROCm 10.2, Qwen3.6-35B-A3B UD-Q4_K_M, `--cpu-moe --load-mode none`, 1 GPU, `MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`).**  Greedy text is byte-identical across all cache arms (`577 chars sha=842bb11879b5`): cache off 20.1 t/s gen, `--moe-cache-mib 576` **32.2 t/s (+60 %)**, 1024 36.2, 2048 45.3.  Tight-VRAM ballast (`gpu-ballast --leave-free`, wide prompt): 6 GiB free -> slab creates with the full 575.5 MiB arena, 29.2 t/s (off 19.6); 5 GiB free -> slab declines, plain fallback keeps the full 575.5 MiB arena, **29.4 t/s (+50 %)**; 4 GiB free -> plain fallback clamps to 225.9 MiB and reads 28.5 t/s; 3 GiB free -> raw arena clamps to 0 and the run streams cleanly.  Qwen4-35B-A3B Q4_K_M + separate `mtp-Qwen4-35B-A3B-Q4_0.gguf` MTP (`-ncmoe 44 --host-experts pinned`, `--spec-type draft-mtp --spec-draft-n-max 3`): off 26.5 t/s vs 576 **37.9 t/s (+43 %)**, identical acceptance `0.71739 (33/46)` and text.  `--moe-cache-fit` on gpt-oss-20B MXFP4 (`--cpu-moe`): before the fix upstream printed `impl: ROCm0 MoE cache size` alongside the delivery arena; after it only the delivery arena runs (`tables=72`, 9682.0 MiB) and upstream stays dormant.

**Validation (tree `54ca39daef3c8c36f81af644d20f2fcec894f24d`, derived tip `620b3f9cb`, release `v20-9c6a37dab-r634`).**  `scripts/gate-moe-cache-cli.sh` **PASS 42/42** on gfx1201 (new B6a-e small budgets + 64 MiB refusal and G1-G5 forced slab-decline AUTO streaming vs explicit plain fallback; all text arms T0 `110 chars sha=461ca8cd0e88`; pre-fix `control-neg` still fails exit 134); `validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, checksums/counts, closure 9 within 32, syntax 74 within 76, rung 0 unexplained / 0 moved / 2 new env mentions, hub churn 0, credit 0 debt, Windows portability/macro-brace/system-header/hygiene clean, numeric policy OK); whole-set `all` build rc 0; `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, eviction census, acceptance 0.68836); coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; GPU journal clean.  Cross-arch: gfx1100 (`fingon`) whole-set `all` build rc 0, coherence 9B Q8_0 `116 chars sha=0fcee4c7c9cb`, small 576 arm `tables=120 slots/table(sum)=948 arena=575.7 MiB (budget 576 MiB/device)`, forced slab-decline plain fallback `fb=1` on the same arena; gfx1151 (`halo`, APU -- the MoE cache system is disabled there because GPU memory is host memory) build rc 0, coherence 4B `111 chars sha=7e6229b260f6`, `--moe-cache-mib 576` exits 0 with no 2048/64 refusal.  The reporter's own gfx1101 arms remain theirs.

**Records.**  `release.json` `v20-9c6a37dab-r634` (base `9c6a37dab`, 20 official + 1 temporary = 21 default, tree `54ca39daef3c8c36f81af644d20f2fcec894f24d`, derived tip `620b3f9cb`); blocks `0012` + `0017` + `0019` amended, patches and `rdna-boosts-all.patch` regenerated; `scripts/gate-moe-cache-cli.sh` extended; `ENVIRONMENT.md` §1.2/§1.3, `DIAGNOSTIC.md` §1.2, `MANIFESTS.md` gate 68, `scripts/README.md`, `patches/README.md` 261225.009, `INVARIANTS.md` r634, `CONTRIBUTORS.md` (`@zbldr`, issue #640, `register`).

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
