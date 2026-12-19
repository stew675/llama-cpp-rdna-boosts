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

## 261218.032 (r566) -- release actions: tag `v20-c4b6890f8-r566`, delivery push, fork re-cut (tip `e93e0195d`, tree `6b25d8f`), issue #558 A3 summary

**What was published.**  The r566 fix commit `24e00f71ead7ec702ec040089df36729dda779a1` on delivery `main` (applied tree
`6b25d8f39592a9d51a65fc6c5163faa731e01133`, `validate-set.sh` PASS, 20 official + 1 temporary = 21 default, 0 optional,
derived tip `e93e0195d`) carries `release.json` `release=v20-c4b6890f8-r566`.  Annotated tag **`v20-c4b6890f8-r566`**
was placed on `24e00f71` and pushed with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`).  The
tag-triggered `Release patch set` workflow and both `Validate delivery set` runs completed success.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply,
applied tree `6b25d8f39592a9d51a65fc6c5163faa731e01133` == `release.json`, deterministic tip
`e93e0195d8da5f9739314aaaf35e38d95a3d44f9` == `.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit
0.000017 / 99.922 %); force-with-lease replaced `b547ebf67` on the personal fork, and `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `e93e0195d8da5f9739314aaaf35e38d95a3d44f9`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the push read **3 missing, 0
stale, 0 module-coverage, 0 unverifiable, 3/6 present**: the `radiance` worker picked up the r566 tag at 22:40 and is
building the published ROCm 10.2 `full` image (a full 11-architecture recompile, expected another ~90 min from start);
per the session instruction this session did not wait on the worker.  The tag is published and the off-host watcher
owned the build; re-run `scripts/build-containers.sh --verify-only` once the worker finishes.

**Issue #558.**  A3 summary comment `#issuecomment-7860914388` posted to the correctness-audit issue covering the
r566 exact DSV4_HC_PRE/_POST fix (blocks `0010` + `0012`), the 0.000000 / 100.000 % table across Qwen4 UD-Q4_K_XL /
UD-IQ4_XS, Flash-Next IQ4_NL PROJFIX 10-/40-chunk and BF16-hc GSQ-IQ3_XXS 10-chunk, the hard-arm `gate-hc-fusions.sh`
PASS and post+rms census, the noise-level performance delta (<1 %), the restore switches, the release checks, and the
campaign status: A1, A3, A4, A7 and A8 resolved, A2, A5 and A6 still open; issue #558 left open.

Record: `WORKLOG.md` 261218.031-.032; `wip/correctness-audit-2026-12-15/RESOLUTION-A3.md`;
`benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`; logs `~/gate-a3-local/logs/final4/fork-refresh-r566.log`,
`verify-containers-r566-0.log`, `~/gate-a3-local/issue558-r566.md`.

## 261218.031 (r566) -- correctness audit A3 resolved: DSV4_HC_PRE/_POST made bit-identical to the chain (blocks `0010` + `0012`)

**What was wrong.**  The DeepSeek-V4 hyper-connection pre/post fused ops (`LLAMA_FUSED_DSV4_HC_PRE` / `_POST`, also built by
qwen4exp) and their fused consumers contracted `MUL` + `ADD` into an FMA where the unfused chain runs separate MUL and ADD
kernels and rounds each product before the add.  The r566 resolution also found and fixed a separate matcher-priority defect:
the standalone `SCALE,UNARY,SCALE,DSV4_HC_POST` fold pre-empted the `DSV4_HC_POST -> RMS_NORM -> MUL`
(`GGML_CUDA_HC_POST_RMS`) matcher whenever that window followed, so the combined post+norm pass was not reached on prefill.
The opt-in HC16 producer-slot arm (`GGML_CUDA_MMB_HC16=1`, 0.015575 / 95.259 % at its own point) is a separate BF16
producer-rounding numerics arm, stays opt-in and is not part of this F32-class claim.

**What landed.**  Block `0010`: `hc-mix.cu` collapse arithmetic non-contracted (`hc_mix_collapse_inject`, BF16 up
collapses, the A1 `dsv4_fma` branch removed); `ggml_hc_mix_set_dsv4_pre` declaration/setter retired from
`ggml.h`/`ggml.c` (two decision rows in `patches/FILE-SET-RETIREMENTS.tsv`, `v20-c4b6890f8-r565`, block `0010`).  Block
`0012`: `dsv4-hc.cu` explicit RN mul/add (`dsv4_mul_rn`/`dsv4_add_rn`, HIP `v_mul_f32_e32` / `v_add_f32_e32`) in
`dsv4_hc_pre` (gated/affine/non-gated), `dsv4_hc_pre_f32_vec4` and `dsv4_hc_post` (sums start at the first term; gated and
affine do sigmoid then multiply); `norm.cu` `dsv4_hc_post_rms_f32` explicit `norm_mul_rn`/`norm_add_rn` for the post sum;
`hyperconn.cu` `DSV4_HC_PRE` lowering no longer passes `use_fma=true`; `qwen4exp.cpp` drops the setter call;
`llama-context.cpp` records the split-dependent `meta_split_active` POST default as historical; `ggml-cuda-try-fuse.cu`
`hc_post_rms_candidate()` gives the post+rms matcher priority over both standalone post folds.  No block added or renumbered;
tree `6b25d8f39592a9d51a65fc6c5163faa731e01133`, derived tip `e93e0195d`, `release.json` `v20-c4b6890f8-r566`.

**Verified (final tree, local gfx1201 3x R9700, `ROCBLAS_USE_HIPBLASLT=0`; full table in
`benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`).**  Qwen4 UD-Q4_K_XL in-domain (`ctx 2048`, `chunks 8`, `ub 2048`)
2-device layer and 3-device tensor: default, `PRE=1 POST=0`, `PRE=0 POST=1` and `GGML_CUDA_HC_POST_RMS=0` all
**-0.000000 / 100.000 % PASS** (old pre-fix baseline 0.0077-0.0079 / ~97.2-97.4 %); Qwen4 UD-IQ4_XS in-domain layer and
tensor default/pre/post **0.000000 / 100.000 % PASS** (old 0.0075-0.0082 / ~97.1-97.4 %); Flash-Next IQ4_NL PROJFIX
10-chunk (base PPL 1.7875) default/pre/post **-0.000000 / 100.000 % PASS** (old PRE 0.023725 / 96.588 %), and its newly
recorded 40-chunk point (base PPL 2.7506) **0.000000 / 100.000 % PASS**; Flash-Next BF16-hc GSQ-IQ3_XXS 10-chunk (base
PPL 1.9397) default/pre/post **-0.000000 / 100.000 % PASS** (old PRE 0.016071 / 97.020 %, POST 0.016490 / 97.255 %).
Greedy 256: Qwen4 IQ4_XS layer/tensor, Flash-Next PROJFIX layer/tensor and BF16-hc layer/tensor default == chain; Qwen4
Q4_K_XL with `LLAMA_FUSED_HC_MIX=0` default == chain on layer (`1108 9cf3ea554a81`) and tensor (`971 ddf47480161c`),
isolating A3; the remaining default residual (layer `1019 a5a711bf8bbd`, tensor `927 b0ff1b1b318a`) is A2.  Oracles/gates:
`test-backend-ops` DSV4 29/29 and HC_MIX/HC_COMBINE_MIX 23/23; width probe Q4_K_XL + IQ4_XS `P=1024 ub=512` PASS
maxdiff 0; `gate-hc-fusions.sh` PASS on STEW675 tensor (chain and every hard arm 438 `f346d80be400`, post+rms census
834 `fused=1`) and layer (chain 436 `01e567764365`, mix/all 438 `f346d80be400`, hard arms exact, 273 `fused=1`);
`GGML_CUDA_HC_POST_RMS=0` silent; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; whole-set `all` build rc 0;
`validate-set.sh` PASS (strict 21/21, tree match, closure 0, syntax 66 == ratchet); `check-rung-file-sets.py --old
v20-c4b6890f8-r565` 0 unexplained / 2 allowed; shlib 16/16; gen-docs OK; GPU journal clean.  Remotes re-synced with the
final `ggml-cuda-try-fuse.cu` and rebuilt rc 0: `fingon` gfx1100 and `halo` gfx1151 both DSV4 29/29, post+rms census 154
`fused=1` lines, Qwen4 IQ4_XS greedy default == chain (`fingon` 344 `352f02f0d76c`, `halo` 320 `65d0c4d26999`).
Performance (`--lazy-mode off`, interleaved old r565): exactness cost within noise (<1 %); Qwen4 Q4_K_XL 2-dev layer
pp512/pp2048 4418/4430 vs 4424/4407, 4497/4469 vs 4481/4475, 3-dev tensor 4086/4128 vs 4103/4121, 3914/3895 vs
3914/3903, tg64 flat; with the priority fix POST default is on par or slightly better than the chain (3-dev tensor pp512
~4242 vs ~4245, pp2048 ~3986/3989 vs ~3951/3971); PRE neutral; batched-bench -npl 1,4,8 flat.

The delivery working tree carries the r566 patches/release.json/gate/destination updates; per sign-off policy it is
**not committed, tagged or pushed yet** -- awaiting maintainer sign-off before the delivery commit, tag, fork refresh,
container worker verify and issue #558 comment.  A2 and A5-A6 remain open under `TODO` #474.

Record: `WORKLOG.md` 261218.031; `wip/correctness-audit-2026-12-15/RESOLUTION-A3.md`;
`benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`; `INVARIANTS.md` r566; `DIAGNOSTIC.md` §7.4/§59;
`ENVIRONMENT.md` §7.4/§59; `GREEDY-PURITY.md` §61; `patches/README.md` 261218.031; `TODO.md` #474;
`wip/CAMPAIGNS.md`.

## 261218.030 (r565) -- release actions: tag `v20-c4b6890f8-r565`, delivery push, fork re-cut (tip `b547ebf67`, tree `b5fb0462`), issue #558 A4 summary posted

**What was published.**  The r565 fix commit `debe9a7301e94c34a9ffd301596556c35d94b8f1` on delivery `main` (applied tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, `validate-set.sh` PASS, 20 official + 1 temporary = 21 default, 0 optional, derived tip `b547ebf67`) carries `release.json` `release=v20-c4b6890f8-r565`.  Annotated tag **`v20-c4b6890f8-r565`** was placed on `debe9a73` and pushed with `main` to `origin` (`github.com/stew675/llama-cpp-rdna-boosts`).  The tag-triggered `Release patch set` workflow and both `Validate delivery set` runs completed success.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply, applied tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e` == `release.json`, deterministic tip `b547ebf67352690c84bff3072caab7e96a77e293` == `.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %); force-with-lease replaced `4974c59d0` on the personal fork, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `b547ebf67352690c84bff3072caab7e96a77e293`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the push read **3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present**: the `radiance` worker was still building the r564 container images (its r564 build held the lock from 18:20 local, multi-arch gfx1152 stage at the check); the r565 tag is queued behind it.  Per the session instruction this session did not wait on the worker; the tag is published and the off-host watcher picks it up once the r564 build releases the lock.

**Issue #558.**  A4 summary comment `#issuecomment-7858244646` posted to the correctness-audit issue covering the r555 holding revert, the exact INT8-WMMA k-quant default-on fix (blocks `0006` + `0012`), the confident-point 0.000000 / 100.000 % results on Qwen4 UD-Q4_K_XL and all-Q6_K Qwen3.6, the preserved old f16 arm at 0.007674 / 97.434 %, the performance table, restore switches, and the campaign status: A1, A4, A7 and A8 resolved, A2-A3 and A5-A6 still open; issue #558 left open.  Also updated the campaign `README.md` and `HANDOVER.md` to stress the resolution approach: prefer a performant, high-fidelity exact replacement for a divergent mechanism, default ON when exact and beneficial, with a revert-to-opt-in only as a holding action.

Record: `WORKLOG.md` 261218.029-.030; `wip/correctness-audit-2026-12-15/RESOLUTION-A4-EXACT.md`; `benchmarks/2026-12-18-moe-kq-f16-exact-default.md`; logs `~/gate-a1-local/fork-refresh-r565.log`, `verify-containers-r565*.log`, `issue558-r565.md`.

## 261218.029 (r565) -- correctness audit A4 resolved: exact INT8-WMMA k-quant routed-expert path default ON (blocks `0006` + `0012`)

**What was wrong.**  The r555 holding action had reverted the routed-expert f16 GEMM (`GGML_CUDA_MOE_KQ_F16`) to opt-in
because its divergent arithmetic failed the confident exact-fallback points (0.007674 / 97.434 % on Qwen4-35B-A3B
UD-Q4_K_XL; 0.020436 / 97.886 % on all-Q6_K Qwen3.6-35B-A3B).  A4 is now superseded by an exact default-on path in the
r564 A1 pattern.

**What landed.**  `mmq-moe-kq-f16.cu` (block `0006`) gains `mkqk_*` exact-integer INT8-WMMA kernels for routed Q4_K /
Q5_K / Q6_K experts: exact `quantize_mmq_q8_1` activation quantization (DS4 half2 `(d, sum)` for Q4_K/Q5_K, D4 float
`d` for Q6_K), register-resident integer weight codes and exact half2 scale pairs, MMQ's accumulation order,
`v_wmma_i32_16x16x16_iu8`, J=32/J=64 non-GLU tiles and fused gate+up+SwiGLU.  Default ON on RDNA4.
`GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` disables the early exact path and the in-mmq int8 kernel, restoring stock routed MMQ;
`GGML_CUDA_MOE_KQ_GEMM_CHECK=1` keeps the old Q4_K/Q5_K bit-for-bit checker arm; `GGML_CUDA_MOE_KQ_F16=1` still
selects the old divergent f16 k-quant arm (unset/`=0` now uses the exact path, not the old chain);
`GGML_CUDA_MOE_KQ_F16_GLU=0` / `_J64=0` also gate the exact k-quant fusion/non-GLU J=64 tile.  Headers/comments updated
(block `0006`); `mmq.cu` three call-site comments updated (block `0012`).  No block added or renumbered.

**Verified (tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, derived tip `b547ebf67`).**  Confident Qwen4 point default vs
exact-chain base **0.000000 / 100.000 % PASS**; `GGML_CUDA_MOE_KQ_F16=1` still **0.007674 / 97.434 % FAIL**; all-Q6_K
Qwen3.6 **0.000000 / 100.000 % PASS**; Qwen3.8-Flash-Next GSQ-RCO-IQ3_S exact IQ control vs `I8_IQ=0` **0.000000 /
100.000 % PASS**; `test-backend-ops -o MUL_MAT_ID` **1617/1617**; width probe PASS maxdiff 0; greedy 256-token default
== disabled == `GLU=0` (`1070 chars sha=20aff136f206` Qwen4; `859 chars sha=0e1e59e500e8` Qwen3.6 Q6_K); MTP plain ==
draft-mtp n64 (`251 chars sha=c3edb08344b5`); census default `f16=126/108 f16_glu=63/54 int8=0`, `GLU=0` `f16_glu=0`,
disabled `f16=0 f16_declined=126/108 mmq_j=63/54 mmq_other=126/108`; `GEMM_CHECK=1` logs 0 differing values.
Canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**; whole-set `all` build rc 0; `validate-set.sh` PASS
(strict 21/21, applied tree match, closure 0, block syntax 66 == ratchet); `check-rung-file-sets.py --old
v20-c4b6890f8-r564` 0 unexplained / 0 moved; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh`
clean; `mmq-moe-kq-f16.cu` compiles clean on gfx1100/gfx1151 (RDNA4-gated, no non-RDNA4 runtime change).

**Performance (`llama-bench -p 512,2048 -n 64 -r 5 -t 8 --lazy-mode off`, Qwen4 UD-Q4_K_XL, 2 devices `-sm layer -fa 1`,
`ROCBLAS_USE_HIPBLASLT=0`).**  r564 exact chain **4263.20 / 4295.32 t/s**, new exact default **4489.48 / 4506.67 t/s**
(**+5.3 % / +4.9 %**), old opt-in f16 **4651.99 / 4683.83 t/s** (new default **-3.5 % / -3.8 %** below the divergent
arm; decode flat 77.5-77.8 t/s).  `llama-batched-bench -npp 512 -ntg 128 -npl 1,4,8`: exact default PP
3897/4084/4092 vs disabled 3053/3720/3776 and old f16 3978/4225/4310 t/s, TG flat.

**Records / delivery state.**  `release.json` re-derived to `v20-c4b6890f8-r565` (20 official + 1 temporary = 21
default, 0 optional) with regenerated `patches/` and `rdna-boosts-all.patch`; docs updated: `DIAGNOSTIC.md` §53,
`ENVIRONMENT.md` §53, `INVARIANTS.md` r565, `patches/README.md` 261218.029 + block notes,
`benchmarks/2026-12-18-moe-kq-f16-exact-default.md`,
`wip/correctness-audit-2026-12-15/RESOLUTION-A4-EXACT.md`, campaign README/TODO #474/CAMPAIGNS.  Release
commit/tag/fork-refresh/container actions are NOT performed; they await maintainer sign-off.

## 261218.028 (r564) -- release actions: tag `v20-c4b6890f8-r564`, delivery push, fork re-cut (tip `4974c59d0`, tree `5ac4c796`), issue #558 A1 summary posted

**What was published.**  The r564 fix commit `866a07b77bd210e7689fb03659ece39b2bd7a033` on delivery `main` (applied tree `5ac4c796127e9cc16e07a71a816d18047348e6e1`, `validate-set.sh` PASS, 20 official + 1 temporary = 21 default, 0 optional, derived tip `4974c59d0`) carries `release.json` `release=v20-c4b6890f8-r564`.  Annotated tag **`v20-c4b6890f8-r564`** was placed on `866a07b7` and pushed with `main` to `origin` (`github.com/stew675/llama-cpp-rdna-boosts`).  Both `Validate delivery set` runs (main and tag) completed success; the tag-triggered `Release patch set` workflow completed success and its GitHub release carries the four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`).

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply, applied tree `5ac4c796127e9cc16e07a71a816d18047348e6e1` == `release.json`, deterministic tip `4974c59d09e1b18f5940dbe38261149687766dbf` == `.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %); force-with-lease replaced `41ee00549` on the personal fork, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `4974c59d09e1b18f5940dbe38261149687766dbf`.

**Container images.**  An immediate/follow-up `scripts/build-containers.sh --verify-only` read **3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present** (the `radiance` worker was still on r562/r563).  Per the maintainer's instruction this session did not wait on the worker; the tag is published and the off-host watcher is expected to pick it up.

**Issue #558.**  A1 summary comment `#issuecomment-7857146131` posted to the correctness-audit issue covering the r514 divergence and its three root causes, the exact-path implementation (blocks `0010` + `0012`), the three-arch 0.000000 / 100.000 % KLD and greedy/width/gate results, the exact-vs-chain and exact-vs-old-divergent performance tables, the A3 `dsv4_hc_pre` carried finding, and the campaign status: A1, A4, A7 and A8 resolved, A2-A3 and A5-A6 still open, issue #558 left open.

Record: `WORKLOG.md` 261218.027-.028; `wip/correctness-audit-2026-12-15/RESOLUTION-A1.md`; `benchmarks/2026-12-18-hc-mix-q6k-exact.md`; logs `~/gate-a1-local/fork-refresh-r564.log`, `verify-containers-r564*.log`, `issue558-comment-r564.log`.

## 261218.027 (r564) -- correctness audit A1 resolved: the fused Q6_K hc mixer replays the unfused chain bit for bit and stays default ON (blocks `0010` + `0012`)

**What was wrong.**  The r514 Q6_K hc-up fused mixer (`LLAMA_HC_MIX_Q6K`, Qwen4-35B-A3B UD-IQ4_XS) was default-on with
mean KLD **0.0225-0.0239 / ~93.8 %** same-top-p against the unfused chain at `ub = 8` (limits 0.005 / 98.0 %).  Three
independent arithmetic differences caused it: (1) the down Q8_0 dots did not match `mul_mat_vec_q_ksplit`'s per-arch
nwarps (RDNA4=1 / RDNA3_5=2 / RDNA3_0=8) item mapping and cross-warp reduction order; (2) the Q6_K up dot always
called `vec_dot_q6_K_q8_1_vdr2`, while the chain selects `vec_dot_q6_K_q8_1` on RDNA3_5/generic/VDR1 and `_vdr2` on
RDNA3_0/RDNA4; (3) the collapse did not reproduce the chain's `DSV4_HC_PRE` FMA contraction.  Reverting to opt-in
restored `-0.000000 / 100.000 %` but cost ~30-45 % decode; the maintainer ruled that loss unacceptable and directed an
exact fused path instead.

**What landed.**  Block `0010`: `hc_mix_down_dots_exact<NT,NW,BPR>` (chain-exact Q8_0 down/inject dots per arch, with
hoisted weight block, compile-time `BPR=256` unrolled K loop and `w_up` L2 prefetch blocks), `hc_mix_quant_v_exact`
for the QV=false path, the rows8 Q6_K dot entry point selection per arch/build, collapse `dsv4_fma` via `__fmaf_rn`,
and the `ggml_hc_mix_set_dsv4_pre()` op-param-3 setter (`ggml.h`/`ggml.c`).  Block `0012`: `build_hc_mix` keeps
`LLAMA_HC_MIX_Q6K` default ON (`=0` chain kill-switch), requires Q8_0-or-null inject for `up_q6k`, and calls
`ggml_hc_mix_set_dsv4_pre(dst_t, cparams.fused_dsv4_hc_pre)`.  The Q8_0-up mixer is unchanged (A2 remains open).  No
block was added, renumbered or removed; the WIP `a1-exact-wip` branch was folded into the existing block chain at
base `c4b6890f8`.

**Verified (folded tree `5ac4c796127e9cc16e07a71a816d18047348e6e1`, derived tip `4974c59d0`, r564).**  Reaching point
Qwen4-35B-A3B `UD-IQ4_XS`, `-c 512 -b 512 -ub 8 --chunks 64 -ngl 99 -fa on -lzm on`, `ROCBLAS_USE_HIPBLASLT=0`:
default vs chain base and `LLAMA_HC_MIX_Q6K=0` vs chain base both read **0.000000 / 100.000 %** on gfx1201
(`0,1,2`), gfx1100 (`fingon`) and gfx1151 (`halo`).  Greedy 256-token text default == off on all three (`1064
8e1cc9de1f6b`, `1140 1c3534fdf5f4`, `1186 c3cd95203ee5`); width probe W=1..8 PASS maxdiff 0 with identical logs;
`test-backend-ops -o HC_MIX -o HC_COMBINE_MIX` 23/23 per backend on all three; `gate-hc-fusions.sh` PASS on all
three (`464 1dc9d7654a91`, `462 dd4b8b6abb62`, `442 121688d4cf5f`) with non-vacuous census (`w_up=q6_K`
`lowrank256-rows8` default, no Q6_K line with `LLAMA_HC_MIX_Q6K=0`).  Canonical `gate-prefill-logits.sh` **0.000017 /
99.922 %**; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean; whole-set `all` build
rc 0; `validate-set.sh` PASS (strict 21/21, tree match, closure 0, rung 0 unexplained / 3 new defines, block syntax
66 unchanged); `check-rung-file-sets.py --old v20-c4b6890f8-r563` 0 unexplained / 0 moved.  On halo the default
`DSV4_HC_PRE=1` matches chain pre1 exactly; the pre0/pre1 difference is the pre-existing A3 arm.

**Performance** (`llama-bench -ngl 99 -fa 1 -ctk q8_0 -ctv q8_0 -p 128 -n 128 -r 2 --lazy-mode off`, interleaved
default/off): gfx1201 1× R9700 tg128 **110.65/110.54 vs 76.77/76.02 (+44.8 %)**; gfx1100 **144.85/145.63 vs
112.95/112.45 (+28.8 %)**; gfx1151 **59.15/59.16 vs 55.93/55.92 (+5.8 %)**; pp128 flat on all three.  Against a
fresh build of the old divergent r563 tree on the same remotes (temporary `build-rocm-olddiv`, interleaved, same
command/model/flags; source restored and old build dirs removed after): gfx1100 exact **145.80/145.76** vs
old-divergent **145.60/145.56** (flat, +0.1 %); gfx1151 exact **59.14/59.16** vs old-divergent **61.71/61.74**
(**-4.2 %**); local gfx1201 exact 110.6 vs old divergent ~111.6 (~-0.9 %).  Exactness is therefore free on gfx1100,
costs ~1 % on gfx1201 and ~4 % on gfx1151 relative to the old divergent kernel.

**Records / delivery state.**  `release.json` re-derived to `v20-c4b6890f8-r564` (20 official + 1 temporary = 21
default, 0 optional) with regenerated `patches/` and `rdna-boosts-all.patch`; docs updated: `DIAGNOSTIC.md` §59,
`GREEDY-PURITY.md` §123, `ENVIRONMENT.md` §59, `INVARIANTS.md` r564 (including the A3 `dsv4_hc_pre` contract(off)
finding), `patches/README.md` 261218.027 + block notes, `scripts/gate-hc-fusions.sh` comments,
`benchmarks/2026-12-18-hc-mix-q6k-exact.md`, `wip/correctness-audit-2026-12-15/RESOLUTION-A1.md`, campaign
`README.md` and `TODO.md` #474 status.  Release commit/tag/fork-refresh/container actions are NOT performed in this
entry; they await maintainer sign-off.

**Campaign status.**  A1 resolved; A2-A3 and A5-A6 remain open, as do the remaining record contradictions and §6
policy/instrumentation recommendations (`TODO` #474 remains OPEN).

Record: `benchmarks/2026-12-18-hc-mix-q6k-exact.md`; `wip/correctness-audit-2026-12-15/RESOLUTION-A1.md`;
`INVARIANTS.md` r564; `DIAGNOSTIC.md` §59; `GREEDY-PURITY.md` §123; `patches/README.md` 261218.027.

## 261218.026 (r563) -- release actions: tag `v20-c4b6890f8-r563`, delivery push, fork re-cut (tip `41ee00549`, tree `f497881a`), containers verified 6/6, issue #562 answered and closed

**What was published.**  The r563 fix commit `743d05c73ae6196023bcbdf9ff87edc459c29e6a` on delivery `main` (applied tree `f497881ae5457e10fcedc0f1cc381b008ab26ca2`, `validate-set.sh` PASS, 20 official + 1 temporary = 21 default, 0 optional, derived tip `41ee00549`) carries `release.json` `release=v20-c4b6890f8-r563`.  Annotated tag **`v20-c4b6890f8-r563`** was placed on `743d05c7` and pushed with `main` to `origin` (`github.com/stew675/llama-cpp-rdna-boosts`).  The tag-triggered `Release patch set` workflow completed success and its GitHub release carries its four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`); both `Validate delivery set` runs (main and tag) completed success.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply, applied tree `f497881ae5457e10fcedc0f1cc381b008ab26ca2` == `release.json`, deterministic tip `41ee005490c786589970d3332a9ab03a30db5aa7` == `.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %); force-with-lease replaced `91bc74788` on the personal fork, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `41ee005490c786589970d3332a9ab03a30db5aa7`.

**Container images.**  An immediate `scripts/build-containers.sh --verify-only` read 3 missing, 0 stale, 0 module-coverage, 3/6 present (the worker was still on r562).  The `radiance` worker picked up `v20-c4b6890f8-r563` and pushed; the follow-up `--verify-only` reads **0 missing, 0 stale, 0 module-coverage, 0 unverifiable, 6/6 present**, every moving tag carries this release (`sha256:ca513ceca109`), and the published module covers all 11 image architectures (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).

**Issue #562.**  Final comment `#issuecomment-7853270103` posted (without emdashes) covering the fixed root cause, the block `0000` Meta-sharing decline, both build shapes (fat multi-arch and per-arch + multi-ar), no configuration/build changes, @kapitalmouse's MMB concern (per-device defaults compose; env overrides are process-wide; remaining `GGML_CUDA_MMB_DENSE=1` RDNA4 `IQ4_XS` doc note recorded as follow-up), the homogeneous 2x R9700 numbers, gates and release references; issue closed as completed.  The campaign directory moved from `wip/issue-562-multiar-spec-decode/` to `archive/work/issue-562-multiar-spec-decode/` and `wip/CAMPAIGNS.md` carries the archive note.

Record: `WORKLOG.md` 261218.025-.026; `archive/work/issue-562-multiar-spec-decode/` (README, logs including `fork-refresh-r563.log` and `verify-containers-r563.log`); `INVARIANTS.md` r563; `patches/README.md` 261218.025; `DIAGNOSTIC.md` §1.3.

## 261218.025 (r563) -- issue #562: HOP-11 compute-buffer sharing declines Meta (`-sm tensor`) splits so draft/target graph reuse survives, block `0000`

**Problem.**  r545 -> r559 `draft-mtp` decode on a `-sm tensor` split regressed by a fixed ~12-13 ms per target forward pass (independent of verify width); the r555/r556 MMB/MOE opt-ins did not recover it.  HOP-11 (`d316259b1`, carried at r546) shares the target and draft compute-buffer pool via `ggml_backend_sched_new_child()`, and `ggml_gallocr_alloc_graph()` resets the shared buffers on every new allocation.  The Meta compute buffer used by `-sm tensor` always advertises `.reset = ggml_backend_meta_buffer_reset`, so `ggml_vbuffer_has_reset()` bumps `pool->gen` on every allocation and the target/draft graphs invalidate each other.  Simple CUDA buffers have `.reset = NULL`, so single GPU and `-sm layer` kept graph reuse.  The regression is therefore in the homogeneous 2-GPU tensor split too (this box), not only mixed-architecture pairs.

**Fix.**  `src/llama-context.cpp` (`sched_shared_parent()`, block `0000`): decline HOP-11 compute-buffer sharing when any backend of the split is `GGML_BACKEND_DEVICE_TYPE_META` (log `the split uses the Meta backend, not sharing its compute buffers`).  The draft falls back to its own compute buffer (the r545/unshared layout) and graph reuse works again.  No new env var, no block added/renumbered/removed; block `0000` amended via fixup + `git rebase --autosquash` at base `c4b6890f8`; blocks `0001`-`0019` and `0300` replayed strictly.

**Measured (gfx1201, 2x R9700 homogeneous, ROCm 10.2; Qwen4-35B-A3B UD-Q4_K_XL, `-sm tensor -fa on -c 8192 -b 2048 -ub 2048 -ctk q8_0 -ctv q8_0 --spec-type draft-mtp --spec-draft-n-max 3`, 128 tokens, `ROCBLAS_USE_HIPBLASLT=0`).**  Pre-fix r562 default **121.9 t/s**, `-lv 4 graphs reused = 0`; r562 with `LLAMA_SHARE_COMPUTE_BUFFERS=0` **162.9 t/s**, `graphs reused = 10`; fixed default **162.6 t/s**, `graphs reused = 10` with the Meta-decline line.  Controls: 1 GPU and `-sm layer` pre-fix reuse graphs (`graphs reused = 10`).

**Verification (fixed tree `f497881ae5457e10fcedc0f1cc381b008ab26ca2`, derived tip `41ee00549`).**  Coherence Qwen3.5-4B Q8_0 seed 42 3-GPU `-sm tensor`: n20 `1c5d32ac537d`, n24 `7e6229b260f6`; `gate-prefill-logits.sh` **PASS 0.000017 / 99.922 %**; `gate-mtp-dev-rows.sh` **PASS** (`ef279d67a708`, 84/126); `gate-spec-purity.sh` **PASS** (both caches, 3-GPU tensor, width probe maxdiff 0); `gate-meta-slot.sh` **PASS** (plain == mtp == chain, role non-vacuity diverges); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; whole-set `all` build rc 0.  Release actions (tag, fork refresh, containers) not performed in this entry.

Record: `archive/work/issue-562-multiar-spec-decode/README.md` and `logs/`; `patches/README.md` 261218.025; `INVARIANTS.md` r563; `DIAGNOSTIC.md` §1.3.

## 261218.024 (r562) -- release actions: tag `v20-c4b6890f8-r562`, delivery push, fork re-cut (tip `91bc74788`, tree `2e206a2f`), containers verified 6/6, issue #556 answered and closed

**What was published.**  The r562 fix commit `d7e06f8a43f53d7d1405962e6b8cbace65d079ec` (applied tree `2e206a2fa60e1228d15a6e05f8439ade373e76cc`, `validate-set.sh` PASS, 20 official + 1 temporary = 21 default, 0 optional, derived tip `91bc74788`) carries `release.json` `release=v20-c4b6890f8-r562`.  Annotated tag **`v20-c4b6890f8-r562`** was placed on `d7e06f8a` and pushed with `main` to `origin` (`github.com/stew675/llama-cpp-rdna-boosts`; pushed over https because the ssh agent is not loaded in this session).  The tag-triggered `Release patch set` workflow completed success and its GitHub release carries the four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`, `SHA256SUMS`); both `Validate delivery set` runs (main and tag) completed success.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates` at `.base` (`c4b6890f8`): strict 21/21 apply, applied tree `2e206a2fa60e1228d15a6e05f8439ade373e76cc` == `release.json`, deterministic tip `91bc74788ab480176769e1fcd7e3281c06d6587b` == `.tip`; gates green (shlib 16/16, coherence, canonical prefill-logit 0.000017 / 99.922 %); force-with-lease replaced `0e181848c` on the personal fork, and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `91bc74788ab480176769e1fcd7e3281c06d6587b`.  (Origin URL was temporarily set to https for the push and restored to ssh afterwards.)

**Container images.**  A `scripts/build-containers.sh --verify-only` immediately after the tag read 3 missing, 0 stale, 0 module-coverage, 3/6 present (the worker was still on r561).  The `radiance` worker picked up `v20-c4b6890f8-r562` and pushed; the follow-up `--verify-only` reads **0 missing, 0 stale, 0 module-coverage, 0 unverifiable, 6/6 present**, every moving tag carries this release (`sha256:806ed627cc4c`), and the published module covers all 11 image architectures (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200 gfx1201`).

**Issue #556.**  Final follow-up comment `#issuecomment-7851585352` posted (without emdashes) covering the root cause, the block `0012` fix (2 MiB host-pool VMA alignment + guarded in-process KFD re-arm poll, `MOE_HOST_POOL_KFD_REARM=0` kill-switch, MES firmware side-effect caveat and kernel-side durable fix), the 600-token/greedy-text/spec-mtp/GTT/eviction numbers, the gates and the `archive/work/issue-556-mmproj-speed/` record; the issue was closed as completed.  The campaign directory moved from `wip/issue-556-mmproj-speed/` to `archive/work/issue-556-mmproj-speed/` and `wip/CAMPAIGNS.md` carries the archive note.

Record: `WORKLOG.md` 261218.023-.024; `archive/work/issue-556-mmproj-speed/` (README §10-§12, HANDOVER, harness, saved diff, logs including `fork-refresh-r562.log` and `verify-containers-r562.log`); `INVARIANTS.md` r562; `patches/README.md` 261218.023; `DIAGNOSTIC.md` §1.2.1.

## 261218.023 (r562) -- issue #556 fix landed as a block `0012` amendment on r561: guarded in-process KFD re-arm watchdog + 2 MiB host-pool VMAs, re-cut to `v20-c4b6890f8-r562`

**Rebase and amendment.**  Delivery `main` fast-forwarded to origin/main r561 (`984e6a4d`, `release.json` tip `0e181848c`, tree `c93487d8`); the uncommitted issue-556 campaign records were replayed onto it and the earlier campaign entries renumbered `261218.006`-`.011` to `.017`-`.022` (r561 already owns `.006`-`.016`).  The saved `moe-expert-cache.cu` diff was rebased onto the r561 applied chain (`apply-all.sh` at `c4b6890f8`): on r561 its context first applies cleanly at the block `0012` rung (the layer carrying the current host-pool allocation/placement code), so it was amended into block `0012` via a fixup commit and `git rebase --autosquash c4b6890f8`; blocks `0013`-`0019` and `0300` replayed with no conflicts.  No block was added, renumbered or removed; `recut-chain.py` was not used (amend-and-rebase keeps attribution clean).  The working chain reads tree `2e206a2fa60e1228d15a6e05f8439ade373e76cc` (tip `b4587c752`); `make-patches.sh` + `make-release.sh` derived canonical tip `91bc74788`, same tree, and wrote `release.json` as `v20-c4b6890f8-r562` (20 official + 1 temporary, 21 default, 0 optional).  `validate-set.sh` reconciled against the newest tag (r560, the tag before HEAD) and a direct `check-rung-file-sets.py --old v20-c4b6890f8-r561` confirmed 0 unexplained / 0 moved / 1 new (the new `MOE_HOST_POOL_KFD_REARM` env var).

**What it carries.**  `ggml/src/ggml-cuda/moe-expert-cache.cu`: (1) `pool_mmap_thp_alloc` returns a 2 MiB-aligned VMA of 2 MiB-multiple length (`POOL_MMAP_ALIGN`, map extra then `munmap` head/tail) with the rounded `alloc_bytes` registered/munmapped; (2) a detached 0.5 s KFD poll (`MOE_HOST_POOL_KFD_REARM`, default on, Linux + `GGML_USE_HIP`) started once a host pool is built runs `open("/dev/kfd")` -> `AMDKFD_IOC_CREATE_PROCESS` -> `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)` -> `close()`, no-op where ioctls are absent/ENOTTY/EINVAL/ENOSYS.  Documented in `DIAGNOSTIC.md` §1.2.1 with the MES-firmware-side-effect caveat and the kernel-side durable fix.

**Validation (r561 + fix tree `2e206a2f`, gfx1201, ROCm 10.2, 1x R9700, default khugepaged 10000, `MOE_EXPERT_HEATMAP=load`).**  600-token `nomm` runs: **86.18 / 86.20 / 86.19 t/s** (11.60 ms/tok; 3 fresh processes); warm 300 / req 150 armed **83.73 / 80.37 t/s** against `MOE_HOST_POOL_KFD_REARM=0` **47.68 / 48.45 t/s**; greedy text byte-identical slow vs armed (warm `6995c0ac22918f50`, req `6d8e92f7eb613b1a`); `--spec-type draft-mtp` 600 tokens **127.90 t/s** (`ab81eb194c3922c3`).  All 120 host-pool VMAs read 2 MiB-aligned start/end and length, fully huge (`AnonHugePages == Rss`); `evicted_ms` stayed 0 across a 14 s idle (past the 10.24 s khugepaged grid) plus a request; GTT 34,619,392 B identical at health/idle/request (no leak).

**Gates on the r562 tree/tip (derived apply tip `91bc74788`, tree `2e206a2f`).**  `validate-set.sh` **PASS** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66, rung 0 unexplained / 1 new env, credit 0 debt, Windows portability, system headers, macro-brace scan, tree hygiene); `check-rung-file-sets.py --old v20-c4b6890f8-r561` **OK** (0 unexplained, 0 moved, 1 new); `gate-host-pool.sh` **60/60 PASS**; `gate-moe-residency-repro.sh` **PASS** (8/8 claim `86b796d314e3`, rows-host 4/4, controls agree, evictions 9766, acceptance 0.68836); `gate-prefill-logits.sh` **PASS 0.000017 / 99.922 %**; `gate-moe-promise.sh --seq-only` **PASS** (no repair line, broken=0 repaired=0, stale=2304, S1/S2 prompt_n 29/29); its `fault` arm is not runnable on this single-R9700 box (identity arena needs >= 2 R9700s; with `FAULT_DEVS=0` it read broken=0, so vacuous here, not a change failure); `check-shlib-symbols.sh` **16/16 OK**; `check-gen-docs.sh` **OK**; `check-gpu-faults.sh` **clean**; whole-set `all` build rc 0.  Records: `patches/README.md` 261218.023, `INVARIANTS.md` r562, `DIAGNOSTIC.md` §1.2.1, `archive/work/issue-556-mmproj-speed/README.md` §12, `wip/CAMPAIGNS.md`; saved diff `archive/work/issue-556-mmproj-speed/issue-556-fix.patch`; raw validation and gate logs under `archive/work/issue-556-mmproj-speed/logs/`.  Release commit/tag/fork/container/issue actions are recorded in `WORKLOG.md` 261218.024.

## 261218.022 (r554 validation tree) -- issue #556 fix implemented and validated on r554: guarded in-process KFD re-arm watchdog + 2 MiB host-pool pool VMAs (block ownership corrected to `0012` at the r561 rebase, 261218.023)

**What was implemented.**  On the r554 tree (`75439d071`, tree `70a759df`) as a local validation branch, only `ggml/src/ggml-cuda/moe-expert-cache.cu` (block `0008`; the block that introduces the host-pool allocator/placement) changed: (1) `pool_mmap_thp_alloc` now returns a VMA whose start is 2 MiB aligned and whose length is a whole 2 MiB multiple (`POOL_MMAP_ALIGN`, map extra then `munmap` head/tail), with the caller registering/munmapping the rounded `alloc_bytes`; (2) a detached 0.5 s background poll (`MOE_HOST_POOL_KFD_REARM`, default on) starts once a host pool is built, doing `open("/dev/kfd")` -> `AMDKFD_IOC_CREATE_PROCESS` -> `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)` -> `close()`; Linux + `GGML_USE_HIP` only, compile-time/runtime no-op where the ioctls are absent or return ENOTTY/EINVAL/ENOSYS, and silent where `/dev/kfd` is missing/unpermitted.  The kill-switch is documented in `DIAGNOSTIC.md` §1.2.1 with the MES-firmware-side-effect caveat and the kernel-side durable fix.  On r554 this was recorded as block `0008`; the r561 rebase (261218.023) showed the host-pool allocation context these hunks edit first exists cleanly at the block `0012` rung, so the amendment landed in block `0012`.  The diff is saved at `archive/work/issue-556-mmproj-speed/issue-556-fix.patch`; nothing in `patches/` was edited on r554, no block added/renumbered, no `TODO` row, no commit or push in the delivery repo.

**Validated combination (gfx1201, ROCm 10.2, 1x R9700, default khugepaged `scan_sleep_millisecs=10000`, `MOE_EXPERT_HEATMAP=load`).** Validation tree `10d00fb2f454c253d626c56524ead9fe6705d706` (local tip `c2dc79f38`), whole-set `all` build rc 0.  600-token `nomm` runs: **86.26 / 86.23 / 84.21 t/s** (11.59 / 11.60 / 11.87 ms/tok; 3 fresh processes); warm 300 tokens 85.13 t/s; `--spec-type draft-mtp` 600 tokens **123.10 t/s**.  Greedy text byte-identical slow vs armed (`HASH_TEXT=1`, no `--mmproj`): warm `6995c0ac22918f50`, request `6d8e92f7eb613b1a`; `MOE_HOST_POOL_KFD_REARM=0` read 47.83 / 48.49 t/s and started no watchdog, armed read 85.13 / 86.24 t/s.  Alignment: all 120 host-pool VMAs read start and end 0 mod 2 MiB, length 274.0 MiB, `AnonHugePages == Rss` (fully huge); `evicted_ms` stayed 0 across a 14 s idle (past the 10.24 s khugepaged grid) plus a request; GTT read 34,619,392 B identically at health, after the 14 s idle (>= 28 re-arm cycles) and after the request (no leak).  `/tmp` logs; GPU journal clean (`check-gpu-faults.sh`).

**Gates run on the validation tree.** `gate-host-pool.sh` (MODEL=Flash-Next GSQ-IQ3_XXS): **60/60 PASS** (all pool arms, KLD pinlate mixture, text identical).  `gate-moe-residency-repro.sh`: **PASS** (claim 8/8 one text `86b796d314e3`, rows-host 4/4, pressure/trigger controls agree, evictions 9766, draft acceptance 0.68836).  `gate-prefill-logits.sh` canonical: **PASS 0.000017 / 99.922 %**.  `gate-moe-promise.sh` with MODEL=Flash-Next 5bpw: `seq` arm **PASS** (no repair line, broken=0 repaired=0, stale=2304, S1/S2 prompt_n 29/29, same text); the `fault` arm is **not runnable on this box** (only one R9700 present; identity arena needs >= 2 R9700, with `FAULT_DEVS=0` it read broken=0, so the arm is vacuous here, not a change failure -- rerun with 2+ devices).  `check-windows-portability.sh`: OK; `check-system-headers.py`: OK; `check-shlib-symbols.sh`: 16/16 OK; `check-gpu-faults.sh`: clean.  **Deferred until the rebase/re-cut** (release preparations paused at the maintainer's direction while another session landed r555/r556 on origin/main): `validate-set.sh`, `check-rung-file-sets.py`, the `patches/README.md` block note, the `release.json` re-cut.  `~/llama.cpp` restored to clean r554 (`rdna-boosts`, tip `75439d071`, tree `70a759df`) and rebuilt; khugepaged at 10000, no tracefs changes, no leftover processes.  Optional open questions in README §10.2 were not pursued.

## 261218.021 (r554) -- wip campaign `issue-556-mmproj-speed`: maintainer approval of the delivery shape (in-process KFD re-arm thread + 2 MiB host-pool alignment)

**Decision.**  The maintainer approved (2026-12-18) implementing, as a block amendment to the delivery, both (1) the guarded background re-arm thread in the ggml-cuda/HIP backend (the validated in-process 0.5 s poll: `open(/dev/kfd)` -> `AMDKFD_IOC_CREATE_PROCESS` -> `AMDKFD_IOC_RUNTIME_ENABLE(mode_mask=0)` -> `close`, Linux + `GGML_USE_HIP` guarded, started only when the MoE host pool is active, default-on with an opt-out env kill-switch, no-op where the ioctl is absent/ENOTTY) and (2) rounding the host-pool `mmap` allocation/alignment up to 2 MiB (`pool_mmap_thp_alloc` / `POOL_PLACE_ALIGN`) so khugepaged has no non-huge boundary pages to collapse and the KFD queue evict/restore decay stops.  Scope of the approval is those two changes; a new block or renumbering is still a maintainer decision and a `TODO.md` item still needs asking first.  No patch edited yet; the next session implements, validates the combination (default khugepaged, 600-token runs, greedy text with `MOE_EXPERT_HEATMAP=load`, GTT flat, spec-mtp, `evicted_ms`/evq proof), runs the gates owed (`gate-host-pool.sh`, `gate-moe-promise.sh`, `gate-moe-residency-repro.sh`, `gate-prefill-logits.sh`, `validate-set.sh`, `check-rung-file-sets.py`, `check-shlib-symbols.sh`, `check-windows-portability.sh`), records a new dated entry, and cuts the amendment through the normal re-cut flow.  Records updated: `archive/work/issue-556-mmproj-speed/README.md` §10.3 (decision), `archive/work/issue-556-mmproj-speed/HANDOVER.md` §0 + prompt for the implementation session, `wip/CAMPAIGNS.md` status.  Docs-only change: no gates owed (AGENTS.md *Verify*).  Nothing in `patches/`, no new block, no `TODO` row.

## 261218.020 (r554) -- wip campaign `issue-556-mmproj-speed`: the arming action is the KFD/MES debug-context op (`SET_SHADER_DEBUGGER` on a fresh KFD process context); an in-process 0.5 s KFD poll gives deterministic mode C (85-86 t/s at 600 tokens)

**What ran.**  Kernel-side traces (`kprobe` on `kfd_dbg_set_mes_debug_mode`, `amdgpu_mes_set_shader_debugger`, `amdgpu_amdkfd_alloc_kernel_mem`, `amdgpu_gart_invalidate_tlb`, `add_queue_mes`; `amdgpu_device_rreg/wreg`; `amdgpu_iv`) plus KFD ioctl logs and the `timeline.py`/`preload_act.cpp`/`rawk_kfd.c`/`keeper.cpp` harness against the clean r554 build (tree `70a759df`).  `MOE_EXPERT_HEATMAP=load`, sequential, khugepaged paused for the isolation runs and default (`10000`) for the end-to-end ones.  `~/llama.cpp` left clean r554; nothing in `patches/`, no `TODO` row (issue #556 is the handle).  Kernel tracefs restored (original 4 kprobes), khugepaged restored to 10000, no leftover processes.

**Findings (README §10).**  (1) **Only the MES `SET_SHADER_DEBUGGER` op arms, and only on a fresh KFD process context**: `AMDKFD_IOC_RUNTIME_ENABLE` -> `kfd_dbg_set_mes_debug_mode` -> `amdgpu_mes_set_shader_debugger(addr=fresh pdd proc_ctx BO, cntl=8 TRAP_EN=1, flags=0, trap_en=1)` (ret 0) flips a warm slow server 47.7 -> 81.5 t/s.  Ruled out: `ACQUIRE_VM`; KFD alloc/map + 5x `gart_invalidate_tlb` (HDP + VMID-0 TLB flush) + MES `ADD_QUEUE` from a helper with `RUNTIME_ENABLE` suppressed (`no_rt.so`: 47.49); in-process `hipStreamCreate` (adds a queue after arm, stays 81.55); `CREATE_PROCESS` alone (47.85); `RUNTIME_ENABLE` on the server's existing primary proc ctx (47.88, identical msd args) and a repeat call on the secondary's existing proc ctx (47.82); a *new* secondary re-arms (80.96) and closing the fd keeps fixed fast.  (2) **In-process route**: `open(/dev/kfd)` + `AMDKFD_IOC_CREATE_PROCESS` + `AMDKFD_IOC_RUNTIME_ENABLE(mask 0 or 1)` from the server's own process arms (81.5-81.6), works with/without `ACQUIRE_VM`.  (3) **Decay** = khugepaged SVM invalidation -> `kfd_process_evict_queues`/`restore` (trace: `evq`/`rsq` + `add_queue_mes`, no kdbg/msd); with khugepaged paused the state persists across a 7.3 s SCLK=0 GFXOFF idle (81.26 t/s) — GFXOFF ruled out.  (4) **Startup transient** at ~0.6-0.8 s (server progress RSS ~0.5-0.6 GiB -> 0.84 GiB): arms before it are undone, arms at >=0.8 s stick; it tracks progress (drifts with tracing) and coincides with the host-pool mmap/memset start (0.687 s), with no KFD ioctl (0.3-4.4 s empty), no amdgpu trace event (0.6-3.0 s empty) and no SMU/HDP burst — unnamed.  (5) **`--mmproj`**: GPU mmproj fast 4/5 with a clean 246-entry trace showing **no** extra `msd`; `--mmproj --no-mmproj-offload` slow 47.83 (so the 1 GiB file-load delay alone is not the fix); mmproj GPU + arm at T=0.5 slow 2/2 -> the transient exists with mmproj too, so its ~8.9-9.0 s GPU/slab/warmup work is the unexplained fast path (open question).  Slow vs fast `amdgpu_iv` histogram identical (no trap interrupts).  Lockdown blocks `resource5` mmap, so the register could not be read (`gpu_reg.c` kept for an unlocked box).  Kernel-side observation: 7.3.8's RS64 proc-ctx-array code has `kfd_dbg_set_mes_debug_mode` allocate `proc_ctx_bo` without `proc_ctx_array_index` (slot 0 aliasing) — a candidate kernel bug, not delivered.

**Validated in-process workaround (README §10.3).**  A background poll in the server every 0.5 s (`open(/dev/kfd)` -> `CREATE_PROCESS` -> `RUNTIME_ENABLE(0)` -> `close`) with **default khugepaged**, no `--mmproj`, no external process, no explicit wait: warm 85.13-85.32 t/s; **600-token 85.40 / 85.58 / 86.57 t/s** (3 runs); GTT unchanged 12 472 320 B after 40+ cycles (~1 ms/cycle); greedy text identical slow vs armed (`6995c0ac22918f50` warm, `6d8e92f7eb613b1a` req); spec-mtp armed 121-126 t/s.  `find_process_by_mm()` filters PRIMARY, so the transient secondary does not shadow the server's primary process.  **Fix options for the maintainer (no patch edited, approval required):** a guarded background re-arm thread in the ggml-cuda/HIP backend, only when the MoE host pool is active, opt-out env kill-switch default-on, no-op where `AMDKFD_IOC_CREATE_PROCESS` is ENOTTY; optional 2 MiB host-pool alignment (handover §2.3) to remove the khugepaged invalidation source; the durable fix is kernel-side (the state is a MES firmware side effect, not a documented API).  Harness added/extended: `preload_act.cpp` (`kfdsec`/`kfdsec_*`/`kfdrt2`/`watchdog`/`I556_EARLY`/`I556_IOLOG`), `no_rt.c`, `gpu_reg.c`, `rawk_kfd.c`, `timeline.py` (`trace`, `iv`, `SIG_AT_S`, `EXTRA_ARGS`, `HASH_TEXT`).

## 261218.019 (r554) -- wip campaign `issue-556-mmproj-speed`: long-request correction -- `--mmproj` fast decays (53 t/s at 600 tokens); a live external HIP context holds ~86 t/s for the full request

**What ran.**  `arm.py` at `MAXTOK=600` (`MOE_EXPERT_HEATMAP=load`, external holder lives after server health) and timing runs of a minimal companion `/tmp/hold` (`1`/`50`/`600` MiB, `HOLD_FREE=1`) relative to server startup; helper script `/tmp/ctx_test.py` (not committed) and the existing holder harness.

**Findings (README §9.4.1).**  (1) **`--mmproj` is not a persistent mode C on a long request**: 600 tokens read **53.03 t/s** (18.86 ms/tok) with `--mmproj`, against 48.47 t/s for `nomm` — fast for only the first ~2-3 s of decode, then mode A; the earlier 85 t/s arms were 30-300 tokens and ended inside the fast window.  (2) **An external HIP process that stays alive keeps the server at mode C**: `nomm` + holder 1/50/600 MiB alive after health read **86.14 / 86.18 / 86.25 t/s** for 600 tokens (~11.6 ms/tok, cpu 12.8 s), and `HOLD_FREE=1` 600 MiB also 86.20; `hold 1`'s HIP context adds ~210 MiB VRAM, so the keeper is a second live KFD context/VMID or its ~210 MiB runtime footprint (not separated yet; in-process 600 MiB ballast did not flip it).  (3) **Timing is load-bearing**: a companion started 0.1 s after the server process (before the server's HIP context exists) gives 48.65 t/s; started 2 s or 6 s into load gives 86.98 / 82.64 t/s; created after health then killed before the request gives 55.27 t/s (only the ~4 s transient).  This is the first repeatable ~86 t/s route without `--mmproj`, via a companion process; it needs maintainer approval before any helper-process code/default, plus full release gates, greedy-text/purity checks and lifecycle/cross-platform guards.  Mode-B fallback (deterministic ~68 t/s) remains the clean floor; root-causing the KFD/VMID state is the preferred fix.  `~/llama.cpp` remains clean r554 (70a759df) and rebuilt; nothing in `patches/`, no `TODO` row.

## 261218.018 (r554) -- wip campaign `issue-556-mmproj-speed` step 1-3 continued: per-node replay stall (~20 us/affected node), requires DR+COLD; fast state is a ~4 s runtime window armed by any hipInit; minimal HIP graph repro negative

**What ran.**  Applied the scratch instrumentation to the clean r554 tree and added GPU `wall_clock64` stamp kernels at captured graph node boundaries, per-node pointer-type census, graph-instantiate timing, mem_gen-bump recapture, graph-upload and in-process-ballast probes; ran sequential `rocprofv3 --kernel-trace` tokens for mode A (default nomm), both mode-B arms (`GGML_MOE_DEVREMAP=0`, `MOE_HOST_POOL_COLD=0`) and mode C (`--mmproj`), plus the minimal 30-node HIP graph repro (`archive/work/issue-556-mmproj-speed/hipgraph_repro.cpp`) and trigger experiments (`hip_trig.cpp`, two-request scripts).  `MOE_EXPERT_HEATMAP=load`; sequential; `~/llama.cpp` restored clean r554 (70a759df) and rebuilt afterwards.

**Findings (README §9).**  (1) The ~9 ms/token gap is a **fixed ~20 us per affected graph node** (rocprof splits it as ~+10 us kernel duration + ~+10 us following gap; cumulative offsets confirm the stall is at node boundaries; MoE block counters stay identical and tiny/fast kernels are untouched).  It is **node-specific, not kernel-specific**: the slow-node pattern is identical across two independent slow processes (layer 6/20), and the same `mul_mat_vec_q_ksplit` template/grid is slow at layer-6 node 13 and fast at node 15 with identical parameter blocks except the weight pointer.  (2) It **needs DR+COLD**: in both mode-B traces every graph kernel is at mode-C speed; mode B's ~68 t/s floor is ~116 extra host `copyBuffer` fills/token (161 vs 45), not slow replay; `MOE_HOST_POOL_COLD=0` stands DR down entirely (`remap_k blk=0`) and `GGML_MOE_DEVREMAP=0` leaves 9 k vs 1.39 M cold blocks.  (3) The switch is **runtime, not capture**: recapturing all graphs in a fast window does not carry fast past the window; **any process calling `hipInit` after server startup arms fast for ~4 s wall time** (48 KB VRAM, no queue; re-armable; decays even while requests run; two CPU busy loops can flip it back; before server load it is lost to the ~11 s load).  Ruled out: clocks (sclk 3.42 vs 3.50 GHz, mclk 1258 MHz both, fclk/socclk not proportional), CPU freq, runtime-PM, free VRAM alone (in-process 600 MiB ballast does not flip; pre-server holder does not; post-health holder does), host-alias throughput (`alias_read` unchanged after 6 s), and the DR mapped-lag `__threadfence_system` path (scratch `use_flag=false` event-only lag test: 43.4 t/s, no improvement).  (4) Minimal HIP graph repro: 30 dense + host-alias kernels replayed flat (~0.758 ms) at 0/1/100/600/860 MiB ballast and after 6 s sleep; one `hipGraphLaunch` is 2.7 us host wall, so replay is batched (the tight-loop CPU scaling was runtime queue-full busy-wait).  No reproducible minimal trigger yet.

**Fix options (no block proposed).**  README §9.5: (a) mode-B fallback (deterministic ~68 t/s, removes the cliff at the cost of the mode-C gain), (b) keep sync-free DR routing but stop the graph's in-graph host-pool reads/fills triggering the per-node stall (needs the unnamed GPU/driver side effect), (c) find a supported way to make mode C persistent (the external hipInit effect is ~4 s and not a delivery mechanism).  Any delivery change is a block amendment and needs maintainer approval.  Nothing in `patches/`, no `TODO` row (issue #556 is the handle); scratch instrumentation extended in `archive/work/issue-556-mmproj-speed/scratch-instrumentation.patch`, new `hipgraph_repro.cpp`/`hip_trig.cpp`.

## 261218.017 (r554) -- wip campaign `issue-556-mmproj-speed` step 1-3 investigation: the 9 ms/token gap is CUDA-graph replay, not the MoE kernel / DR policy / free-VRAM read

**What ran.**  Rebuilt `~/llama.cpp` cleanly at r554 (`base c4b6890f8` + `scripts/apply-all.sh`, tree `70a759df`, `~/bin/build-llama-rocm`) and re-ran the matrix (N=6 fresh processes per arm, `MOE_EXPERT_HEATMAP=load`): `nomm` 47.56-47.87 t/s 6/6; `mm` 84.98-85.31 t/s 5/6 with one 47.62; `mm --no-mmproj-offload` 47.61-47.90 6/6; `nomm GGML_MOE_DEVREMAP=0` 68.35-68.52 6/6; `nomm MOE_HOST_POOL_COLD=0` 67.81-68.01 6/6; holder 600 MiB 85.15-85.31 and 860 MiB 85.00-85.30, both 6/6.  Raw output is `archive/work/issue-556-mmproj-speed/r554-matrix-raw.txt`.

**Findings (see campaign README §8).**  (1) The only decode-path free-VRAM decision candidate, `ggml_cuda_pool_floor_refuses()`, **never refuses** in any mode (`size=1.07 MiB`, floor 512 MiB, free 1326/546/538 MiB); `GGML_CUDA_POOL_MIN_FREE_MIB=2000` does not flip nomm and `=0` does not flip mm.  `optional_alloc_within_free_cap` allows both; no per-token `hipMemGetInfo` caller exists (hipalloc-trace `HIPALLOC_TRACE_INFO` extension, 19-25 calls/run, none during decode).  (2) Raw host-alias read and copy throughput (`alias_read.cpp`) is identical with 0/860 MiB internal ballast (55.7 GB/s seq, 50 GB/s 2 MiB copy), clocks and host THP match.  (3) DR/COLD host counters are identical slow vs fast (`prep=36822`, `policy_runs` 35732/35734, `policy_colds` 2497/2498, `prep_ms` 40.5/40.8; all 120 tables same geometry).  (4) Device-side `clock64` + `wall_clock64` counters in `mul_mat_vec_q_moe` are identical slow vs fast; copy-event totals differ only ~0.36 ms/token.  (5) Event timing around `ggml_cuda_graph_evaluate_and_capture` shows the ~9 ms/token gap: direct graph evals are identical (570 vs 564 ms/100 tokens), **replay graph evals differ 1777 vs 1046 ms (1.70x)**; per-layer replay medians are ~1.7-2x in mode A except layer graphs 2/38/39 (identical) -- the sharpest remaining clue.  `GGML_CUDA_OP_TIMING=1` disables graphs and erases the difference (all per-op GPU sums identical, both 32.2 t/s).  Mode is stochastic: `--mmproj` is ~1-in-4 slow; 1/10/25/50/100 MiB holders are bimodal although 600/860 were 12/12 fast; a mixed run (`r_h1b`) was fast for 256 tokens then slowed; CPU polling can flip mm to mode A.

**State / next.**  Scratch instrumentation is saved as `archive/work/issue-556-mmproj-speed/scratch-instrumentation.patch`; `~/llama.cpp` was restored and rebuilt clean at r554.  Next session: identify the slow node/gap inside a replayed layer graph (remaining kernel families or replay gap), why layer graphs 2/38/39 are immune (MoE-N vs N+1 attention half), and what flips the state stochastically (minimal HIP graph repro + streaming per-token timing).  Nothing in `patches/`, no block proposed, no `TODO` row (issue #556 is the handle).

## 261218.016 (r561, contributor PR #559, @zhq445078388) -- disk prompt-cache hardening on upstream `--cache-disk`: compat id, header-v3 checksum, chunked I/O, sleep L1 release (blocks `0012` + `0016` + `0019`)

**What changed.**  Contributor PR #559 (`@zhq445078388`, `yikuaier <445078388@qq.com>`) supersedes #525 and
extends upstream's `server_prompt_cache_disk` (`571cefad8`) in place, no new CLI flag and no new environment
variable.  Folded into blocks `0012`, `0016` and `0019` (no new block; `n_blocks` 20, `n_default` 21):
`src/llama-context.cpp` (`llama_state_seq_compat_id`) hashes resolved `rope_scaling_type`,
flash-attention/KV-unified/offload/batch/thread geometry, `rs_replay`, KV window/pool/MTP/fusion flags and
per-layer indexer RoPE; `tools/server/server-slot-sched.cpp` extends the 16-hex compat id with backend
topology/split/device/override/batch/draft geometry and the runtime environment namespaces as a sorted scan
(`GGML_*`, `LLAMA_*`, `MOE_*`, `MTP_*`, `MTMD_*`, `HIP_*`, `ROCR_*`, `ROCBLAS_*`, `HSA_*`, `AMD_*`, `GPU_*`,
`CUDA_*`, `ROCM_*`, `OMP_*`, `KMP_*`, `HCC_*`, plus loader/cache path variables), moves cache files to header
v3 with a streaming XXH3-64 payload checksum over main/drft/checkpoints and 64 MiB chunked I/O, rejects legacy
v2 files, and `server_context_impl::destroy()` resets the prompt cache after `flush_prompt_cache()` when
`--cache-disk` is active (L1 RAM released on sleep); `test-server-component` gains compat/env/corruption/legacy
arms and `scripts/gate-cache-disk.sh` (gate 73) drives the CLI end to end.  The two-lane compat fields
(`cparams.prefill_lanes`, `params.two_lane_prefill`) and their test live in block `0019`, which introduces them,
so block closure stays 0.

**Assessment and corrections.**  The submission's claims reproduce on Linux r560/r561 (gate, unit suite,
corruption recovery, shared-prefix reuse, quota eviction, cross-arch builds), but two claims were inaccurate and
were corrected in the fold: (1) its "209 audited live env vars" allow-list omitted numeric/kernel-selection
carriers documented here, including `MOE_EXPERT_CACHE_MIB`, `MOE_EXPERT_CACHE_MIB_TOTAL`, `MOE_EXPERT_HEATMAP`,
`MOE_EXPERT_PREFILL_IN_PLACE`, `MOE_HOST_POOL_MIB`, `GGML_CUDA_CUBLAS_WS_MIB`, `GGML_CUDA_ROCBLAS_DEVMEM_MIB`,
`GGML_HIP_FA_TILE_GQA6_FOLD` (not bit-identical by construction) and `LLAMA_SPEC_ALIGN_WIDTH_BAND`; replaced
with the namespace scan, plus probes/gate arms covering the previously missing switches; (2) the shared-prefix
arm cited repo issue #538 (the interleaved-request issue) — the tag was removed and the arm renamed
`arm6_shared_prefix`.  The dynamic MoE heat-map sidecar and auto-sized arena are not in the fingerprint;
`ENVIRONMENT.md` §15 documents the cross-restart pin (`MOE_EXPERT_HEATMAP=load` + explicit
`MOE_EXPERT_CACHE_MIB`, `GREEDY-PURITY.md` §89).  The gate's Qwen4 arm now defaults to the local Q4_K_M shard
(with a visible SKIP when absent) and its added env arms make the count **18/18**.

**Verification (tree `c93487d89b95953e215972f38e0d4e1cded946af`, derived tip `0e181848c`, gfx1201/ROCm 10.2).**
`validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure **0**, syntax 66 unchanged, rung 0
unexplained / 0 new, Windows portability clean); whole-set `all` build rc 0; `test-server-component` **76/76,
554 assertions**, 0 failures; `scripts/gate-cache-disk.sh` **PASS 18/18** (default-off `gate-cache-ram` census
compat, restart warm restore `loads=1.0 compat=fe5b4238d397724f eq=True`, sleep/wake RSS `1909.6 -> 980.8 MiB`
with `wake_pn=4`, 11 compat rejection arms incl. `MOE_EXPERT_CACHE_MIB`/`MOE_EXPERT_HEATMAP`/
`GGML_HIP_FA_TILE_GQA6_FOLD` and Qwen4 `LLAMA_QSA_KEYS_ONLY`, 1-bit corruption removed + recomputed, shared-prefix
`ref_pn=(1468,1466) warm_pn=(514,512)`, quota eviction `tight=246MiB after=175.3MiB evictions=1.0 tmps=0`).
Coherence Qwen3.5-4B Q8_0 seed 42: 1 GPU n20 `1c5d32ac537d`, n24 `7e6229b260f6`, 3-GPU tensor n24
`7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**; `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 env-exempt); `check-windows-paths.sh` 6525
paths safe; `build-containers.sh --check-module --force` covers all 11 image arches; `gate-optional-build.sh`
SKIP (0 optional); `check-gpu-faults.sh` clean.  Server gates: `gate-cache-ram` PASS (3 arms),
`gate-ckpt-reuse` PASS, `gate-park-idle-slots` PASS (3-GPU default Flash-Next MTP4, park == lazyoff and
post-concurrency compaction), `gate-server-text-reuse` PASS 20/20, `gate-prefill-progress` PASS 7/7,
`gate-prefill-fairness` PASS, `gate-prefill-duty` PASS (2.14x bound), `gate-kv-admit` PASS,
`gate-state-pipe` PASS, `gate-two-lane-prefill` **15/15**.  MTP/spec: `gate-mtp-dev-rows` PASS
(`ef279d67a708`, 84/126), `gate-moe-residency-repro --quick` PASS (`86b796d314e3`, 4/4 + rows-host + controls),
`gate-mtp-hnorm` PASS (`b5a372227fa8`, acceptance 0.71076/0.69623), `gate-spec-purity` PASS (both caches,
3-device tensor, width probe 0 diff).  Remote `all` builds on gfx1100 (`fingon`) and gfx1151 (`halo`) rc 0 on
tree `c93487d8`; `test-server-component` 76/76 / 554 assertions on both; halo coherence `1c5d32ac537d`, fingon
greedy run rc 0 on Qwen3.8-27B IQ3_S.  `release.json` re-derived to `v20-c4b6890f8-r561`, tip `0e181848c`,
tree `c93487d89b95953e215972f38e0d4e1cded946af`.

Record: `patches/README.md` 261218.016; `INVARIANTS.md` r561; `ENVIRONMENT.md` §15; `MANIFESTS.md` gate 73;
`scripts/README.md`; `CONTRIBUTORS.md` (PR #559); `archive/work/prompt-cache-disk-hardening-r557/`.

## 261218.015 (r560) -- release actions: tag `v20-c4b6890f8-r560`, delivery push, fork re-cut (tip `7cb3a4b40`, tree `8af158fa`), issue #560 answered and closed

**What was published.**  The r560 fix commit `8d19a6e99faba44674e62bbbc0df0752660b60de` (tree
`8af158fa5302c9d23fe19d9f2d252fb26d99d6b7`, `validate-set.sh` PASS, 20 official + 1 temporary = 21 default,
0 optional, derived tip `7cb3a4b40`) carries `release.json` `release=v20-c4b6890f8-r560`.  Annotated tag
**`v20-c4b6890f8-r560`** was placed on `8d19a6e9` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`); the tag-triggered `Release patch set` workflow completed success
and the GitHub release carries its four assets (`patches.tar.gz`, `rdna-boosts-all.patch`, `release.json`,
`SHA256SUMS`).

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates`: strict 21/21 apply at `.base` (`c4b6890f8`),
applied tree `8af158fa5302c9d23fe19d9f2d252fb26d99d6b7` == `release.json`, deterministic tip
`7cb3a4b4066dbc8fb7cdec11212038ee1b5bbc7f` == `.tip`; gates green (shlib 16/16, coherence, canonical
prefill-logit 0.000017 / 99.922 %); force-with-lease replaced `940baeec1` on the personal fork, and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` reads `7cb3a4b40...`.  Freshness is read
on the ref, not commit dates: the fork carries `7cb3a4b40`.

**Container images.**  The `radiance` worker picked up the tag at 11:40:03 -06:00 (`new release
v20-c4b6890f8-r560 (last built: v20-c4b6890f8-r559); building (attempt 1/3)`) and pushed the images at 11:45:04
(`v20-c4b6890f8-r560 pushed`).  `scripts/build-containers.sh --verify-only` then read **0 missing, 0 stale, 0
module-coverage, 0 unverifiable, 6/6 present**, every moving tag carries this release (`sha256:d9b3389f3db1`),
and the `full-rocm-10.2-v20-c4b6890f8-r560` module covers all 11 image architectures.  An immediate
post-tag check before the worker ran had read the expected 3/6 present.

**Issue #560.**  Comment `#issuecomment-7848439782` posted (without emdashes) covering the shared compute-buffer
cause, the `!sched_child` fix, the before/after narrow-2 and arena numbers, the identical greedy text and the
gates/release references; issue closed as completed.

Record: `WORKLOG.md` 261218.014-.015; `benchmarks/2026-12-18-issue-560-draft-shared-compute.md`;
`archive/work/issue-560/` (README + logs including `fork-refresh-r560.log` and `verify-containers-r560.log`);
`INVARIANTS.md` r560; `patches/README.md` 261218.014; `CONTRIBUTORS.md` (issue #560).

## 261218.014 (r560, GitHub issue #560, @DanoPTT) -- narrow-2 belongs to an UNSHARED draft: HOP-11 shared compute buffers no longer pin a region from the parent's size, block `0000`

**What changed.**  `src/llama-context.cpp` (block `0000`): the narrow-2 floor re-affirm in `sched_reserve()` and
the narrow-2 routing in `graph_reserve()` / `prepare_ubatch()` now require `!sched_child`.  A draft context that
shares its parent's compute buffers (HOP-11, `d316259b1`, active since r551) allocates in the shared parent pool
and must not pin a separate narrow-2 region; `backend_buf_exp_size` in that case is the PARENT's wide prefill
size, so the old code charged the expert arena the target's full layout as draft compute.  An unshared draft
(`LLAMA_SHARE_COMPUTE_BUFFERS=0` or a refused share) keeps the previous narrow-2 behaviour.  No new environment
variable, no block added/renumbered/removed.

**Reproduced and resolved (gfx1201, local R9700, ROCm 10.2, reporter's Flash-Next IQ4_XS + shared Q4_K_M MTP
server command, `-c 262144 -np 2 --kv-unified -ncmoe 47 --host-experts pool -b 8192 -ub 8192
--spec-type draft-mtp --spec-draft-n-max 3`, q8_0 KV, `GGML_CUDA_SLAB_HEADROOM_MIB=2048`,
`ROCBLAS_USE_HIPBLASLT=1`, `GPU_MAX_HW_QUEUES=2`).**  Pre-fix r559 tree: narrow-2 pinned **3.06 GiB** at
`[15.56, 18.62]`, evicted **1172 MiB** of arena tables (`arena 12399.1 -> 12265.9 MiB` after the first
request).  Fixed r560 tree: **no narrow-2 pin** and no eviction (`arena 13555.2 -> 13407.6 MiB`).  Greedy
400-token `/v1/chat/completions` response byte-identical across arms (`1277 chars sha256[:16]
2a4844a9c5299932`, draft acceptance `0.64059`, `262/409`); decode **43.09 -> 47.87 t/s (+11.1 %)**.
Unshared control (`LLAMA_SHARE_COMPUTE_BUFFERS=0`): both trees keep a 0.50 GiB narrow-2 in unmapped VA spare
at ctx 32768 with no arena eviction.

**Verification (tree `8af158fa5302c9d23fe19d9f2d252fb26d99d6b7`, derived tip `7cb3a4b40`).**  `validate-set.sh`
PASS (strict 21/21 fresh tarball, tree match, closure 0, credit clean, rung 0 unexplained / 0 new); canonical
`gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**; `gate-mtp-dev-rows.sh` PASS (`ef279d67a708`, acceptance
84/126); `gate-moe-residency-repro.sh --quick` PASS (all arms `86b796d314e3`); `gate-mtp-hnorm.sh` PASS
(`b5a372227fa8`, acceptance 0.71076/0.69623); `gate-spec-purity.sh` PASS (both caches, 3-device `-sm tensor`,
width probe 0 diff); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean.
Remote `all` builds on gfx1100 (`fingon`) and gfx1151 (`halo`) both rc 0 on the same tree; Qwen3.6-35B-A3B
Q8_0 `-ncmoe 24` + `draft-mtp` exits 0 with no narrow-2 pin on either.  `release.json` re-derived to
`v20-c4b6890f8-r560`, tree `8af158fa5302c9d23fe19d9f2d252fb26d99d6b7`, derived tip `7cb3a4b40`.

Record: `benchmarks/2026-12-18-issue-560-draft-shared-compute.md`; `archive/work/issue-560/` (README + raw
logs); `INVARIANTS.md` r560; `DIAGNOSTIC.md` §1.3; `patches/README.md` 261218.014; `CONTRIBUTORS.md`
(issue #560).

## 261218.013 (r559, correctness audit A7 follow-up) -- exact routed MMB default extended to RDNA3_0 (gfx1100), block `0006`

**What changed.**  `mmb_arch_defaults`' RDNA3_0 branch now sets `c.routed = 1` (was 0 since r376 when the old
BF16 routed arm was a loss on gfx1100).  On RDNA3_0 the routed MMB path now serves the same **exact per-32
`Q8_1 x IQ4_NL/IQ4_XS` INT8-WMMA** GEMM and fused GLU kernels as r558 default on RDNA3_5; all other routed
types still stand down to stock MMQ via the RDNA3 predicate.  `GGML_CUDA_MMB_ROUTED=0` remains the exact
stock fallback.

**Measured on gfx1100 (`fingon`, `Qwen3.6-35B-A3B-IQ4_XS.gguf`, ctx 2048 x 8 chunks, ub 2048, base
`GGML_CUDA_MMB_ROUTED=0`).**  Default (exact routed) vs stock base: **-0.000004 / 100.000 % PASS**;
`llama-bench --lazy-mode off` pp512/2048/4096 default **5249.46 / 7553.06 / 7375.29 t/s** vs
`MMB_ROUTED=0` **5020.95 / 7045.04 / 6862.37** (**+4.5 / +7.2 / +7.5 %**; pp512 noisy), so both fidelity
and prefill are better on gfx1100.  The gfx1100 and gfx1151 defaults now take one exact path.

**Release state.**  r558 was released first (`v20-c4b6890f8-r558`, tree
`d9f6759c548b332f2a87776b6473fb76ef2f6e39`, derived tip `186f10240`, fork `rdna-boosts` refreshed to
`186f10240`; issue #558 comment `#issuecomment-7845833291`).  This r559 revision re-cuts the same block
`0006` with the one-line RDNA3_0 default flip; tree `cfea753bb83f4aaff27a8a29d9713807f41b4603`, derived tip
`940baeec1`, `validate-set.sh` PASS, whole-set `all` build rc 0, canonical RDNA4 `gate-prefill-logits.sh`
**0.000017 / 99.922 % PASS**.  The r558/r559 dead-code cleanup (removing the old BF16 routed kernels) is
recorded as a campaign follow-up action, not done here.

Record: `benchmarks/2026-12-18-rdna3-mmb-exact-routed.md`; `archive/work/rdna3-mmb-exact-routed/`;
`INVARIANTS.md` r559; `DIAGNOSTIC.md` §10.1; `ENVIRONMENT.md` §10; `patches/README.md` 261218.012;
`wip/correctness-audit-2026-12-15/RESOLUTION-A7.md`.

## 261218.012 (r558, correctness audit A7) -- exact gfx11 routed MMB path for IQ4_NL/IQ4_XS, block `0006`

**What changed.**  Block `0006` amended (`ggml/src/ggml-cuda/mmb.cu`, `tests/test-backend-ops.cpp`).  On
RDNA3/RDNA3_5 the routed MMB path (`MUL_MAT_ID` + fused `gate+up+SwiGLU`) now serves **exact per-32
`Q8_1 x IQ4_NL/IQ4_XS` INT8-WMMA** kernels built on the r557 gfx11 16-byte fragment shim, the existing exact
per-32 activation quantiser/cache, big `BM=128/BN=128` and small `BM=64/BN=32` descriptor tiles, and
register prefetch.  On RDNA3 `ggml_cuda_mmb_supported_mmid` admits only those two exact types: every other
routed weight type stands down to stock MMQ, so the divergent BF16 routed tile is never a default on gfx11
(RDNA4's opt-in routed BF16 row is unchanged and default off).  RDNA3/RDNA3_5 default `routed_thresh` and
`glu_thresh` to **64** (RDNA4 keeps 32).  `GGML_CUDA_MMB_ROUTED` remains the switch (`=0` restores stock MMQ)
and `GGML_CUDA_MMB_LOG=1` prints `MMB_ROUTED_EXACT_CENSUS` alongside the existing `MMB_GLU fused` line.  No
new environment variable; the r557 skipped-slot zeroing contract is preserved.  `test-backend-ops` gains
`MUL_MAT_ID`/`MUL_MAT_FUSION` IQ4_NL/IQ4_XS cases at `n=512` covering both tile classes, skip=0/1 and the
fused GLU lane.

**A7 baseline reproduced and resolved (gfx1151 `halo`, `Qwen3.6-35B-A3B-IQ4_XS.gguf`, corpus
`prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x 8 chunks, ub 2048, 1 device, `ROCBLAS_USE_HIPBLASLT=0`,
base `GGML_CUDA_MMB_ROUTED=0`; the original Ornith IQ4_XS file is no longer on the gfx11 boxes).**  r557
default vs base: **0.017507 / 97.764 % FAIL**; r558 default vs base: **-0.000004 / 100.000 % PASS**; same-seed
greedy text default == `MMB_ROUTED=0` `5fe88dd55819...`; census
`MMB_ROUTED_EXACT_CENSUS dev=0 exact_per32=1 launches=32 iq4nl=(gemm_big=4,gemm_small=4,glu_big=4,glu_small=4)
iq4xs=(gemm_big=4,gemm_small=4,glu_big=4,glu_small=4)`; `MUL_MAT_ID` **1617/1617** and targeted
`MUL_MAT_ID`/`MUL_MAT_FUSION` **16/16**.  `llama-bench --lazy-mode off` (3 rounds, pp512/2048/4096):
r557 default 2220.47/2695.07/2622.12 t/s; **r558 default 2279.14/2690.39/2626.59** (**+2.6 / -0.2 / +0.2 %**,
pp2048 parity inside noise); `MMB_ROUTED=0` 2021.33/2382.92/2321.88 (**+12.7 / +12.9 / +13.1 %**).

**RDNA4 and delivery checks (tree `d9f6759c548b332f2a87776b6473fb76ef2f6e39`, derived tip `186f10240`).**
Canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**; `gate-mmb-fp8.sh` PASS; `gate-mmb-i8.sh` PASS
(21 passed, 0 failed, 3 skipped); coherence Qwen3.5-4B Q8_0 `d1d2fff70670`; `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `check-gpu-faults.sh` clean; whole-set `all` build rc 0; `validate-set.sh` PASS
(strict 21/21 fresh tarball, tree match, closure 0, credit clean, rung 0 unexplained / 0 new).  Block `0006`
amended; blocks `0000`-`0005`, `0007`-`0019` and `0300` replayed strictly; 21 default patches, no block added
or renumbered; `release.json` re-derived to `v20-c4b6890f8-r558`.  Tag/push/fork refresh not performed in
this session (awaiting maintainer sign-off).

**Issue #558.**  Follow-up comment `#issuecomment-7845833291` posted covering the A7 finding, the exact
gfx11 routed fix, the exactness/opcode/performance results, and how to restore the old path.

Record: `benchmarks/2026-12-18-rdna3-mmb-exact-routed.md`; `archive/work/rdna3-mmb-exact-routed/` (README +
raw logs); `INVARIANTS.md` r558; `DIAGNOSTIC.md` §10.1; `ENVIRONMENT.md` §10; `patches/README.md` 261218.012;
`wip/correctness-audit-2026-12-15/RESOLUTION-A7.md`.

## 261218.011 (r557) -- release actions: tag `v20-c4b6890f8-r557`, delivery push, fork re-cut (tip `1ce209c0e`, tree `104b1526`)

**What was published.**  The r557 release commit `0333eaaa9a8917e91cccd1d76e1bc8eb8e8b9434` (tree
`104b15260eec61035db9a9e8a329195457e3ed7d`, `release.json` `release=v20-c4b6890f8-r557`, base `c4b6890f8`,
base_tree `01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional,
derived tip `1ce209c0e`) carries `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0,
syntax 66 == ratchet, credit clean, rung 0 unexplained / 2 new defines), whole-set `all` build rc 0,
`check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK, canonical prefill-logit **0.000017 / 99.922 %**,
coherence Qwen3.5-4B Q8_0 `1c5d32ac537d`, `gate-mmb-fp8.sh` PASS, `gate-mmb-i8.sh` PASS (21/0/3), gfx11 exact
default **-0.000005 / 100.000 %** vs `MMB=0` on both gfx1100 and gfx1151 (`MMB_DENSE=1` 0.015982 / 96.848 %
preserved), routed MMB `MUL_MAT_ID` 1609/1609 on both, and gate evidence on tree `104b1526`.  Annotated tag
**`v20-c4b6890f8-r557`** was placed on `0333eaaa9a8917e91cccd1d76e1bc8eb8e8b9434` (tag ref
`258da00b4dd7b6453fd83a5441b25045f698e1d6`) and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`); `main` fast-forwarded `90c13813..0333eaaa`.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes --gates`: strict 21/21 apply at `.base` (`c4b6890f8`),
applied tree `104b15260eec61035db9a9e8a329195457e3ed7d` == `release.json`, deterministic tip
`1ce209c0e17e063b13ebcbf4c0e56e00ab7546f5` == `.tip`; gates green (shlib 16/16, coherence, canonical
prefill-logit 0.000017 / 99.922 %); force-with-lease replaced `44bdd6682` on the personal fork.  Freshness is
read on the ref, not commit dates: `rdna-boosts` carries `1ce209c0e`.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the tag read **3 missing,
0 stale, 0 module-coverage, 0 unverifiable, 3/6 present**: missing `full-rocm-10.2-v20-c4b6890f8-r557`,
`rocm-10.2-v20-c4b6890f8-r557` and module coverage; the moving tags still carry the previous digest.  The r557
image build is pending on the `radiance` worker; re-run `--verify-only` once the worker reports.

**Issue #558.**  Follow-up comment `#issuecomment-7844624339` posted covering the r557 Option B exact gfx11
default, the switch precedence (`GGML_CUDA_MMB_DENSE=1` keeping the old BF16 trade opt-in), the exact and
performance results on both boxes, the routed MMB skip-slot fix, and the release/fork references; it overrides
the earlier r556 trade-off comment.

Record: `WORKLOG.md` 261218.010-.011; `benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`;
`archive/work/rdna3-mmb-exact-dense/` (README + logs including `fork-refresh-r557.log` and
`verify-containers-r557.log`); `INVARIANTS.md` r557; `patches/README.md` 261218.010.

## 261218.010 (r557) -- exact per-32 Q8_1 x INT8-WMMA dense kernels on gfx11 (Option B), routed MMB skipped-slot zeroing, block `0006`

**What shipped.**  Block `0006` amended (`ggml/src/ggml-cuda/mmb.cu`, `tests/test-backend-ops.cpp`).  The four
exact per-32 `Q8_1 x INT8-WMMA` dense paths (`Q5_0`, `Q8_0`, `IQ4_NL`, `IQ3_S`; standalone GEMM and fused dense
`gate+up+SwiGLU`) now accept RDNA3/RDNA3.5 as well as RDNA4 and are **default ON on gfx1100/gfx1151**.
The gfx11 fragment map is explicit beside gfx12's (`RDNA4`/`RDNA3` guards): 16-byte `v4i` fragment carrying the
whole K row, duplicated across wave halves and loaded as two 8-byte words (keeps `LD=72` 8-byte aligned),
accumulator `m = 2*e + hi`, `n = l16`; gfx12 keeps the 8-byte `v2i`, `8*hi` split, `m = 8*hi + e`.  The map was
verified against a standalone CPU-reference WMMA oracle on both gfx1100 and gfx1151 before any model run.
Types without an exact kernel (including the measured model's `Q6_K output.weight`) stay on stock MMQ.

**Switch precedence.**  On gfx11 the explicit generic dense opt-in (`GGML_CUDA_MMB_DENSE=1`, or
`GGML_CUDA_MMB_DENSE_TYPES=<csv>` selecting the type) makes the exact path yield for that type and restores the
pre-S10 generic BF16 tile (0.015982 / 96.848 % recorded cost); default/unset, `DENSE=0` and `MMB=0` stay exact.
The existing per-type exact knobs (`GGML_CUDA_MMB_{Q50,Q80,IQ4NL,IQ3S}_I8` / `_GLU` / `_MIN_T`) and censuses are
reused; no new environment variable.

**Routed MMB skip-slot fix.**  Found during validation: `MUL_MAT_ID skip=1` on gfx1151 read NaN in skipped
(`id=-1`) rows because `ggml_cuda_mul_mat_id_mmb` and its fused GLU launcher passed `dst = nullptr` to
`ggml_cuda_launch_mm_ids_helper`; pre-existing in r556 (reproduced with the exact paths disabled).  Both now pass
the real destination and strides, matching the r491 MMQ pair contract.  On halo: `MUL_MAT_ID` 1609/1609,
`MUL_MAT_ID -p skip=1` 460/460, `MUL_MAT_FUSION -p skip=1` 337/337 (pre-fix 1605/1609 / 456/460).

**Measured (r557 tree `104b15260eec61035db9a9e8a329195457e3ed7d`, derived tip `1ce209c0e`, both gfx11 boxes
unless noted).**  Baseline first reproduced r556 exactly: default vs base-a8 -0.000005 / 100.000 % PASS, opt-in
`MMB_DENSE=1` 0.015982 / 96.848 % FAIL.  r557 default vs the same base: **-0.000005 / 100.000 % PASS** on both
(the -0.000005 is the existing F32 MMB residual); `MMB_DENSE=1` still reproduces **0.015982 / 96.848 % FAIL** on
both.  Census on both: `MMB_Q50_CENSUS ... gemms=496 dense_128=272 dense_64=96 glu_pairs=64 fallback=0(...)`.
`test-backend-ops` on both: `MUL_MAT` q5_0 68/68, q8_0 133/133, iq4_nl 98/98, iq3_s 61/61 (new 1536x1536 cases
reach the 128x128 tile on gfx1100), `MUL_MAT_FUSION` q5_0/iq4nl/iq3s 1/1 and q8_0 162/162, `MUL_MAT_ID`
1609/1609.  Same-seed greedy text (`prose-rdna-boosts.txt`, seed 42, temp 0, n=24, `-c 4096`): default ==
`MMB=0` **96 chars sha=db556809f0e6** on both.  `llama-bench --lazy-mode off` (2 interleaved rounds,
pp512/2048/4096): gfx1100 default 1281.4/1354.6/1339.7 t/s vs r556 default 1233.8/1270.7/1256.9
(**+3.9 / +6.6 / +6.6 %**) and old BF16 opt-in 1238.5/1312.8/1300.6 (**+3.5 / +3.2 / +3.0 %**); gfx1151 default
543.7/525.0/517.2 t/s vs r556 default 395.5/449.3/445.1 (**+37.5 / +16.9 / +16.2 %**) and old BF16 opt-in
500.7/487.3/484.3 (**+8.6 / +7.7 / +6.8 %**).

**Local RDNA4 and delivery checks.**  Canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; `gate-mmb-fp8.sh`
PASS; `gate-mmb-i8.sh` PASS (21 passed, 0 failed, 3 skipped); coherence Qwen3.5-4B Q8_0 seed 42 n20 `-c 2048`
**100 chars sha=1c5d32ac537d**; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh`
clean; whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0,
syntax 66 == ratchet, credit clean, rung 0 unexplained / 2 new defines).  Block `0006` amended; blocks
`0000`-`0005`, `0007`-`0019` and `0300` replayed strictly; 21 default patches, no block added or renumbered;
tree `104b15260eec61035db9a9e8a329195457e3ed7d`, derived tip `1ce209c0e`, `release.json` re-derived to
`v20-c4b6890f8-r557`.

Record: `benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`; `archive/work/rdna3-mmb-exact-dense/` (README + raw
logs); `INVARIANTS.md` r557; `DIAGNOSTIC.md` §10.2/§10.6-§10.9; `ENVIRONMENT.md` §10.2/§10.5-§10.8;
`patches/README.md` 261218.010; `TODO.md` #474 note; `wip/CAMPAIGNS.md` archive note.

## 261218.009 (r556) -- release actions: tag `v20-c4b6890f8-r556`, delivery push, fork re-cut (tip `44bdd6682`, tree `ece7480`), issue #558 answered

**What was published.**  The r556 fix commit `1451a6919fc7dc3161fbc9b471fa757e396f283b` (tree
`ece748036456367d26483e1d558e72c5c44a596e`, `release.json` `release=v20-c4b6890f8-r556`, base `c4b6890f8`, base_tree
`01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip
`44bdd6682`) carries `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet,
credit clean, rung 0 unexplained / 0 new), whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16,
`check-gen-docs.sh` OK, canonical prefill-logit 0.000017 / 99.922 %, coherence Qwen3.5-4B Q8_0 `1c5d32ac537d` /
`7e6229b260f6`, A8 gates and cost record (`benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`,
`wip/correctness-audit-2026-12-15/RESOLUTION-A8.md`), and gate evidence on tree `ece7480`.  Annotated tag
**`v20-c4b6890f8-r556`** was placed on `1451a691` (tag ref `c028a852a0d52a4bea97611d8d7eabd697be4bdd`) and pushed
with `main` to `origin` (`github.com:stew675/llama-cpp-rdna-boosts`); `main` fast-forwarded `72d12e8b..1451a691`.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `.base` (`c4b6890f8`), applied
tree `ece748036456367d26483e1d558e72c5c44a596e` == `release.json`, deterministic tip
`44bdd668282fd213f2a9676cb793402c5f58d257` == `.tip`; force-with-lease replaced `19156368d` on the personal fork,
and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` matches.

**Issue #558.**  Follow-up comment `#issuecomment-7841986211` posted without emdashes, covering the A8
investigation, the gfx1100/gfx1151 confident-point failure, the block `0006` opt-in revert, the exact default and
preserved opt-in cost, the local RDNA4 gates, the measured prefill cost, and the user switches
`GGML_CUDA_MMB_DENSE=1` (whole generic dense tile) and `GGML_CUDA_MMB_DENSE_TYPES=<csv>` (per-type) to restore
the speed at the recorded numeric tradeoff.

**Container images.**  `scripts/build-containers.sh --verify-only` immediately after the tag read **3 missing,
0 stale, 0 module-coverage, 0 unverifiable, 3/6 present**: missing `full-rocm-10.2-v20-c4b6890f8-r556`,
`rocm-10.2-v20-c4b6890f8-r556` and module coverage; the moving tags still carry the previous digest.  The r556
image build is pending on the `radiance` worker; re-run `--verify-only` once the worker reports.

## 261218.008 (r556) -- correctness audit A8 resolved: non-RDNA4 generic BF16 MMB dense reverted to opt-in (block `0006`)

**What was chosen and why.**  Item A8 of `wip/correctness-audit-2026-12-15/` (non-RDNA4 generic BF16 MMB dense path,
default-on on RDNA3_0/RDNA3_5, measured FAIL on both gfx1100 and gfx1151, deferred at r532 in
`wip/rdna3-mmb-bf16-precision/`).  On the confident 27B Q5_0 GDN point
(`/home/stew675/models/Qwen3.8-27B-Q5_0.gguf`, 505 Q5_0 + Q6_K output; `prompts/kld-corpus-35b-in-domain.txt`
sha256 `0818e79e012ed7e4...`, ctx 2048 x 8 chunks, ub 2048, 1 device, `ROCBLAS_USE_HIPBLASLT=0`, base arm
`GGML_CUDA_MMB=0`, base PPL 2.5097, base sha256 `1a152bba...`) the r555 default reads **mean KLD 0.015982 /
same-top-p 96.848 % FAIL** on both `fingon` (gfx1100) and `halo` (gfx1151).  The mixed file's `Q6_K output.weight`
alone also carried a 0.002015 / 97.923 % residual; the generic tile served every quantized type (and BF16 dense
weights).  Per the delivery rule (a path over the 0.005 / 98.0 % limits is never a default), the default reverts
to the exact MMQ/BLAS chain and the faster pre-S10 path stays opt-in under the existing switch.

**What shipped.**  `ggml/src/ggml-cuda/mmb.cu` (block `0006`): `mmb_dense_flag()` now defaults false on every
arch, `mmb_dense_tmask()` returns `0` on non-RDNA4 instead of `~0ull`, and the comments record the A8 debt and
the switch.  `GGML_CUDA_MMB_DENSE=1` restores the pre-S10 generic dense path (quantized + BF16 weights), `=0`
forces it off, `GGML_CUDA_MMB_DENSE_TYPES=<csv>` selects individual types; RDNA4's `Q4_1` dense set, the exact
per-32 Q8_0/IQ4_NL/Q5_0/IQ3_S paths and the routed/HC paths are untouched.  Blocks `0000`-`0005`, `0007`-`0019`
and `0300` replayed strictly; 21 default patches, no block added or renumbered; tree
`ece748036456367d26483e1d558e72c5c44a596e`, derived tip `44bdd6682`, `release.json` re-derived to
`v20-c4b6890f8-r556`.

**Measured on both gfx11 boxes.**  Default vs same-tree `GGML_CUDA_MMB=0`: **-0.000005 / 100.000 % PASS** on
both (the -0.000005 is the residual F32 MMB path; quantized dense is bit-identical to `MMB=0`).
`GGML_CUDA_MMB_DENSE=1` vs the same base reproduces **0.015982 / 96.848 % FAIL** on both.  `GGML_CUDA_MMB_LOG=1`
generic dense launch count: default 0, opt-in 80 (log cap) on both; greedy text default == `MMB=0` == opt-in
`595 chars sha=4851e9241294` on both; `test-backend-ops -o MUL_MAT type_a=q5_0` passed default and opt-in.
Performance (`llama-bench -ngl 99 -fa 1 -p 512,2048,4096 -n 0 -b 2048 -ub 2048 -r 2 -t 8 --lazy-mode off`,
`ROCBLAS_USE_HIPBLASLT=0`, 2 interleaved rounds) default vs opt-in `MMB_DENSE=1`: gfx1100 1217.95 / 1272.19 /
1259.23 vs 1241.15 / 1318.52 / 1303.45 t/s (**-1.9 / -3.6 / -3.5 %**); gfx1151 392.80 / 450.92 / 445.52 vs
510.84 / 487.08 / 484.05 t/s (**-23.1 / -7.4 / -8.0 %**).

**Local RDNA4 checks.**  `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 ==
ratchet, credit clean, rung 0 unexplained / 0 new); whole-set `all` build rc 0; canonical `gate-prefill-logits.sh`
**0.000017 / 99.922 %**; `gate-mmb-fp8.sh` PASS (default bit-identical, cost recorded; non-RDNA4 inertness arm OWED
on gfx1201); `gate-mmb-i8.sh` PASS (20 passed, 0 failed; non-RDNA4 inertness skipped on gfx1201);
`check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; GPU journal clean.

**Records.**  `benchmarks/2026-12-18-rdna3-mmb-bf16-dense-default-off.md`;
`wip/correctness-audit-2026-12-15/RESOLUTION-A8.md`; campaign `wip/rdna3-mmb-bf16-precision/` moved whole to
`archive/work/rdna3-mmb-bf16-precision/` with raw logs; `TODO.md` #474, `wip/CAMPAIGNS.md`, `INVARIANTS.md` r556,
`DIAGNOSTIC.md` §10.2/§10.3, `ENVIRONMENT.md` §10.2/§10.7/§10.8, `patches/README.md` 261218.008, `CONTRIBUTORS.md`
rows updated.  Release actions (tag `v20-c4b6890f8-r556`, fork refresh, issue #558 follow-up) follow the fix commit.

## 261218.007 (r555) -- release actions: tag `v20-c4b6890f8-r555`, delivery push, fork re-cut (tip `19156368d`, tree `8f841f7c`), campaign A4 marked resolved, issue #558 answered

**What was published.**  The r555 fix commit `16a64b54b63412df5b523ba85cf9f6153b63bbbf` (tree
`8f841f7c33003553aeceaca86946d3563ee18fda`, `release.json` `release=v20-c4b6890f8-r555`, base `c4b6890f8`, base_tree
`01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip
`19156368d`) carries `validate-set.sh` PASS (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 ==
ratchet, credit clean, rung 0 unexplained / 0 new), whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16,
`check-gen-docs.sh` OK, `gate-optional-build.sh` SKIP, canonical prefill-logit 0.000017 / 99.922 %, and the A4
records (`benchmarks/2026-12-18-moe-kq-f16-default-revert.md`, `wip/correctness-audit-2026-12-15/RESOLUTION-A4.md`).
Annotated tag **`v20-c4b6890f8-r555`** was placed on `16a64b54` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`); `main` fast-forwarded `91651e71..16a64b54` and the tag ref resolves
as `8dfd960de7c797a8f59b0262021a96d32222d3ae`.  The tag-triggered and `main` workflows were in progress at the
release-action check.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `.base` (`c4b6890f8`), applied
tree `8f841f7c33003553aeceaca86946d3563ee18fda` == `release.json`, deterministic tip
`19156368dea60f122348707028ce2208d3cd77e0` == `.tip`; force-with-lease replaced `75439d071` on the personal fork,
and `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` matches.

**Campaign and issue #558.**  `wip/correctness-audit-2026-12-15/README.md` now carries a per-item status table
(A4 **RESOLVED at r555**, A1-A3/A5-A7/A8 OPEN) and the active "What remains" list has A4 removed; `TODO.md` #474
keeps its OPEN handle with A4 recorded as resolved.  Issue #558 (the tracking issue for the correctness audit) was
answered without emdashes (comment `#issuecomment-7840651342`) with what was investigated, found, fixed, the
verification results, the performance trade and the opt-in switch (`GGML_CUDA_MOE_KQ_F16=1`) users can set to
restore the +8.6 / +8.8 % prefill gain.

**Container images.**  `scripts/build-containers.sh --verify-only` at release-action time read **3 missing, 0 stale,
0 module-coverage, 0 unverifiable, 3/6 present**: missing `full-rocm-10.2-v20-c4b6890f8-r555`,
`rocm-10.2-v20-c4b6890f8-r555` and module coverage; the moving tags still carry the r554 digest.  The r555 image
build is pending on the `radiance` worker; re-run `--verify-only` once the worker reports.

## 261218.006 (r555) -- correctness audit A4 resolved: `GGML_CUDA_MOE_KQ_F16` reverted to opt-in at a confident point, decoupled from the exact INT8-WMMA IQ path (blocks `0006` + `0012`)

**What was chosen and why.**  Item A4 of `wip/correctness-audit-2026-12-15/` (`GGML_CUDA_MOE_KQ_F16`, default-on
since r494 on an unconfident flip A/B plus the direction argument).  The confident-point exact-fallback A/B now
fails the 0.005 / 98.0 % limits on both reaching models: Qwen4-35B-A3B UD-Q4_K_XL mean KLD **0.007674 / 97.434 %**
(base PPL 2.0085; ctx 2048 x 8, ub 2048, 2 devices `-sm layer`, `ROCBLAS_USE_HIPBLASLT=0`; same-kernel ubatch
control 0.007690 / 97.067 %) and the all-Q6_K Qwen3.6-35B-A3B point **0.020436 / 97.886 %** (base PPL 1.4920).  A
temporary per-type mask found no safe subset (Q4_K-only 0.007947 / 97.226 %, Q5_K-only 0.007760 / 97.397 %, Q6_K-only
0.002803 / 98.448 % on Qwen4's down-only Q6_K, but the all-Q6_K point fails).  The r494 direction is confirmed
against a **new BF16 reference** of Qwen4-35B-A3B (`/llm/models/Qwen4/35B-A3B/BF16/`, 3 devices `-ncmoe 8`, same
point, PPL 2.0061): Q4_K_XL int8 KLD 0.016493 / 96.029 % vs f16 **0.015559 / 96.053 %** (0.00093 closer), so the
f16 arm is the more accurate one and that property is retained on the opt-in arm; the default nevertheless returns
to the exact chain, because a path over the limits is not a default.

**What shipped.**  `ggml/src/ggml-cuda/mmq-moe-kq-f16.cu` (block `0006`): `ggml_cuda_moe_kq_f16_mode()` defaults OFF
(`GGML_CUDA_MOE_KQ_F16=1` opts in), the k-quant `type_ok` predicate requires that mode, the fused-GLU admission and
the host guard no longer require the k-quant mode, and the exact INT8-WMMA IQ/Q2_0 path (`GGML_CUDA_MOE_KQ_I8_IQ`,
default ON) is decoupled from the f16 switch.  `common-context.cuh` (block `0006`) comment and `mmq.cu` (block `0012`)
triple-fusion condition/comments follow.  Blocks `0000`-`0005`, `0007`-`0011`, `0013`-`0019`, `0300` replayed
strictly; 21 default patches, no block added or renumbered; tree `8f841f7c33003553aeceaca86946d3563ee18fda`, derived
tip `19156368d`, `release.json` re-derived to `v20-c4b6890f8-r555`.

**Measured (gfx1201, 2 devices `-sm layer -fa 1 --lazy-mode off`, `ROCBLAS_USE_HIPBLASLT=0`).**  `llama-bench
-p 512,2048 -n 64 -r 5`: default pp512 4231.56 / pp2048 4303.65 / tg64 78.17 t/s; `GGML_CUDA_MOE_KQ_F16=1` pp512
4602.71 (+8.8 %) / pp2048 4675.00 (+8.6 %) / tg64 78.07 (flat).  Default vs the fallback base **0.000000 / 100.000 %**
on both Qwen4 and Qwen3.6 Q6_K; IQ exact default same-tree **0.000000 / 100.000 %** vs `I8_IQ=0` (`f16=68/64/60
f16_glu=34/32/30`), and `GGML_CUDA_MOE_KQ_F16=0` no longer disables it; `F16_IQ=1` still runs the r505 arm.
`MOE_KQ_CENSUS` default `f16=0 int8=58/36`, opt-in `f16=42/38 f16_glu=21/19`, `GLU=0` `f16_glu=0` (Qwen4);
`test-backend-ops -o MUL_MAT_ID` **1609/1609** default and opt-in; `test-logits-width-probe RS=0` PASS maxdiff 0 both;
MTP plain == draft-mtp `474178b72629` (acceptance 0.56552); `llama-batched-bench -npl 1,4,8` recorded; canonical
prefill-logit **0.000017 / 99.922 %**; coherence Qwen3.5-4B Q8_0 `1c5d32ac537d` / `7e6229b260f6` == r554 and Qwen4
UD-Q4_K_XL default == `MOE_KQ_F16=0` `9c0a06e5e82d`; `validate-set.sh` PASS (strict 21/21, tree match, closure 0,
syntax 66, credit clean, rung 0 unexplained / 0 new); whole-set `all` build rc 0; `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; GPU journal clean.

**Record contradiction resolved.**  The r494 benchmark's hunk purity (0.000000 / 100.000 %) and the flip A/B
(0.024373 / 94.941 % at base PPL 8.04) are the same kernel in two switch states, not a conflict: the four hunks are
bit-identical in either configuration; the value change belongs to the switch.  The new record pairs both tables and
adds the confident point, the BF16 direction and the per-type sweep:
`benchmarks/2026-12-18-moe-kq-f16-default-revert.md`; `wip/correctness-audit-2026-12-15/RESOLUTION-A4.md`.

Record: `patches/README.md` 261218.006; `INVARIANTS.md` r555 (plus the r494/r516 superseded notes); `DIAGNOSTIC.md`
§53; `ENVIRONMENT.md` §53; `AGENTS.md` gate row; `benchmarks/2026-12-18-moe-kq-f16-default-revert.md`;
`wip/correctness-audit-2026-12-15/RESOLUTION-A4.md` and its `README.md`.

## 261218.005 (r554) -- wip campaign `issue-556-mmproj-speed` opened: the 3-mode decode cliff on Qwen4-35B-A3B Q8_0 (`--mmproj` vs not, issue #556)

**What was opened.**  Investigation of GitHub issue #556 (decode ~35 % slower without `--mmproj` on the Qwen4-35B-A3B Q8_0 `runme` config, 1x R9700 gfx1201, `-ncmoe 48 -lme mirror --kv-unified --kv q8_0`).  A single 300-token greedy request reproduces it on this box (47.7 t/s no-mmproj vs 85.1 t/s with `--mmproj`; with `--spec-type draft-mtp` the same ratio reads ~65-68 vs ~86-100 t/s).  The tree was fast-forwarded to r554 (`6912d7df`) first; record in `archive/work/issue-556-mmproj-speed/README.md` + `HANDOVER.md`, harness `arm.py` + `hold.cpp`.  Nothing is in `patches/`, no block is proposed, no `TODO` row (issue #556 is the handle).

**Three modes, measured.**  (A) ~47.6-48.6 t/s: no `--mmproj` — also `--mmproj --no-mmproj-offload` (projector on CPU, GPU memory identical to no-mmproj) — also ~1-in-4 fresh `--mmproj` processes.  (B) ~67.8-68.7 t/s: `GGML_MOE_DEVREMAP=0` or `MOE_HOST_POOL_COLD=0`, deterministic on both arms.  (C) ~85.0-85.4 t/s: `--mmproj` on the GPU, or no-mmproj with 600-860 MiB of unrelated VRAM held by another process (`hipMalloc`+memset, 3/3).  So the **free VRAM level** is the switch (mmproj holds 857.6 MiB + a 512 MiB mtmd compute buffer; free VRAM during decode ~262-418 MiB vs ~1122-1278 MiB, arena/slab identical because it is sized before mmproj loads), and the difference is carried by the sync-free decode device remap reading admission-rejected experts in place from the pinned host pool over PCIe.  Ruled out: the multimodal/`pos_2d` code path (`LLAMA_KQ_MASK_PACKED_RESERVE=1` inert), prompt/template/tokens, greedy text, op counts (`CUDAGC calls=8360 nodes=791011`), graph replay census, MoE census (hits/fills/colds/remap/takeover equal), K/V+QSA knobs, H2D copy types/counts (median 35.8 us both), clocks and CPU.  Any serialisation (`rocprofv3 --kernel-trace`, `GGML_CUDA_OP_TIMING=1`) erases the gap, so it is a pipelining/overlap effect.

**Next.**  `HANDOVER.md` has the cold-session prompt: re-measure on r554, instrument the free-VRAM reads (candidate `ggml_cuda_pool_floor_refuses()`, 512 MiB `GGML_CUDA_POOL_MIN_FREE_MIB`), measure the pinned-pool alias read throughput at high/low free VRAM, count DR lag-skips per mode, explain the 1-in-4 bimodal `--mmproj` process (mmap/driver release hypothesis), then make mode C deterministic without the projector.

## 261218.004 (r554) -- release actions: tag `v20-c4b6890f8-r554`, delivery push, fork re-cut (tip `75439d071`, tree `70a759df`), issue #557 answered and closed

**What was published.**  The r554 fix commit `4936ea5593175b577a119ffdd3f6340c6a9018b6` (tree
`70a759df0eccd641ef2025083bea1ef4bedc41a8`, `release.json` `release=v20-c4b6890f8-r554`, base `c4b6890f8`, base_tree
`01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official + 1 temporary = 21 default, 0 optional, derived tip
`75439d071`) carries `validate-set.sh` **PASS** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 ==
ratchet, credit clean, rung 0 unexplained / 2 new), whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16,
`check-gen-docs.sh` OK, `gate-optional-build.sh` SKIP, module coverage 11 arches, coherence and canonical
prefill-logit **0.000017 / 99.922 %** unchanged from r553, and gate evidence recorded on tree `70a759df` for those
gates.  Annotated tag **`v20-c4b6890f8-r554`** was placed on `4936ea55` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`); `main` fast-forwarded `39837ce3..4936ea55` and the tag ref resolves
at `db2ff9f3d5cf39e3d257e69d29acdd89949fae97`.  The tag-triggered and `main` workflows were in progress at the
release-action check (the first success was already reported for `4936ea55`).

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes` at `.base` (`c4b6890f8`): strict 21/21 apply, applied tree
`70a759df0eccd641ef2025083bea1ef4bedc41a8` == `release.json`, deterministic tip
`75439d07125e8e5d25cc906905b21c1490cf8577` == `.tip`; force-with-lease replaced `cee87d33a` on the personal fork, and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` matches
`75439d07125e8e5d25cc906905b21c1490cf8577`.

**Issue #557.**  Answered on the issue without emdashes (comment `#issuecomment-7839218150`) with the shipped edits,
the reproduced pre/post Windows-target parser result, the Linux neutrality evidence and the release state; closed as
completed.

**Container images.**  The `radiance` watcher was still building `v20-c4b6890f8-r553` at release-action time
(started `05:10:02 -06:00`), so `scripts/build-containers.sh --verify-only` read **3 missing, 0 stale, 0
module-coverage, 0 unverifiable, 3/6 present**: missing `full-rocm-10.2-v20-c4b6890f8-r554`,
`rocm-10.2-v20-c4b6890f8-r554` and module coverage; the moving tags still carry digest `sha256:3349896f57c0`.
The r554 image build is pending behind the r553 build on the worker; re-run `scripts/build-containers.sh
--verify-only` once the worker reports.

## 261218.003 (r554) -- issue #557 folded: Windows+HIP host-blocking flush declaration made once in `mm.cuh` and external (blocks `0000` + `0016`)

**Reproduction (no Windows host here; reproduced with the Windows-target parser).**  Issue #557 (`@noctrex`, Windows 11
ROCm 10.2 clang HIP, `gfx1100`, `GGML_HIP_NO_VMM=ON`) reported two compile stops inside
`#if defined(_WIN32) && defined(GGML_USE_HIP)`.  Compiling the real TUs with the build's own compile flags plus
`-D_WIN32 -U__linux__ -fms-extensions -fdeclspec -fsyntax-only` reproduced both exactly: `ggml-cuda.cu:256` used
`ggml_cuda_win32_flush_active_comm` before its `static` forward declaration at line 505 (the r522 host-malloc
hook); and `mm.cu:153/1192/1229` called the same `static` function defined in `ggml-cuda.cu` (~line 10052) with no
relied-on declaration, so the two TUs could neither compile (`mm.cu`) nor link with a mere declaration (internal
linkage).  The previous r512 Windows-target parse was vacuous: it lacked `-DGGML_USE_HIP`, so the guard was false
and zero added lines compiled.

**Fix.**  Block `0000`'s `ggml/src/ggml-cuda/mm.cuh` now declares
`void ggml_cuda_win32_flush_active_comm(int kind);` under the same `_WIN32 && GGML_USE_HIP` guard (both
`ggml-cuda.cu` and `mm.cu` include `mm.cuh`, and block `0000` owns the `mm.cu` call sites and `mm.cuh`).  Block
`0016` removes the `static` forward declaration from `ggml-cuda.cu`'s declaration block and drops `static` from the
definition, giving it external linkage while the comm state, register/unregister helpers and
`ggml_cuda_graph_capture_active` stay `static`.  No behaviour changes on Linux or non-HIP Windows; every added or
changed line remains inside the guard.

**Verification (tree `70a759df0eccd641ef2025083bea1ef4bedc41a8`, derived tip `75439d071`, gfx1201 ROCm 10.2 unless
noted).**  Windows-target parser after the fix: `ggml-cuda.cu` has no diagnostic at the touched lines and only the
two pre-existing `_putenv_s` errors (746/9403), `mm.cu` rc 0 (only the two pre-existing `nodiscard` warnings at
461/472); pre-fix it reported the same `ggml-cuda.cu:256` and `mm.cu:153/1192/1229` errors.  Linux full-TU
preprocessed token streams with `-E -P` are byte-identical before/after for both TUs (`ggml-cuda.cu`
`cb33d5230bf1…`, `mm.cu` `1007bd54ea42…`).  `validate-set.sh` **OK** (strict 21/21 fresh tarball, tree match,
closure 0, syntax 66 == ratchet, credit clean, rung 0 unexplained / 2 new); whole-set `all` build rc 0;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 artifacts);
`build-containers.sh --check-module --force` covers all 11 image arches; coherence Qwen3.5-4B Q8_0 seed 42 1 GPU
and 3-GPU `-sm tensor` n20 `1c5d32ac537d` / n24 `7e6229b260f6` == r553; canonical `gate-prefill-logits.sh` mean KLD
**0.000017 / same-top-p 99.922 %**; gfx1100 (`fingon`) and gfx1151 (`halo`) `all` builds rc 0 with Qwen3.5-4B Q8_0
coherence `1c5d32ac537d` on halo; GPU journal clean.  The reporter's Windows 11 build/run remains theirs.

**Where it landed / tree.**  Blocks `0000` and `0016` amended; blocks `0001`-`0015`, `0017`-`0019` and `0300`
replayed strictly; 21 default patches, no block added or renumbered; derived tree
`70a759df0eccd641ef2025083bea1ef4bedc41a8`, derived tip `75439d071`; `release.json` re-derived to
`v20-c4b6890f8-r554`.  Credit: `CONTRIBUTORS.md` row for `@noctrex` (issue #557, register).

Record: `patches/README.md` 261218.003 (plus blocks `0000`/`0016`); `INVARIANTS.md` r554; `CONTRIBUTORS.md`
(issue #557).

## 261218.002 (r553) -- release actions: PR #554 merged, tag `v20-c4b6890f8-r553`, delivery push, fork re-cut (tip `cee87d33a`, tree `00234bde`), container worker building

**What was published.**  PR #554 was merged first as merge commit `40fff0d2ddec5576a07c84fba0d1b4227befbfc5`
(first-time-contributor credit; the wip submission moved to `archive/work/rx9070-rdna4-pieces-r551/` in the release
commit).  The promotion commit `0537048a` (tree `00234bdecdd079f5d923ed46226d9c5572dab8a9`, `release.json`
`release=v20-c4b6890f8-r553`, base `c4b6890f8`, base_tree `01be837a958aa01f008cc1a8e4cd44f7a7b6775f`, 20 official
+ 1 temporary = 21 default, 0 optional, derived tip `cee87d33a`) carries `validate-set.sh` **PASS** (strict 21/21
fresh tarball, tree match, closure 0, syntax 66 == ratchet, credit clean, rung 0 unexplained / 2 new).  Annotated
tag **`v20-c4b6890f8-r553`** was placed on `0537048a` and pushed with `main` to `origin`
(`github.com:stew675/llama-cpp-rdna-boosts`); `main` fast-forwarded `bffabdfe..0537048a` after the PR merge.

**Fork refresh.**  `scripts/fork-refresh.sh --push --yes` at `.base` (`c4b6890f8`): strict 21/21 apply, applied
tree `00234bdecdd079f5d923ed46226d9c5572dab8a9` == `release.json`, deterministic tip
`cee87d33a81f017a1df5975df7e7187424362b04` == `.tip`; force-with-lease replaced `8d88df703` on the personal fork, and
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` matches `cee87d33a81f017a1df5975df7e7187424362b04`.

**Container images.**  The `radiance` container watcher picked up the tag at `05:10:02 -06:00` ("new release
v20-c4b6890f8-r553 (last built: v20-c4b6890f8-r552); building (attempt 1/3)") and is building the 11-architecture
ROCm 10.2 images off-host (log `~/.cache/rdna-containers/build-v20-c4b6890f8-r553.log` on `radiance`).
`scripts/build-containers.sh --verify-only` at release-action time read **3 missing, 0 stale, 0 module-coverage, 0
unverifiable, 3/6 present**: missing `full-rocm-10.2-v20-c4b6890f8-r553`, `rocm-10.2-v20-c4b6890f8-r553` and
module coverage; the moving tags still carry digest `sha256:3349896f57c0`.  The wait for the worker was stopped at
the maintainer's direction (the 11-arch build needs ~30 more minutes); re-run `scripts/build-containers.sh
--verify-only` once the worker reports.

## 261218.001 (r553) -- PR #554 folded: four RDNA4 pieces (exact WMMA accumulation, narrow dense MMQ tiles, default-on GQA-6 prefill attention, opt-in exact hi/lo GDN prefill), blocks `0003`/`0004`/`0005` + `0012`/`0014` glue

**What landed.**  Contributor PR #554 (`@katalystnord`, register in `CONTRIBUTORS.md`) is folded into the layer
blocks that own the lines: block `0003` gains the RDNA4 int8 WMMA accumulation trick (each K block starts its int32
accumulator at the bits of `1.5 * 2^23` and converts to float by subtracting `12582912.0f`, exact while
`|sum| <= 2^19`; it replaces `v_cvt_f32_i32` with a dual-issuable `v_sub_f32`) and the dense RDNA4 narrow-J rule
(when the default launch has fewer than `nsm/4` tiles take the narrowest valid J; every output keeps its K-block
sum order); block `0004` gains `fattn-prefill-rdna4.cu/.cuh` -- the GQA-6 head-256 prefill attention kernel over
q8_0 K and q8_0/q4_0 V, **default ON on RDNA4** with `GGML_CUDA_PP_ATTN=0` as the kill switch (the previous
tile/MMA dispatch), 21 new `test-backend-ops` `FLASH_ATTN_EXT` cases; block `0005` gains
`gated_delta_net_chunked_hilo.cu` -- the **opt-in** (`GGML_CUDA_GDN_HILO=1`, default off) exact hi/lo bf16 chunked
GDN prefill kernel (RDNA4, S_v = 128, f32 q/k/v; replay ops stay on the other kernels).  The header declaration and
dispatch hunk live in block `0012` and the `fattn.cu` call in block `0014` (the rungs that own those lines; closure
stays 0).  Blocks `0006`-`0011`, `0013`, `0015`-`0019` and `0300` replayed strictly; 21 default patches, no block
added or renumbered.  Tree `00234bdecdd079f5d923ed46226d9c5572dab8a9`, derived deterministic tip `cee87d33a`;
`release.json` re-derived to `v20-c4b6890f8-r553` (20 official + 1 temporary, 0 optional).

**Assessment of the PR's claims (reproduce here; gfx1201, one R9700, ROCm 10.2 unless noted).**  (1) MMQ pair:
`MUL_MAT` 3068/3068; greedy text bit-identical to r552 on Qwen3.8-27B IQ3_S (`37d23b4253ec`) and Qwen3.5-4B Q8_0
(`7386359e5dac`); alternating `llama-bench -fa 1` pp512 1388 -> 1424 t/s (+2.6 %) and pp2048 1291 -> 1319 (+2.2 %)
against the PR's +2.5 %.  (2) GQA-6 prefill attention: `FLASH_ATTN_EXT` 7843/7843 default and same with
`GGML_CUDA_PP_ATTN=0`; mixed-KV-quant build 7872/7872 (the PR's q4_0-V path is unreachable on the default
`GGML_CUDA_FA_QUANTS` build, as the PR itself notes, and the variant build exercises it); q8_0 K/V prefill pp4096
1383.8 -> 1419.1 (+2.5 %) and pp16384 1189.3 -> 1248.7 (+5.0 %) against the PR's +1.7 / +3.3 %; `gate-prefill-logits
--family-switch --ab "GGML_CUDA_PP_ATTN=0" --kv q8_0 --ctx 2048 --chunks 10` **PASS** at mean KLD **0.002208** /
same-top-p **98.798 %** against its own `=0` arm (same-kernel ubatch control **0.002313 / 98.729 %**; absolute
limits 0.005 / 98.0 % both pass); canonical prefill-logit **0.000017 / 99.922 %**.  (3) Opt-in exact hi/lo GDN:
`GATED_DELTA_NET` 118/118 on both arms; op-level NMSE **~1.5e-12** (~1e-6 RMS) on the f32 head-128 prefill cases
where the default single-pass bf16 kernel is **~4.9e-7** (~1e-3 RMS); the end-to-end KLD against sequential f32 is
~0.00055, but fp32 chunked reads 0.00057 at the same point, so that residual is chunked-vs-sequential, not the hi/lo
kernel.  (4) One claim nit: patch 0001's message says every K block converts, while the `q2_K` WMMA path still uses
`(float) C.x[l]`; not a correctness defect and not in the tested families.

**Does 0004 fit the correctness audit?**  No Tier A/A8 item (`wip/correctness-audit-2026-12-15/`): A1-A7 and A8
are hc-mixer, `MOE_KQ_F16`, `LLAMA_SEQPAR`, `MMB_TINY_BF16_XH`/`MMB_BF16_DENSE` and `MMB_ROUTED` divergences, none
of them on the chunked GDN prefill.  It tightens **B1** (`GGML_CUDA_GDN_CHUNKED_BF16`, already default-on and inside
the prefill-logit limits at 0.000707 / 98.8 %) from ~1e-3 to ~1e-6 kernel error at ~-0.9 % prefill cost.  Per the
maintainer's call it still ships, as an **opt-in exactness arm** (default off; `DIAGNOSTIC.md` §9 row), not a
default.  The PR's `0003` takes a different rule -- beneficial feature, so **default ON** with `GGML_CUDA_PP_ATTN=0`
as kill switch (`DIAGNOSTIC.md` §8), with `GGML_CUDA_PP_ATTN_MIN_Q` and `GGML_CUDA_PREFILL_CHUNK` in
`ENVIRONMENT.md` §8.  The PR's KV page-pool question is answered on the PR as not-in-this-release / needs a
validated optional-or-block proposal with design notes first.

**Validation here (tree `00234bdecdd079f5d923ed46226d9c5572dab8a9`, derived tip `cee87d33a`; gfx1201, ROCm 10.2 unless
noted).**  `validate-set.sh` **OK** (strict 21/21 fresh tarball, tree match, closure 0, syntax 66 == ratchet, credit
clean, rung 0 unexplained / 2 new); whole-set `all` build rc 0; `gate-prefill-logits --family-switch` **PASS**
(0.002208 / 98.798 %, control 0.002313 / 98.729 %, GPU faults clean); canonical prefill-logit **0.000017 / 99.922 %**;
`gate-spec-purity.sh` **PASS** (plain == draft-mtp on q8_0 and bf16, 3-device `-sm tensor`, width probe maxdiff 0);
`test-backend-ops` `MUL_MAT` 3068/3068, `FLASH_ATTN_EXT` 7843/7843, `GATED_DELTA_NET` 118/118 default and
`GGML_CUDA_GDN_HILO=1`, mixed-quant build `FLASH_ATTN_EXT` 7872/7872; coherence Qwen3.8-27B IQ3_S `37d23b4253ec`
and Qwen3.5-4B Q8_0 `7386359e5dac` == r552; `gate-gqa6-fold.sh` arms A/B PASS on RDNA4 (arm C base absent; the fold
is untouched); gfx1100 (`fingon`) and gfx1151 (`halo`) `all` builds rc 0 with Qwen3.5-9B/4B default ==
`GGML_CUDA_PP_ATTN=0` == `GGML_CUDA_GDN_HILO=1` (`0fcee4c7c9cb` / `7e6229b260f6`); GPU journal clean over the gate
windows.  Cross-arch builds ran at `~/llama-pr554` on both boxes.

**Integration and credit.**  PR #554 was merged as merge commit `40fff0d2` (first-time-contributor credit);
`wip/rx9070-rdna4-pieces-r551/` was archived to `archive/work/rx9070-rdna4-pieces-r551/` with `DELIVERY.md` in this
commit (tree `00234bde`).  Release actions -- tag `v20-c4b6890f8-r553`, delivery push, fork refresh and container
image verification -- are recorded in `WORKLOG.md` 261218.002.

Record: `patches/README.md` 261218.001; `INVARIANTS.md` r553; `CONTRIBUTORS.md` (PR #554);
`archive/work/rx9070-rdna4-pieces-r551/DELIVERY.md`; `ENVIRONMENT.md` §8; `DIAGNOSTIC.md` §8/§9.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
