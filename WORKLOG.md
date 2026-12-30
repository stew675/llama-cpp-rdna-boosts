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
## 261229.037 (r696) -- release actions: `v20-96585a55b-r696` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed; container publish/verify owed (radiance worker build not yet pushed); both boxes on r696 rebuilt; multi-device / default-model gates residual

**Release state.**  Promotion commit `fc6cc9534fa9f1802c554d6dd40bc538ebbb170c` on `main` and `rdna4-to-rdna3`
(pushed `c8d95bd6..fc6cc953` on `main`, force-with-lease `372cd3bd...fc6cc953` on `rdna4-to-rdna3` after the
rebase onto r695), tagged annotated **`v20-96585a55b-r696`** (tag object
`075750e2be6e2fb0e573580aa627026ec2adb9ea`) and pushed; this post-release record commit follows it on both
branches.  `release.json` = `v20-96585a55b-r696` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `481d50543e0e91e83045d4ad649e5815958977f1`, derived tip
`a44257902`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`481d50543e0e91e83045d4ad649e5815958977f1` == `release.json.tree`; applied tip `a44257902` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`6a9d56576 -> a44257902`, personal fork only), confirmed by `gh api
repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` and `git ls-remote`
(`a442579025a715380096ba7ce5d4b03aacc737c5`).  `~/llama.cpp` left on branch `rdna-boosts` at `a44257902`,
`build-rocm` rebuilt rc 0; `halo` delivery checkout synced to `fc6cc953`, `~/llama.cpp` re-applied canonical
`rdna-boosts` at `a44257902`, `build-rocm` rebuilt rc 0.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r696` (moving tags
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` resolve to `sha256:6b0e67ec90c8`; missing
the two immutable r696 tags and module coverage).  The off-host worker watcher on `radiance` polls the new tag
every 10 minutes and runs that tag's `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once
it reports pushed.  No container build ran on the primary box.

**Residuals / delegated.**  Multi-device (`-sm tensor`/`-sm layer` 2+ devices) prefill KLD/text/server arms were
not run on the 1-GPU `fingon` / single-iGPU `halo` boxes; default-model `gate-host-pool.sh` / `gate-nemochonk-*.sh`
default paths were not run (their default Flash-Next / UD-Q4_K_XL models are absent or different; equivalent
text/KLD/census/op-matrix arms ran on both boxes).  Gate evidence recorded on tree
`481d50543e0e91e83045d4ad649e5815958977f1` for validate-set, check-gen-docs, check-shlib-symbols,
gate-prefill-logits (I5/I3/I4/Q4KW), gate-rdna-verify-step (gate 85 halo), op-matrix, greedy-anchors,
build-all and check-gpu-faults.  Campaign remains open for I6/I9/I2/I7 and recorded I3/I4/I8 residuals; I5 C
stays instrument only.

## 261229.036 (r696) -- `wip/rdna4-to-rdna3/` promotion: gfx11 I5 sparse prefill + derived indexer + RDNA3_0 indexer4 default, I3 routed k-quants, I4 NemoChonk exact fusions, I8 Q4KW gfx11 opt-in + gfx1151 `MMQ_FEW_MULTI`; release `v20-96585a55b-r696` prepared

**Rebase and promotion only (no new block, no renumber, no new env, no TODO).**  Committed session 5's I5
patches/records and rebased `rdna4-to-rdna3` onto `origin/main` `c8d95bd6` (r695, after preserving the untracked
raw `.log` evidence in a backup and restoring it post-rebase; raw logs stay gitignored).  The r693-r695 releases
had moved `origin/main` (bimodal, PR #687, RDNA4 Q4KW); next revision from the numeric tag suffix was r696.
Folded the validated candidate source (`~/llama.cpp` branch `promote-r696-source`, `a71f7338d`) with
`scripts/fold-into-blocks.py --fix-whitespace` onto the r695 chain (`base` `96585a55b`, old tip `6a9d56576`, new
tree `481d50543e0e91e83045d4ad649e5815958977f1`, derived tip `a44257902`): block `0006`
`tests/test-backend-ops/gemm.cpp`; `0007` `mmq-few.cuh`, `q4kw-rdna4.cuh`, `ssm-gate-beta-q8.cuh`,
`topk-moe.cuh`; `0011` `ggml-cuda-gdn-arms.cu`; `0012` `gdn-conv.cu`, `lightning-indexer.cu`, `mm.cu`,
`mmb.cuh`, `mmq.cu`, `norm.cu`, `topk-moe.cu`, `src/models/nemochonk.cpp`; `0014` `mmvq.cu`,
`src/llama-graph.cpp`; `0016` `fattn.cu`, `ggml-cuda-try-fuse.cu`, `mmb.cu`, `mmq-few.cu`; `0019`
`ggml-cuda.cu`.  No block added/renumbered/retired; whitespace OK; block syntax 73 within 76; rung
reconciliation 0 unexplained / 0 moved / 3 new; closure within ratchet.

**What shipped.**  (1) **I5 A+B + RDNA3_0 indexer4 default** — direct head-256 sparse prefill on RDNA3/RDNA3.5
(`llama-graph.cpp` `direct_sparse` + `fattn.cu` AMD WMMA admit/preference), derived-mask dense-parts prefill
indexer on gfx11 (`lightning-indexer.cu` gfx11 WMMA4 keyreg derived branch + RDNA3 Q8_0 keys + `nemochonk.cpp`
`dense_parts`/`q8_dense`), and `indexer4_arch_enabled()` default ON for RDNA3_0
(`GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=0` kill switch; RDNA3_5/RDNA4 already on).  I5 C (Q8_0 sparse-tile
decode) is **not** folded: instrument only (decode-width KLD gate failed `0.001494/97.997 %` vs control
`0.001703/98.095 %`, marginal +0.56..0.77 % @32K), backup kept in `wip/rdna4-to-rdna3/patches/`.  (2) **I3
residual** — routed-expert exact INT8-WMMA `Q4_K`/`Q5_K`/`Q6_K` (WTYPE 9..11) in `mmb.cu` block `0016`, same
routed-exact harness, no new env (`GGML_CUDA_MMB_ROUTED=0` / `_TYPES` kills); census `q4k/q5k/q6k`.  (3)
**I4** — validated NemoChonk/Qwen4 RDNA4-only exact fusions admitted on `RDNA3 || RDNA4` across blocks
`0007`/`0011`/`0012`/`0014`/`0016`/`0019` with all existing kill switches preserved; residuals kept (HC write
fold only on F32-mix packs, GDN direct-store refuted, shexp co-launch graph-order gap, cat2/mixed + mmid mark
unreached, qkvz Q6_K unreached, MMB MXFP4 tail/compact/up-act not justified).  (4) **I8** — Q4KW gfx11
prefill-only Q4_K port merged into the r695 Path B `q4kw-rdna4.cuh` (blocks `0007`/`0012`/`0016`), **opt-in
default OFF on gfx11** (`GGML_CUDA_Q4KW=1`; RDNA4 remains default ON with `=0` kill switch), documented in
`HIGH-SPEED.md`; ruuts MIT credit/notice extended (`third_party/ruuts/README.md`, `NOTICE`, `CONTRIBUTORS.md`);
the r695 multiple-of-16 weighted `MUL_MAT q4_K` fixtures (`m=256,n=48,k=512`, `m=512,n=64,k=256`) already
exercise the gfx11 path.  gfx1151 `MMQ_FEW_MULTI` one-line `RDNA3 || RDNA4` admit in `mmq-few.cu` block `0016`
with `scripts/gate-rdna-verify-step.sh` (gate 85) updated and PASS on halo.

**Validation (tree `481d50543e0e91e83045d4ad649e5815958977f1`, candidate tree identical on both boxes).**
Whole-set `all` build rc 0 on `fingon` (gfx1100) and `halo` (gfx1151); `check-shlib-symbols.sh` 16/16 both
boxes; `check-gpu-faults.sh` clean both; greedy anchors identical (Qwen4 GSQ `97 chars 01bd36d716b0` default/off/on,
NemoChonk GSQ/MXFP4 `86 chars 03538c6bf922`, Glimmer `65 chars ffae1bf513fd` default/on/off, Flash-Next
`82 chars 7a8734a9f1a6`).  **I5**: gfx1100 combined family-switch KLD `0.001378 / 98.266 %` vs same-kernel
ub256 control `0.001412 / 98.413 %` (base PPL 6.7986, control 6.7970); gfx1151 `0.001282 / 98.486 %` vs
control `0.001377 / 98.242 %` (base 6.7867, control 6.7888); Qwen4 gfx1100 indexer4 flip `-0.000007 /
100.000 %` at ctx 16384 ub1024 vs env-off (control 0.019134 / 94.897 %, base 4.0130, control 4.0231) and
`-0.000011 / 100.000 %` at ctx 8192 ub2048; `LIGHTNING_INDEXER` 374/374, `FLASH_ATTN_EXT` 8129/8129 both boxes;
NemoChonk census fires derived indexer `derived=1 tokens=8192 ... parts=16`, sparse FA `ncols1=8 ncols2=8
derived=1`, and the I4 censuses.  **I3**: `MUL_MAT_ID` (`GGML_CUDA_MMB_MIN_T=1`) q4_K 181/181, q5_K 24/24,
q6_K 24/24 both boxes; `MUL_MAT_FUSION q4_K` 170/170; prefill KLD exact vs `GGML_CUDA_MMB_ROUTED=0`
`-0.000010 / 100.000 %` (Qwen4 Q4_K_S gfx1100), `0.000000 / 99.995 %` (Q4_K_M gfx1151).  **I4**: prefill KLD vs
all I4 RDNA3 kill switches off `-0.000000 / 100.000 %` gfx1100 and `0.000000 / 100.000 %` gfx1151.
**I8**: Glimmer Q4KW prefill family-switch KLD `0.000389 / 99.153 %` gfx1100 (control `0.000001 / 100.000 %`)
and `0.000400 / 98.892 %` gfx1151 (control `0.000000 / 100.000 %`), decode-width ub1 exact `0.000001` /
`-0.000001` (100.000 %), weighted `MUL_MAT q4_K` fixture 3/3 both boxes with `Q4KW CENSUS`, gate 85 PASS halo
(W16 `mmq_few_multi`, DFlash text `9c7d38614880`).  `scripts/validate-set.sh PASS`; `check-credit.sh` 67
handles / 267 rows / 0 debt; `check-gen-docs.sh` OK; rung/closure/syntax/whitespace checks green.

**Docs / records.**  `patches/README.md` 261229.036; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §10.12, §64, §70, §73,
§75, §81; `HIGH-SPEED.md`; `scripts/numeric-defaults.tsv` rows `r696-i5-nemochonk-sparse-indexer-rdna3`,
`r696-i5-indexer4-gfx1100`, `r696-routed-kquant-gfx11`, `r696-nemochonk-i4-rdna3`, `r696-q4kw-gfx11`,
`r696-mmq-few-multi-gfx1151`; `GREEDY-PURITY.md` §148; `INVARIANTS.md` r696; `MANIFESTS.md` current release +
r696 verification row; campaign records `wip/rdna4-to-rdna3/results/r696-promotion.md`, `results/*r696*`,
`patches/2026-12-29-r696-promotion-source.diff`, `README.md`/`ITEMS.md`/`HANDOVER.md`/`patches/README.md`/
`results/README.md`, `wip/CAMPAIGNS.md`.

**Residuals / not run here.**  Multi-device (`-sm tensor`/`-sm layer` 2+ devices) prefill KLD/text/server arms
(1-GPU `fingon`, single-iGPU `halo`) remain delegated; default-model `gate-host-pool.sh` / `gate-nemochonk-*.sh`
default paths (their default Flash-Next/UD-Q4_K_XL models are absent/different on these boxes) were not run —
equivalent text/KLD/census/op-matrix arms ran on both boxes.  Campaign remains open for I6, I9, I2, I7 and
recorded I3/I4/I8 residuals; I5 C stays instrument only.

## 261229.035 (r695) -- release actions: `v20-96585a55b-r695` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed; container publish/verify owed (radiance worker build not waited on); multi-device and cross-arch arms residual/delegated

**Release state.**  Promotion commit `a30a594da01c554b4751caaf387b2aeb859ab468` on `main` (fast-forwarded from `origin/main` `a072a6096` after rebasing the q4kw campaign branch and merging the promotion commit) tagged annotated **`v20-96585a55b-r695`** (tag object `609c99fe53a8b6b3ff35f78c6134153bd31df171`) and pushed to origin `main` + tag (`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r695` -> `a30a594da` / `609c99fe5`); this post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r695` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `2baf972f658761236768066fd3b0f4f12f4fea1e`, derived tip `6a9d56576`, 20 official + `0300` = 21 default blocks, 0 optional).  Push used the HTTPS origin with the `gh` credential helper for this session because the SSH agent was unavailable; the remote URLs were restored afterward.

**Personal fork.**  `scripts/fork-refresh.sh --push --yes` (the tree had already been built `all` and gated on the primary box in this cycle, per release-cycle rule 3): strict 21/21 apply at `96585a55b`; applied tree `2baf972f658761236768066fd3b0f4f12f4fea1e` == `release.json.tree`; applied tip `6a9d56576` == `release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`c1bc3f069 -> 6a9d56576`, personal fork only), confirmed by `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` and `git ls-remote` (`6a9d56576d02396ce253fe4196229ac2421b9105`).  `~/llama.cpp` left on branch `rdna-boosts` at `6a9d56576` (tree `2baf972f`), `build-rocm` built from the identical promotion-candidate tree.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r695` (moving tags `full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` all resolve to digest `sha256:f1eb197813ff`; missing the two immutable r695 tags and the module-coverage check).  The off-host worker watcher on `radiance` polls the new tag and runs that tag's `scripts/build-containers.sh --push --prune`; re-run `--verify-only` once it reports pushed.  No container build ran on the primary box.

**Residuals.**  Multi-device (`-sm tensor`/`-sm layer` 2+ devices) prefill KLD/text/server arms were not run on this 1-GPU box and remain delegated to the gfx11/multi-device follower; gfx1100/gfx1151 whole-set builds/coherence and execution likewise (hosts unavailable), and the gfx11 Q4KW prefill-only port must be rebased onto this r695 narrow-guarded header.  Path B prefill gap remains deferred `TODO` #511; routed MoE remains out of Q4KW dense scope.  Gate evidence recorded on tree `2baf972f658761236768066fd3b0f4f12f4fea1e` for validate-set, check-credit, check-gen-docs, check-shlib-symbols, check-offline-tests, check-rung-file-sets, coherence, gate-prefill-logits (canonical + Q4KW family-switch/decode points), gate-glimmer-norms, gate-lora-fusion, gate-norm-rows-alias, mtp-four-axis, batched-bench and check-gpu-faults.

## 261229.034 (r695) -- `archive/work/q4kw-rdna4-general/` promotion: RDNA4 layout-preserving dense Q4_K/Q5_K/Q6_K prefill (`Q4KW`), default ON with narrow-width guard, into existing blocks `0006`+`0007`+`0012`+`0016`; quant screening closed; release `v20-96585a55b-r695` prepared

**Promotion only on the release tree (no new block, no renumber).**  Rebased the q4kw campaign branch onto
`origin/main` (`a072a6096`, r694) with the campaign WORKLOG ids renumbered to `261229.027-.033` (r694 already
held `.025/.026`), then folded the promoted tree with `scripts/fold-into-blocks.py` onto the r694 chain (`base`
`96585a55b`, old tip `c1bc3f069`, new tree `2baf972f658761236768066fd3b0f4f12f4fea1e`, derived tip
`6a9d56576`): block `0006` `tests/test-backend-ops/gemm.cpp`; block `0007`
`ggml/src/ggml-cuda/mmq-few.cuh` + new `ggml/src/ggml-cuda/q4kw-rdna4.cuh` (explicit owner); block `0012`
`mm.cu`/`mmq.cu`/`norm.cu`; block `0016` `ggml-cuda-try-fuse.cu`/`mmq-few.cu`.  No block added, renumbered or
retired; closure 17 within ratchet 32, block syntax 73 within 76, rung reconciliation 0 unexplained / 0 moved /
4 new envs.

**What shipped.**  Path B RDNA4 dense prefill for Q4_K/Q5_K/Q6_K at `T > 32` reading the original
`block_q4_K`/`block_q5_K`/`block_q6_K` layout directly through FP16-WMMA kernels, with fused same-type
gate+up+SwiGLU and same-`src1` multi-projection; no weight repack, no persistent cache, transient `f16_tile`
pool scratch only.  **Default ON** (`GGML_CUDA_Q4KW=0` kill switch; `GGML_CUDA_Q4KW_GLU=0` / `_MULTI=0` A/B
kills; `GGML_CUDA_Q4KW_CENSUS=1` census) — default-on policy: beneficial, gated, within numeric limits.  `T <= 32`
remains stock decode/verify (bit-identical).  Narrow-width performance guard in `ggml_cuda_q4kw_should_use`:
real shapes (`nrows*nunits >= 4096`) require `grid_m*grid_n >= 64`; Q6_K requires `T >= 256` and
`T % 128 == 0`; Q4_K/Q5_K at `T > 64` require >=85 % useful 128-token tile columns; `T=33..64` requires
`grid_m >= 64`; fused SwiGLU only `T > 64`; tiny weighted fixtures (<4096 weight blocks) bypass the guard so
the census probe fires.  Rejected widths stay exact stock.  Q8_0/IQ4_XS remained dropped; remaining types
screened/closed (IQ4_NL/IQ3_S/Q4_0/Q5_0 refuted, Q3_K dropped for partial/no pure local model).

**Docs / credit / archive.**  `patches/README.md` 261229.034; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §81;
`GREEDY-PURITY.md` §147; `INVARIANTS.md` r695; `scripts/numeric-defaults.tsv` row `r695-q4kw` (`exception`,
within 0.005/98.0); `CONTRIBUTORS.md` `@ruuts` row + `NOTICE`/`third_party/ruuts/README.md` scope extended
(same MIT repo/commit `2ed2860f`; register form); `MANIFESTS.md` current release + verification row;
`AGENTS.md` gate row; `README.md` summary mention; `TODO.md` #511 path updated to
`archive/work/q4kw-rdna4-general/` (still open, deferred optimization); campaign moved whole from
`wip/q4kw-rdna4-general/` to `archive/work/q4kw-rdna4-general/` with `RESOLUTION.md`, `wip/CAMPAIGNS.md`
archived banner + row removed, no stub.

**Numeric / correctness gates (tree `2baf972f658761236768066fd3b0f4f12f4fea1e`).**  Q4KW family-switch prefill
KLD (`--ctx 2048 --chunks 3 --ub 2048`): UD-Q4_K_M **PASS** 0.000288 / 99.218 % (control 0.000433 / 99.088 %,
base PPL 6.2275, control PPL 6.2326); Qwen3.8 Q6_K **PASS** 0.000127 / 99.479 % (control 0.000473 / 99.511 %,
base PPL 6.2235, control PPL 6.2195); decode ub4 (`--ctx 512 --chunks 2 --ub 4`) **PASS** 0.000000 / 100.000 %
(control 0.000409 / 98.627 %, base PPL 6.1649).  Width probe PASS worst maxdiff 0 on UD-Q4_K_M, Q6_K and
Swift Q4_K_S.  Weighted `MUL_MAT` fixture 3/3 on both eval shapes with default-ON census firing for
Q4_K/Q5_K/Q6_K; `test-backend-ops -o MUL_MAT` `type_a=(q4_K|q5_K|q6_K)` **528/528**.  Coherence Qwen3.5-4B
Q8_0 `111 chars sha=7e6229b260f6`.  Full 4.8k prompt temp-0 greedy `-n 128` ub1024 (temp-0 DFlash2 spec ==
plain per arm): UD-Q4_K_M stock 601 `e1b97a9dc517` vs default 604 `ad02f05dd32c` (near-tie flip); Q6_K stock
536 `efad2aa9a83e` vs default 537 `e058db857221`; Swift Q4_K_S stock == default 536 `af6e47095399`.

**Performance (same session, sequential, f16 KV).**  `llama-bench -r 2` default ON vs `GGML_CUDA_Q4KW=0`:
UD-Q4_K_M pp512 1555.10 -> **1680.60 (+8.1 %)**, pp2048 1483.76 -> **1612.15 (+8.7 %)**, pp8192 1494.48 ->
**1613.62 (+8.0 %)**, tg128 d0 34.21 -> 34.20 (parity); Qwen3.8 Q6_K pp512 1215.86 -> **1287.99 (+5.9 %)**,
pp2048 1214.17 -> **1281.73 (+5.6 %)**, pp8192 1179.28 -> **1244.25 (+5.5 %)**, tg128 26.10 -> 26.10; Swift
Q4_K_S pp512 1467.19 -> **1709.79 (+16.5 %)**, pp2048 1465.01 -> **1703.43 (+16.3 %)**, pp8192 1415.97 ->
**1645.05 (+16.2 %)**, tg128 34.50 -> 34.50.  MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU,
`-n 3000`, bf16 KV, `-b/-ub 1024`, `ROCBLAS_USE_HIPBLASLT=0`, draft-mtp n3 vs none): `none == draft-mtp` all
axes R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`;
acceptance 0.78046 / 0.78091 / 0.88429 / 0.98148; draft generation 1.87-2.3x plain.  `llama-batched-bench
-npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 1 GPU, q8_0 KV, `-c 2048 -b 2048 -ub 512`) rc 0 (TG
19.62/76.43/135.50 t/s).

**Ladder / checks.**  Whole-set `all` build rc 0; `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball
apply, tree match, whitespace OK, closure 17/32, syntax 73/76, rung 0 unexplained / 0 moved / 4 new envs, hub
churn 0, credit 67 handles / 267 rows / 0 debt); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
`check-offline-tests.sh` PASS (4 environment-exempt, 1 stale-cache refresh); `gate-optional-build.sh` SKIP;
canonical `gate-prefill-logits.sh` 0.000017 / 99.922 % (Qwen3.8-27B Q8_0); `gate-glimmer-norms.sh` PASS (KLD
0.000000 / 100.000 % at ub1/ub8, width probe identical, census 103 chains), `gate-lora-fusion.sh` PASS,
`gate-norm-rows-alias.sh` PASS; GPU journal clean.

**Residuals.**  Multi-device (2+ device `-sm tensor`/`-sm layer`) prefill KLD/text/server arms not run on this
1-GPU box; delegated to the gfx11/multi-device follower.  gfx1100/gfx1151 execution and the rebase of the gfx11
prefill-only port onto this narrow-guarded header remain with that follower.  Path B prefill gap remains `TODO`
#511 (deferred, not a promotion blocker); routed MoE `MUL_MAT_ID` out of Q4KW dense scope.

## 261229.033 (r693, wip) -- `q4kw-rdna4-general` session 7: narrow-width (T=33..128) audit + performance guard; fused Q4KW SwiGLU T>64 cutoff; quant-breadth screening CLOSED at Q4_K/Q5_K/Q6_K; still WIP (no delivery change)

**Campaign only — no delivery `patches/` change, no block, no TODO change, no promotion.**  Work is in
[`wip/q4kw-rdna4-general/`](wip/q4kw-rdna4-general/README.md); new snapshot
`patches/2026-12-29-q4kw-r693-narrow-guard.patch` (sha256 `1e02dc9318e48fb26efc6b2ebd8b9187e34e36b274ebe2163b61d5b94563616b`,
against `~/llama.cpp` `rdna-boosts` @ r693 `2596623e1`; `git diff` applied to a clean r693 worktree matches the
source tree `3e3c609e271f2c72a0f0ed121433eb5837406659`; supersedes session 6's unguarded `...q5q6-prefill-clean.patch`,
kept).  `~/llama.cpp` branch `wip-q4kw-rdna4` @ `8f34cd553` + `build-rocm`.

**Narrow-width audit (primary).**  `test-backend-ops perf` on the 27B FFN shapes (`GGML_CUDA_Q4KW_MULTI=0`,
single op; up `m=17408,n,k=5120`, down `m=5120,n,k=17408`) at n=33..512 showed unguarded Q4KW
regressing in the narrow band: up Q4_K/Q5_K parity/win at n=48/64 but -7..-12 % at 72/80 and -13..-14 % at
160/192; down Q4_K/Q5_K -23..-40 % at n=48..96 and -10..-13 % at 128/160/192; Q6_K -15..-36 % on both shapes at
n<=96 (and -10..-21 % at 160/192); sawtooth at 128-column multiples confirmed the 128x128 cooperative tile pads
n up to a multiple of 128 (n=160 computes 256 columns), and the down shape has only `grid_m=40` 128-row blocks
(<2 blocks/WGP on gfx1201).  Model-level unguarded: UD-Q4_K_M pp64 918 -> 829 (-9.7 %), pp96 1019 -> 959
(-5.9 %); the fused Q4KW SwiGLU (4x1 warps, 64-row) was also slower than separate Q4KW gate/up at T<=64 (Swift
Q4_K_S pp64 871 vs 915 with `GGML_CUDA_Q4KW_GLU=0`, stock 903).

**Fix — guard the prefill eligibility (`ggml_cuda_q4kw_should_use`), do not carry a narrow kernel over a faster
stock path.**  For real shapes (`nrows*nunits >= 4096`; the weighted op fixture has 512 weight blocks and bypasses
the guard so its census probe still reaches the kernels): Q6_K requires `T >= 256` and `T % 128 == 0`; Q4_K/Q5_K
for `T > 64` require >=85 % useful columns in the 128-token tile and `grid_m*grid_n >= 64`; `T=33..64` requires
`grid_m >= 64` (48/64-column non-coop tiles accepted on high-row shapes, down shape stock).  Fused Q4KW SwiGLU is
taken only for `T > 64` (below it the separate Q4KW gate/up launches run, same path as `GLU=0`).  Rejected widths
execute the exact stock path; T<=32 decode untouched.  After the guard op-level accepted: Q4_K up n=33..64
+0.2..+2.9 %, 128 +20.1 %, 256 +17.9 %, 384 +16.7 %, 512 +14.8 %; Q4_K down 256 +16.6 %, 384 +12.5 %, 512
+11.3 %; Q5_K up 33..64 +3.5..+8.4 %, 128 +18.9 %, 256 +16.3 %, 384 +14.6 %, 512 +14.3 %; Q5_K down 256 +14.6 %,
384 +13.0 %, 512 +11.8 %; Q6_K up 256 +4.3 %, 384 +2.4 %, 512 +3.3 %; Q6_K down 256 +7.5 %, 384 +4.1 %, 512
+1.1 %; rejected widths (72/80/96/160/192/320/416 and all Q6_K <256) flat within ~1 % run noise (exact stock
path).  Model-level small-prompt `llama-bench` (`r=2`): UD-Q4_K_M pp48 +0.9 %, pp64 -0.4 %, pp128 +4.1 %,
pp256 +8.7 %, pp512 +8.5 %; Qwen3.8 Q6_K pp48/64/80/96/128 -0.3..+0.2 %, pp256 +9.5 %, pp512 +6.0 %; Swift
Q4_K_S pp48 +1.8 %, pp64 +0.4 %, pp80/96 -0.2/-0.3 %, pp128 +10.8 %, pp256 +19.3 %, pp512 +16.5 %.

**Quant-breadth screening — item 2 CLOSED.**  Stock `test-backend-ops perf` (`type_a=...`, `weights=true`,
`GGML_CUDA_Q4KW=0`) at the 27B FFN shapes, TFLOPS up/down at n=48 / 64 / 512: IQ4_NL 63.7/55.3, 73.4/63.3,
99.6/99.1; Q3_K 43.5/38.8, 50.7/44.6, 68.4/66.8; IQ3_S 54.4/47.7, 65.1/56.1, 89.1/86.6; Q4_0 64.8/56.3,
74.9/64.6, 98.2/95.1; Q5_0 57.0/49.0, 68.0/57.2, 93.6/93.5.  Local coverage scanned: UD-Q4_K_M has IQ4_NL 7 /
Q3_K 7 / IQ3_S 4; UD-Q4_K_XL 6/3/1; pure IQ4_NL model 257 IQ4_NL + 8 Q4_0; Swift GSQ-RCO-IQ3_S 144 IQ3_S (plus
39 Q4_K); Q5_0 appears on NemoChonk Nano-95B (MoE), no pure 27B Q5_0.  IQ4_NL/IQ3_S/Q4_0/Q5_0 are all at or near
this FP16-WMMA family max (~95/90) or served by existing exact default-on RDNA4 paths -> refuted; Q3_K is the
only type with headroom but has only partial coverage (7/3 tensors UD-M/XL, no pure local Q3_K model) and is not
carried.  No loader added; header comment records why; scope stays Q4_K/Q5_K/Q6_K.

**Verification (session 7, `8f34cd553` build, sequential).**  Prefill family-switch KLD UD-Q4_K_M **PASS**
0.000288/99.218 % (control 0.000433/99.088 %, base PPL 6.2275); Qwen3.8 Q6_K **PASS** 0.000127/99.479 % (control
0.000473/99.511 %, base PPL 6.2235); decode ub4 UD-Q4_K_M **PASS** 0.000000/100.000 % (control 0.000409/98.627 %).
Width probe PASS worst maxdiff 0 on UD-Q4_K_M, Q6_K and Swift Q4_K_S.  Weighted `MUL_MAT` fixture both eval shapes
(m=256,n=48,k=512 and m=512,n=64,k=256) 3/3 with census firing Q4KW for Q4_K/Q5_K/Q6_K.  Greedy text full 4.8k
prompt temp 0 seed 42 ub1024 f16 KV (temp-0 DFlash2 spec == plain per arm): UD-Q4_K_M stock 601
`e1b97a9dc517` vs Q4KW 604 `ad02f05dd32c` (near-tie flip; guard keeps the 178-token tail on stock); Q6_K stock 536
`efad2aa9a83e` vs Q4KW 537 `e058db857221` (one-char near-tie flip); Swift Q4_K_S stock == Q4KW 536
`af6e47095399`.  `llama-bench` `r=2`: UD-Q4_K_M pp512 1552.40 -> 1674.93 (+7.9 %), pp2048 1481.71 -> 1612.67
(+8.8 %), pp8192 1491.98 -> 1611.45 (+8.0 %), tg128 34.20 -> 34.21 parity; Qwen3.8 Q6_K pp512 1214.89 -> 1287.54
(+6.0 %), pp2048 1213.38 -> 1280.60 (+5.5 %), pp8192 1178.72 -> 1244.98 (+5.6 %), tg128 26.10 -> 26.10 parity;
Swift Q4_K_S pp512 1461.59 -> 1706.30 (+16.7 %), pp2048 1464.68 -> 1701.18 (+16.1 %), pp8192 1415.79 -> 1642.27
(+16.0 %), tg128 34.47 -> 34.52 parity.  GPU fault journal clean on every run.

**Campaign docs updated:** `wip/q4kw-rdna4-general/README.md` (session 7 changes, op-level/model-level tables,
screening table, gates, open items: item 2 closed, narrow guard recorded), `wip/CAMPAIGNS.md`.  No delivery patch,
`release.json`, `TODO.md` or `patches/` change; no TODO created/changed.  Open unchanged: Path B prefill gap under
`TODO` #511; gfx11 rebase (follower; mirror the narrow guard if its tile config differs); multi-device arms
delegated; routed MoE; promotion/credit/licensing.

## 261229.032 (r693, wip) -- `q4kw-rdna4-general` session 6 follow-up: Q8_0/IQ4_XS loaders DROPPED (maintainer decision) after measurement; clean Q4_K/Q5_K/Q6_K snapshot; still WIP (no delivery change)

**Campaign only — no delivery `patches/` change, no block, no TODO change, no promotion.**  Follow-up to
`261229.031` on the maintainer's instruction: the Q8_0 and IQ4_XS loaders added earlier in session 6 are removed
from the WIP header, with a comment in `ggml/src/ggml-cuda/q4kw-rdna4.cuh` recording the measurement that
motivated the drop (stock RDNA4 Q8_0 exact MMB i8 and IQ4_XS MMQ both ~98 TFLOPS at the 27B FFN prefill shape
`m=17408,n=512,k=5120` vs Q4KW 83.8/81.2 TFLOPS, losing 15-21 %; Qwen3.8 Q8_0 pp512 1804 -> 1491 (-17 %);
enabling them on UD-M/UD-XL cuts the default arm's +8-11 % prefill gain to +0.7-5.6 %; Q8_0 stock is also exact).
The header now carries Q4_K/Q5_K/Q6_K only (`qkw_traits<2>` for Q6_K, bit-identical), the census
`GGML_CUDA_Q4KW_CENSUS=1`, and no `GGML_CUDA_Q4KW_EXTRA_TYPES` switch.  The weighted `tests/test-backend-ops/gemm.cpp`
fixture is trimmed to Q4_K/Q5_K/Q6_K; the cleaned build passes the fixture 3/3 with census confirming Q4KW fires
for all three types.  Earlier session-6 record entries `261229.031` and its extra-types snapshot
`patches/2026-12-29-q4kw-r693-q5q6-q8iq4xs-prefill.patch` are kept as the historical/refuted record.

New current snapshot: `patches/2026-12-29-q4kw-r693-q5q6-prefill-clean.patch` (sha256 `83b9dd43...`, against r693
`2596623e1`; `git diff` tree-match verified in a clean worktree); `~/llama.cpp` branch `wip-q4kw-rdna4` @
`5722391e7`.  Campaign README and `wip/CAMPAIGNS.md` updated to the clean snapshot and the dropped-loaders state;
the default-arm KLD/bench numbers from `261229.031` remain the gates of record.  No TODO item added/changed.

## 261229.031 (r693, wip) -- `q4kw-rdna4-general` session 6: Path B Q8_0/IQ4_XS breadth implemented + validated but opt-in (15-21 % slower than stock RDNA4 paths); op-matrix fixture, q8_0/bf16 KV and server smoke closed; still WIP (no delivery change)

**Campaign only — no delivery `patches/` change, no block, no TODO change, no promotion.**  Work is in
[`wip/q4kw-rdna4-general/`](wip/q4kw-rdna4-general/README.md); new snapshot
`patches/2026-12-29-q4kw-r693-q5q6-q8iq4xs-prefill.patch` (sha256 `a996a34e...`, applies cleanly to `~/llama.cpp`
`rdna-boosts` @ r693 `2596623e1`; full `git diff 2596623e1 HEAD` tree match verified in a clean worktree;
supersedes session 5's `...q5q6-prefill.patch`, kept).  `~/llama.cpp` branch `wip-q4kw-rdna4` @ `3a375e864` + `build-rocm`.

**Implemented.**  Extended Path B layout-preserving prefill to **Q8_0** (`block_q8_0` int8 `qs[32]` + `d`, 8 blocks
per 256-value unit) and **IQ4_XS** (`block_iq4_xs` nibbles via the `kvalues_iq4nl` in-register `v_perm_b32`
biased-F16 codebook, per-32 scale `d*(ls-32)`), by generalizing the Q6_K cooperative kernels into a K-family
template (`qkw_traits<2/3/4>`, `k_qkw_prefill_f16_coop`/`_coop_swiglu`/`_coop_multi`).  Same-type fused multi/GLU
guards inherited from the existing machinery (heterogeneous pairs fall back to individual prefill matmuls); Q6_K
arithmetic unchanged (Q6_K KLD bit-identical).  Added `GGML_CUDA_Q4KW_EXTRA_TYPES=1` (opt-in, default OFF) gating
Q8_0/IQ4_XS eligibility, plus opt-in `GGML_CUDA_Q4KW_CENSUS=1` (one INFO line per op/type at first launch).  WIP
test change in `~/llama.cpp` (`tests/test-backend-ops/gemm.cpp`): weighted `weights=true` multiple-of-16 `MUL_MAT`
eval/perf fixtures for Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS.

**Finding — extra types default OFF.**  On gfx1201 at the 27B FFN prefill shape (`m=17408,n=512,k=5120`, single
MUL_MAT, `MULTI=0`, stock -> Q4KW TFLOPS) Q4_K 83.3->95.7 (+14.9 %), Q5_K 80.5->92.3 (+14.6 %), Q6_K 64.6->67.1
(+3.8 %), but **Q8_0 98.4->83.8 (-14.8 %)** and **IQ4_XS 97.8->81.2 (-17.0 %)** (the down shape `5120x17408` is
worse: -21.0/-20.7 %).  Stock RDNA4 already has an exact default-on MMB i8 Q8_0 dense path and a fast IQ4_XS MMQ
path (~98 TFLOPS); the FP16-WMMA family tops out ~80-96.  Model-level `llama-bench` (`r=2`): UD-Q4_K_M stock/default/
extra pp512 1548.0/**1671.3 (+8.0 %)**/1558.6 (+0.7 %), pp2048 1476.0/**1606.8 (+8.9 %)**/1509.8, pp8192
1492.1/**1607.5 (+7.7 %)**/1503.5; UD-Q4_K_XL pp512 1499.1/**1640.4 (+9.4 %)**/1563.9 (+4.3 %), pp2048
1432.5/**1588.6 (+10.9 %)**/1513.1, pp8192 1445.3/**1576.6 (+9.1 %)**/1505.6; Qwen3.8 Q8_0 pp512
1804.5/1804.5(stock path)/**1491.1 (-17.4 %)**; pp2048/8192 extra -17.4/-16.6 %; `tg128` d0 parity everywhere.
Quick prompt prompt-eval (DFlash2, 5298 tok): UD-M 1367.3/**1472.5 (+7.7 %)**/1389.0; UD-XL
1327.9/**1445.0 (+8.8 %)**/1393.7; Q8_0 1587.3/1593.5(stock)/1345.3 (-15.2 %).  So the default arm keeps the
Q4_K/Q5_K/Q6_K gain and the new types stay available behind the opt-in for validation/other arches only.

**Gates (session 6).**  Prefill family-switch KLD on UD-M: default 0.000288/99.218 % (unchanged/bit-identical;
control 0.000433/99.088 %), extra 0.000284/99.022 %; UD-XL (new base PPL 6.1922, control 0.000482/98.827 %):
default 0.000292/99.055 %, extra 0.000330/99.185 %; Qwen3.8 Q8_0 (new base PPL 6.2161, control 0.000394/98.990 %):
default 0.000000/100 % (stock path), extra 0.000361/99.218 %; Glimmer UD 0.000044/99.609 %, Swift Q4_K_S
0.000114/99.479 %, Qwen3.8 Q6_K 0.000127/99.479 % re-verified unchanged.  Decode-width ub4 KLD 0.000000/100.000 %
on UD-M extra, UD-XL default/extra and Q8_0 extra (controls 0.000409/98.627, 0.000392/98.824, 0.000343/99.020).
`q8_0` KV UD-M prefill KLD default 0.000329/99.153 %, extra 0.000322/99.153 % (control 0.000451/98.794 %); `bf16` KV
default 0.000313/98.860 %, extra 0.000300/99.153 % (control 0.000435/98.762 %).  Width probe PASS worst maxdiff 0
on UD-M extra, UD-XL extra, Q8_0 extra, Q6_K default.  `test-backend-ops MUL_MAT` **830/830** for
`type_a=(q4_K|q5_K|q6_K|q8_0|iq4_xs)` with Q4KW+EXTRA; the new weighted `weights=true` fixture reaches Q4KW for all
five types (census lines) and passes 5/5 with Q4KW off and on — closes the prior op-matrix caveat.  4-slot
`llama-server -np 4` UD-Q4_K_M concurrent smoke: 4/4 responses identical (118 chars) across slots and default/extra
arms, no faults.  Plain + temp-0 DFlash2 spec greedy (full 4.8k prompt, `-n 128`, temp 0 seed 42; spec==plain per
arm): UD-M stock==extra `601 chars sha=e1b97a9dc517`, default `565 chars sha=c38818d6110c`; UD-XL stock
`602 sha=93c1c4708e98`, default `534 sha=412b732545a5`, extra `534 sha=7b54a1ae72b3`; Q8_0 stock==default
`535 sha=2eb597253646`, extra `536 sha=efad2aa9a83e` — near-tie flips recorded honestly; KLD better than control.
GPU fault journal clean on every run.

**Still open / delegated.**  Multi-device (`-sm tensor`/`-sm layer` 2+ devices) prefill KLD/text/server cannot be
run on this 1-GPU box and are delegated to the gfx11/multi-device follower (with gfx1100/gfx1151 execution; kernels
stay `GGML_CUDA_CC_IS_RDNA4`-gated).  Remaining quant types IQ4_NL/Q3_K/IQ3_S/Q4_0/Q5_0 unstarted (IQ4_NL already
has an exact default-on RDNA4 MMB i8 path — measure first); Path B prefill gap stays deferred to `TODO` #511;
gfx11 rebase (follower) onto this header; promotion/credit/licensing and maintainer numeric-family/block decision
owed before anything moves into `patches/`.

## 261229.030 (r693, wip) -- `TODO` #511 filed for the deferred Q4KW Path B prefill gap; campaign next focus set to Q8_0/IQ4_XS then op-matrix/validation cleanup

**Docs/tracker only — no delivery patch or `release.json` change.**  At the maintainer's request (2026-12-29),
filed **`TODO` #511** (next free bumped to `#512`) for the optional Path B prefill optimization: the ~3-4 % gap is
only relative to the retired repacked Path A (Glimmer INT4-Q4_K pp512 1462.12 stock -> 1772.61 Path B (+21.2 %) vs
1827.90 Path A (+25.4 %)), not to stock.  Path B stays the selected design (stock decode parity + no in-place size
constraint + Q4_K/Q5_K/Q6_K breadth); the gap is deferred and not a campaign/promotion blocker.  Campaign README
and `wip/CAMPAIGNS.md` updated: next focus is Q8_0 then IQ4_XS (remaining IQ4_NL/Q3_K/IQ3_S/Q4_0/Q5_0), then the
multiple-of-16 weighted op-matrix fixture and `q8_0`/`bf16` KV, server/multi-slot and multi-device validation
cleanup.  Records: `TODO.md` #511, `wip/q4kw-rdna4-general/README.md`, `wip/CAMPAIGNS.md`.

## 261229.029 (r693, wip) -- `q4kw-rdna4-general` session 5 continuation: Q4KW Path B Q5_K/Q6_K quant breadth; source snapshot updated; still opt-in WIP (no delivery change)

**Campaign only — no delivery `patches/` change, no block, no TODO handle, no promotion.**  Work is in
[`wip/q4kw-rdna4-general/`](wip/q4kw-rdna4-general/README.md); new snapshot
`patches/2026-12-29-q4kw-r693-q5q6-prefill.patch` (sha256 `94ca76c4...`, applies to `~/llama.cpp` `rdna-boosts`
@ r693 `2596623e1`; supersedes the Path B Q4_K-only snapshot, kept).  `~/llama.cpp` branch `wip-q4kw-rdna4` @
`cd13f4b3b` + `build-rocm` carry the working tree.

**Implemented.**  Extended Path B layout-preserving prefill from Q4_K to **Q5_K and Q6_K** (Item 2):
`q4kw_block_t<0/1/2>` type-templated Q4_K/Q5_K prefill/SwiGLU/multi kernels (Q5_K adds the `qh[32]` 5th bit to
the existing nibble dequant; `q6kw_load_frag` + dedicated cooperative Q6_K prefill/SwiGLU/multi kernels read
`ql/qh/scales/d` per 16-value sub-block); eligibility and host dispatch accept all three types; fused multi/GLU
require same weight type (heterogeneous pairs fall back to individual Q4KW prefill matmuls).  Decode/verify
`T <= 32` remains untouched stock; no repack, no persistent VRAM/load cost.  GPU journal clean.

**Measured (gfx1201, 1x R9700, f16 KV, sequential).**  Qwen3.8 Q6_K pp512 1215.42 -> **1332.82 (+9.7 %)**,
pp2048 1217.25 -> 1284.13 (+5.5 %); Swift Q5_K_M pp512 1406.03 -> **1635.11 (+16.3 %)**; Qwen3.8 UD-Q4_K_M
pp512 1570.73 -> **1717.75 (+9.4 %)**, pp2048 +7.6 %, pp8192 +8.7 %; Qwen3.8 UD-Q4_K_XL pp512 1506.26 ->
**1688.94 (+12.1 %)**, pp2048 +9.3 %, pp8192 +11.0 %; Swift Q4_K_S pp512 1488.41 -> **1761.86 (+18.4 %)**, pp2048
1478.05 -> 1724.13 (+16.6 %), tg128 parity; UD-Q4_K_M quick prompt prompt-eval 1369.58 -> **1479.02 t/s (+8.0 %)**
(from +3.6 % with Q4_K only).  Glimmer INT4-Q4_K Path B numbers unchanged (pp512 +21.2 %, tg parity).

**Gates.**  Prefill family-switch KLD PASS: Glimmer UD 0.000044/99.609 % (control 0.000340/99.251 %), Swift
0.000114/99.479 % (control 0.000388/98.827 %), Qwen3.8 Q6_K 0.000127/99.479 % (control 0.000473/99.511 %), Qwen3.8
UD-Q4_K_M 0.000288/99.218 % (control 0.000433/99.088 %); decode-width ub4 KLD **0.000000 / 100.000 %** on
Glimmer/Swift/UD-M (stock decode); width probe PASS worst maxdiff 0 (Glimmer INT4, Swift, Qwen3.8 Q6_K, UD-M);
`test-backend-ops MUL_MAT` q4_K 229/229, q5_K 160/160, q6_K 133/133 (recorded caveat: weighted q4_K op matrix
cases are not 16-row multiples so they do not reach Q4KW — KLD/text/width are the oracle; a multiple-of-16 weighted
case is owed before promotion).  Plain greedy on the 4096-token context identical stock vs Q4KW on Glimmer INT4
(`dfd9a851fc53`), Swift and UD-M (`db556809f0e6`); full 4867-token prompt plain greedy identical on Swift
(`48f4f25c975b`) but **near-tie flips on Qwen3.8 UD-Q4_K_M (`d765fa744575` -> `773b30717b91`) and Qwen3.8 Q6_K
(`d03d0bc727a8` -> `6c847ce06d5e`)** once Q5_K/Q6_K join the lossy prefill family switch (KLD still better than
same-kernel control); temp-0 DFlash2 spec text matches its plain full-prompt arm in both cases.

**Cross-session note.**  The follower `rdna4-to-rdna3` session (origin @ `562ab0ec3`) independently selected the
same prefill-only original-layout design on gfx1100/gfx1151 (+14.7..16.5 % prefill, `tg128` parity, prefill KLD
0.000396/99.022 % and 0.000391/98.794 %, decode ub1 exact) and will rebase onto this r693 Path B header; its
r692-based patch leaves the RDNA4 repacked arm unchanged.  Its recorded op-matrix caveat matches the one above.

**Open.**  Path B prefill gap ~3-4 % vs Path A; remaining quant types (Q8_0/IQ4_XS/Q3_K/IQ4_NL/Q4_0); gfx11
rebase (follower); routed MoE; multi-device/cross-arch; multiple-of-16 weighted op-matrix fixture;
promotion/credit/licensing + maintainer decision.  Q4KW stays opt-in default OFF.

## 261229.028 (r693, wip) -- `q4kw-rdna4-general` session 5: Path A-vs-B evaluated; **layout-preserving prefill (Path B) selected**, stock decode parity; new snapshot on r693; still opt-in WIP (no delivery change)

**Campaign only — no delivery `patches/` change, no block, no TODO handle, no promotion.**  Work is in
[`wip/q4kw-rdna4-general/`](wip/q4kw-rdna4-general/README.md); new snapshot
`patches/2026-12-29-q4kw-r693-layout-preserving.patch` (sha256 `776621c4...`, applies to `~/llama.cpp` `rdna-boosts`
@ r693 `2596623e1`; supersedes session 4's `2026-12-29-q4kw-r693-breadth-decode.patch`, kept).  `~/llama.cpp` branch
`wip-q4kw-rdna4` @ `0fb7a1c75` + `build-rocm` carry the working tree.

**Path A (repacked layout, evaluated, not selected).**  Session-4 baseline Glimmer INT4-Q4_K: pp512 1457.28 ->
1827.90 (+25.4 %), tg128 37.28 -> 36.23 (-2.8 %).  Added T=1 specialized decode kernels (decode/glu/multi only
output token 0's `v=0` dot; token-0 arithmetic unchanged) and a T=1 32-thread quantizer (one warp per 256-value
block, token-0 slots, bit-identical per-32 scales/quants); NWARPS scan 4=36.80, 8=36.96, 16=37.00, 32=36.95
(Glimmer tg128).  Best A = NWARPS 16 + T=1 quantizer: tg128 **37.05 t/s (-0.6 % vs stock 37.28)**; greedy hash
`dfd9a851fc53` unchanged.  Remaining ~0.18 ms/token is the standalone quant launch chain (4/layer, ~0.3 ms/token);
closing it needs quant fused into norm/GLU producers.  Path A was not selected because it keeps the in-place
`sizeof(q4kw_tile) == 16*sizeof(block_q4_K)` constraint and a nonzero decode numeric family.

**Path B (selected).**  Prefill kernels now take `const block_q4_K *`, read the original row-major weight layout
directly and dequantise into WMMA fragments on the fly (`hdr` from the block's first 16 bytes; `q4kw_load_qs`
reproduces the repack's exact nibble/byte arrangement, so prefill arithmetic is bit-identical to session 4's
prefill).  Dispatch is `T > 32` only — decode/verify `T <= 32` is untouched stock MMVQ/MMQ/few-row/test dispatch.
Removed the repack kernel/mutex/sets, `q4kw_tile`/`q8_g256_tile`, INT32 decode kernels, 4 MiB activation cache
fields/hooks, and the `ggml-cuda.cu` free/prepare/invalidate hooks; fusion guards in try-fuse/mmq/norm/mm are
width-aware.  No weight repack, no persistent extra VRAM, stock load cost; prefill f16_tile pool scratch only
(~21 MiB ub512 / ~82 MiB ub2048 on Glimmer).

**Measured Path B (gfx1201, 1x R9700, f16 KV, sequential).**  Glimmer INT4-Q4_K: pp512 1462.12 -> **1772.61 t/s
(+21.2 %)**, pp2048 1397.63 -> **1708.58 (+22.2 %)**, pp8192 1388.61 -> **1672.62 (+20.4 %)**, tg128 d0 37.26 ->
37.23, d4096 36.64 -> 36.63, d16384 36.17 -> 36.18, d65536 34.65 -> 34.64 (parity).  Glimmer UD-Q4_K_XL pp512
1371.13 -> **1659.21 (+21.0 %)**; Swift Q4_K_S pp512 1476.28 -> **1719.98 (+16.5 %)**, pp2048 +16.0 %, pp8192
+16.0 %, tg128 34.55 -> 34.52; Qwen3.8 UD-Q4_K_M pp512 1558.66 -> **1626.06 (+4.3 %)**; Qwen4 35B-A3B flat
(4369 -> 4344 pp512, 107.9 -> 107.6 tg128, noise).  4.8k quick prompt prompt-eval: Glimmer INT4 1396.07 ->
1626.37 t/s (+16.5 %), Qwen3.8 UD 1371.07 -> 1420.87 t/s (+3.6 %) (generation eval is not apples-to-apples because
the prefill family switch changes draft proposals/acceptance).  Path B retains ~85 % of Path A's prefill gain with
exact stock decode.

**Gates (final snapshot).**  Prefill family-switch KLD PASS: Glimmer UD 0.000044/99.609 % (control 0.000340/99.251 %),
Swift 0.000120/99.185 % (control 0.000388/98.827 %); **decode-width ub4 KLD PASS 0.000000 / 100.000 %** on both
(stock decode; controls 0.000396/99.216 % and 0.000439/98.627 %); width probe PASS worst maxdiff 0 (flat + boundary,
Glimmer INT4 + Swift); plain greedy hash identical (Glimmer `dfd9a851fc53`, Swift `db556809f0e6`), temp-0 DFlash2
spec text identical (Glimmer `15e83e079e74`, Qwen3.8 UD `d765fa744575`); `test-backend-ops MUL_MAT type_a=q4_K`
229/229; GPU journal clean.

**Open.**  Path B prefill gap ~3-4 % vs Path A (coalescing/staging of original-layout row reads is a possible
follow-up); Q5_K/Q6_K/Q8_0/IQ4_NL breadth (now free of the in-place size constraint); gfx11 port;
multi-device/cross-arch validation; promotion/credit/licensing and maintainer decision.  Recommendation for Item 2:
continue on Path B's layout-preserving pattern.

## 261229.027 (r693, wip) -- `q4kw-rdna4-general` session 4: multi-projection fusion wired, per-32 decode scales, cache persistence, norm fusion, breadth gates; snapshot on r693; still opt-in WIP (no delivery change)

**Campaign only — no delivery `patches/` change, no block, no TODO handle.**  Work is in
[`wip/q4kw-rdna4-general/`](wip/q4kw-rdna4-general/README.md); new snapshot
`patches/2026-12-29-q4kw-r693-breadth-decode.patch` (sha256 `eb23ecfd...`, applies to `~/llama.cpp` `rdna-boosts`
@ r693 `2596623e1`).  `~/llama.cpp` branch `wip-q4kw-rdna4` + `build-rocm` carry the working tree.

**Implemented.**  (1) Wired `ggml_cuda_q4kw_multi_try_fuse` to the already-present `k_q4kw_decode_multi` /
`k_q4kw_prefill_f16_coop_multi` kernels (Q/K/V fused; `GGML_CUDA_Q4KW_MULTI=0` kill).  (2) Persistent
per-graph activation cache via overlap invalidation (`mmq_few_y_invalidate_if_overlaps`); quant launches
2358 -> 1890 over 9 decode tokens.  (3) Q8_G256 decode activation scales per-32 (`d[8][16]`), decode_glu
two-pass + combined dot order (208 VGPR, 0 scratch); decode-width KLD moved from 0.001678/97.451 % FAIL to
0.000355-0.000403 / 99.0-99.6 % PASS.  Per-64 alternative measured but rejected (Swift 0.000664/98.431 %
vs 0.000439/98.627 % control).  (4) `rms_norm_post_pre` now fuses for a repacked Q4KW consumer with
`y == nullptr` (skips Q8_1).  (5) Guards added in `ggml_cuda_should_fuse_mul_mat_vec_q` and the MMVQ group
candidate; repack serialized with a mutex, `prepare_graph` checks repacked/blocked before shape checks,
`GGML_CUDA_Q4KW_LOG=1` census.

**Measured (gfx1201, 1x R9700, f16 KV, sequential).**  Glimmer INT4-Q4_K (official): pp512 1442.0 ->
**1802.3 t/s (+25.0 %)**, tg128 37.21 -> 36.18 (-2.8 %), DFlash2 quick 1329.5 -> **1254.9 ms** (95.5 -> 101.2
t/s); Glimmer UD-Q4_K_XL pp512 1364.6 -> **1691.1 (+23.9 %)**, tg128 36.67 -> 35.49 (-3.2 %); Qwen3.8 27B
Swift Q4_K_S pp512 1474.7 -> **1772.8 (+20.2 %)**, tg128 34.53 -> 33.51 (-3.0 %); Qwen3.8 UD-Q4_K_M pp512
1545.7 -> 1620.7 (+4.9 %), tg128 34.22 -> 33.85 (-1.1 %), DFlash2 quick 2260.5 -> **2058.6 ms** (56.2 -> 61.7
t/s); Qwen3.8 UD-Q4_K_XL pp512 1493.8 -> 1539.9 (+3.1 %), tg128 32.25 -> 32.02 (-0.7 %); Qwen4 35B-A3B
Q4_K_M/X_L flat (all 48 Q4_K tensors are routed `ffn_*_exps` blocked by the MUL_MAT_ID guard).  Repack ~86 ms
once (751 launches 61.9 ms + 751 copies 24.2 ms), steady 4 MiB cache + pool scratch.

**Gates.**  Prefill KLD family-switch PASS: Glimmer 0.000044/99.609 % (control 0.000340/99.251 %), Swift
0.000120/99.185 % (control 0.000388/98.827 %); **decode-width ub4 KLD PASS**: Glimmer 0.000355/99.608 %
(control 0.000396/99.216 %), Swift 0.000403/99.020 % (control 0.000439/98.627 %); width probe PASS
(flat + boundary, both models, multi on/off identical); greedy text identical plain and DFlash2 spec (temp 0)
on Glimmer INT4/UD, Swift, Qwen3.8 Q4_K_M; `test-backend-ops MUL_MAT type_a=q4_K` 229/229; GPU journal clean.

**Open.**  Decode T=1 still -2.5..-3 % plain tg128 (quant kernel ~1.1 % + per-32 scale math/mat throughput);
Q5_K/Q6_K/Q8_0/IQ4_NL breadth; gfx11 port; multi-device/cross-arch arms (one GPU here); MIT attribution /
CONTRIBUTORS / ENVIRONMENT-DIAGNOSTIC rows and the maintainer's numeric-family/block decision before promotion.

## 261229.026 (r694) -- release actions: `v20-96585a55b-r694` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed; container publish/verify owed (radiance worker build not waited on); cross-arch builds deferred (fingon/halo unavailable)

**Release state.**  Promotion commit `5ea6d1b12f87f95759e762d1e2f97ea5cc3859a3` on `main` (PR #687 merge commit
`848f1302` before it) tagged annotated **`v20-96585a55b-r694`** (tag object
`71007b44bd888b4d8e12d1073c18f56db52e5756`) and pushed to origin `main` + tag (`git ls-remote origin
refs/heads/main refs/tags/v20-96585a55b-r694` -> `5ea6d1b1` / `71007b44`); this post-release record commit follows
it on `main`.  `release.json` = `v20-96585a55b-r694` (base `96585a55b`, base_tree
`df62369cce6e7bd3ca402a48988487746f25455c`, tree `00593a14e7c250b55e5d43f3732f18f10d619186`, derived tip
`c1bc3f069`, 20 official + `0300` = 21 default blocks, 0 optional).  PR #687 was merged into `main` (`848f1302`)
for the formal merged-PR acknowledgement; submission archived at `archive/work/pr-687-prompt-order-r692/` (no
stub).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `00593a14e7c250b55e5d43f3732f18f10d619186` == `release.json.tree`; applied tip `c1bc3f069` ==
`release.json.tip`; whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; coherence 4B Q8_0
`111 chars sha=7e6229b260f6`; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; force-with-lease push to
`git@github.com:stew675/llama.cpp.git` `rdna-boosts` (`2596623e1 -> c1bc3f069`, personal fork only), confirmed by
`gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq .commit.sha` and `git ls-remote`
(`c1bc3f0696402217931b88373ec12c4488c678fc`).  `~/llama.cpp` left on branch `rdna-boosts` at `c1bc3f069` (tree
`00593a14`), `build-rocm` built at that tree.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r694` (moving tags
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` still resolve to the r693 digest
`sha256:865b2a6148bb`; missing the two immutable r694 tags and the module-coverage check).  The off-host worker
watcher on `radiance` last polled at 18:00 (up to date on r693, which pushed at 17:44) and will pick up the new
tag at its next poll (every 10 min); the r693 build took ~2 h, so this was not waited on here.  Re-run
`scripts/build-containers.sh --verify-only` once the worker reports `v20-96585a55b-r694 pushed`.  No container
build ran on the primary box.

**Residuals.**  Cross-arch whole-set builds/coherence on gfx1100 (`fingon`) and gfx1151 (`halo`) were not run
(hosts unavailable this session); the r694 change is host-side server C++ only (`tools/server/server-context.cpp`,
no architecture-specific code).  `gate-prefill-fairness.sh` on the 27B/35B MTP-n3 shapes reported its
time-separated lone-prefill check as a flake (stock r693 control PASS, direct alternating lone control equal
~1290 t/s; recorded as `REPORTED` in the gate-evidence ledger and in `WORKLOG.md` 261229.025).

## 261229.025 (r694) -- PR #687 integrated (server prompt admission): short prompts first when several prompts wait on a recurrent / hybrid model; release `v20-96585a55b-r694` prepared

**Assessment (contributor PR #687, `@briansp2020`, base r692; applied on r693).**  One patch (+55 lines,
`tools/server/server-context.cpp`): `share_prompt_ubatches()` runs inside `share_prompt_budget()` when a
recurrent / hybrid model has more prompts waiting than the step has whole ubatches (`budget / n_ubatch`; two
prompts at `-b == -ub`).  It gives the whole ubatches to the prompts with the fewest tokens left (SRPT), and
promotes any prompt that got nothing for **4** steps in a row so a long prompt under a short-prompt stream still
progresses; non-recurrent models, room-for-every-prompt, less-than-one-whole-ubatch and paused
(`SLOT_STATE_PREEMPTED`) steps keep the max-min fair share.  `LLAMA_SERVER_PREFILL_SHORT_FIRST=0` restores the
old policy.  Host-side scheduling only: no kernel, arithmetic expression or layout change.  **The first upload
had a 16-step limit in the patch body/commit message while its README and logs measured 4** (60K under stream
50.5 s at 4 vs 146 s at 16); the author pushed follow-up commit `4becefb8` correcting the attached patch to 4 and
updating the tree hashes.  The corrected patch applies to r693 and produces the recorded tree
`dafba2b961cec8310e3bda389ce7cb266bf74554` exactly.

**Claims reproduce on gfx1201.**  The PR's NemoChonk table was not re-run here; the mechanism and text purity
reproduce on Qwen3.5-4B Q8_0 (hybrid/recurrent, 1 GPU, `-np 2 -c 65536 -b 2048 -ub 2048 -kvu -ctk/ctv q8_0`): a
600-token prompt on slot 1 arriving 250 ms into a 16K cold prompt on slot 0 reads short TTFT **1.725 s -> 0.529 s
(3.26x)**, the kill switch reproduces stock (`1.732 s`, same text), the short greedy text is byte-identical solo
vs overlapped and across arms (`2f3f7e44660a`), the long first tokens agree (`e5a82702ea26`), and under a
continuous 1.5K-prompt stream the 16K prompt still finishes at 3.12 s vs 1.94 s solo (1.61x) with the same text
(`e5a82702ea26`).  `scripts/gate-prefill-short-first.sh --self-test` rejects the pre-r694 policy.

**Findings / adaptations:** (1) kept the measured 4-step limit (author's corrected patch); (2) reset
`prefill_skipped` for inactive slots so a new request cannot inherit a cancelled request's wait promotion, and
named `k_wait_limit = 4`; (3) appended `short_first = on|off` to the startup `prefill admission:` census (the
existing fairness/duty regexes still match); (4) added gate **94** `scripts/gate-prefill-short-first.sh`
(+ `--self-test`) because the existing fairness/duty/progress gates cannot reach this branch (`-ub 512` with
`-b 2048`, or a decoding slot, trips the guard); (5) recorded the scheduling/text rule as `GREEDY-PURITY.md` §146
and `INVARIANTS.md` r694; no numeric-defaults row (scheduling only, no prefill-logit change; canonical gate
0.000000 / 100.000 %); `LLAMA_SERVER_PREFILL_SHORT_FIRST` catalogued in `DIAGNOSTIC.md`/`ENVIRONMENT.md` §80.
**Pre-existing gate observation:** `gate-prefill-fairness.sh` on the 27B IQ3_S + draft-mtp n3 shape read a lone
prefill delta of -8.2 % once (baseline 1338 t/s vs candidate 1228 t/s); stock r693 on the same shape read
1232 -> 1227 t/s PASS and the candidate arm on the shipped build read 1227 t/s on both runs -- the single-prompt
path is inert in this change and the candidate code is identical there; recorded rather than editing the gate.

**Integration.**  PR #687 (updated head `4becefb8`) was merged into `main` (`848f130206acc7610b3a0e6af1bc0206438a65ce`) for the formal
merged-PR acknowledgement; the submission directory was carried whole to
`archive/work/pr-687-prompt-order-r692/` (no stub).  The change was folded as a preserving last-touch fold with
`scripts/fold-into-blocks.py` onto the r693 chain (`base` `96585a55b`, old tip `2596623e1`, new tree
`00593a14e7c250b55e5d43f3732f18f10d619186`): `tools/server/server-context.cpp` -> block `0019` by last-touch
ownership (the server prompt-admission feature layer is `0016`; same placement rule as r693's bimodal context
lines); every untouched rung preserved.  Submission archived whole at `archive/work/pr-687-prompt-order-r692/`
(no stub) with `RESOLUTION.md`.  Patches regenerated (`0019`..`0300` + net); `release.json` derived
`v20-96585a55b-r694` (base `96585a55b`, tree `00593a14e7c250b55e5d43f3732f18f10d619186`, tip `c1bc3f069`, 20
official + `0300` = 21 default blocks, 0 optional).

**Validation (tree `00593a14e7c250b55e5d43f3732f18f10d619186`, derived tip `c1bc3f069`).**
`scripts/gate-prefill-short-first.sh` **PASS** (short TTFT 1.73 -> 0.53 s = 3.26x, text `2f3f7e44660a` /
`e5a82702ea26`, stream non-starvation 3.12 vs 1.94 s, census `short_first = off/on`, GPU faults clean) and
`--self-test` **PASS**; `gate-prefill-fairness.sh` dense 4B **PASS** (1.724 -> 0.654 s 2.6x, share 15/15, lone
-2.1 %, text identical) and `--self-test` **PASS**; streamed host-expert (Flash-Next GSQ-IQ3_XXS 2-GPU
`-sm tensor -ncmoe 47`, `MOE_EXPERT_CACHE_MIB=8192`) **PASS** (15.66 -> 6.35 s 2.5x, share 15/15, lone +0.4 %,
text identical); pooled KV **PASS** (1.70 -> 0.41 s 4.1x, share 15/15, lone -0.1 %).  **MTP-n3 fairness arm
(27B IQ3_S/Q4_K_XL and 35B-A3B Q4_K_M):** the gate's time-separated lone-prefill check failed on the shipped
build (27B IQ3_S 1340 -> 1222 t/s three runs, Q4_K_XL 1283 -> 1180, 35B 4973 -> 4185) while the stock r693
control on the same 27B IQ3_S shape read PASS (1232 -> 1227 t/s, -0.4 %); a direct alternating lone-prefill
control on the shipped build read base/cand 1193/1293, 1291/1290, 1290/1287 t/s (steady ~1290 both, stream
1190/1291, 1290/1288).  The single-prompt path is inert in this change (`share_prompt_ubatches` returns false,
and the baseline FAIR=0 arm never calls it), so the gate delta is a run-to-run GPU/DPM drift on this box's
time-separated lone servers, NOT a code regression; recorded rather than editing the gate.  `gate-prefill-duty.sh`
dense 4B **PASS** (14 -> 126 tokens 9.0x, stretch 2.19x, lone -0.3 %, text identical), 27B IQ3_S + draft-mtp n3
**PASS** (51 -> 395 tokens 7.7x, stretch 1.72x, acceptance 0.90307 both arms, lone -0.1 %), 35B-A3B `-ncmoe 20`
**PASS** (14 -> 169 tokens 12.1x, stretch 1.96x, lone +0.9 %); `gate-prefill-progress.sh` **PASS** (5/5
contended steps progressed, prompt done 1.55 s vs decoder 8.42 s); `gate-kv-admit.sh` **PASS**;
`gate-park-idle-slots.sh` **PASS**; `gate-cache-ram.sh --quick` **PASS**; `gate-server-text-reuse.sh` **PASS
20/20**; `gate-ckpt-reuse.sh` **PASS**.  Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU and 3-GPU
tensor); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; MTP four-axis Protocol A
(Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none) `none == draft-mtp`
all axes (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`;
acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
(Qwen3.8-27B Q8_0, 3-GPU `-sm tensor`, q8_0 KV) rc 0.  Final checks: `scripts/validate-set.sh` **PASS** (strict
21/21 fresh-tarball apply, tree match `00593a14e7c250b55e5d43f3732f18f10d619186`, whitespace OK, closure 17
within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 67
handles / 267 rows / 0 debt, numeric register 89 rows); `check-credit.sh --strict` PASS; `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gpu-faults.sh
--since "2026-12-29 16:30:00"` clean (full-journal check flags the pre-existing 2026-12-29 10:39:48 fault from
r691's rejected 3-rank direct gather trial, recorded there); `gate-optional-build.sh` SKIP (0 optional); whole-set
`all` build rc 0 at the final tree (incremental rebuild of `libllama-server-impl.so` from the r693 build; the only
delivery tree change is `tools/server/server-context.cpp`).  Cross-arch builds on `fingon` (gfx1100) and `halo`
(gfx1151) were not run this session (hosts unavailable); the change is host-side server C++ with no
architecture-specific code.  Release commit/tag/push and the container worker publish await maintainer
confirmation.

**Records.**  `patches/README.md` 261229.025; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §80; `GREEDY-PURITY.md` §146;
`INVARIANTS.md` r694; `CONTRIBUTORS.md` PR #687; `MANIFESTS.md` block 0016/0019 rows; `scripts/README.md` gate 94;
`benchmarks/2026-12-29-pr687-prompt-order.md`; `archive/work/pr-687-prompt-order-r692/` with `RESOLUTION.md`;
`wip/CAMPAIGNS.md` archive entry.

## 261229.024 (r693) -- release actions: `v20-96585a55b-r693` tagged/pushed, personal fork `rdna-boosts` refreshed and pushed; container publish/verify still owed (radiance worker build not waited on); TODO #510 filed for multi-device `--bimodal`

**Release state.**  Promotion commit `9dad7cee0d48b1c3f3566c7ad85858cdaf2121cd` on `main` (fast-forwarded from
`origin/main` `091cbb378`) tagged annotated **`v20-96585a55b-r693`** (tag object
`b906090da7e489c2bedf442505933a9437ffbc4a`) and pushed to origin `main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r693` -> `9dad7cee0` / `b906090da`); this
post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r693` (base `96585a55b`,
base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`6d1dd00bac8e31e4749c21b87814b84873a41c24`, derived tip `2596623e1`, 20 official + `0300` = 21 default blocks,
0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`6d1dd00bac8e31e4749c21b87814b84873a41c24` == `release.json.tree`; applied tip `2596623e1` == `release.json.tip`;
force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`e0e7ee1df -> 2596623e1`, personal fork only).

**Containers (owed, not waited on).**  `scripts/build-containers.sh --verify-only` immediately after the tag
reported `3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r693` (missing
the two immutable release tags and the module-coverage check; the moving tags still resolved to the r692 digest
`sha256:468a6d2e4ac5`).  The off-host worker watcher (`scripts/container-watch.sh` on `radiance`) was still
building after ~10 min and the maintainer elected not to wait (the worker build was going to take over an hour);
re-run `scripts/build-containers.sh --verify-only` once the worker reports `v20-96585a55b-r693 pushed`.  No
container build ran on the primary box.

**TODO #510.**  The maintainer requested a `TODO.md` item for the deferred follow-up: enable `--bimodal on` for
multi-device `-sm layer` and `-sm tensor` splits.  Filed as `TODO` #510 (next free handle bumped to #511), with
the design/validation requirements and records; `ENVIRONMENT.md` §79, `patches/README.md` 261229.023 and
`archive/work/bimodal-slab/RESOLUTION.md` cross-reference it.  No delivery patch changed (docs only).

## 261229.023 (r693) -- `wip/bimodal-slab/` promoted as `--bimodal on|off` (complete-layer prefill arena, default off, single discrete GPU) in blocks `0012` + `0016` + `0019`; release `v20-96585a55b-r693` prepared

**Promoted (maintainer-approved campaign).**  The opt-in bimodal MoE prefill arena from `wip/bimodal-slab/`
(archived whole to [`archive/work/bimodal-slab/`](archive/work/bimodal-slab/RESOLUTION.md), no stub left;
`wip/CAMPAIGNS.md` updated): `--bimodal on|off` (`LLAMA_ARG_BIMODAL`, default off) for host-resident MoE models
on ONE discrete GPU.  Guard: MTP draft context silently disables; layer/tensor/meta splits, integrated/
non-discrete devices and CPU-only layouts WARN and disable.  On a multi-batch prefill (batch tokens > `n_ubatch`,
or a prompt chunk with zero output rows), after the wide graph/transport decision and before compute,
`moe_cache_bimodal_enter()` evicts every partial table, keeps existing complete identity layers, and packs as
many COMPLETE layers (all experts of gate/up/down, identity-resident) as fit above
`ggml_cuda_slab_seed_floor(dev) + 256 MiB` in ascending layer-byte order, forcing identity placement; an explicit
`MOE_EXPERT_CACHE_MIB` / `MOE_EXPERT_CACHE_MIB_TOTAL` budget still caps the packing via `g_size_request[dev]`.
At the prefill -> decode drop `moe_cache_rearm()` releases all complete-layer tables, stands non-pinned tables
down and rebuilds the heat-seeded arena; `moe_cache_forget_all()` clears the state on teardown.  While active,
`sched_bimodal_force_stage()` prefers staged prefill (bypassing first-graph/exposure/ratio/width and
`min_tokens`) only when staging is enabled/available, respecting `GGML_SCHED_STAGE=0`,
`GGML_SCHED_PIPELINE=0`, `GGML_SCHED_STAGE_SELECT=0`, no staging backend or no carved region; the transport unit
is sized from `llama_model::max_host_expert_layer_bytes()` with a 3-input tail reserve.  No block added,
renumbered or retired; temporary `0300` untouched.

**Placement / fold.**  Ported the saved r691 prototype diff cleanly onto the r692 base, cleaned WIP/PoC
comments and help text, regenerated `tools/{cli,completion,server}/README.md`, then folded with
`scripts/fold-into-blocks.py` onto the r692 official chain (`--base 96585a55b --old-tip 8833a303e`, with the
temporary `0300` diff reversed so no promoted line lands in `0300` and replayed unchanged on top):
`src/llama-model.h` -> `0012`; `moe-expert-cache.{cu,h}`, `ggml-cuda-slab.cu`, `ggml-cuda-vmm.h` -> `0016`; the
option/plumbing/scheduler/context/generated docs -> `0019`.  `scripts/make-patches.sh` +
`scripts/make-release.sh --release v20-96585a55b-r693`: base `96585a55b`, tree
`6d1dd00bac8e31e4749c21b87814b84873a41c24`, derived tip `2596623e1`, 20 official + `0300` = 21 default, 0
optional.  Docs updated: `ENVIRONMENT.md` §79, `DIAGNOSTIC.md` §79, `patches/README.md` 261229.023,
`MANIFESTS.md` block row, `INVARIANTS.md` r693, campaign `README.md` + `RESOLUTION.md`, `wip/CAMPAIGNS.md`;
`CONTRIBUTORS.md` unchanged (no external credit).

**Findings fixed in review.**  (1) The prototype's `moe_cache_bimodal_enter()` ignored an explicit cache budget:
with `MOE_EXPERT_CACHE_MIB=4096` it packed all 16 400 MiB of host experts; now capped by `g_size_request[dev]`
(verified: 10 complete layers = 3836 MiB, `resident 3776.0 MiB (budget 4096 MiB/device)`, identical PPL).  (2)
`moe_cache_forget_all()` now resets the bimodal state so an aborted/teardown path cannot leave a later context
seeing a stale active mode.

**Measured (gfx1201 / ROCm 10.2, Qwen4-35B-A3B GSQ-RCO-Q4_K_S, 1x R9700, 16 GiB GPU ballast,
`MOE_EXPERT_HEATMAP=load`, `LLAMA_MTP_INGEST_TAIL=8192`, 69 206-token prompt, `ctx=73728`, `-ncmoe 40 -lme
mirror`, `draft-mtp,ngram-mod n_max 4 p_min 0.05 vocab auto`, runme env).**  `--bimodal on` vs `off` prompt-eval:
`-ub 8192` final pair **4913.7 -> 5300.6 t/s (+7.9 %)**, earlier pre-fix pair 4945.4 -> 5276.8 (+6.7 %; one
baseline outlier 4421.5); 8 complete layers pinned (3008 MiB), 870 staged fills, 0 device gathers vs baseline
1059.  `-ub 4096` final pair 5092.0 -> 5105.3 (+0.3 %), earlier 5170.4 -> 5127.3 (within the box's period-2
spread; prior 5103 -> 5189/5338; 11 layers pinned; host traffic 191139 -> 206496 MiB).  `-ub 2048` final pair
4887.0 -> 4791.5 (earlier 4964.5 -> 4968.8; flat/no clear win; 14 layers).  `-ub 512` 2278.8 -> 1981.7
(**-13.0 %**, 13 layers) -- a documented trade: forced staged prefill at tiny ubatches loses the gather, so the
option is for wide ubatches (`>= 2048`, clear at 8192).  Same-seed greedy text on/off is byte-identical
(`56 chars sha=b48d6e055c80`); full-VRAM control (`-ncmoe 0`) reads 5561.2/5556.2 t/s on/off with the same text.
Bimodal prefill-logit point (Qwen4 GSQ, `-c 1024 --chunks 1 --ub 512` with batch 1024, `-ncmoe 40 -lme mirror`,
arena 4096 MiB, pins `MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0,MOE_EXPERT_CACHE_MIB=4096`) off vs on:
**-0.000001 mean KLD / 100.000 % same-top-p** (base PPL 3.6838).  Transport-disabled arms
(`GGML_SCHED_STAGE=0`, `GGML_SCHED_PIPELINE=0`, `GGML_SCHED_STAGE_SELECT=0`) all exit clean with the normal
gather decision and no forced-STAGE line (text `4986571caf93`).  No-mirror `-lme 1` baseline vs bimodal: both
clean, same greedy text (`48 chars sha=4986571caf93`; bimodal pinned 10 layers 3836 MiB, released 30 tables at the
drop, `arena 7564.9 MiB`); induced mid-prefill eviction observed on the `-ub 4096`/`-ub 2048`/no-mirror bimodal
arms (`evicted 132/138 MiB ... 1-2 table(s) stood down`) with all 120 tables rearmed at the drop.  Guard negative
arms (`--device ROCm0,ROCm0 -sm layer` / `-sm tensor` Meta, `--device none`) WARN and disable; single R9700
warning-free.

**Validation on the release tree (`6d1dd00bac8e31e4749c21b87814b84873a41c24`, build rc 0).**
`scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within
ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new option, hub churn code-only in
`common/common.h`, `ggml/include/ggml-backend.h`, `include/llama.h`, `src/llama-model.h`); `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; `check-credit.sh` 67 handles / 266 rows / 0 debt; `check-offline-tests.sh` PASS
(4 environment-exempt, 1 stale-cache refresh); `check-gpu-faults.sh` clean over the validation window; canonical
`gate-prefill-logits.sh` (27B Q8_0, ctx 512, ch 40) **0.000017 / 99.922 %**; `gate-host-pool.sh` **64/64** on
Flash-Next GSQ-RCO-IQ3_S (text `50 chars sha=8e7cb6422ad1`, pinlate KLD 0.000000 / 100.000 %; primary box has
one R9700, so `GPU2=0,0` ran the `tsplit` arms as single-device arms -- true 2-device tensor geometry and the
integrated-GPU guard branch were not exercised here); MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M,
1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, `ROCBLAS_USE_HIPBLASLT=0`, draft-mtp n3 vs none): `none == draft-mtp`
all four axes (R `8910 sha=2410a21f3f75`, P `5910 sha=4ee8cc6513e5`, C `12666 sha=cc067c8ccfd9`, K
`2167 sha=5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462; rates 121.7->229.3 / 118.7->214.5 /
121.1->254.0 / 121.8->278.8 t/s); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` (Qwen3.8-27B Q8_0, 1 GPU,
`-b 2048 -ub 512`, q8_0 KV) rc 0 (TG 19.27 / 73.77 / 132.14 t/s).  Release actions (commit/tag/push, fork refresh, container publish/verify) are pending maintainer confirmation of the block placement and findings (this entry records the prepared release).

## 261229.022 (r692) -- release actions: `v20-96585a55b-r692` tagged/pushed, fork `rdna-boosts` refreshed and pushed, container images published and verified; cross-arch release-tree validation on gfx1151

**Release state.**  Promotion commit `d0a5961428f74eb2d1bb92dde46c4da77fad3453` on `main` (fast-forwarded from
`aea0447f`) tagged annotated **`v20-96585a55b-r692`** (tag object
`9f4e0564193d900920581a88d3b6ae7363d4cb86`) and pushed to origin `main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r692` -> `d0a596142` / `9f4e05641`); this
post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r692` (base `96585a55b`,
base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip `e0e7ee1df`, 20 official + `0300` = 21 default blocks,
0 optional).  Chained on the published `v20-96585a55b-r691` seqpar release.

**Personal fork.**  `scripts/fork-refresh.sh --push --yes`: strict 21/21 apply at `96585a55b`; applied tree
`527906a1f3115d23c46d4bb12416fec5a020eabd` == `release.json.tree`; applied tip `e0e7ee1df` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`e1581863d -> e0e7ee1df`, personal fork only); `git ls-remote` + the GitHub API confirm the fork branch at
`e0e7ee1df6178b89066069cb32a9a8b7edf46a4a`.

**Cross-arch release-tree validation on gfx1151 (`halo`).**  Synced `halo`'s delivery repo to `main`
(`d0a596142`) and its `~/llama.cpp` to the release tip `e0e7ee1df` (tree `527906a1`, via git bundles — halo has
no github ssh access): whole-set `all` build rc 0, `check-shlib-symbols.sh` 16/16, coherence 4B Q8_0 `111 chars
sha=7e6229b260f6` (matches known-good gfx1151 hash), Flash-Next targeted routed-IQ prefill-logit compare against
the all-six-off base **-0.000000 / 100.000 %** PASS with clean journals.  (gfx1100 gates: 261229.021.)
`gate-evidence.sh` records on tree `527906a1...`: validate-set, whole-set-build, check-shlib-symbols, coherence,
gate-prefill-logits, check-gen-docs, test-backend-ops-mul-mat-id, gate-prefill-logits-routed-iq,
gate-qsa-multiseq-purity, cross-arch-build (all PASS).

**Containers.**  The off-host worker watcher (`scripts/container-watch.sh` on `radiance`) picked up
`v20-96585a55b-r692` at 13:10:01, exported it at `d0a5961428f74eb2d1bb92dde46c4da77fad3453`, and reported
`v20-96585a55b-r692 pushed` at 13:19:31 (log `~/.cache/rdna-containers/build-v20-96585a55b-r692.log`).
`scripts/build-containers.sh --verify-only` **OK**: all 6 tags (`full-rocm-10.2`, `full-rocm-10.2-96585a55b`,
`full-rocm-10.2-v20-96585a55b-r692`, `rocm-10.2`, `rocm-10.2-v20-96585a55b-r692`, `latest`) resolve and every
moving tag carries this release (digest `sha256:468a6d2e4ac5...`), and the published collective module covers
every image architecture (`gfx1030 gfx1100 gfx1101 gfx1102 gfx1103 gfx1150 gfx1151 gfx1152 gfx1153 gfx1200
gfx1201`).  No container build ran on the primary box.

**Campaign state.**  `wip/rdna4-to-rdna3/` stays open (~2/5 complete; I1 + I3 IQ/Q2_0 shipped in r692); the
remaining register (I8 Glimmer dense Q4_K/Q4KW gfx11 port, I3 residual routed `Q4_K`/`Q5_K`/`Q6_K` +
`IQ1_M`, I4, I5, I6, I9, I2, I7; residuals: 2-device gfx1100 d64K and gfx1100 Flash-Next arms) is documented
in `ITEMS.md` and the refreshed `HANDOVER.md`, with the campaign row in `wip/CAMPAIGNS.md` updated.
## 261229.021 (r692) -- `rdna4-to-rdna3` I1 (QSA3 default ON for RDNA3_0) + I3 (gfx11 routed-expert exact INT8-WMMA IQ/Q2_0) promoted into blocks `0012` + `0016`; release `v20-96585a55b-r692` prepared; campaign docs cleaned and remaining work recorded

**Promoted (the maintainer's go-ahead, 2026-12-29).**  Two campaign results from `wip/rdna4-to-rdna3/` are now
in the delivery patch set, on top of the published `v20-96585a55b-r691` seqpar release; no block added,
renumbered or retired, no `TODO` handle, no CLI option:

* **I1 — `GGML_CUDA_QSA3` packed-block QSA prefill default ON for RDNA3_0** (`ggml/src/ggml-cuda/fattn-qsa3.cu`,
  block `0012`; folded earlier on the local branch commit `1add4c45`, kept unchanged here).  `GGML_CUDA_QSA3=0`
  remains the kill switch; maintainer decision 2026-12-29: default ON to match RDNA3_5/RDNA4, general QSA3
  fidelity/numeric policy revisit later (`scripts/numeric-defaults.tsv` row `r692-qsa3-rdna3`
  `class=exception`).  Evidence: pp4096/16384/32768/65536 **+6.6 / +9.9 / +8.9 / +8.0 %** (gfx1100 Qwen4 GSQ,
  q8_0 KV, ub512), pp512/tg128 flat; family-switch KLD `--allow-control-pass` candidate
  **0.013602 / 94.786 %** vs same-kernel `-ub 256` control **0.015607 / 94.449 %** (base PPL 5.8650, control
  5.8730); `test-backend-ops -o FLASH_ATTN_QSA` **53/53** (`=0` 37/37); `gate-qsa-multiseq-purity.sh` **12 PASS /
  0 HARD**; greedy text moves a near-tie (default `97 chars sha=01bd36d716b0` vs `=0`
  `90 chars sha=705847fd24a5`); gfx1151 Flash-Next GQA-12 pp4096 +14..16 % with QSA3 on.
* **I3 — gfx11 routed-expert exact INT8-WMMA `IQ3_S` / `IQ3_XXS` / `Q2_0` / `IQ2_S` / `IQ2_XS` / `IQ2_XXS`**
  (`ggml/src/ggml-cuda/mmb.cu`, block `0016` by last-touch fold; WTYPE 3..8 in the `mmb_routed_exact_gemm_kernel`
  / `mmb_routed_exact_glu_kernel` harness) with per-type default-ON kill switches
  `GGML_CUDA_MMB_ROUTED_{IQ3S,IQ3XXS,Q20,IQ2S,IQ2XS,IQ2XXS}` (`DIAGNOSTIC.md` §10.12, `ENVIRONMENT.md` §10.11,
  `scripts/numeric-defaults.tsv` rows `r692-routed-iq-gfx11` / `r692-routed-q20-rdna35`, `class=exact`).  The
  diff also carries the required pool-LIFO fix in `ggml_cuda_mul_mat_id_mmb_glu`: `mmb_q80_i8_activation` is
  hoisted before the plain pool temporaries (it may push a long-lived activation block; the routed GLU was
  Flash-Next's first reader of its gate/up input and tripped the VMM pool `OUT OF ORDER` assert on gfx1151).
  Coverage: Qwen4 GSQ-RCO-IQ3_S (IQ3_S/IQ3_XXS/IQ2_*; one `IQ1_M` and one `Q4_K` layer remain stock MMQ),
  NemoChonk GSQ-RCO-IQ3_S (all routed tensors), Flash-Next GSQ-IQ3_XXS (all 48 gate/up + all 48 down: `Q2_0` x30
  + `IQ4_NL` x18).  Oracles on gfx1100 and gfx1151: `test-backend-ops -o MUL_MAT_ID -p type_a=<t>` with
  `GGML_CUDA_MMB_MIN_T=1` (routed floor 512) — iq3_s 27/27, iq3_xxs 14/14, q2_0 79/79, iq2_s 14/14, iq2_xs
  19/19, iq2_xxs 88/88, old iq4_nl 22/22 / iq4_xs 42/42 / mxfp4 134/134, new kernels fire in
  `MMB_ROUTED_EXACT_CENSUS`; greedy text identical all-six-off vs default (Qwen4 GSQ `97 chars sha=01bd36d716b0`,
  Flash-Next `82 chars sha=7a8734a9f1a6`, NemoChonk GSQ `86 chars sha=03538c6bf922`); prefill-logit KLD vs
  all-six-off `/tmp`-free bases `-0.000010 / 100.000 %` (Qwen4 gfx1100, base PPL 5.8642) and
  `-0.000000 / 100.000 %` (Flash-Next gfx1151, base PPL 3.5218); `llama-batched-bench` Qwen4 S_PP +1.6..+3.9 %
  with S_TG unchanged; Qwen4 GSQ prefill +2.7..+4.8 % (pp512/4096/16384/32768), tg128 flat; Flash-Next pp4096
  **795.33/789.88 -> 918.12/918.79 t/s (+15.4..+16.3 %)**; NemoChonk GSQ gfx1100 host-expert pp512 flat (I/O
  bound, not a kernel verdict); `check-shlib-symbols.sh` 16/16; no GPU faults.

**Fold and release identity.**  I3 folded with `scripts/fold-into-blocks.py` (plan: `ggml/src/ggml-cuda/mmb.cu`
-> block `0016`, last old block touching the file; blocks 0000-0015 rungs byte-preserved, final tree matched
`527906a1f3115d23c46d4bb12416fec5a020eabd`), then `scripts/make-patches.sh` + `scripts/make-release.sh`:
release **`v20-96585a55b-r692`**, base `96585a55b` (base tree
`df62369cce6e7bd3ca402a48988487746f25455c`), derived tip **`e0e7ee1df`**, tree
**`527906a1f3115d23c46d4bb12416fec5a020eabd`**, 20 official + `0300` = 21 default blocks, 0 optional.  Docs:
`DIAGNOSTIC.md` §10 row + §10.12, `ENVIRONMENT.md` §10.11, `scripts/numeric-defaults.tsv` 89 rows (rows
`r692-routed-iq-gfx11`, `r692-routed-q20-rdna35`), `patches/README.md` amendments 261229.021 / 261229.019 (and
block `0012` / `0016` notes), `MANIFESTS.md` block-0016 r692 amendment row, `INVARIANTS.md` r692 (updated
released-state + I3 items 5-8).

**Validation on the release tree (build `e0e7ee1df`).**  `scripts/validate-set.sh` PASS (strict 21/21
fresh-tarball apply, tree match `527906a1...`, whitespace OK, closure 17 within ratchet 32, block syntax 73
within 76, rung 0 unexplained / 0 moved, hub churn 0, credit 67 handles / 266 rows / 0 debt, numeric register
89 rows / `check-numeric-policy` OK); whole-set `all` build rc 0 (branch `rdna-boosts` re-cut at `96585a55b`,
21/21, tree/tip match) and `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-credit.sh` 0 debt;
coherence gfx1100 9B Q8_0 `116 chars sha=0fcee4c7c9cb` (`HIP_VISIBLE_DEVICES=0`, `-sm tensor`); canonical
`gate-prefill-logits.sh --record --model Qwen3.8-27B-UD-Q4_K_M --ctx 512 --chunks 4 --pin
ROCBLAS_USE_HIPBLASLT=0` base PPL 5.8988, mean KLD **-0.000011 / 100.000 %** (base `.kld` sha256
`96db938dfab10b2d23b5b65b7ea8e5d4fddf852bb139c555c9a134bfc28facd2`, identical to the pre-existing recorded base);
`gate-optional-build.sh` SKIP (0 optional).

**Campaign cleanup.**  `wip/rdna4-to-rdna3/` now reflects the shipped state: `README.md` (status + S1/S5 folded
+ backlog table), `ITEMS.md` (I1/I3 marked shipped; remaining work register I2/I4/I5/I6/I7/I8/I9 + I3 routed
k-quant/IQ1_M/gfx1100-Flash-Next residuals), `HANDOVER.md` (fresh-session prompt with the remaining queue and
r692 state), `patches/README.md` (folded statues; removed the superseded
`qsa3-rdna3-folded-block-0012.patch` / `qsa3-rdna3-folded-release.json` snapshots — the release `patches/` +
`release.json` are the source of truth), `results/README.md` + a release note on
`results/r692-routed-exact-iq-gfx11.md`, `wip/CAMPAIGNS.md` row.  No `TODO.md` change.
## 261229.020 (r692, wip) -- rdna4-to-rdna3 I3 pilot: exact routed-expert INT8-WMMA IQ/Q2_0 kernels on gfx11 (experimental patch, NOT committed/folded/published)

**Experimental campaign work only — no delivery patch, `release.json`, commit, tag or push was touched** (the
`rdna4-to-rdna3` branch and its r692 candidate stay as they were; the change lives in the working tree of
`~/llama.cpp` and the backup below).  The gfx11 routed exact INT8-WMMA harness (`ggml/src/ggml-cuda/mmb.cu`,
`mmb_routed_exact_gemm_kernel` / `mmb_routed_exact_glu_kernel`, previously `IQ4_NL`/`IQ4_XS`/`MXFP4` only) gains
`IQ3_S` (WTYPE 3), `IQ3_XXS` (4), `Q2_0` (5), `IQ2_S` (6), `IQ2_XS` (7) and `IQ2_XXS` (8), each with a
per-type default-ON kill switch (`GGML_CUDA_MMB_ROUTED_{IQ3S,IQ3XXS,Q20,IQ2S,IQ2XS,IQ2XXS}=0` restores stock
MMQ).  The IQ2_S/IQ2_XS loaders reproduce stock MMQ's re-quantised `{8,25,43}->{16,50,86}` / rounded-min-half
LUT with the shared `d*smax/16` per-32 scale; IQ3_XXS/IQ2_XXS cache their grids in LDS; Q2_0 uses the `(c-1)*d`
perm LUT with one scale per 64-value block.  The same diff carries a required **pool-LIFO fix** in
`ggml_cuda_mul_mat_id_mmb_glu`: `mmb_q80_i8_activation` is hoisted to before the plain pool temporaries because
it may push a long-lived activation cache block; Flash-Next's routed GLU was the first reader of its gate/up
input and tripped the VMM pool OUT OF ORDER assert on gfx1151 (`desc_small` free below the live block).

**Coverage reached:** Qwen4 GSQ (all routed IQ3_S/IQ3_XXS/IQ2_* except one IQ1_M and one Q4_K layer), NemoChonk
GSQ (all routed tensors), Flash-Next (all 48 gate/up tensors and all 48 down: Q2_0 x30 + IQ4_NL x18).  Still on
stock MMQ: routed `Q4_K`/`Q5_K`/`Q6_K` (Qwen4 UD-Q4_K_S/M/XL) — the next I3 port (needs a routed DS4/k-quant
kernel with descriptors/bounds + GLU).

**Validation (gfx1100 `fingon` r692 build `36f57a32e`; gfx1151 `halo` r690 build `62296b893`, `mmb.cu`
byte-identical):** `test-backend-ops -o MUL_MAT_ID -p type_a=<t>` with `GGML_CUDA_MMB_MIN_T=1` on both boxes —
iq3_s 27/27, iq3_xxs 14/14, q2_0 79/79, iq2_s 14/14, iq2_xs 19/19, iq2_xxs 88/88 (census shows the new kernels
fire), old types still iq4_nl 22/22, iq4_xs 42/42, mxfp4 134/134, default-MIN_T iq3_s 27/27; greedy text
identical all-six-off vs default (no `-lv`, `prompts/prose-rdna-boosts.txt -n 16 --seed 42 --temp 0`) — Qwen4
`97 chars sha=01bd36d716b0`, Flash-Next `82 chars sha=7a8734a9f1a6`, NemoChonk GSQ `86 chars sha=03538c6bf922`;
prefill-logit gate `--ctx 8192 --chunks 10 --kv q8_0 --record --ab "<all six=0>"`: Qwen4 gfx1100 base PPL 5.8642
candidate **-0.000010 mean KLD / 100.000 %** same-top-p, Flash-Next gfx1151 (pins `MOE_EXPERT_HEATMAP=load`,
`--extra "-ot per_layer_token_embd.*=CPU"`) base PPL 3.5218 candidate **-0.000000 / 100.000 %** — both PASS;
`llama-batched-bench` Qwen4 (`-npp 512,2048 -ntg 32 -npl 1,4,8`) S_PP +1.6..+3.9 % with S_TG unchanged;
`check-shlib-symbols.sh` clean; gate/journal reports no GPU faults.

**Performance (interleaved rounds, one job at a time, `ROCBLAS_USE_HIPBLASLT=0`):** Qwen4 GSQ gfx1100
(`-ctk/-ctv q8_0 -b 2048 -ub 512`) pp512 2812/2908 -> 2948/3003 (+3.3..+4.8 %), pp4096 3619/3666 ->
3717/3823 (+2.7..+4.3 %), pp16384 3687/3695 -> 3816/3826 (+3.5 %), pp32768 3616/3622 -> 3747/3737
(+3.2..+3.6 %), tg128 146.28 -> 146.22 (flat); Flash-Next gfx1151 (`-b/-ub 2048 -p 4096`) 795.33/789.88 ->
**918.12/918.79 (+15.4..+16.3 %)**; NemoChonk GSQ gfx1100 (`-ncmoe 40` host-expert streaming) pp512 flat
(808/823 -> 805/795; overlapped with host reads, not a kernel verdict).

**Backups / docs:** patch `wip/rdna4-to-rdna3/patches/2026-12-29-routed-exact-iq-gfx11.diff` (sha256
`9ce8322f60afe8036133b3c9dd61bc318680c5a4bc6d9f5157e20f578230adcd`); record
`wip/rdna4-to-rdna3/results/r692-routed-exact-iq-gfx11.md` plus op-matrix logs and KLD `.meta` files;
`wip/rdna4-to-rdna3/README.md` §S5, `ITEMS.md` I3, `patches/README.md`, `results/README.md`,
`wip/CAMPAIGNS.md`.  Promotion to the delivery (block fold, `DIAGNOSTIC.md` kill switches, numeric-register
`class=exact` rows, `validate-set.sh`) is owed and awaits the maintainer's go-ahead.
## 261229.019 (r692, wip) -- rdna4-to-rdna3 I1: `GGML_CUDA_QSA3` default ON for RDNA3_0 folded into block `0012` on top of the published r691 baseline; LOCAL CANDIDATE ONLY (not published)

**Local delivery candidate on branch `rdna4-to-rdna3`.**  The r691 release (`v20-96585a55b-r691`, tree
`1359f80812c4031c73dd35a1143ca085b7c787fe`, derived tip `e1581863d`) is the `seqpar-gather-overlap` promotion
pushed from the other host.  Our QSA3 RDNA3_0 default-on change was rebased onto that release and folded into
existing block `0012` with `scripts/fold-into-blocks.py` (no block added/renumbered/retired, no `TODO`, no new
env/option; seqpar's `0016`/`0019` changes preserved).  Candidate `patches/`, `rdna-boosts-all.patch` and
`release.json` are regenerated as `v20-96585a55b-r692` (tree
`78a5a0f94daa4931600115e300bbd6ac5aed4fea`, derived tip `36f57a32e`) on a **local branch only**.  The earlier
unauthorised r691 candidate commit/tag/push/fork/container attempt was reverted; origin main/tag and fork remain
the other host's r691 release.  **Do not publish this branch or tag/push/fork/refresh containers until the
campaign is complete and the maintainer explicitly approves.**

**What changed.**  `ggml/src/ggml-cuda/fattn-qsa3.cu` drops the `RDNA3_0 && qsa3_env != 1` rejection, so
`GGML_CUDA_QSA3` is default ON for gfx1100 like RDNA3_5/RDNA4; `=0` remains the kill switch (non-zero no-op).
Docs/register updated on the branch: `patches/README.md` 261229.019 amendment + block-0012 note, `DIAGNOSTIC.md`
§8, `ENVIRONMENT.md` §8, `INVARIANTS.md` r692, `scripts/numeric-defaults.tsv` row `r692-qsa3-rdna3`
(`class=exception` per the maintainer's 2026-12-29 decision: default ON to match the other arches, general QSA3
fidelity/numeric policy revisit later), `wip/rdna4-to-rdna3/` docs + backups, `wip/CAMPAIGNS.md`.

**Evidence (unchanged from the validated gfx1100 campaign work).**  Prefill +6.6 / +9.9 / +8.9 / +8.0 % at
pp4K/16K/32K/64K; pp512 and tg128 flat.  Prefill-logit family-switch point candidate **0.013602 / 94.786 %** vs
same-kernel `-ub 256` control **0.015607 / 94.449 %** (base PPL 5.8650, control 5.8730), over absolute limits,
PASS under §46 `--allow-control-pass`.  Greedy text moves on a near-tie (`97 chars 01bd36d716b0` default/on vs
`90 chars 705847fd24a5` `=0`; chat logprobs token-13 gap 0.141 nats; VEC `-ub 1024` flips too
`952b74ae6b7b`); a hi/lo F16-probability repair matched VEC op NMSE but did not move text/KLD and is refuted.
Op matrix default **53/53** (`=0` 37/37); `gate-qsa-multiseq-purity.sh` 12 checks PASS/0 HARD; gfx1151
Flash-Next GQA-12 pp4096 +14..16 %.  `scripts/validate-set.sh` PASS on candidate tree `78a5a0f9` (87-row
numeric register).  Residuals owed: 2-device gfx1100 d64K arm, gfx1100 Flash-Next arm.

**Next session.**  Continue the remaining campaign items (I3/I8/I4/I5/I6/I9/I2/I7) on local branch
`rdna4-to-rdna3`; do not publish or release until the campaign is complete and approved.

## 261229.018 (r691) -- release actions: `v20-96585a55b-r691` rebased onto `origin/main`, tagged/pushed, fork `rdna-boosts` refreshed and pushed; container publish owed

**Rebase (tag conflict with another machine).**  Another machine's conflicting r691 attempt was backed out, but
`origin/main` had advanced from `0b911a05` to `d713d393` (`wip/rdna4-to-rdna3` campaign scope, which used
WORKLOG ids `261229.014/.015`).  Rebased our two commits (`wip: seqpar-gather-overlap ...` and the r691
promotion) onto `d713d393`; origin's WORKLOG entries and campaign files preserved, our entries renumbered to
`261229.016` (WIP record) and `261229.017` (promotion record), with every changed-doc reference updated
(`patches/README.md` 261229.017, `MANIFESTS.md`, `RESOLUTION.md`, `scripts/numeric-defaults.tsv`,
`wip/CAMPAIGNS.md`).  Patches, `rdna-boosts-all.patch` and `release.json` are byte-identical to the pre-rebase
r691 prep (tree `1359f80812c4031c73dd35a1143ca085b7c787fe`, derived tip `e1581863d`); `scripts/validate-set.sh`
PASS again on the rebased set.

**Release state.**  Promotion commit `cbbc605af15980a45fd0c9dac7ef1ed32b5070d8` on `main` tagged annotated
**`v20-96585a55b-r691`** (tag object `e9faeec796ee314e2fe5e9c08a1ab1048acff011`) and pushed to origin `main` +
tag (`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r691` -> `cbbc605af` / `e9faeec79`); this
post-release record commit follows it on `main`.  `release.json` = `v20-96585a55b-r691` (base `96585a55b`,
base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`1359f80812c4031c73dd35a1143ca085b7c787fe`, derived tip `e1581863d`, 20 official + `0300` = 21 default blocks,
0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `1359f80812c4031c73dd35a1143ca085b7c787fe` == `release.json.tree`; applied tip `e1581863d` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`62296b893 -> e1581863d`, personal fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` confirms `e1581863dec104988a7136b022bbefe6bc4135af`.  `--gates` PASS: `check-shlib-symbols.sh`
16/16, coherence, canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**, journal clean.
`~/llama.cpp` left on branch `rdna-boosts` at `e1581863d` (tree `1359f8081`), `build-rocm` built at that tree.

**Containers.**  Off-host worker watcher (`scripts/container-watch.sh` on `radiance`) picks up the new tag;
`scripts/build-containers.sh --verify-only` is owed once the worker reports the tag pushed.  No container
build was run on the primary box.  Cross-arch gfx1100/gfx1151 builds/coherence were not run in this local-only
session and remain owed before any follow-up release.

## 261229.017 (r691) -- `seqpar-gather-overlap` promoted into blocks `0016`+`0019` (exact 2-rank direct-write F32 gather + single-round scratch for 3+ ranks), campaign archived to `archive/work/seqpar-gather-overlap/`; release `v20-96585a55b-r691` prepared

**Promoted (bit-identical, no new block).**  The maintainer's go-ahead promoted the r691 WIP result from
`archive/work/seqpar-gather-overlap/` (WORKLOG 261229.016).  Folded with `scripts/fold-into-blocks.py` by last-touch
ownership: `ggml/src/ggml-cuda/allreduce-hip.cu` -> block `0016` (`ggml_cuda_ar_ce_all_gather_direct_raw`),
`ggml/src/ggml-cuda/ggml-cuda.cu` -> block `0019` (2-rank direct-write caller + full-slice gather scratch).
No block added, renumbered or retired; block `0012` remains the seqpar graph/layer owner in `qwen4exp.cpp`.

* **2-rank direct-write F32 gather** (`GGML_SEQPAR_GATHER_DIRECT=0` kill, default ON, homogeneous `n == 2` F32
  only): each rank writes its slice into its own and the peer's destination slice on the compute streams
  (`gfree`/`gready` events), removing the receive-scratch hop and local scratch->dst copy.  The 3-rank direct
  path is deliberately not reachable: it regressed ~12 % and produced an SDMA1 permission page fault in testing
  (journal 10:39:48, `gpucore.3276423.gpu`).  The `-lv 4` line `sequence-parallel all_gather: direct-write F32
  gather (2 ranks, no receive scratch hop)` is the census and `scripts/gate-seqpar.sh` arm 4 now requires it.
* **Single-round gather scratch** (`GGML_SEQPAR_GATHER_FULL_SCRATCH=0` kill, default ON; grows to the whole
  slice when `(n-1) * slice * 4 <= 64 MiB`): 3 devices at ub4096 24 -> 28 MiB, one round instead of two; a
  refused grow (budget/allocation) falls back to the chunked path.
* **Comm-stream overlap (candidates 1/2) refuted and removed**: a meta prefix split + per-rank comm stream was
  prototyped; a prefix must stop at a gather src/dst buffer alias (graph allocator recycles a dead gather
  source), and the per-gather cross-stream event handoff costs ~4 % of prefill against <1 % hideable
  shared-expert compute (net -2.5 to -3.5 %).  Details in the archived README.

**Measured (local 3x R9700 gfx1201, ROCm 10.2.0, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`;
Flash-Next GSQ-IQ3_XXS, `-sm tensor -ncmoe 47 -ot per_layer_token_embd.*=CPU`, interleaved).**  Buffered ->
default: p8192 2-dev 2546.85/2575.25/2605.47 -> 2573.94/2601.53/2630.74 t/s (**+1.0 %**); p31500 2-dev 2605.87
-> 2622.99 (**+0.7 %**); p8192 3-dev 2729.00/2737.42 -> 2755.77/2761.63 (**+0.9 %**); p31500 3-dev 2705.09 ->
2718.34 (**+0.5 %**); Qwen4-35B-A3B UD-Q4_K_XL 2-dev p8192 (`-b/-ub 2048`) 4918.47/5183.03 -> 5060.33/5271.16
(+2.9 % / +1.7 %); Flash-Next 2-dev `tg128` 66.74 -> 66.94 (flat).

**Validation (tree `1359f80812c4031c73dd35a1143ca085b7c787fe`, derived tip `e1581863d`, release
`v20-96585a55b-r691`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match,
whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 2 new
env, hub churn 0, credit 67 handles / 266 rows / 0 debt, numeric register 86 rows); `check-shlib-symbols.sh`
16/16; `check-gen-docs.sh` OK; `gate-seqpar.sh` PASS (ON default exact F32 -0.000000 / 99.990 % vs OFF base,
OFF identity -0.000000 / 99.990 %, BF16 wire == round control 0.012590 / 96.637 %, ON text == OFF
`c2179b4c31a2`, direct-write census present, inertness/floor/relaxed-tensor PASS, GPU faults clean); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**; greedy text identical OFF/`DIRECT=0`/default on
Qwen4-35B-A3B and Flash-Next at 2 and 3 devices; kernel journal clean since 11:00.  Whole-set `all` build rc 0
locally; **cross-arch gfx1100/gfx1151 builds/coherence were not run (local-only session) and remain owed before
a tag**.  No tag, push, fork refresh or container publish was performed.  Docs: `DIAGNOSTIC.md`/`ENVIRONMENT.md`
§21, `patches/README.md` 261229.017, `INVARIANTS.md` r691, `MANIFESTS.md` gate 12 + amendment row,
`scripts/numeric-defaults.tsv` r691 row, `GREEDY-PURITY.md` §92; `scripts/gate-seqpar.sh` arm 4 now requires
the direct-write census line.

**Archive/move.**  `wip/seqpar-gather-overlap/` moved whole to
[`archive/work/seqpar-gather-overlap/`](archive/work/seqpar-gather-overlap/RESOLUTION.md) (no stub, with
`RESOLUTION.md`, updated README and gate log, and the pre-promotion patch snapshot); `wip/CAMPAIGNS.md` row
replaced by the archived banner; all live references updated to the archive path.

## 261229.016 (r690, wip) -- `seqpar-gather-overlap`: comm-stream overlap refuted; exact direct-write F32 gather (2-rank) and single-round gather scratch (3+ rank) validated in WIP patch; nothing in delivery `patches/`

**Campaign only — no delivery patch, `release.json`, block or TODO change.**  Work in
[`archive/work/seqpar-gather-overlap/`](archive/work/seqpar-gather-overlap/README.md) with the WIP patch
`patches/2026-12-29-seqpar-gather-direct.patch` (2 files: `allreduce-hip.cu`, `ggml-cuda.cu`) and the gate log
`gate-seqpar-2026-12-29.log`; the local `~/llama.cpp` working tree (rdna-boosts @ r690, `62296b893`) carries the
patch and `build-rocm` is built from it.

* **Overlap (candidates 1/2) refuted.**  A meta-backend split prefix (shared-expert FFN) + per-rank comm stream
  with producer/consumer events was prototyped.  Correctness needs the prefix stopped at the first node whose
  output aliases the gather source or destination (the graph allocator recycles a dead gather source -- seen on
  a PLE key/value prefix).  Net throughput was **-2.5 to -3.5 %**: the per-gather cross-stream event handoff
  costs ~4 % of prefill (same-stream control matches baseline; ~1 ms per async gather, host API only ~25 us),
  while hideable shared-expert compute is only ~0.8-1.0 %.  Code removed.
* **Direct-write F32 gather (candidate 3), 2-rank only.**  Each rank writes its slice into its own and the
  peer's destination slice (`gfree`/`gready` events, compute streams, no receive scratch / local
  scratch->dst hop).  Exact/bit-identical; `GGML_SEQPAR_GATHER_DIRECT=0` kill switch (default ON).  Gated to
  `n == 2` because n = 3 regressed ~12 % and produced an SDMA1 permission page fault (the only journal fault
  window, 10:39:48, from the pre-gating trial).  Measured Flash-Next 2-dev p8192 **+1.0 %** (2546.85/2575.25/
  2605.47 -> 2573.94/2601.53/2630.74), p31500 **+0.7 %** (2605.87 -> 2622.99); Qwen4-35B-A3B 2-dev p8192
  +2.9 %/+1.7 % (4918.47/5183.03 -> 5060.33/5271.16); decode tg128 flat (66.74 vs 66.94).
* **Single-round gather scratch (3+ ranks).**  Default ON (`GGML_SEQPAR_GATHER_FULL_SCRATCH=0` kill) grows the
  gather receive region to the whole slice when <= 64 MiB (3 devices ub4096: 24 -> 28 MiB), one round instead
  of two; a failed grow falls back to the chunked path.  Measured 3-dev p8192 **+0.9 %** (2729.00/2737.42 ->
  2755.77/2761.63), p31500 **+0.5 %** (2705.09 -> 2718.34).
* **Validation (default-on build):** `scripts/gate-seqpar.sh` PASS (ON default -0.000000 / 99.990 % vs OFF
  base; OFF identity -0.000000 / 99.990 %; BF16 wire == round control 0.012590/96.637 %; text
  `c2179b4c31a2` identical across arms; inertness/floor/relaxed PASS; GPU faults clean);
  `scripts/check-shlib-symbols.sh` 16/16; greedy text identical OFF/`DIRECT=0`/default on Qwen4-35B-A3B (2 and
  3 dev) and Flash-Next (2 and 3 dev); kernel journal clean after the rejected 3-dev direct trial.
* **Remaining gap:** the ~3 % left is the SDMA byte ceiling; exact byte reduction needs a model/weight-layout
  change that would break the exact wire's bit-identity to `LLAMA_SEQPAR=0`.  **Promotion into block `0012` is
  the maintainer's decision** (report before shipping); the campaign can close once that decision is recorded.

## 261229.015 (r690, wip) -- rdna4-to-rdna3: Glimmer + Qwen3.8 Flash-Next added to scope; QSA3 RDNA3_0 default ON validated on gfx1100 (4K-64K +6.6..+9.9 %, KLD/53-53 op PASS; gfx1151 Flash-Next +14..16 %), ready patch backed up; all campaign patches backed up; handover prompt written

**Campaign only — delivery `patches/`, `release.json` and `rdna-boosts-all.patch` unchanged; no block/TODO.**
Updated [`wip/rdna4-to-rdna3/`](wip/rdna4-to-rdna3/README.md) (`README.md`, `ITEMS.md`, `patches/README.md`,
`results/`, new `HANDOVER.md`) and its `wip/CAMPAIGNS.md` row.  Scope now names **Glimmer 1.5 30B Q4_K_XL**
(`/llm/models/Glimmer-1.5/30B/Q4_K_XL/`: `muse-glimmer`, 52 dense layers, GQA-16 head 128, 418 Q4_K weights,
14.60 GiB; gfx1100 baseline pp512 1143.8 / pp4096 1148.5 / tg128 48.52 t/s, `-r 2`) and **Qwen3.8 Flash-Next
GSQ-IQ3_XXS** (`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/`: `qwen4exp`, 48 blocks, GQA-12 head 256, 512
experts / 10 used, BF16 routers, 70.62 GiB with `per_layer_token_embd.*=CPU`; loads/runs on `halo`, gfx1100 arm
owed), and states the policy that RDNA4 items are to be **adapted** for RDNA3_0/RDNA3_5 and defaulted ON when
faster and fidelity-clean.  New items: `I8` Glimmer dense Q4_K / Q4KW gfx11 port (snapshot copied to campaign
`patches/`; RDNA4 pp512 +21 %, decode parity/KLD owed) and `I9` Flash-Next specifics (Q2_0/IQ routed, BF16
router/HC/PLE, 512-expert MoE plumbing, q8_0 indexer keys).

**QSA3 investigations (all r690 build `62296b893`).**  gfx1100 Qwen4 GSQ-RCO-IQ3_S (`fingon`, q8_0 KV, ub512,
2 interleaved passes) baseline vs `GGML_CUDA_QSA3=1`: pp4096 3453.2 -> **3681.0 (+6.6 %)**, pp16384 3378.0 ->
**3713.0 (+9.9 %)**, pp32768 3326.9 -> **3624.2 (+8.9 %)**, pp65536 3226.3 -> **3483.4 (+8.0 %)**; pp512 flat
(2559.8 -> 2560.0) and tg128 flat (143.6 -> 144.1).  Greedy text on `prompts/prose-rdna-boosts.txt` (`-n 16
--seed 42 --temp 0`, no `-lv`) is identical both arms: `90 chars sha=705847fd24a5`.  Prefill-logit
`--family-switch` PASS on gfx1100 (`--kv q8_0 --ctx 8192 --chunks 10`, pin `ROCBLAS_USE_HIPBLASLT=0`,
`--allow-control-pass`): candidate **0.013602 / 94.786 %** vs same-kernel control (`GGML_CUDA_QSA3=0`, -ub 256)
**0.015607 / 94.449 %** (base PPL 5.8650, control 5.8730) — candidate no worse on both, same §46 calibration as
the existing r456 QSA3 row.  `test-backend-ops -o FLASH_ATTN_QSA` with `GGML_CUDA_QSA3=1` on gfx1100: **53/53
passed**.  gfx1151 `halo` Qwen3.8 Flash-Next GSQ-IQ3_XXS (GQA-12) pp4096: QSA3 on (default) 791.1 / 794.6 t/s vs
`GGML_CUDA_QSA3=0` 682.7 / 699.9 t/s (**+14..16 %**).  Old 2x RX 7900 XTX d64K loss cannot be re-measured on
`fingon` (one served gfx1100 dGPU; iGPU gfx1036 not served) — recorded as residual owed.

**Ready patch, not yet in delivery.**  Source diff against the r690 tree saved as
`wip/rdna4-to-rdna3/patches/2026-12-29-qsa3-rdna3-default.diff` (removes the `RDNA3_0 && qsa3_env != 1`
rejection in `fattn-qsa3.cu`, keeps `GGML_CUDA_QSA3=0` kill switch, updates the policy comment).  Per
AGENTS.md report-findings-before-shipping the delivery fold (block `0012` via `fold-into-blocks.py`, numeric
row, r691 release flow, full gates) is left as the first action of the next session; the residual 2-device
gfx1100 arm and the gfx1100 Flash-Next arm are recorded for the maintainer.  All campaign patches backed up in
`wip/rdna4-to-rdna3/patches/` (`q8-indexer-wmma4.diff` sha `74eeff4d...`, `q4kw-prefill-optin.patch` sha
`284809cd...`, `qsa3-rdna3-default.diff` sha `d013504c...`) and listed in that directory's `README.md`.

**Handover.**  `wip/rdna4-to-rdna3/HANDOVER.md` carries the self-contained prompt for a fresh session
(campaign state, I1 landing procedure, maintainer's default-on/adaptation rules, queued items I3/I8/I4/I5/I6/I9/
I2/I7, box/model/scratch-dir notes).  `~/llama.cpp` remains clean at r690 tree `62296b893`; only `wip/` and
this WORKLOG entry changed (no `validate-set.sh` owed).  Repo HEAD had advanced to `0b911a05` (r690 release
actions) while this session ran; this entry is on top of it.

## 261229.014 (r690, wip) -- new scoping campaign `wip/rdna4-to-rdna3/`: RDNA4-only optimization survey for NemoChonk/Qwen4; seed finding QSA3 +6.5..+9.4 % prefill on gfx1100; Q8-indexer pilot flat

**Campaign setup only — nothing in delivery `patches/`, no block, no renumbering, no `TODO` handle.**  Added
[`wip/rdna4-to-rdna3/`](wip/rdna4-to-rdna3/README.md) (`README.md`, `ITEMS.md`, `results/`, one reverted pilot
patch) and its [`wip/CAMPAIGNS.md`](wip/CAMPAIGNS.md) row, to explore porting RDNA4-only optimizations to RDNA3
(gfx1100 = RDNA3_0, gfx1151 = RDNA3_5) for the maintainer's named model families: **NemoChonk Nano-95B-A7B
Preview** (MXFP4, GSQ-RCO-IQ3_S) and **Qwen4 35B-A3B** (GSQ-RCO-IQ3_S and other quants).

**Boxes / models.**  `fingon` (gfx1100, 1x RX 7900 XTX 24 GiB, ROCm 10.2) at r690 tree `62296b893`; `halo`
(gfx1151, 123 GiB unified) at the same tree.  Qwen4-35B-A3B GSQ-RCO-IQ3_S loads/runs on `fingon` with its
shared Q8_0 ngram/PLE second shard (`--ple` is an alias of `--shard`; a scratch dir supplies the
`-00002-of-00002.gguf` name for `llama-bench`).  NemoChonk MXFP4 (53.4 GB) and GSQ-RCO-IQ3_S (40 GB) run on
`fingon` with `-ngl 99 -ncmoe 40 --host-experts auto -lm dio` and `MOE_EXPERT_HEATMAP=load`.

**Seed baselines (gfx1100, exploratory, `-ctk/ctv q8_0 -b 2048 -ub 512`).**  Qwen4 GSQ-RCO-IQ3_S:
pp512 2558.8/2572.6, pp4096 3338.2/3358.6, pp16384 3360.1, pp32768 3297.3, tg128 143.6 t/s.  NemoChonk MXFP4:
pp512 494.96, tg64 36.65 t/s.  NemoChonk GSQ-RCO-IQ3_S: pp512 820.52, tg64 52.20 t/s.

**Seed finding S1 — `GGML_CUDA_QSA3=1` on gfx1100.**  On Qwen4 GSQ-RCO-IQ3_S the opt-in packed-block QSA
prefill is faster at every depth that reaches sparse QSA prefill: pp4096 3393.7 -> **3612.7 (+6.5 %)**,
pp16384 3360.1 -> **3673.0 (+9.3 %)**, pp32768 3297.3 -> **3608.1 (+9.4 %)**; pp512 2559.8 -> 2560.0 flat and
tg128 143.6 -> 144.1 flat.  Greedy text on `prompts/prose-rdna-boosts.txt` (`-n 16 --seed 42 --temp 0`, no
`-lv`) is identical in both arms: `90 chars sha=705847fd24a5`.  The current RDNA3_0 default (`fattn-qsa3.cu:801`)
is opt-in OFF from an older 2x RX 7900 XTX d64K measurement; a default flip owes interleaved repeats, a
prefill-logit family-switch point, a 64K check and a 2-device arm before any delivery change.  Adding
`LLAMA_QSA_SCORE_WMMA=1 GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=1` reads +6.5/+11.1/+11.1 % over default
(3614/3733/3664 t/s); the indexer part alone is ~flat to +1.5 %.

**Seed finding S2 (refuted on Qwen4) — Q8_0-key WMMA4 lightning indexer on gfx11.**  `lightning-indexer.cu:1231`
gated the already-compiled gfx11 `qsa_indexer_wmma16_keyreg<block_q8_0>` path to RDNA4; a one-line
`(RDNA3 || RDNA4)` pilot was built and measured in the scratch tree (reverted afterwards, saved as
`wip/rdna4-to-rdna3/patches/2026-12-29-q8-indexer-wmma4.diff`): pp4096/16384/32768 3403.8/3369.8/3341.7 t/s vs
unpatched 3404.5/3386.0/3348.1 — flat within noise, so not a Qwen4 candidate.  The same Q8_0 path may still
matter for NemoChonk's dense-parts indexer; that is a separate measurement.

**Backlog (register in [`wip/rdna4-to-rdna3/ITEMS.md`](wip/rdna4-to-rdna3/ITEMS.md)).**  I1 QSA3 default on
RDNA3_0 (seed win); I2 Qwen4 QSA/indexer parity (decode crossover, score-WMMA policy, `indexer_relu_sum` fusion
currently RDNA3_5-only); **I3 exact routed-expert INT8-WMMA IQ/k-quant kernels for gfx11** (`mmq-moe-kq-f16.cu`
RDNA4-only; RDNA3's routed exact MMB covers only IQ4_NL/IQ4_XS/MXFP4, so Qwen4 GSQ IQ3_S, Qwen4 Q4_K_XL and
NemoChonk GSQ IQ3_S routed experts all take stock MMQ today — highest-value port); I4 the NemoChonk/Qwen4
RDNA4-only exact fusion groups (GDN front/tail/conv+front/direct-store, FFN-act q8_1/xsplit/up-act, HC
read/write norm prefill, mmvq decode folds, router+shexp co-launch, MMB routed MXFP4 tail tiling); I5
NemoChonk sparse attention/indexer RDNA4 gates (direct sparse prefill, head-256 sparse MMA, Q8_0 sparse tile
decode, derived kq mask); I6 MoE plumbing on gfx1100 (routed-compact MMQ, 512-expert `mm_ids_helper_512_10`
which NemoChonk 512/10 matches, 512-expert topk-moe verify); I7 lower-priority decode/prefill tuning parity.

**State.**  `~/llama.cpp` restored clean to `rdna-boosts` r690 (`git status` empty) and `build-rocm` rebuilt at
it.  Nothing delivery-side changed (only `wip/` + this WORKLOG entry), so no `validate-set.sh` is owed.  No
`TODO` handle taken; block/default-on decisions remain the maintainer's.

## 261229.013 (r690) -- release actions: `v20-96585a55b-r690` tagged/pushed, fork `rdna-boosts` refreshed and pushed, off-host containers built/pushed and verified at push time

**Release state.**  Integration commit `b2c213565bacb76a22bbe44325786ccab50b50c6` on `main` tagged annotated
**`v20-96585a55b-r690`** (tag object `10ed67b5ff1917468bc8697d3b0e4a0dcf0cdfdb`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r690` -> `b2c213565` / `10ed67b5`).  The tag sits
on the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r690` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`a91d15143ad7abc6958643c849e45afbe385be2d`, derived tip `62296b893`, 20 official + `0300` = 21 default blocks,
0 optional; gate evidence recorded on tree `a91d15143ad7abc6958643c849e45afbe385be2d`).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `a91d15143ad7abc6958643c849e45afbe385be2d` == `release.json.tree`; applied tip `62296b893` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`236bc7cb9 -> 62296b893`, personal fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` confirms `62296b893d000daa55a06f5df730f144747cf053`; `git ls-remote` agrees.  `--gates` PASS:
`check-shlib-symbols.sh` 16/16, coherence, canonical `gate-prefill-logits.sh` **0.000017 / 99.922 %**; journal
clean.  `~/llama.cpp` left on branch `rdna-boosts` at `62296b893` (tree `a91d15143`), `build-rocm` built at that
tree.

**Cross-arch validation at tree `a91d15143`.**  `fingon` (gfx1100): whole-set `all` build rc 0, coherence 9B Q8_0
`116 chars sha=0fcee4c7c9cb`, gate 85 PASS (`mmq_few_multi` census on gfx1100, DFlash text `9c7d38614880`,
journal clean).  `halo` (gfx1151): whole-set `all` build rc 0, coherence 4B Q8_0 `111 chars sha=7e6229b260f6`
and 9B `116 chars sha=0fcee4c7c9cb`, gate 85 PASS (`mmq_few_multi` inert on gfx1151, DFlash text
`9c7d38614880`, journal clean).  Local gfx1201 also ran gate 80 PASS, width probe PASS maxdiff 0, `MUL_MAT`
q4_K 229/229 / q5_K 160/160 / q6_K 133/133 / iq4_nl 104/104, exact pre-change-r689 `ub16` KLD
0.000000 / 100.000 %, `r640-mmq-few-multi` A/B 0.000000 / 100.000 %, MTP Protocol A all four axes
`none == draft-mtp` (R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`,
K `2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462), `llama-batched-bench -npl 1,4,8` rc 0.
`scripts/check-credit.sh`, `check-gen-docs.sh`, `check-offline-tests.sh`, `check-rung-file-sets.py`,
`check-gpu-faults.sh` PASS; `validate-set.sh` PASS; `gate-optional-build.sh` SKIP (0 optional).

**Containers (off-host worker).**  The `radiance` watcher (`scripts/container-watch.sh`, manual trigger while
the 10-minute cron would have picked it up) saw the new tag at `09:21:16`, exported it at
`b2c213565bacb76a22bbe44325786ccab50b50c6`, and reported **`v20-96585a55b-r690 pushed`** at `09:28:00`
(`~/.cache/rdna-containers/build-v20-96585a55b-r690.log`).  The push-time `verify_published` in
`scripts/build-containers.sh --push` ran the full `--verify-only` check against the freshly built local image:
all six tags present at digest `sha256:f97e2329d250` (`full-rocm-10.2`, `full-rocm-10.2-96585a55b`,
`full-rocm-10.2-v20-96585a55b-r690`, `rocm-10.2`, `rocm-10.2-v20-96585a55b-r690`, `latest`), moving tags carry
this release, and `MODULE` covers the image's eleven-arch list
 (`gfx1030;gfx1100;gfx1101;gfx1102;gfx1103;gfx1150;gfx1151;gfx1152;gfx1153;gfx1200;gfx1201`) -> `OK: all 6 tags
for v20-96585a55b-r690 resolve`.  A standalone `--verify-only` re-run on the worker after `--prune` removed the
local image tries to re-pull the ~30 GB `full` image and was interrupted on a slow link; the push-time check is
the same `verify_published` function and is the verification record.  No TODO handle filed.

## 261229.012 (r690) -- Glimmer safe `mmq-few` candidates promoted into block `0016`; `archive/work/glimmer-30b-rdna4-opt/` closed; Q4KW stays WIP under `wip/q4kw-rdna4-general/`; release `v20-96585a55b-r690` prepared

**What was promoted (bit-identical, no new block).**  The two safe candidates from the archived
[`archive/work/glimmer-30b-rdna4-opt/`](archive/work/glimmer-30b-rdna4-opt/README.md) campaign were folded by
`scripts/fold-into-blocks.py` into existing block `0016` (the last old block touching
`ggml/src/ggml-cuda/mmq-few.cu`; block `0007` owns the few-row WMMA layer, `0016` has net edits in the file
and `q8_1_cache_get` is block `0012`'s).  No block added, renumbered or retired; closure stays 17 within
ratchet 32; rung reconciliation 0 unexplained / 0 moved / 0 new; block syntax 73 within 76.

* `mmq_few_wmma_vec_dot_q45_K()` gains the RDNA4 Q4_K `2xint2` half-warp `qs` loader (two `int2` loads per
  half-warp, same nibble/scale arithmetic with the r661 `ggml_cuda_mul_small` multiply) and
  `ggml_cuda_mul_mat_q_few_wmma()` routes `src1_q` through the context's `q8_1_cache` (`layout=2`), so shared
  `src1` quantises once.  Credit finding: the `2xint2` hunk and the cache reuse are verbatim/adapted from
  ruuts' MIT `github.com/ruuts/muse-glimmer-1.5-r9700` (`Ruud Seydel <ruud@seydel.me>`) — added a
  `CONTRIBUTORS.md` row (`@ruuts`, block `0016`, `register`), copied the MIT licence to `third_party/ruuts/`
  and scoped it in `NOTICE`/`README.md`/`AGENTS.md`.  Reported for the maintainer's review before release.
* `ggml_cuda_mul_mat_q_few_multi_supported()` extends `GGML_CUDA_MMQ_FEW_MULTI` from RDNA3_0-only to RDNA3_0
  or RDNA4 (`ggml_cuda_rdna_few_waves()`), so neighbouring dense `MUL_MAT`s sharing `src1` at 9..16 columns
  share one wide-kernel launch on gfx1201 (Glimmer Q/K/V `n=3`, FFN gate/up `n=2`).  **The old gfx1201
  multi trial quoted in the r640 note did not reproduce** with the current `max_waves=9` wide kernel (a
  `max_waves=12` variant regressed and was reverted); `INVARIANTS.md` r640 scope note corrected and r690
  appended; `DIAGNOSTIC.md`/`ENVIRONMENT.md` §67, `scripts/numeric-defaults.tsv` (`r640-mmq-few-multi` scope
  updated; new exact row `r690-few-row-q4k-2xint2`), `MANIFESTS.md`/`scripts/README.md` gate 85 and
  `scripts/gate-rdna-verify-step.sh` (now expects `mmq_few_multi` on gfx1100 **and** gfx1201, gfx1151 inert).
* **Q4KW / `GGML_CUDA_Q4KW` was NOT promoted**: it is absent from `patches/` and `release.json`; it remains
  opt-in default OFF WIP in [`wip/q4kw-rdna4-general/`](wip/q4kw-rdna4-general/README.md) (decode T=1 parity,
  decode-width KLD and a maintainer numeric-policy decision still owed), with the Glimmer campaign's
  cumulative snapshot/quick harness preserved in `archive/work/glimmer-30b-rdna4-opt/` and
  `wip/q4kw-rdna4-general/`.

**Archive/move.**  `wip/glimmer-30b-rdna4-opt/` moved whole to `archive/work/glimmer-30b-rdna4-opt/` (no
stub) with `RESOLUTION.md`; `wip/CAMPAIGNS.md` active row replaced by an archived record; live links fixed
(`wip/q4kw-rdna4-general/README.md`, `WORKLOG.md` 261229.008-.011, the campaign README).  Campaign WORKLOG
entries were renumbered on the rebase onto r689 as 261229.008-.011 (origin/main already held .002-.007).

**Validation so far (release tree `a91d15143ad7abc6958643c849e45afbe385be2d`, derived tip `62296b893`,
`v20-96585a55b-r690`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match,
whitespace, closure 17/32, syntax 73/76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 67
handles / 266 rows / 0 debt, numeric 85 rows); `check-credit.sh`, `check-gen-docs.sh`,
`check-offline-tests.sh` (4 env-exempt), `check-rung-file-sets.py`, `check-gpu-faults.sh` PASS;
`gate-optional-build.sh` SKIP (0 optional); whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16;
canonical `gate-prefill-logits.sh` 0.000017 / 99.922 % (base ROCm 10.2.0); exact pre-change-r689-base
`ub16` point (`r690-few-row-q4k-2xint2`) 0.000000 / 100.000 %; `r640-mmq-few-multi` A/B
`GGML_CUDA_MMQ_FEW_MULTI=0` 0.000000 / 100.000 % and `GGML_CUDA_RDNA_FEW_WAVES=0` 0.000000 / 100.000 %;
`test-logits-width-probe` PASS maxdiff 0 (flat + boundary) and `MUL_MAT` q4_K 229/229, q5_K 160/160,
q6_K 133/133, iq4_nl 104/104; gate 85 PASS (`mmq_few_multi type=q4_K` on gfx1201, switch suppresses,
kill switch silent, DFlash text `9c7d38614880`, journal clean); gate 80 PASS; coherence gfx1201 4B Q8_0
`111 chars sha=7e6229b260f6` (1-GPU layer + 3-GPU tensor); MTP Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU,
`-n 3000`, bf16 KV, `-b/-ub 1024`, `draft-mtp n3` vs none): `none == draft-mtp` all axes R `8910
2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance 0.75801 /
0.71993 / 0.87874 / 0.99462; rates R 121.6->230.0, P 118.8->215.2, C 121.3->255.2, K 121.8->279.7 t/s;
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0.

## 261229.011 (r686, wip) -- new follow-up campaign `wip/q4kw-rdna4-general/`; Q4KW snapshot carried forward

**Campaign setup only — nothing in delivery `patches/`.**  Created
[`wip/q4kw-rdna4-general/`](wip/q4kw-rdna4-general/README.md) as the live follow-up campaign for the generic
RDNA4 Q4_K Q4KW mechanism from `glimmer-30b-rdna4-opt` session 3; copied its cumulative snapshot
(`patches/2026-12-29-q4kw-prefill-optin.patch`) and Glimmer quick harness into that campaign so the work
survives the Glimmer archive.  Added its `wip/CAMPAIGNS.md` row.  Backlog recorded there: decode T=1..8 parity
and multi-projection fusion (current plain tg128 -3.2 %), other dense Q4_K model measurements, fusion-guard/GLU
variants, Q5_K/Q6_K/Q8_0/IQ4_NL and RDNA3/3.5 breadth, routed `MUL_MAT_ID` decision, repack/load/server
robustness, decode-width KLD + promotion/credit/licensing/attribution gates.  No block, no default-on knob, no
TODO handle.  Also noted in the Glimmer README.

## 261229.010 (r686, wip) -- `glimmer-30b-rdna4-opt` session 3 (prefill): Q4KW WIP opt-in arm pp512 1438-1453→1753 t/s (+21 %), 4.8k prompt 1398→1650 t/s, quick total -11.5 %

**Campaign only — default path unchanged.**  No delivery block, no `patches/` change, no TODO handle.  Work is
in [`archive/work/glimmer-30b-rdna4-opt/`](archive/work/glimmer-30b-rdna4-opt/README.md); cumulative WIP snapshot
**`patches/2026-12-29-q4kw-prefill-optin.patch`** (r686 + `0001` + `0002` + Q4KW) is opt-in **default OFF**
(`GGML_CUDA_Q4KW=1`; A/B kills `GGML_CUDA_Q4KW_GLU=0`, `GGML_CUDA_Q4KW_CACHE=0`).  `~/llama.cpp` `rdna-boosts`
@ `8ae973615` working diff = that cumulative snapshot; `build-rocm` rebuilt at that tree; default quick remains
99.3 t/s.

**What landed in the WIP patch.**  Port of ruuts' MIT `q4kw-rdna4.cuh` (their `0001` has the same `2xint2` hunk
as our `0001`): lazy in-place Q4_K 16-row repack before graph capture, pure-INT32 Q8_G256 WMMA decode (T<=32)
with per-graph activation cache, 128x128 FP16-WMMA cooperative prefill (T>32), fused gate+up+SwiGLU
prefill/decode.  Only RDNA4 Q4_K weights (`ne0%256=0`, `ne1%16=0`, F32 src1/dst, contiguous, not token_embd /
non-MUL_MAT) are repacked.  Guards added so stock fusions never read repacked layouts: dense pair
(`mul_mat_q_pair`), few-row multi, row-concat, dual-output, `GLU->MMQ down`, and `unary(sigmoid)->MUL->matmul`
Q8_1 (that last one skipped F32 output, the cause of the first garbage-output debugging round).  Cache resets
per graph, persists only across consecutive repacked MUL_MATs (Q/K/V, gate/up), invalidated after any other
node/fused group; cache on/off width-probe hash identical `4c05a2d148849102`.

**Measured (1x R9700, f16 KV, idle, sequential).**  `llama-bench pp512` clean interleaved pair base
1438.4/1453.3 ±1.3 -> Q4KW **1752.8/1753.2 ±1.2 t/s** (+20.6..21.9 %; earlier runs 1641 as box power moved,
237 W at the final pair); `pp2048` 1409.6 ±11.0 -> **1702.8 ±15.7** (+20.8 %); `pp16` 478.5 -> 495.9 (+3.6 %);
quick 4867-token prompt 3480-3510 ms / 1387-1398 t/s -> **2950-2997 ms / 1624-1650 t/s** (-15.2 % prompt time);
quick default temp1.0 eval 1278-1286 ms / 98.75-99.33 t/s -> **1254-1274 ms / 99.70-101.25 t/s** (acceptance
4.06 vs 4.23 because temp-1.0 drafting diverges); quick prompt+eval total ~4790 -> **~4212 ms (-11.5 %)**;
plain `tg128` 37.31 -> 36.13 t/s (-3.2 %; before cache 34.96 / -6.3 %, cache recovered ~2.6 points).

**Numeric / purity.**  `scripts/gate-prefill-logits.sh --family-switch --ab "GGML_CUDA_Q4KW=0"
--candidate-env "GGML_CUDA_Q4KW=1"` on Glimmer Q4_K_XL (`--ctx 2048 --chunks 3 --ub 2048`): **PASS mean KLD
0.000044 / same-top-p 99.609 %**, control same-kernel `-ub 256` 0.000340 / 99.251 % (base PPL 7.8166, control
7.8221); GPU journal clean.  Same-seed greedy f16 text identical (`02b981f1f8ed`); `test-logits-width-probe`
PASS worst maxdiff 0.  The KLD point exercises the FP16-WMMA prefill path; the Q8_G256 decode arithmetic still
owes a decode-width numeric gate and the maintainer a promotion decision (numeric family switch).

**Next.**  Tune Q4KW T=1..8 decode / add multi-projection QKV fusion to remove the ~3 % plain-tg regression;
run decode-width KLD; then re-test q8_0 FA staging row-extent and draft-lattice D2H/sync from 261229.003.

## 261229.009 (r686, wip) -- `glimmer-30b-rdna4-opt` session 2: RDNA4 `MMQ_FEW_MULTI` candidate (f16 quick 98.1→99.1-99.2 t/s), f16/q8 KV diagnosis, next leads

**Campaign only — nothing in the delivery.**  No block, no `patches/` change, no TODO handle.  Work is in
[`archive/work/glimmer-30b-rdna4-opt/`](archive/work/glimmer-30b-rdna4-opt/README.md); WIP patch backups in `patches/` are `0001`
(previous session, unchanged) and new **`0002-mmq-few-multi-rdna4.patch`** (independent of `0001`, applies on
r686).  `~/llama.cpp` `rdna-boosts` @ `8ae973615` working diff = `0001` + `0002`; `build-rocm` rebuilt at that
tree.

**Kept candidate (bit-identical).**  `0002`: extend `ggml_cuda_mul_mat_q_few_multi_supported()` from RDNA3_0-only
to RDNA3_0 or RDNA4 (using `ggml_cuda_rdna_few_waves()`), so the existing `GGML_CUDA_MMQ_FEW_MULTI` shared launch
fuses Glimmer's Q/K/V (`n=3`) and FFN gate/up (`n=2`) at 9..16 columns (census: `mmq_few_multi type=q4_K n=2/3
ncols=16/13/10`; a 4th matrix is not reached because `wqkv_gate` is non-adjacent after attention).  Reporter quick
(f16 KV, temp 1.0, idle 1x R9700): default `p_cum=0.3` multi off 1294.45 ms / 98.11 t/s -> on **1281.63 ms /
99.09 t/s** (repeat 1279.75 / **99.24**), acceptance unchanged (4.23, 97/175); fixed-width `p_cum=0`: off
1313.48/1315.94 (96.69/96.51) -> on **1288.52/1289.81 (98.56/98.46)**; q8_0 fixed-width 89.56 -> **90.43**
(default 88.01 -> 88.31).  Same-seed greedy f16 text identical on/off (`02b981f1f8ed`), width probe PASS; pp9/16/512
multi off->on 284.28/484.60/1451.49 -> 288.25/490.58/1452.56 t/s (no regression; the old gfx1201 multi trial quoted
in `INVARIANTS.md` did not reproduce with the current wide kernel).  `max_waves=12` regressed fixed-width f16
(1293.7/1296.1 vs 1288.5/1289.8 ms) and was reverted to 9.

**Findings.**  (a) Fused gate+up+SwiGLU for few-row WMMA is low-value: the GLU kernel is only ~1.6 ms (+ ~1.6 ms
q8_1 form) in the 585 ms n=64 generation kernel window (~0.5 %).  (b) Lead 2 correction: the
`fattn_stage_try_get` false warning is logged on the first capturing call even when the arena already fits (arena
16 MiB vs ~9 MiB per-layer request), and q8_0 actually runs its staging conversion (1606 `dequantize_block_q8_0_f16`
calls for 803 FA ops); `GGML_CUDA_GRAPH_MAX_TOKENS=8` did not help q8 (88.68 vs 88.64 t/s).  The q8 cost is
per-step conversion over full `n_ctx` + FWHT writes, not a missing arena.  (c) f16 KV's +11 % temp-1.0 quick win
is partly greedy-draft workload divergence (175 vs 192 draft tokens); fixed-width `p_cum=0` still +7.8 % (1317 vs
1419 ms), plain tg128 only +1.5 % (37.28 vs 36.74 t/s).  (d) `TEMP=0` exported to the child breaks ROCm
(`hipStreamCreateWithFlags` OOM); `scripts/quick.sh` now passes `env -u TEMP` to the child.  (e) Gap trace: ~4 ms
one-time first capture, ~1.1 ms/step draft-lattice D2H boundary before `ain_batch`, ~0.3 ms/step softcap boundary;
the many ~4 us gaps are profiler/dispatch overhead.

**Not implemented / next.**  Cloned the MIT `ruuts/muse-glimmer-1.5-r9700` reference (their `0001` has the same
`2xint2` hunk as our `0001`, plus Q4KW in-place repack + coalesced INT32-WMMA decode/prefill, custom FA, norm
Q8_G256 producer, top-k).  Next: port Q4KW repack + decode as a gated WIP numeric arm (target 520-567 GB/s);
narrow q8_0 FA staging conversion to attended rows (SWA 2048 / active `n_kv`) to close the q8 gap without VRAM;
profile the draft-lattice D2H/sync; then their FP16-WMMA prefill (pp512 1452 -> ~1800 target).

## 261229.008 (r686, wip) -- `glimmer-30b-rdna4-opt` session 1: f16 KV +11 % on Glimmer+DFlash2, bit-identical mmq-few Q4_K 2xint2 + q8_1 cache candidate

**Campaign only — nothing in the delivery.**  No block, no `patches/` change, no TODO handle.  Work is in
[`archive/work/glimmer-30b-rdna4-opt/`](archive/work/glimmer-30b-rdna4-opt/README.md) with WIP patch backups in `patches/`.

**Measured on r686 (`~/llama.cpp` `rdna-boosts` @ `8ae973615`, 1x R9700, gfx1201, idle box).**  Reporter quick
arm (`scripts/quick.sh`, 4867-token prose, n=128, `--spec-draft-n-max 15`): q8_0 KV **87.8 t/s**, f16 KV
**97.6 t/s** (+11 %, draft 262→207 ms; the q8_0 run hits the staged-FA-in-capture warning and reads K/V natively).
`llama-bench pp512` 1451-1453 t/s (J cap 64/96/112/128 = 1378/1268/1302/1453 → 128 best); plain tg128 36.8-37.2
t/s.  Metric profile: target verify dense Q4_K GEMMs ≈73 % of generation kernels at ~450-460 GB/s effective
(peak ~604), draft+FA+norms ≈25 %, ~2-3 ms/step host gap.  `p_cum=0` / `n_max 7` / `n_max 3` all lost to the
default (`94.3 / 85.8 / 81.6` t/s).

**Candidate patch (bit-identical).**  `patches/0001-mmq-few-q4k-2xint2-q8-cache.patch`: RDNA4 Q4_K `2xint2`
half-warp loader in `mmq_few_wmma_vec_dot_q45_K` + reuse the context's existing `q8_1_cache` (layout tag 2) for
few-row WMMA `src1_q`; reporter quick f16 97.63→**98.66 t/s** (q8_0 88.48), acceptance counts unchanged,
`test-logits-width-probe` PASS worst maxdiff 0.  `~/llama.cpp` `build-rocm` is built at this tree (working diff
is that patch only).  Experimental snapshot (few-WMMA 3..8 + RDNA4 Q4_K VDR4 default + pure-greedy backend
sampling) saved as `patches/2026-12-29-experimental-few3wide-vdr4-sampling.patch`: changes text / breaks W=1..2
width purity; NWARPS 8/16 regressed (98.5→92.1 t/s) and `-bs` was slower (1295 vs 1274 ms) — all rejected/parked
with numbers.

**Next leads.**  Adapt ruuts' MIT RDNA4 Q4_K Q4KW INT32-WMMA decode + MALL FP16-WMMA prefill kernel suite
(520-567 GB/s target, 1588-1798 t/s pp512) as a gated numeric arm; extend `MMQ_FEW_MULTI` to RDNA4 + 4 matrices
and fuse gate+up+SwiGLU; pre-grow the FA staging arena so q8_0 matches f16; profile the ~2-3 ms/step host gap.
## 261229.007 (r689) -- release actions: `v20-96585a55b-r689` tagged/pushed, fork `rdna-boosts` refreshed; container publish owed

**Release state.**  Integration commit `d13287ca445af5ac942b35d8905a0b388d9ba28d` on `main` tagged annotated
**`v20-96585a55b-r689`** (tag object `388d2b70458781c24d8897e77a92e305acd24f44`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r689` -> `d13287ca` / `388d2b70`).  The tag sits
on the integration commit (parent: PR #685 merge commit `1d82654684cabf29aa0e8a7fc1a8d42e9854806f`); this
post-release records commit follows it on `main`.  `release.json` = `v20-96585a55b-r689` (base `96585a55b`,
base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree `50c5574817dd1be6fc22eb97dcdbe73907f8d0ba`, tip
`236bc7cb9`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `50c5574817dd1be6fc22eb97dcdbe73907f8d0ba` == `release.json.tree`; applied tip `236bc7cb9` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`a466447e2 -> 236bc7cb9`, personal fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` confirms `236bc7cb9148ab7f80ed32597595229258fc5b31`; `git ls-remote` agrees.  `--gates` PASS:
`check-shlib-symbols.sh` 16/16, coherence, canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; journal
clean.  `~/llama.cpp` left on branch `rdna-boosts` at `236bc7cb9` (tree
`50c5574817dd1be6fc22eb97dcdbe73907f8d0ba`), `build-rocm` built at that tree; the eval branch `pr685-eval` and
`~/llama-fold-r689` remain as history only.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r689` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `ed85eb63991a`; missing
`full-rocm-10.2-v20-96585a55b-r689`, `rocm-10.2-v20-96585a55b-r689` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag; re-run
`--verify-only` after it reports pushed.

## 261229.006 (r689) -- PR #685 integrated (block `0012`): equal-length non-causal sequences share one ubatch on the iSWA KV cache (`-np N --no-kv-unified` DFlash draft blocks take one pass); release `v20-96585a55b-r689` prepared

**Assessment (contributor PR #685, `@briansp2020`, base r684; applied on r688).**  One patch (+21/-1, 3 files):
`llama_batch_allocr::seqs_equal(n_ubatch)` (`src/llama-batch.cpp`/`.h`, block `0012`) returns true when the batch
holds at least two sequence sets, every set is a singleton sequence id (no coupled token), every sequence has the
same token count, and the whole batch fits one ubatch; `llama_kv_cache_iswa::init_batch()` then takes
`split_equal(n_ubatch, !unified, 0)` instead of `split_seq(n_ubatch)` for an `embd_all` batch on a non-unified iSWA
cache.  `split_equal` keeps each sequence whole in one ubatch, so the draft blocks of several server slots
(DFlash/DFlash2 under `-np N --no-kv-unified`) run as ONE drafter pass instead of one per slot; a unified cache
already went through in one pass.  Every other batch (unequal lengths, coupled token, one sequence, wider than
`n_ubatch`) keeps the per-sequence split.  Host-side batching only: no kernel, no arithmetic expression or layout
change.  The plain `llama_kv_cache::init_batch()` keeps its split (no measured drafter there; disclosed, left
alone).  **Claims reproduce on gfx1201** (1x R9700, ROCm 10.2, Glimmer 1.5 30B Q4_K_XL + DFlash2 Q4_K_M, q8_0 KV,
64K/slot, the PR's `multi.py`, deterministic repeated runs, journals clean): 1 slot greedy n7 byte-identical
(`20e7f3e5f5`, 1400/2036 accepted, 53.8 -> 53.6 ms, inert); 2 slots step 60.2 -> 53.4 ms sampled n7 seed1500
(-11.3 %, 67.2 -> 73.0 t/s/slot), 68.0 -> 61.7 ms greedy n7 (-9.3 %), 63.5 -> 60.1 ms greedy n-max 3 (-5.4 %,
text identical `148300076b`), 67.2 -> 68.1 ms greedy n-max 15 (**+1.3..1.5 %**; the PR's gfx1100 single run read
-1.5 %, disclosed); 4 slots 107.3 -> 91.2 ms sampled n7 (-15.1 %), 136.2 -> 119.5 ms greedy n7 (-12.3 %, accepted
5787 -> 5809 of 7200, matching the PR's 5809), 92.3 -> 79.2 ms greedy n-max 3 (-14.2 %).  Multi-slot text moves by
design (a new numerics reference, `GREEDY-PURITY.md` §145); single-slot is the text oracle.

**Findings / adaptations:** (1) added the default-on kill switch `LLAMA_KV_ISWA_EQUAL_BATCH` (`=0` restores
`split_seq`), verified byte-identical to stock on 2-slot greedy n7 (`e1e936565c`, 5941/7010, 68.0 ms vs default
`cf16f54016`, 5957/7047, 61.6 ms); (2) added `tests/test-batch-alloc.cpp` `seqs_equal_predicate` (accept: two
equal-length singleton sets fitting one ubatch + `split_equal` keeps both whole; decline: unequal lengths, wider than
`n_ubatch`, one sequence, coupled token) — 64 tests / 454 assertions, 0 failures; (3) `DIAGNOSTIC.md` /
`ENVIRONMENT.md` §78 and `GREEDY-PURITY.md` §145, no numeric-defaults row (host batching, no prefill-logit change;
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**); (4) **pre-existing finding reported, not fixed:**
`scripts/gate-server-arms.sh` cannot run its Flash-Next arms on this box (hard-coded
`.../Flash-Next/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf` missing; the file lives under `shared/` with a symlink in
`GSQ-RCO-IQ3_S/`), and its `35b10` baseline is stale on stock r688 and this tree alike (`0.82857 / a326ff3bdb3b`
both slots vs recorded `0.59559 0.60000 / 10050d7d1b2f df3deb00c56b`); this PR leaves that arm identical
(stock == PR).  Left for the maintainer as a separate decision.

**Integration.**  PR merged into `main` (`1d82654684cabf29aa0e8a7fc1a8d42e9854806f`) for the formal merged-PR acknowledgement; submission archived
whole at `archive/work/pr-685-drafts-one-pass-r684/` (no stub) with `RESOLUTION.md`.  Change folded into block
`0012` (`scripts/fold-into-blocks.py`, owner = last old block touching `llama-batch.cpp`, `llama-batch.h`,
`llama-kv-cache-iswa.cpp` = `0012`; explicit owner for `tests/test-batch-alloc.cpp` = `0012`, no old block touched
it); every untouched rung preserved.  Patches regenerated (`0012`..`0300` + net); `release.json` derived
`v20-96585a55b-r689` (base `96585a55b`, tree `50c5574817dd1be6fc22eb97dcdbe73907f8d0ba`, tip `236bc7cb9`, 20
official + `0300` = 21 default blocks, 0 optional).

**Validation (tree `50c5574817dd1be6fc22eb97dcdbe73907f8d0ba`, derived tip `236bc7cb9`, release
`v20-96585a55b-r689`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace
OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn 0,
credit 66 handles / 265 rows / 0 debt, numeric register 84 rows); `check-credit.sh` PASS; `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gpu-faults.sh` clean;
`gate-optional-build.sh` SKIP (0 optional).  Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**.
Coherence: gfx1201 Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer + 3-GPU tensor), gfx1100 9B
`116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6` and 9B `116 chars sha=0fcee4c7c9cb`.  MTP
four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, canonical penalties,
`draft-mtp n3` vs none): `none == draft-mtp` all axes R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C
`12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462; rates
112.4->212.7 / 110.2->199.4 / 112.7->236.6 / 113.2->253.9 t/s.  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8`
rc 0 (TG 97.87 / 305.72 / 433.21 t/s).  Block-0012 gates: `gate-ckpt-reuse.sh` PASS (keep 3, created 5<8, A1-A4
text identical, journal clean); `gate-state-pipe.sh` PASS (pipe/copy0/pipe1/read1/banded/banded0 5/5 cycles
byte-identical to sync, journal clean); `gate-seqpar.sh` PASS (OFF base recorded from the pre-change r688 tree;
ON==OFF `c2179b4c31a2`, KLD -0.000000 / 99.990 %, `-sm relaxed-tensor` engages, journal clean).
`gate-dflash2-adaptive.sh` PASS (greedy `178f9fae450f` on==off, sampled gain 1.1969x, two-slot smoke clean,
journal clean); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (plain==draft-mtp 3-device tensor: q8_0
`94d1f9071ec4`, bf16 `9fde951db8b9`).  Cross-arch whole-set `all` builds rc 0 at tree `50c55748` on gfx1100
(`fingon`) and gfx1151 (`halo`); `test-batch-alloc` 64 tests / 454 assertions, 0 failures on all three boxes; GPU
journals clean on soar/fingon/halo.  Gate evidence recorded on tree `50c55748` for all of the above.

**Records.**  `patches/README.md` 261229.006; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §78; `scripts/numeric-defaults.tsv` unchanged (84 rows, no new row); `GREEDY-PURITY.md` §145; `INVARIANTS.md` r689; `CONTRIBUTORS.md` PR #685;
`MANIFESTS.md` verification row; `benchmarks/2026-12-29-pr685-drafts-one-pass.md`;
`archive/work/pr-685-drafts-one-pass-r684/` with `RESOLUTION.md`; `wip/CAMPAIGNS.md` archive entry.

## 261229.005 (r688) -- release actions: `v20-96585a55b-r688` tagged/pushed, fork `rdna-boosts` refreshed; container publish owed

**Release state.**  Integration commit `79e70ee709779b16df8754a6a66b895cd9084c63` on `main` tagged annotated
**`v20-96585a55b-r688`** (tag object `92f5e527d4a4c79d868a3d2d595c03db2d119bcb`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r688` -> `79e70ee7` / `92f5e527`).  The tag sits
on the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r688` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae`, tip `a466447e2`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae` == `release.json.tree`; applied tip `a466447e2` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`ee902e039 -> a466447e2`, personal fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts --jq
.commit.sha` confirms `a466447e202b9b586cee9689203b82b6012878e4`; `git ls-remote` agrees.  `--gates` PASS:
`check-shlib-symbols.sh` 16/16, coherence, canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; journal
clean.  `~/llama.cpp` left on branch `rdna-boosts` at `a466447e2` (tree
`7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae`), `build-rocm` built at that tree; the eval branch `pr684-eval` and
`~/llama-fold-r688` remain as history only.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r688` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `558cd774ea88`; missing
`full-rocm-10.2-v20-96585a55b-r688`, `rocm-10.2-v20-96585a55b-r688` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag; re-run
`--verify-only` after it reports pushed.

## 261229.004 (r688) -- PR #684 integrated (block `0000`): Q8_0 K/V tile loader converts int8 to f16 with `v_perm_b32` on RDNA3/RDNA3.5/RDNA4 (bit-identical); release `v20-96585a55b-r688` prepared

**Assessment (contributor PR #684, `@briansp2020`, base r683; applied on r687).**  One file,
`ggml/src/ggml-cuda/fattn-tile.cuh` (+63/-20): on HIP RDNA3/RDNA4 targets the Q8_0 K/V tile loader replaces the
per-element int8 -> f16 conversion with `v_perm_b32` (byte ^ 0x80 under constant byte 0x64 = exact f16
`1024 + (q + 128)`; one packed `__hsub2` of 1152 recovers exact `q` for two values at once), `bool c_perm` threaded
through the tile loader/iter/kernel, host `fattn_tile_kernel()` selecting the perm kernel from
`GGML_CUDA_FA_TILE_PERM` (default on, `=0` restores; the Q8_0 tile kernels compile twice on HIP).  **Exactness**
holds analytically (`1024..1279` has ulp 1 and subtract 1152 is exact, so `d2 *` has the same operands/same bits)
and empirically: **claims reproduce** on gfx1201 (Qwen3-Coder-30B-A3B Q4_K_M, 1 GPU, q8_0 KV, `tg128 @ d32768`, 3
interleaved `-r 3 -t 8` pairs: off 94.48/94.82/94.68 -> on **96.97/97.50/97.71 t/s, +2.9 %** against the PR's
+3.2 %); exact-fallback KLD A/B vs `GGML_CUDA_FA_TILE_PERM=0` (Qwen3.6-35B-A3B UD-Q4_K_M, `--kv q8_0 --ctx 512
--chunks 8 --ub 8`, pin `ROCBLAS_USE_HIPBLASLT=0`): gfx1201 **0.000000 / 100.000 %** (base PPL 6.2162), gfx1100
**-0.000000 / 100.000 %** (6.2108), gfx1151 **-0.000000 / 100.000 %** (6.2168); greedy text identical on/off on
all three (4B q8_0 KV; 35B q8_0 KV 14K prompt `787 chars sha=22eb4bc39cd1`); `FLASH_ATTN_EXT` **8185/8185**
gfx1201 in both arms (879 q8_0 cases incl. 79 sparse `n_kv_max > 0`) and **8121/8121** gfx1100/gfx1151 default
(q8_0 subset 876/876 both arms); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %.  **Findings /
adaptations:** (1) the PR text said RDNA3/RDNA4 and it ran gfx1201 only (gfx1100 compiled only), but `RDNA3`
covers `__GFX11__` including RDNA3.5/gfx1151 -- both other delivery arches were built at the release tree and
validated, and the scope is documented RDNA3/RDNA3.5/RDNA4; (2) non-RDNA3/4 HIP targets still instantiate a
duplicate `c_perm=true` Q8_0 kernel (inner guard compiles the new conversion out -- identical device code,
compile-time only), left unmodified so the shipped tree is the validated contributor code; (3) the kill switch is
kept (contributor offered to drop it) per the default-on exact numeric policy despite the extra Q8_0 tile
instantiation on HIP; (4) no new op-matrix cases needed -- existing dense and sparse Q8_0 cases cover both loader
call paths.  No block added, renumbered or retired; no CLI option or `#define`; new kill switch
`GGML_CUDA_FA_TILE_PERM` in `DIAGNOSTIC.md` §8, exact row `r688-fa-tile-q8-vperm`.

**Integration.**  PR merged into `main` (`e4856a2a`) for the formal merged-PR acknowledgement; submission archived
whole at `archive/work/pr-684-q8-tile-vperm-r683/` (no stub) with `RESOLUTION.md`.  Change folded into block
`0000` (`scripts/fold-into-blocks.py`, owner = last old block touching `fattn-tile.cuh` = `0000`); every other rung
tree preserved.  Patches regenerated (`0000`..`0300` + net); `release.json` derived `v20-96585a55b-r688` (base
`96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae`, tip `a466447e2`, 20 official + `0300` = 21 default blocks, 0 optional).

**Numeric / tests.**  Exact row `r688-fa-tile-q8-vperm` (gfx1201/gfx1100/gfx1151 0.000000 or -0.000000 /
100.000 %; base PPL 6.2162 / 6.2108 / 6.2168), `GREEDY-PURITY.md` §144, `INVARIANTS.md` r688.

**Validation (tree `7a8a6e42f4c54b09d4b8a3eeda640139fbbcafae`, derived tip `a466447e2`, release
`v20-96585a55b-r688`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 66 handles / 264 rows / 0 debt, numeric register 84 rows); `check-credit.sh` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gpu-faults.sh` clean; `gate-optional-build.sh` SKIP (0 optional).  Exact-fallback KLD A/B `r688-fa-tile-q8-vperm` 0.000000 / 100.000 % (base PPL 6.2162); canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `test-backend-ops -o FLASH_ATTN_EXT` 8185/8185 gfx1201 both arms, 8121/8121 gfx1100/gfx1151 (q8_0 876/876 both arms).  Coherence: gfx1201 Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer + 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`.  MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `draft-mtp n3` vs none): `none == draft-mtp` all axes R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462.  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0.  Cross-arch whole-set `all` builds rc 0 at tree 7a8a6e42 on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journals clean on soar/fingon/halo.  Gate evidence recorded on tree 7a8a6e42 for all of the above.

**Records.**  `patches/README.md` 261229.004; `DIAGNOSTIC.md` §8; `scripts/numeric-defaults.tsv` row `r688-fa-tile-q8-vperm`; `MANIFESTS.md` verification row; `CONTRIBUTORS.md` PR #684; `INVARIANTS.md` r688; `GREEDY-PURITY.md` §144; `benchmarks/2026-12-29-pr684-q8-tile-vperm.md`; `archive/work/pr-684-q8-tile-vperm-r683/` with `RESOLUTION.md`; `wip/CAMPAIGNS.md` archive entry.

## 261229.003 (r687) -- release actions: `v20-96585a55b-r687` tagged/pushed, fork `rdna-boosts` refreshed; container publish owed

**Release state.**  Integration commit `fb89a1396f39f5969e6eee3601d8c247a9f2b647` on `main` tagged annotated
**`v20-96585a55b-r687`** (tag object `10f77734a3263f084a8ee0f9c06de75ddfaf7bf1`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r687` -> `fb89a1396` / `10f77734a`).  The tag sits
on the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r687` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`c4ed3ea7f53dcf2842bccda232ea7fe383247636`, tip `ee902e039`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `c4ed3ea7f53dcf2842bccda232ea7fe383247636` == `release.json.tree`; applied tip `ee902e039` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`8ae973615 -> ee902e039`, personal fork only); `gh api repos/stew675/llama.cpp/branches/rdna-boosts` confirms
`ee902e0392df898cc3cb09b2ff296c42e9aa2b02`.  `--gates` PASS: `check-shlib-symbols.sh` 16/16, coherence,
canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; journal clean.  `~/llama.cpp` left on branch
`rdna-boosts` at `ee902e039` (tree `c4ed3ea7f53dcf2842bccda232ea7fe383247636`), `build-rocm` built at that tree;
the working branch `r687-work` and `~/llama-fold-r687` remain as history only.

**Validation.**  Tree `c4ed3ea7f53dcf2842bccda232ea7fe383247636` (derived tip `ee902e039`, release
`v20-96585a55b-r687`): `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK,
closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit
66 handles / 263 rows / 0 debt, numeric register 83 rows); `check-credit.sh` PASS; `check-gen-docs.sh` OK;
`check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gpu-faults.sh` clean
on soar/fingon/halo; `gate-optional-build.sh` SKIP (0 optional).  Gate 84 PASS on gfx1100 (`fingon`, full matrix
incl. iq4_nl + op matrix **8121/8121**) and gfx1201 (inertness; op matrix **8185/8185**); gate 50 default PASS on
gfx1100 (`Q5K=0 FA=0 IQ4=0`).  Prefill-logit: canonical gfx1201 **0.000000 / 100.000 %**; gfx1100 Glimmer q8_0
family-switch ub1024 0.000417 / 98.827 %, ub8 0.000439 / 98.824 %, **ub16 0.000428 / 98.431 %** (control
0.000536 / 99.216 %, base PPL 4.7906), **ub48 0.000344 / 99.608 %** (control 0.000462 / 99.608 %, base PPL
4.7790).  Coherence gfx1201 Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer + 3-GPU tensor), gfx1100 9B
`116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; MTP four-axis Protocol A (Qwen3.6-35B-A3B
UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, draft-mtp n3 vs none): `none == draft-mtp` all axes (R `2410a21f3f75`,
P `4ee8cc6513e5`, C `cc067c8ccfd9`, K `5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462);
`llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0; cross-arch whole-set `all` builds rc 0 on gfx1100
(`fingon`) and gfx1151 (`halo`) at tree c4ed3ea7.  Evidence recorded on tree `c4ed3ea7f53dcf2842bccda232ea7fe383247636`
for validate-set, gate-rdna3-gqa16-attn, gate-prefill-logits, coherence, mtp-four-axis, batched-bench, cross-arch,
gate-rdna3-text-escapes, check-shlib-symbols, check-gen-docs, check-credit, check-offline-tests and
check-gpu-faults; logs under `~/.cache/rdna-boosts/gates/r687/`.  CI on the push/tag: `Validate delivery set` on
`main` and tag `v20-96585a55b-r687` and `Release patch set v20-96585a55b-r687` all completed successfully.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r687` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `0960c63ddfa9`; missing
`full-rocm-10.2-v20-96585a55b-r687`, `rocm-10.2-v20-96585a55b-r687` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) builds and pushes them from the tag; re-run
`--verify-only` after it reports pushed.

## 261229.002 (r687) -- PR #683 integrated (block `0016`): RDNA3_0 split-key attention serves short-read batches up to 48 tokens (was 8); release `v20-96585a55b-r687` prepared

**Assessment (contributor PR #683, `@briansp2020`, base r681/r682; applied on r686).**  One constant: `P3_MAXQ_DEC`
8 -> 48 in `ggml/src/ggml-cuda/fattn-prefill-rdna3.cu` (kernel unchanged; comments only), so the RDNA3_0 head-128
GQA-16 split-key attention path (`p3_decode`, Q8_0 and opt-in iq4_nl K/V) serves Q=9..48 batches that previously
took the generic kernel, while prefill stays Q>=192 and 49..191 stays generic.  **Claims reproduce** on gfx1100
(`fingon`, ROCm 10.2, Glimmer 1.5 30B UD-Q4_K_XL, q8_0 KV): single-pass `llama_process` (ms, median of 30 timed
repeats; stock r686 -> patched; P=2K/16K/48K) 9 tokens 32.8/38.6/49.7 -> **29.2/30.8/33.7**, 16 tokens
33.8/39.7/51.0 -> **31.2/33.5/37.3**, 24 tokens 56.6/63.9/76.7 -> **55.2/58.4/63.9**, 32 tokens 56.9/65.7/78.5 ->
**56.2/60.5/67.3**, 48 tokens 72.5/83.2/95.3 -> 71.5/**78.0/88.3**, 8 tokens and 64..191 flat (the 64-token
crossover / 96-token loss reproduce as flat-to-small); `test-backend-ops -o FLASH_ATTN_EXT` 8103/8103 pre-change
and **8121/8121** gfx1100 / **8185/8185** gfx1201 with the added cases.  **Findings / adaptations:** (1) the PR's
`test-logits-width-probe` PASS is the unchanged W=1..8 band and is vacuous for the new 9..48 reach (the model's
other kernels already use width bands at 9 and 17), so integration adds op-matrix cases at Q=9/16/32/48 (packed
finite-bias+hole and derived masks, both KV types, KV-cache layout; multi-stream 16) and records the new reaching
widths as `r687-dec-attn-rdna3-ub16`/`-ub48` in `scripts/numeric-defaults.tsv`; (2) the scratch is
`n_parts * nelements(dst)` floats (~1.5 MiB/token, ~72 MiB at 48 on Glimmer's 32 query heads), a per-graph VMM pool
transient, disclosed and accepted; (3) RDNA3_0 only, inert on gfx1201/gfx1151, W=1..8 byte-for-byte unchanged; the
contributor's server table was not re-run (the pass timings above are its mechanism).  No block added, renumbered
or retired; no CLI option, env var, `#define` or default added.

**Integration.**  PR merged into `main` (`7eca3b4e`) for the formal merged-PR acknowledgement; submission archived
whole at `archive/work/pr-683-attn-dec48-gfx11-r682/` (no stub) with `RESOLUTION.md`.  Change folded into block
`0016` (`fold-into-blocks.py`): `ggml/src/ggml-cuda/fattn-prefill-rdna3.cu` (constant + comments) and
`tests/test-backend-ops/attention.cpp` (18 short-read cases).  Patches regenerated (`0016`..`0300` + net);
`release.json` derived `v20-96585a55b-r687` (base `96585a55b`, tree
`c4ed3ea7f53dcf2842bccda232ea7fe383247636`, tip `ee902e039`, 20 official + `0300` = 21 default blocks, 0 optional).

**Numeric / tests.**  Family-switch points on gfx1100 (Glimmer 30B Q4_K_XL, q8_0 KV, pin `ROCBLAS_USE_HIPBLASLT=0`,
`--family-switch --ab "GGML_CUDA_DEC_ATTN_RDNA3=0 GGML_CUDA_PP_ATTN_RDNA3=0"`): ub1024 0.000417 / 98.827 %
(control 0.000420 / 98.827 %), ub8 0.000439 / 98.824 % (control 0.000517 / 98.824 %), **ub16 0.000428 / 98.431 %**
(control 0.000536 / 99.216 %, base PPL 4.7906), **ub48 0.000344 / 99.608 %** (control 0.000462 / 99.608 %, base
PPL 4.7790) -- all PASS.  Rows `r687-dec-attn-rdna3-ub16`/`-ub48`; `GREEDY-PURITY.md` §143; `INVARIANTS.md` r687.

**Validation (tree `c4ed3ea7f53dcf2842bccda232ea7fe383247636`, derived tip `ee902e039`, release
`v20-96585a55b-r687`).**  `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 66 handles / 263 rows / 0 debt, numeric register 83 rows); `check-credit.sh` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt); `check-gpu-faults.sh` clean; `gate-optional-build.sh` SKIP (0 optional).  Gate 84 PASS on gfx1100 (`fingon`, full matrix incl. iq4_nl + op matrix 8121/8121) and gfx1201 (inertness; op matrix 8185/8185); gate 50 default PASS on gfx1100 (`Q5K=0 FA=0 IQ4=0`, q5_K/FA hsk256/iq4_nl op subsets).  Prefill-logit: canonical gfx1201 **0.000000 / 100.000 %**; gfx1100 Glimmer q8_0 family-switch ub1024 0.000417 / 98.827 % (control 0.000420 / 98.827 %), ub8 0.000439 / 98.824 % (control 0.000517 / 98.824 %), **ub16 0.000428 / 98.431 %** (control 0.000536 / 99.216 %, base PPL 4.7906), **ub48 0.000344 / 99.608 %** (control 0.000462 / 99.608 %, base PPL 4.7790).  Coherence: gfx1201 Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1-GPU layer + 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`.  MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, draft-mtp n3 vs none): `none == draft-mtp` all axes R `8910 2410a21f3f75`, P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`; acceptance 0.75801 / 0.71993 / 0.87874 / 0.99462; rates 112.7->212.2 / 110.2->199.6 / 112.5->236.6 / 112.6->259.6 t/s.  `llama-batched-bench` `-npp 16 -ntg 32 -npl 1,4,8` rc 0.  Cross-arch whole-set `all` builds rc 0 at tree c4ed3ea7 on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU journals clean on soar/fingon/halo.  Gate evidence recorded on tree c4ed3ea7 for all of the above.

**Records.**  `patches/README.md` 261229.002; `DIAGNOSTIC.md` / `ENVIRONMENT.md` §8; `MANIFESTS.md` gate 84;
`CONTRIBUTORS.md` PR #683; `benchmarks/2026-12-29-pr683-attn-dec48.md`; `archive/work/pr-683-attn-dec48-gfx11-r682/`
with `RESOLUTION.md`; `wip/CAMPAIGNS.md` archive entry.

## 261229.001 (r686) -- release actions: `v20-96585a55b-r686` tagged/pushed, fork `rdna-boosts` refreshed; container publish owed

**Release state.**  Integration commit `0c071526a7e04d63498bcc832fbda41592f6da90` on `main` tagged annotated
**`v20-96585a55b-r686`** (tag object `8dd0d9a8ce63c3244f734b4a9bd1c08fb21b0c68`) and pushed to `origin main` + tag
(`git ls-remote origin refs/heads/main refs/tags/v20-96585a55b-r686` -> `0c071526a` / `8dd0d9a8`).  The tag sits
on the integration commit; this post-release records commit follows it on `main`.  `release.json` =
`v20-96585a55b-r686` (base `96585a55b`, base_tree `df62369cce6e7bd3ca402a48988487746f25455c`, tree
`018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`, tip `8ae973615`, 20 official + `0300` = 21 default blocks, 0 optional).

**Personal fork.**  `scripts/fork-refresh.sh --build --gates --push --yes`: strict 21/21 apply at `96585a55b`;
applied tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5` == `release.json.tree`; applied tip `8ae973615` ==
`release.json.tip`; force-with-lease push to `git@github.com:stew675/llama.cpp.git` `rdna-boosts`
(`618f3e75a -> 8ae973615`, personal fork only); `git ls-remote origin refs/heads/rdna-boosts` confirms
`8ae973615832ab1763617146f3421ce9c11aba1d`.  `--gates` PASS: `check-shlib-symbols.sh` 16/16, coherence, canonical
`gate-prefill-logits.sh` **0.000017 / 99.922 %**; journal clean.  `~/llama.cpp` left on branch `rdna-boosts` at
`8ae973615` (tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`), `build-rocm` built at that tree; the local WIP
branch `wip/nemochonk-followup-r685` and `~/llama-recut-r686` remain as history only.

**Validation.**  Final `scripts/validate-set.sh` PASS on the r686 set (strict 21/21 fresh-tarball apply, tree match,
whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 8 new envs,
hub churn 2 code headers, credit 66 handles / 262 rows / 0 debt, numeric register 81 rows); `scripts/check-credit.sh`
PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-gpu-faults.sh` clean.  Gate evidence recorded
on tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5` for: `gate-nemochonk-decode` (gate 91, 39 checks),
`gate-nemochonk-prefill` (gate 93, single-GPU arms + W2 censuses + 3 KLD points; 2-device tensor arms SKIP on the
1-GPU `radix` box with the device count printed), `gate-prefill-logits` (canonical 0.000017 / 99.922 %, decode-width
`--ub 1` 0.000518 / 98.925 %, top-k exact points 0.000000 / 100.000 %), `gate-host-pool` 64/64 (`83d058e8af9c`),
`gate-moe-residency-repro` (one text `86b796d314e3`), `gate-moe-devremap-partial` (25 checks, `16c01822b96f`),
`coherence` (Qwen3.5-4B Q8_0 `7e6229b260f6`, NemoChonk 32K/131K anchors `a72574d9fb01`/`8b1fde871b3a`),
`mtp-four-axis` (Protocol A Qwen3.6-35B-A3B UD-Q4_K_M `-n 3000`: `none == draft-mtp` on R/P/C/K, prose acceptance
0.75980), `batched-bench` (`-npp 16 -ntg 32 -npl 1,4,8` flat vs all-off), `cross-arch` (`fingon` gfx1100 build rc 0
+ 9B `0fcee4c7c9cb`; `halo` gfx1151 build rc 0 + 4B `7e6229b260f6`; both tree `018ea339`, default == all-off),
`check-shlib-symbols`, `check-gen-docs`, `check-credit`.  Details in 261228.035; all logs under
`~/.cache/rdna-boosts/gates/r686/`.

**Containers (owed).**  `scripts/build-containers.sh --verify-only` immediately after the tag reported
`3 missing, 0 stale, 0 module-coverage, 0 unverifiable, 3/6 present` for `v20-96585a55b-r686` (present
`full-rocm-10.2`, `full-rocm-10.2-96585a55b`, `rocm-10.2`, `latest` at digest `b901b05ba5ab`; missing
`full-rocm-10.2-v20-96585a55b-r686`, `rocm-10.2-v20-96585a55b-r686` and module coverage of the release-tagged full
image).  The off-host `radiance` worker (`scripts/container-watch.sh`) picked up the tag at 00:00:01 (after aborting
the r685 build as superseded) and is building/pushing it; re-run `--verify-only` after it reports pushed.

## Archive index — days before today

| day | entries | ids | file |
|---:|---:|---|---|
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
