# PR #704 resolution -- QSA multi-stream prefill query stripping and non-contiguous `INDEXER_TOPK` view strides (r716, 2026-12-31)

**Submission.** Contributor PR #704 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/qsa-multistream-strip-r711`), one patch
`0001-qsa-multistream-strip-r711.patch` (sha256 `a63aed4a9796cecbda6e1499982b1f6c4474f26d5afb460f36222347e88d03a1`,
45 162 B, 5 files, +645/-37), cut against r711, applying cleanly to r712 and r715.  PR merged into
`main` (merge commit `Merge pull request #704 from zhq445078388/wip/qsa-multistream-strip-r711`) and
the submission directory was moved here whole (no stub).

**What it does.**  `qwen4exp_query_strip()` (`src/models/qwen4exp.cpp`, block `0016`) now applies the
`LLAMA_QSA_SCORE_STRIP` (default 1024) prefill query strip when `n_stream > 1` (the non-unified
`-np 2` / `-np 3` shape), under kill switch `LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0` (default ON; also
obeys `LLAMA_QSA_SCORE_STRIP=0`).  Causal block trimming stays single-stream only: the contributor
adds `mctx->get_n_stream() != 1` to `qwen4exp_score_key_limits()`, matching the existing
`qsa_position_prefix()` precondition, so multi-stream strips are scored at full block width and are
mathematically identical to the unstripped scorer.  `lightning_indexer_op_supported()` is probed with
the per-strip `n_query` rather than `n_tps`.  A strip's `q_pos`/`q_col`/`blk_tail` views have the
root's full token count as stream stride, `blk_idx` is a row view, and the F16 4D mask / F32 3D bias
additive views carry the full token stride; `ggml/src/ggml-cpu/ops.cpp` and
`ggml/src/ggml-cuda/indexer-topk.cu` now derive all six strides from `nb[1..3]/element_size` (with
`size_t` indexing) instead of assuming contiguous `s * n_tps`.  Adds
`tests/test-qsa-multistream-strip.cpp` and its `tests/CMakeLists.txt` entry.

**Assessment -- accepted; ideas and fix are sound.**  The non-contiguous stride bug is real on the
multi-stream strip graph and is fixed in both backends; the strip is exact because per-token score
and top-k are independent of other tokens and causal trimming is off for multi-stream.  The test as
submitted mostly mirrored the arithmetic in the test itself; the delivery's polish:
- Extended `tests/test-qsa-multistream-strip.cpp` with a REAL ggml-cpu `INDEXER_TOPK` oracle over the
  production non-contiguous views (derived visibility, F16 4D mask, F32 3D bias) against contiguous
  copies of the same logical inputs; the pre-patch `ops.cpp` fails it (`additive_mode=0`), post-fix
  PASS, `--falsify` RC=1.  The test is a required offline ctest (eight delivery tests).
- Added three strided-view `INDEXER_TOPK` cases to `tests/test-backend-ops/fusion.cpp` (explicit
  owner block `0012`; 14 -> 17 cases) so the GPU backend is compared against the fixed CPU reference.
- Added the presence-only `LLAMA_QSA_SCORE_STRIP_DEBUG` census
  `QSA query strip: n_tps=... n_stream=... strip=... strips=...` in `build_qsa_top_k()` so the strip
  arm is observable without `-lv`; documented the kill switch and diagnostic in
  `DIAGNOSTIC.md`/`ENVIRONMENT.md` §8.
- Added gate **96** `scripts/gate-qsa-multistream-strip.sh` (unit+falsify, op matrix, main and
  tail KLD exactness with strip-census non-vacuity, GPU journal clean).
- Numeric register row `r716-qsa-multistream-strip` (`exact`); credit row in `CONTRIBUTORS.md`.

**Contributor's arms (as submitted; Windows 11, 2x R9700 gfx1201, Flash-Next GSQ-RCO IQ3_S, 131K
`-np 2 -b/-ub 6144`):** `CompBuf 5433.56 -> 5152.06 MiB (-281.50 MiB)`, Arena `39454.4 -> 39594.3
MiB (+139.9)`, slots `60363 -> 60621 (+258)`, zero `low_free_warn`; deterministic single-batch
`n_stream=2 2500+2500` (3 strips `1024+1024+452`) 96-token greedy parity `base == off == on` (seq0
`3ea32686421e8b79...`, seq1 `2b631ceebf2ab368...`); `INDEXER_TOPK` 14/14, `LIGHTNING_INDEXER`
374/374; 3-arch compile audit RC=0 +0 warnings; release UT PASS / falsify RC=1 on Clang++/MSVC/Ninja.

**Independent validation here (tree `cfc84c5a7745bab6d6196026a057281802d5703b`, derived tip
`e609acc08`, release `v20-96585a55b-r716`).**  `validate-set.sh` PASS (strict 21/21 fresh-tarball
apply, tree match, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76, rung 0
unexplained / 0 moved / 1 new env, hub churn 0, credit 67 handles / 280 rows / 0 debt, numeric
register 113 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`) and gfx1151
(`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh` OK; `check-offline-tests.sh`
PASS (4 environment-exempt, new test required); canonical `gate-prefill-logits.sh` **0.000000 /
100.000 %**; gate 96 PASS all three boxes (`INDEXER_TOPK` 17/17, `LIGHTNING_INDEXER` 374/374, main
ub=4096 **-0.000000 / -0.000011 / -0.000012 mean KLD** and tail ub=2050 **0.000000 / -0.000011 /
-0.000012** (gfx1201 / gfx1100 / gfx1151, all 100.000 % same-top-p; the negative readings are the
recorded ROCm cross-arch run floor accepted by the signed exact-row rule), candidate vs base strip
censuses `strip=1024 strips=2` vs `strip=2048/1025 strips=1` non-vacuous); `gate-qsa-multiseq-purity.sh` 21/21; `gate-qsa-topk-regular.sh` PASS; MTP four-axis
Protocol A `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654
8a6a5dbf15cb`, K `2173 b99f18798b64`; rates 113.9->209.8 / 112.1->199.7 / 114.6->232.1 / 115.3->253.2
t/s); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (TG 31.90 / 138.41 / 226.37 t/s);
coherence 4B `111 chars sha=7e6229b260f6` (1-GPU layer/tensor and 3-GPU layer/tensor), gfx1100 9B
`116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `gate-host-pool.sh` 64/64
(`156 chars sha=83d058e8af9c`); `gate-optional-build.sh` SKIP (0 optional); GPU journals clean on all
three boxes.  Contributor's timing table recorded as theirs in
`benchmarks/2026-12-31-pr704-qsa-multistream-strip.md`; `-281.50 MiB` not independently re-timed, the
bit-identity is.

**Records.** `benchmarks/2026-12-31-pr704-qsa-multistream-strip.md`; `patches/README.md` 261231.022;
`INVARIANTS.md` r716; `CONTRIBUTORS.md` PR #704; `WORKLOG.md` 261231.022; `DIAGNOSTIC.md`/
`ENVIRONMENT.md` §8; `scripts/numeric-defaults.tsv` `r716-qsa-multistream-strip`; `MANIFESTS.md`
gate 96; `scripts/README.md`; `scripts/check-offline-tests.sh`; `wip/CAMPAIGNS.md`.
