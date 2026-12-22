# RESOLUTION — PR #586, hybrid n-gram + draft-mtp* EMA arbiter, promoted r600

**Status: PROMOTED (2026-12-22, r600).**  Contributor PR #586 (`@zhq445078388`, `yikuaier
<445078388@qq.com>`) adds a default-on cost-aware EMA arbiter (`LLAMA_SPEC_HYBRID_ARBITER=0` kill
switch) in `common/speculative.cpp` for chains that enable both an n-gram speculator and
`draft-mtp`/`draft-mtp-adaptive`.  It compares draft-length-bucketed expected accepted n-gram tokens
(1.05x draft-skip bonus) against MTP's per-position acceptance EMA, keeps the n-gram candidate as a
fallback if MTP returns nothing, and probes skipped n-gram hits every 16 steps.  It is inactive for
single-drafter configs.

**Assessment.**  Sound and accurate on this box: on Qwen3.8-27B UD-Q4_K_XL (1 GPU, embedded MTP,
`-n 400`) legacy `ngram-simple,draft-mtp` reads 79.9 t/s (code) / 61.0 (prose) against pure MTP's
87.8 / 67.8; the arbiter default reads 87.3 / 66.8 (+9.3 % / +9.5 % over legacy) with identical
greedy text pure/off/default.  On `ngram-mod` nm45 + `draft-mtp-adaptive` recall the default keeps
the recall win (382.4 vs 380.9 t/s; `ngram_wins=6`) and all arms read one text.  The contributor's
Windows 11 / ROCm 10.0 numbers remain theirs.

**Integration adaptations.**  (1) Added `COMMON_SPECULATIVE_TYPE_NGRAM_V2` to the n-gram-family
detector (the submission predates the r597 `ngram-v2` delivery) and raised `MAX_POS` 16 -> 64 so the
default `ngram-v2` (63) / `ngram-mod` (64) draft widths are covered; block `0014` carries the enum
case for closure.  (2) Fixed the submission's `docs/speculative.md` example, which used the removed
`--draft-max` argument, to `--spec-draft-n-max`, included `ngram-v2` in the type list and updated the
preceding "draftless decoding has higher precedence" paragraph.  (3) Removed the duplicate
`#include <cstdlib>` the submission added (`block 0014` already provides it; block `0013` now adds
the single sorted include and block `0014` no longer repeats it).  (4) Added regression gate 75
`scripts/gate-spec-hybrid-arbiter.sh` because the feature is default-on and the text-pure arms alone
would pass vacuously.

**Placement.**  No block created, renumbered or retired: arbiter core in `0013`, the `ngram-v2`
case in `0014`, `docs/speculative.md` in `0017`.  Tree `810f2dcd5f968bc055c5447e36d9aee657daf44a`,
derived tip `add64ceb4`, release `v20-6a72ead81-r600`.

**Validation (Linux gfx1201 / ROCm 10.2).**  `validate-set.sh` PASS; whole-set `all` build rc 0;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4
environment-exempt); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; `gate-spec-purity.sh
--no-probe --no-four-axis` PASS; `gate-spec-hybrid-arbiter.sh` PASS 12/12; MTP four-axis Protocol A
`none == draft-mtp` all axes; `llama-batched-bench -npl 1,4,8` rc 0; coherence 4B `7e6229b260f6` on
1 GPU and 3-GPU tensor; cross-arch builds + coherence on gfx1100 (`fingon`) and gfx1151 (`halo`); GPU
journal clean.  Record: `WORKLOG.md` 261222.035, `INVARIANTS.md` r600, `patches/README.md` 261222.035.
