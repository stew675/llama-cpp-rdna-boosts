# RESOLUTION — PR #614, split decode cold-miss peer handoff + split-aware shared L2 eviction sink, promoted r615 (paired with #613)

**Status: PROMOTED (2026-12-23, r615).**  Contributor PR #614 (`@zhq445078388`) carries two standalone
commits on r604: the bounded split decode cold-miss peer handoff ring (`MOE_DEVREMAP_SPLIT_COLD_SHARE=1`,
slots `MOE_DEVREMAP_SPLIT_COLD_SLOTS=32`, 128 MiB / `pool_ram_cap/8` cap, new `moe-split-cold-plan.h`)
and the split-aware shared L2 eviction sink (`MOE_HOST_POOL_SINK_SPLIT=1`, new `moe-split-sink-plan.h`,
`ggml_backend_i::moe_cache_split_scope` plus the Meta full-split scope guard, device-global event state
and post-compute drain; `MOE_HOST_POOL_SINK_SPLIT_SPARE=-1` auto).

**Assessment.**  Sound; the mechanisms are real and reproduce on Linux, with every arm bit-identical.
Two submission claims are corrected in the delivery record: (1) the combined `#613`+`#614` `-sm tensor`
speedup's absolute patched figure reproduces (727.8 t/s), but the relative `35.6x` is not reproduced on
Linux r614 (baseline 420.1 t/s, +73.2 %); (2) the "stock r604 MTP crash at tok 4281" is not reproduced on
r614 Linux (baseline and patched both exit 0 over a 4500-token MTP-3 run, identical
`1867 chars sha=f3686563fcbc`, generation 109.2 vs 110.4 t/s).  No isolated `#614`-only performance claim
was measured by the submission, and none is asserted here; the partial-pool decode A/B is flat-to-small-positive
(`llama-bench` tg128 50.64 -> 51.51 t/s, share-off 51.04, sink-off 51.15; within noise).

**Integration adaptations.**  Folded with #613 into blocks `0012` (new `moe-split-cold-plan.h` /
`moe-split-sink-plan.h` and all `moe-expert-cache.{cu,h}` changes, interface field, CPU/RPC/CUDA
initializers, `ggml-cuda.cu` split-scope hook) and `0016` (`ggml-backend-meta.cpp` split-scope guard and
initializer, plus the `moe_cache_pass_end` stream call in `ggml-cuda.cu`); no block added/renumbered/retired.
New tests for both plan headers were appended to `tests/test-moe-cache-plan.cpp`.  The r614 tree's
`moe_cache_identity_nosplit` field precedes `moe_cache_split_scope` in all positional initializers.

**Validation.**  Same tree/ladders as PR #613: `test-moe-cache-plan` PASS; `validate-set.sh` PASS;
`check-shlib-symbols.sh` 16/16; canonical and host-expert tensor prefill-logit **0.000000 / 100.000 %**;
`gate-host-pool.sh` 60/60 (split arms active: `sink split 144 tables active | partials: 6 started,
6 promoted`, `split cold share: fills=426 peer_hits=409 saved=214.5 MiB`, text identical
`156 chars sha=83d058e8af9c`); `gate-moe-promise.sh` PASS; `gate-moe-residency-repro.sh --quick` PASS;
`gate-spec-purity.sh` PASS; `gate-meta-slot.sh` PASS; `gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh`
PASS; `gate-host-expert-text.sh --quick` PASS; `MUL_MAT_ID` 1793/1793; greedy text identical on every
kill-switch arm (`25 chars sha=6145e62c557a`).  Cross-arch carrier builds gfx1100/gfx1151 (see WORKLOG).
The submission's Windows 11 arms remain theirs.

**Submission files** (preserved verbatim from the PR branch): `README.md`,
`0001-ggml-cuda-split-decode-cold-miss-peer-handoff.patch`,
`0002-ggml-cuda-split-aware-shared-L2-eviction-sink.patch`.

Record: `WORKLOG.md` 261223.022; `patches/README.md` 261223.022; `INVARIANTS.md` r615; `CONTRIBUTORS.md`;
`benchmarks/2026-12-23-pr613-pr614-moe-tensor-split-staging.md`; blocks `0012` + `0016`;
release `v20-6a72ead81-r615`.
