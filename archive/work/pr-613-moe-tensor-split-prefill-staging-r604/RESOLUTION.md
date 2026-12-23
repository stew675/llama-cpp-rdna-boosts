# RESOLUTION — PR #613, split-aware `-sm tensor` MoE prefill staging, promoted r615 (paired with #614)

**Status: PROMOTED (2026-12-23, r615).**  Contributor PR #613 (`@zhq445078388`) carries two standalone
commits on r604: split-aware coalesced prefill spans (new pure-C++ `moe-split-prefill-plan.h`; axis-0
strided 2D copies chunked at 16,384 rows, axis-1 contiguous slices; `MOE_HOST_POOL_STAGE_SPAN_SPLIT=0`
kill switch) and Meta forwarding of `moe_cache_prefill_stream` with child zero-copy-L1 invalidation on
every decline (`MOE_PREFILL_SPLIT_STREAM=0` kill switch).

**Assessment.**  Sound and accurate on the mechanism and absolute figures; the headline relative `35.6x`
is NOT reproducible on Linux r614 and is recorded as a platform-specific baseline (the submission's stock
`20.49 t/s` arm was 2x R9700 / 64 GiB RAM against a 94 GiB model).  On Linux gfx1201 / ROCm 10.2 the patched
absolute prefill throughput matches the submission's `728.85 t/s`: Flash-Next STEW675-IQ4_NL, 2 devices
`-sm tensor -ncmoe 48 --load-mode dio --lazy-mode on --lazy-size 512`, `MOE_HOST_LIMIT_FRAC=40`,
`prompts/prose-rdna-boosts.txt` (5246 tokens), `-ub 2048`: **420.1 -> 727.8 t/s (+73.2 %)** against the
r614 baseline; all four switches off reads **412.8 t/s**; `STAGE_SPAN_SPLIT=0` alone 568.5; `PREFILL_SPLIT_STREAM=0`
alone 577.6; greedy text identical `25 chars sha=6145e62c557a` on every arm.

**Integration adaptations.**  Folded by layers into existing blocks (no block added/renumbered/retired):
block `0012` owns the three new pure-C++ plan headers (plus tests appended to `tests/test-moe-cache-plan.cpp`),
all `moe-expert-cache.{cu,h}` changes, `ggml-backend-impl.h` + CPU/RPC/CUDA interface field and initializers,
and the `ggml-cuda.cu` include/invalidation/`moe_cache_split_scope` hook; block `0016` owns all
`ggml-backend-meta.cpp` changes (the prefill forwarding + child L1 invalidation) and the
`moe_cache_pass_end(..., stream)` guard call in `ggml-cuda.cu`.  The r614 tree's `moe_cache_identity_nosplit`
iface field (r612) precedes the new `moe_cache_split_scope` field in every positional initializer.

**Validation (tree `f1336c880cc9d439679d451f097cc0a50e419e3d`, derived tip `95418d22a`, release
`v20-6a72ead81-r615`).**  Whole-set build rc 0; `validate-set.sh` PASS; `check-shlib-symbols.sh` 16/16;
`test-moe-cache-plan` extended tests PASS; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %;
host-expert `-sm tensor` exact-fallback prefill-logit gate 0.000000 / 100.000 % (base PPL 3.0101);
`gate-host-pool.sh` 60/60; `gate-moe-promise.sh` PASS; `gate-moe-residency-repro.sh --quick` PASS;
`gate-spec-purity.sh` PASS; `gate-meta-slot.sh` PASS; `gate-gather-mask.sh` 10/10;
`gate-fusion-alias-copy.sh` PASS; `gate-host-expert-text.sh --quick` PASS; `MUL_MAT_ID` 1793/1793;
coherence 4B 1-/3-GPU `111 chars sha=7e6229b260f6`; cross-arch carrier builds gfx1100/gfx1151 (see WORKLOG).
The submission's Windows 11 arms remain theirs.

**Submission files** (preserved verbatim from the PR branch): `README.md`,
`0001-ggml-cuda-split-aware-coalesced-parallel-stage-spans.patch`,
`0002-ggml-cuda-wire-meta-moe_cache_prefill_stream-and-unl.patch`.

Record: `WORKLOG.md` 261223.022; `patches/README.md` 261223.022; `INVARIANTS.md` r615; `CONTRIBUTORS.md`;
`benchmarks/2026-12-23-pr613-pr614-moe-tensor-split-staging.md`; blocks `0012` + `0016`;
release `v20-6a72ead81-r615`.
