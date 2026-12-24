# RESOLUTION — PR #617, parallel qd=12 decode-miss NVMe wave engine and sub-mirror batch repair, promoted r618

**Status: PROMOTED (2026-12-23, r618).**  Contributor PR #617 (`@zhq445078388`) carries two standalone
commits on r604 + #614: a parallel decode-miss NVMe wave engine with direct L2 fills, capture / teardown
safety and an eager `moe_cache_update_host` rewrite (`MOE_DECODE_MISS_PARALLEL=1` default ON, `=0` serial;
`MOE_DECODE_MISS_QD` default 12, clamped 1–16), and layer-batched sub-mirror inline miss repair through the
same engine (`devremap_submirror_repair_batch`, bounded by `MOE_DEVREMAP_MAX_JOBS`).

**Assessment.**  Sound and accurate on the mechanism.  The submission's Windows 11 / 2x R9700 arms are
theirs; Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` validation was completed here on gfx1201.  On the Flash-Next
STEW675-IQ4_NL 2-device partial host-pool shape (`-sm tensor -ncmoe 48 --load-mode dio --lazy-mode on
--lazy-size 512`, `MOE_HOST_LIMIT_FRAC=40`, pins `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`) the
eager decode-miss arm (`GGML_MOE_DEVREMAP=0`, greedy n=64) reads **30.7 -> 36.7 t/s (+19.5 %)** with
identical text `156 chars sha=83d058e8af9c`; the default devreamp arm reads 33.0/32.4 -> 33.9/33.3 t/s on
two interleaved rounds (greedy text identical) and `llama-bench -p 16 -n 128` is flat (51.48 -> 51.43 t/s,
within run noise).  The `-lv 4` census shows the engine active (`parallel decode reads (qd=12): 177 waves,
851 experts, 714.5 MiB, 168.4 ms (4242.4 MiB/s)` on the eager arm; 180 waves / 928 experts / 779.7 MiB /
180.7 ms on the default arm) and the sub-mirror batch repair path running.  One submission note is corrected:
the PR README targets block `0008`, but the delivered tree's `moe-expert-cache.cu` changes since r615/r616
fold into block `0012` (line ownership); no block was added, renumbered or retired.

**Integration adaptations.**  Folded into block `0012` (all changed lines are in
`ggml/src/ggml-cuda/moe-expert-cache.cu`).  The one context conflict in `moe_cache_update_host` (r611's
`decode_tok_note_locked`) was resolved by keeping `t_post` re-indexing after the unlocked wave and retaining
`decode_tok_note_locked(t_post, n_tok)`.  The two new success paths (`repaired_hit` and the parallel
job-0 repair) also call `decode_tok_note_locked`, preserving the W3-2 decode-token census.  Both env vars are
documented: `MOE_DECODE_MISS_PARALLEL` as a default-ON kill switch in `DIAGNOSTIC.md` §1.2.1 and
`MOE_DECODE_MISS_QD` as a tuning row in `ENVIRONMENT.md` §1.2.1; the `MOE_EXPERT_CACHE_DEDUP` rows were
updated to name the new batch-repair function.  The submission's two patch files and README are preserved
verbatim here.

**Validation (r618 tree `ec98f22db0c683f13a4085b0e85fb6941bcbd368`, derived tip `62ae90672`, release
`v20-6a72ead81-r618`).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 4 within ratchet 32,
rung 0 unexplained / 0 moved / 5 new env, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build
rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-windows-portability.sh` clean;
`check-offline-tests.sh` PASS (4 environment-exempt); canonical `gate-prefill-logits.sh` **0.000000 /
100.000 %**; host-expert `-sm tensor` exact-fallback point against `MOE_DECODE_MISS_PARALLEL=0`
**0.000000 / 100.000 %** (base PPL 3.0101); `gate-host-pool.sh` **60/60** (all arms text
`156 chars sha=83d058e8af9c`); `gate-moe-promise.sh` PASS (`seq` + `fault` `595 chars sha=c16ca3874bc2`);
`gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, evictions 9149,
acceptance 0.68836); `gate-spec-purity.sh --no-probe --no-four-axis` PASS (`7faa30b876f7` /
`9fde951db8b9`); `gate-meta-slot.sh` PASS; `gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh` PASS;
`gate-host-expert-text.sh --quick` PASS (`337 chars sha=bed4f0c88454`); `test-backend-ops -o MUL_MAT_ID`
1793/1793; coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor;
cross-arch carrier builds rc 0 and coherence gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and
gfx1151 (`halo`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean over the gate windows.  Full
measurement record: `benchmarks/2026-12-23-pr617-moe-parallel-decode-miss-waves.md`.

Submission files: `README.md`, `0001-ggml-cuda-parallel-decode-miss-nvme-wave-engine.patch`,
`0002-ggml-cuda-submirror-inline-batch-repair.patch`.

Record: `WORKLOG.md` 261223.028; `patches/README.md` 261223.028; `INVARIANTS.md` r618; `CONTRIBUTORS.md`;
`ENVIRONMENT.md` §1.2.1; `DIAGNOSTIC.md` §1.2.1; block `0012`; release `v20-6a72ead81-r618`.
