# RESOLUTION — PR #625, kv park: one-pass already-compact check and restore-side derived-pool invalidation, promoted r620

**Status: PROMOTED (2026-12-23, r620).**  Contributor PR #625 (`@briansp2020`) adds
`llama_kv_cells::seq_is_compact(seq_id, n)` (one pass over the cell arrays for the `[0, n)` identity layout) and
uses it in `llama_kv_cache::can_compact()` / `seq_compact()` and the hybrid indexer's `attn_idx_in_step()`.  The
hybrid `seq_compact()` returns before marking stale and dropping the derived indexer pool watermark when both
caches are already compact; `llama_memory_hybrid_idx::state_read()` now calls `pool_invalidate_all()` itself
whenever it rewrites cells.  Diff: 4 files, `+59 / -1`; no env var, option, or block.

**Assessment.**  Sound and accurately explained.  The predicate is equivalent to the old set-walk identity path
(non-identity layouts fall through to the original path), the hybrid position comparison is equivalent while both
caches are compact, and the early return skips only a no-op stale mark and pool reset because nothing moved.  The
submission's Flash-Next UD-IQ4_XS 2x R9700 gap numbers (65/69 -> 24/23 ms at 128K, 119/118 -> 36/38 ms at 245K)
are theirs; on Linux gfx1201 / ROCm 10.2 with Qwen4-35B-A3B UD-Q4_K_XL, 2x R9700, q8_0 KV, 125,928-token cached
prefix + three 2,394-token extensions the local gap A/B reads **32.7 -> 21.4 ms mean** (-11.3 ms, -34.6 %),
prompt-eval time flat (562.3 -> 565.1 ms mean).

**Integration.**  Folded into block `0012` only (`src/llama-kv-cache.h`, `src/llama-kv-cells.h`,
`src/llama-kv-park.cpp`, `src/llama-memory-hybrid-idx.cpp`); no block added, renumbered or retired.  Block `0012`'s
commit message records r620/PR #625 and the credit row is `CONTRIBUTORS.md` (`register`).  Submission files archived
verbatim here (`README.md`, `0001-kv-park-check-for-an-already-compact-sequence-with-o.patch`,
`logs/r9700-r612.log`).

**Validation (r620 tree `bc115013eee541a90366949402e493a446d939e4`, derived tip `00a6b6401`, release
`v20-6a72ead81-r620`).**  `validate-set.sh` PASS; whole-set `all` build rc 0; `gate-park-idle-slots.sh` PASS;
`gate-ckpt-reuse.sh` PASS; `gate-state-pipe.sh` PASS; canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %;
`gate-qsa-multiseq-purity.sh` 21/21; `gate-host-pool.sh` 60/60; `gate-stage-keepup.sh` PASS A-G;
`gate-sched-prefetch.sh` PASS; `gate-two-lane-prefill.sh` PASS 15/15; `gate-moe-promise.sh`,
`gate-moe-residency-repro.sh --quick`, `gate-spec-purity.sh --no-probe --no-four-axis`, `gate-meta-slot.sh`,
`gate-gather-mask.sh` 10/10, `gate-fusion-alias-copy.sh`, `gate-host-expert-text.sh --quick` PASS;
`test-backend-ops -o MUL_MAT_ID` 1793/1793 and `-o INDEXER_FILL` 22/22; `check-offline-tests.sh` PASS;
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-windows-portability.sh` / `check-windows-paths.sh`
clean; `build-containers.sh --check-module` covers all 11 image arches; coherence Qwen3.5-4B Q8_0 n24
`111 chars sha=7e6229b260f6` (1/3 GPU); cross-arch carrier builds rc 0 and coherence gfx1100 (`fingon`, 9B
`116 chars sha=0fcee4c7c9cb`) / gfx1151 (`radiance`, 4B `111 chars sha=7e6229b260f6`); GPU journal clean.

**Finding (pre-existing, not PR-caused).**  `gate-park-idle-slots.sh` does not pin `MOE_EXPERT_HEATMAP=load`, so its
server arm rewrote the writable STEW675-IQ4_NL heat-map sidecar and a following `gate-host-pool.sh` `pinlate` run
latched at layer 3 with 0 failed fills (59/60) before a rerun passed 60/60; recorded in `INVARIANTS.md` r620 and
`WORKLOG.md`.  No gate or patch changed here.

Submission files: `README.md`, `0001-kv-park-check-for-an-already-compact-sequence-with-o.patch`,
`logs/r9700-r612.log`.

Record: `WORKLOG.md` 261223.032; `patches/README.md` 261223.032; `INVARIANTS.md` r620;
`benchmarks/2026-12-23-pr625-kv-park-compact-check.md`; `CONTRIBUTORS.md`; block `0012`; release
`v20-6a72ead81-r620`.
