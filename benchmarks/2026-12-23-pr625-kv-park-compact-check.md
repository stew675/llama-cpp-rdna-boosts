# PR #625 — kv park: one-pass already-compact check and restore-side derived-pool invalidation (r620)

**Submission.** PR #625 (`@briansp2020`, base r618, folded on the r619 tree): `llama_kv_cells::seq_is_compact(seq_id, n)`
tests in one pass over the cell arrays that cells `[0, n)` hold that sequence alone in strictly increasing position
order (the layout `seq_compact()` produces); `can_compact()` / `seq_compact()` return early on it, and the hybrid
indexer's `attn_idx_in_step()` compares positions directly when both caches are compact.  The hybrid `seq_compact()`
returns before `mem_idx_stale_set(-1, 0)` / `pool_invalidate_all()` when both caches are already compact (nothing
moved, so the derived indexer pool stays valid), and `llama_memory_hybrid_idx::state_read()` now calls
`pool_invalidate_all()` itself when it rewrites cells because the launch-time compaction drop no longer covers a
restore.  Diff: 4 files, `+59 / -1`; no new env var or option.

**Host fold.** Block `0012` only (`src/llama-kv-cache.h`, `src/llama-kv-cells.h`, `src/llama-kv-park.cpp`,
`src/llama-memory-hybrid-idx.cpp`); no block added, renumbered or retired.  The block `0012` commit message records
r620/PR #625.  Submission files archived under `archive/work/pr-625-kv-park-compact-r618/`.

**Claim/mechanism check.**  The one-pass predicate is equivalent to the old set-walk fast path: cells `[0, n)` all
non-empty, owned by `seq_id` alone and in strictly increasing position order means the sorted `(pos, cell)` set is
`{(pos[i], i) : i < n}`, the identity layout the old `seq_compact()` computed with `src[k] == k` (layouts with tied or
unsorted positions take the original path and return the same answer).  `attn_idx_in_step()` still checks both
caches' set sizes and compares positions over `[0, n)` only when both are compact; other layouts take the original
`sp_attn != sp_idx` comparison.  The derived-pool invalidation moves to `state_read()` where the cells are actually
rewritten; the early return on an already-compact pair skips only a no-op stale mark and watermark drop.

**Local gap A/B (Linux gfx1201 / ROCm 10.2, old r619 tree vs new tree `bc115013eee541a90366949402e493a446d939e4`).**
Qwen4-35B-A3B UD-Q4_K_XL, 2x R9700 (`HIP_VISIBLE_DEVICES=0,2`) `-sm tensor -ngl 99 -c 140000 -ub 2048 -b 2048
-ctk q8_0 -ctv q8_0 -fa on --cache-ram 0`, `kv_unified = true` (4 auto slots); prime 125,928 tokens (prose x24),
then three requests each extending the cached prefix by 2,394 tokens.  `gap = TTFT - prompt_ms` from `/completion`
streaming timings:

| arm | prompt_n (prime / ext) | prompt_ms mean (ext) | gap ms (ext1 / ext2 / ext3) | gap mean |
|---|---:|---:|---|---:|
| old r619 (`build-rocm-base`) | 125,928 / 2,394 | 562.3 | 32.5 / 31.5 / 34.2 | 32.7 ms |
| new (PR #625) | 125,928 / 2,394 | 565.1 | 21.5 / 21.1 / 21.7 | **21.4 ms** (-11.3 ms, -34.6 %) |

The direction and mechanism reproduce; the submission's Flash-Next UD-IQ4_XS 2x R9700 figures (gap 65/69 -> 24/23 ms
at 128K, 119/118 -> 36/38 ms at 245K, MTP-3 + ngram-mod) are their own model/shape and were not re-run here; the
Qwen4 shape reads a smaller absolute gap reduction at the same depth.

**Correctness/validation (tree `bc115013eee541a90366949402e493a446d939e4`, derived tip `00a6b6401`; local gfx1201 /
ROCm 10.2 unless noted).**  `validate-set.sh` PASS (strict 21/21, tree match, closure 4 within ratchet 32, rung 0
unexplained / 0 moved, hub churn 0, credit 0 debt, check 14 OK); whole-set `all` build rc 0;
`gate-park-idle-slots.sh` PASS (8 park / 6 unpark moves, post-concurrency compaction traced, A-D + E byte-identical to
lazy-off); `gate-ckpt-reuse.sh` PASS (3 restored checkpoints, 3 kept, A1-A4 text identical); `gate-state-pipe.sh`
PASS (all 7 arms, 5/5 cycles byte-identical, banded 28 bands); canonical `gate-prefill-logits.sh` **0.000000 /
100.000 %**; `gate-qsa-multiseq-purity.sh` **21/21** PASS; `gate-host-pool.sh` **60/60** (second run; see finding);
`gate-stage-keepup.sh` PASS A-G (`set=468 served=468 declined=0`); `gate-sched-prefetch.sh` PASS;
`gate-two-lane-prefill.sh` PASS 15/15; `gate-moe-promise.sh` PASS (`595 chars sha=c16ca3874bc2`);
`gate-moe-residency-repro.sh --quick` PASS (claim 4/4 `86b796d314e3`, rows-host 4/4, acceptance 0.68836);
`gate-spec-purity.sh --no-probe --no-four-axis` PASS (`7faa30b876f7` / `9fde951db8b9`); `gate-meta-slot.sh` PASS
(`568 chars sha=50ef4385ff0b`); `gate-gather-mask.sh` 10/10; `gate-fusion-alias-copy.sh` PASS;
`gate-host-expert-text.sh --quick` PASS (`337 chars sha=bed4f0c88454`); `test-backend-ops -o MUL_MAT_ID`
**1793/1793**; `-o INDEXER_FILL` **22/22**; `check-offline-tests.sh` PASS (4 environment-exempt);
`check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-windows-portability.sh` / `check-windows-paths.sh`
clean; `gate-optional-build.sh` SKIP (no optional artifacts); `build-containers.sh --check-module` covers all 11
image arches; coherence Qwen3.5-4B Q8_0 n24 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; cross-arch
carrier builds rc 0 on gfx1100 (`fingon`, 9B `116 chars sha=0fcee4c7c9cb`) and gfx1151 (`radiance`, 4B
`111 chars sha=7e6229b260f6`); GPU journal clean over the gate windows.

**Assessment and finding.**  Accepted: small, exact, no new default/knob/block, and the measured gap reduction is
real.  One pre-existing gate/environment finding was observed while validating on this box (not caused by PR #625):
`gate-park-idle-slots.sh` does not pin `MOE_EXPERT_HEATMAP=load`, so its server arm rewrites the writable
`Qwen3.8-Flash-Next-MTP4-IQ4_NL.moe-heatmap` sidecar; the following `gate-host-pool.sh` run (`HEATMAP=load`) read the
updated prior and its `pinlate` arm latched at layer 3 with 0 failed fills (`MOE_HOST_POOL_SHARED_BOUNCE=0` cannot
satisfy the shared-bounce branch) for 59/60, while a rerun read 60/60 and a single `pinlate` arm under the same
sidecar latched at layer 29 with `FAILED fills: 1`.  Recorded in `INVARIANTS.md` r620 and `WORKLOG.md`;
no gate or patch was changed.
