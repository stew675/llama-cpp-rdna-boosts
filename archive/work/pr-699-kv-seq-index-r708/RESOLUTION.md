# PR #699 resolution — KV cell removals and the first attention mask row from the sequence index

**Submission.** Contributor PR #699 (`@briansp2020`, branch `wip/kv-seq-index-r707`), cut against r707 tree
`1174918da9fd52e1664c9b64548d4e37985e3d44`; one patch
`0001-kv-cache-removals-and-the-mask-row-from-the-sequence.patch` (sha256
`4158292d02d027dc8ee0185f1d17f5ce36f3c70b262e787c6d8141d157f8a073`), 3 files, +50/-29, no kernel change.
The submission merged into `main` (`067f350b`) for the formal merged-PR acknowledgement and the whole directory
was moved here (no stub).

**Assessment — accepted; ideas and code sound; polished with unit-test coverage and docs.**
- `seq_rm_scan` now calls `llama_kv_cells::seq_rm(seq_id, p0, p1, lim)` with `lim = park_bound()` when the
  sequence is not parked and `cells.size()` otherwise.  The per-sequence `seq_pos[seq_id]` index holds exactly
  the non-empty cells carrying the sequence in `[p0, p1)`, so the walk removes the same cells and returns the
  same lowest-freed index as the old full scan, in `O(k log n)` instead of `O(used cells)`; cells at or above
  `lim` are untouched, preserving the parked-region bound (issue #273).
- The first attention-mask row (when `!alibi && !swa && !is_2d && !prev && rows == nullptr`) is filled from the
  per-sequence cell bitmap (`seq_bits_get`) and then the near-batch cells from the position index are added to
  `idxs` and causal-future cells dropped.  `seq_bits` is the maintained transpose of `seq` through
  `seq_pos_inc`/`seq_pos_dec` (add, remove, bulk move, `seq_rm`), so the bitmap sets exactly the cells the old
  scan kept; every cell with `pos > p1` is inside the near-batch position window, so it is dropped as before.
  SWA, M-RoPE, ALiBi and row-gathered masks keep the existing loop, and `LLAMA_KV_MASK_BITS=0` restores the loop
  for the covered case.  The removal path has no switch, as submitted.
- Independent review and validation found no functional gap.  Validation added `check_seq_bits` (bitmap equals
  `seq_has` invariant across add/move/remove/bounded-rm) and a bounded-`seq_rm` case with cells above `lim`,
  shared cells, and the default-`lim` overload to `tests/test-kv-cache.cpp` (block `0012`).

**Integration (no block added, renumbered or retired; `0300` unchanged; one new env var `LLAMA_KV_MASK_BITS`).**
Fold by `scripts/fold-into-blocks.py --fix-whitespace` onto r708 (`base` `96585a55b`, old tip `b7a497917`):
`0012` `src/llama-kv-cells.h` + `tests/test-kv-cache.cpp`; `0014` `src/llama-kv-cache.cpp` +
`src/llama-kv-park.cpp`.  `LLAMA_KV_MASK_BITS` catalogued in `DIAGNOSTIC.md`/`ENVIRONMENT.md` §85 (default on
kill-switch; removal has no switch).  Release `v20-96585a55b-r709`, derived tip `505e56edf`, tree
`6d3e07980646863e8a42be5a175772c59ba995ed`.

**Validation (tree `6d3e07980646863e8a42be5a175772c59ba995ed`).**  Whole-set `all` builds rc 0 on gfx1201
(`soar`), gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three; `test-kv-cache`
PASS on all three (new cases included); `check-offline-tests.sh` PASS (4 environment-exempt);
`validate-set.sh` PASS (strict 21/21, whitespace OK, closure 17 within ratchet 32, block syntax 73 within 76,
rung 0 unexplained / 0 moved / 1 new env, hub churn 0, credit 67 handles / 276 rows / 0 debt, numeric register
110 rows); `check-gen-docs.sh` OK; `gate-optional-build.sh` SKIP (0 optional); canonical
`gate-prefill-logits.sh` **0.000000 / 100.000 %**.  Coherence 4B Q8_0 `111 chars sha=7e6229b260f6`
(1-GPU layer and 3-GPU tensor; default == `LLAMA_KV_MASK_BITS=0`), 9B Q8_0 on `fingon` `116 chars
sha=0fcee4c7c9cb`, `halo` 4B `7e6229b260f6`.  Long-context MTP rollback arm (`Qwen3.6-35B-A3B UD-Q4_K_M`,
`-c 24576 -b/-ub 2048`, `--spec-type draft-mtp --spec-draft-n-max 3`, ~15k-token prompt, `-n 256`): default ==
`LLAMA_KV_MASK_BITS=0` (`1378 chars sha=e8216c7497f0`).  `gate-spec-purity.sh --no-probe --no-four-axis` PASS
(q8_0 `94d1f9071ec4`, bf16 `9fde951db8b9`, plain == draft-mtp on 3-device tensor); `gate-park-idle-slots.sh`
PASS (8 park + 6 unpark moves, post-concurrency compaction, park == lazyoff A/B/C/D/E); block-0012 gates
`gate-ckpt-reuse.sh`, `gate-state-pipe.sh`, `gate-seqpar.sh` PASS; `gate-kv-window-split.sh` PASS;
`gate-kv-residency.sh --window-only` PASS (wref/wres/wspill `be904e86f248`, 16 credits, restore
holder 27518 MiB, restored 24392 tokens, `605ada875848`, 0 refused writes, stage `865b41ce941e`, sstale
`10cb3f2e2d08`/`81eb31796938`); `gate-host-pool.sh` 64/64 (`156 chars sha=83d058e8af9c`); MTP four-axis Protocol
A `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K
`2173 b99f18798b64`; the pre-PR r708 build reproduces the R hash); `llama-batched-bench -npp 16 -ntg 32 -npl
1,4,8` rc 0; GPU journals clean.  The contributor's timing table (2x R9700, legacy pool, Nano UD-Q4_K_XL + MTP,
52K/121K) is recorded in `benchmarks/2026-12-31-pr699-kv-seq-index.md` as theirs; the mechanism and exactness
were verified here, the timing win was not independently re-timed.

**Records.**  `patches/README.md` 261231.004, `INVARIANTS.md` r709, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §85,
`CONTRIBUTORS.md` PR #699, `WORKLOG.md` 261231.004, `benchmarks/2026-12-31-pr699-kv-seq-index.md`.
