# PR #665 resolution -- unified-KV bulk cell compaction (r658, 2026-12-26)

**Outcome:** accepted and integrated into existing blocks `0012` + `0014`.  No block added, renumbered or
retired; no new environment variable, CLI option, `#define` or arithmetic change.  The PR branch was merged
into `main` first (`a98d1ff4`) for the formal merged-PR acknowledgement, then the change was folded by line
ownership and the submission directory moved whole here (no stub).

## What shipped

- `llama_kv_cache::cells_move()` (block `0012`, `src/llama-kv-park.cpp`): reads each layer's K/V rows in
  coalesced ranges (read-ahead capped at twice the moved rows, falling back to consecutive runs only when
  scattered), reorders them in host memory and writes each tensor once.  The scratch buffers are allocated
  before any write and are not zero-initialised.
- `llama_kv_cells::mv(src, dst)` (block `0012`, `src/llama-kv-cells.h`): moves a vector of non-empty cells to
  a contiguous destination range in bulk, preserving `pos`, `ext`, `shift`, `seq`, `used`, `n_multi`,
  `seq_pos` and `seq_bits`; overlapping source/destination cells are safe because all source metadata is
  saved before any clear.
- `park_move()` (block `0012`) uses `cells_move()` when the old chunked block-copy path would need more than
  32 block copies.
- `seq_compact()` (block `0012`) leaves leading in-place cells alone, keeps monotonic block moves within the
  32-block budget, and otherwise uses `cells_move()`; the old general-permutation scratch cell and its
  full-cache refusal are gone.
- Block `0014` adds `cells_move()`'s `kv_pool_invalidate()` call beside `park_move()`'s (the attendance-pool
  feature owns the invalidation edge; block closure stays 17 within ratchet 32).
- `tests/test-kv-cache.cpp` gains a bulk-`mv` metadata case covering overlapping source/destination, `ext`,
  `shift`, a multi-sequence cell, `n_multi` and ordered `seq_pos`.

## Assessment of the PR's claims

The defect and the mechanism are as described.  On the r657 tree `seq_compact()` took the general
permutation path with one `park_move(..., 1)` per cell; on `-sm tensor` each cell move is a synchronous
per-layer/per-tensor host round trip.  The contributor's logs (Flash-Next UD-IQ4_XS, 2x R9700, `-sm tensor`)
are internally consistent with that code path and their test-only row checker.  Locally (gfx1201 / ROCm
10.2, Qwen3.8-27B IQ4_NL, q8_0 KV) a monotonic 5 260-cell compaction needing 44 block copies (crossing the
32 threshold) measured baseline vs patched: 1 GPU `0.266 -> 0.262 s`, 2-GPU layer `0.315 -> 0.311 s`,
2-GPU tensor `0.527 -> 0.339 s`.  The host path is neutral at that block count on 1 GPU / layer and a clear
win on a tensor split, so the 32 threshold was kept.

## Validation (tree `9fd90179aa796b766249b17c967f6945e35de01b`, release `v20-9c6a37dab-r658`)

- `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, closure 17 within ratchet 32,
  block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 0 debt, numeric register 62 rows,
  Windows/macro/system-header/tree-hygiene checks OK).
- Whole-set `all` build rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); coherence Qwen3.5-4B Q8_0
  `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`, gfx1100 9B `116 chars sha=0fcee4c7c9cb`,
  gfx1151 4B `111 chars sha=7e6229b260f6`; `test-kv-cache` rc 0 on all three.
- `scripts/gate-park-idle-slots.sh` PASS on 3-GPU tensor default model (8 park / 6 unpark moves,
  post-concurrency compaction traced, E == lazyoff, journal clean), 1-GPU tensor q8_0 / 27B and 2-GPU layer
  q8_0 / 27B.
- `scripts/gate-ckpt-reuse.sh` PASS (3 restored checkpoints kept, 5 vs 8 created, A1-A4 byte-identical,
  journal clean); `scripts/gate-state-pipe.sh` PASS (7 arms, 5/5 cycles identical, banded 28 bands).
- `scripts/gate-prefill-logits.sh` **-0.000000 / 100.000 %** (NemoChonk MXFP4 2-device tensor q8_0
  `--ctx 512 --chunks 2 --ub 2048`, pinned, journal clean).
- `check-gen-docs.sh`, `check-shlib-symbols.sh` (16/16), `check-windows-paths.sh`,
  `check-windows-portability.sh`, `build-containers.sh --check-module` (11 image arches) and
  `check-offline-tests.sh` PASS.

Note: the initial `gfx1151` verification failed because `halo`'s `~/bin/build-llama-rocm` predated the r649
ccache depend-mode update and reused stale objects; updating the script to the current build settings and a
clean rebuild passes the whole set and reads the same coherence hash as r654.  No delivery code fix was
needed for that observation.
