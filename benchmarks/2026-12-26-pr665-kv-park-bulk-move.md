# PR #665 -- unified-KV out-of-order bulk compaction (r658, 2026-12-26)

**Submission:** GitHub PR #665 (`@briansp2020`, register) -- `wip/kv-park-bulk-move-r656`: when two unified-KV
slots overlap and one continues alone, `seq_compact()` can take the general-permutation branch and move cells
one at a time (a synchronous copy per layer and K/V tensor per cell; the contributor's r628 flash-next logs show
~250 s pauses).  The PR adds `cells_move()` (one host-staged read/reorder/write per tensor) and uses it from
`seq_compact()`/`park_move()`.

## Delivered

- Block `0012`: `llama_kv_cache::cells_move()` (`src/llama-kv-park.cpp`), `llama_kv_cells::mv(src, dst)`
  (`src/llama-kv-cells.h`), the 32-block threshold in `park_move()`, and the `seq_compact()` split between
  monotonic block moves and bulk host reorder; leading in-place cells stay; the scratch-cell refusal is gone.
  Read-ahead is capped at `2 * moved_rows` (falling back to consecutive ranges when scattered) and the scratch
  buffers are uninitialised `unique_ptr<uint8_t[]>`.
- Block `0014`: adds `kv_pool_invalidate()` to `cells_move()` (same attendance-pool edge as `park_move()`;
  block closure stays 17 within ratchet 32).
- `tests/test-kv-cache.cpp`: bulk-`mv` metadata case (overlap, ext, shift, multi-seq, n_multi, ordered seq_pos).
- No new block, env var, CLI option, `#define` or arithmetic change.  Credit: `CONTRIBUTORS.md` PR #665.

## Assessment / measurements

The pre-fix `seq_compact()` general-permutation branch moves one cell per `park_move(..., 1)`; on `-sm tensor`
each is a synchronous per-layer/per-tensor host round trip.  The contributor's logs and test-only row checker
are internally consistent with that path.  Local A/B (gfx1201 / ROCm 10.2, Qwen3.8-27B IQ4_NL, q8_0 KV) on a
monotonic 5 260-cell compaction requiring 44 block copies (crossing the new 32 threshold):

| arm | baseline | patched |
|---|---:|---:|
| 1 GPU `-sm tensor` | 0.266 s | 0.262 s |
| 2 GPU `-sm layer` | 0.315 s | 0.311 s |
| 2 GPU `-sm tensor` | 0.527 s | 0.339 s |

Neutral on 1 GPU / layer at 44 blocks and a clear win on tensor split; 32 kept.

## Validation (tree `9fd90179aa796b766249b17c967f6945e35de01b`, release `v20-9c6a37dab-r658`)

`scripts/validate-set.sh` PASS (strict 21/21, tree match, closure 17 within 32, block syntax 73 within 76, rung
0 unexplained, hub churn 0, credit 0 debt, numeric 62 rows); whole-set `all` build rc 0 on gfx1201, gfx1100
(`fingon`) and gfx1151 (`halo`); `gate-park-idle-slots.sh` PASS on 3-GPU tensor default, 1-GPU tensor q8_0/27B
and 2-GPU layer q8_0/27B (post-concurrency compaction traced, E == lazyoff, journal clean);
`gate-ckpt-reuse.sh` PASS; `gate-state-pipe.sh` PASS; `gate-prefill-logits.sh` **-0.000000 / 100.000 %**
(NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512 --chunks 2 --ub 2048`, pinned, journal clean); coherence
Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`,
gfx1151 4B `111 chars sha=7e6229b260f6`; `test-kv-cache` rc 0 on all three arches; `check-gen-docs.sh`,
`check-shlib-symbols.sh` (16/16), `check-windows-paths.sh`, `check-windows-portability.sh`,
`build-containers.sh --check-module` and `check-offline-tests.sh` PASS.

The initial gfx1151 failure on `halo` was a stale-build artifact: its `~/bin/build-llama-rocm` predated r649's
ccache depend-mode/namespace update; after updating the script to the current flags and a clean rebuild the
same tree passes 4B coherence (`7e6229b260f6`) and `test-kv-cache`.  No delivery code change was needed for it.
