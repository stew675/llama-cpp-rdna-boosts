# r670: unified-KV scattered compaction reads cells in windows -- PR #671

**Submission:** GitHub PR #671 (`@briansp2020`, `register`) -- `wip/kv-park-windowed-reads-r665`, a small
follow-up to PR #665 (r658 bulk `cells_move()`).  When three or more unified-KV slots generate side by side, each
sequence's cells are spread thinly enough that the coalesced span exceeded `cells_move()`'s `2 * n` read-ahead cap;
the move then fell back to one synchronous `ggml_backend_tensor_get` per run of consecutive cells per layer and
K/V tensor, and the next solo launch's `seq_compact()` waited for all of them.

**Tree:** `f415707fb23657526116e97435e3bfabcad4edc9` (derived tip `c71283b2f`, release `v20-9c6a37dab-r670`).
**Blocks changed:** `0012` only (`src/llama-kv-park.cpp`, `cells_move()`).  No new block, env var, CLI option,
`#define`, arithmetic change or numeric register row.

## Delivered

- `cells_move()` drops the `2 * n` read-ahead cap: gaps up to 256 cells are always read through, and the read is
  split into windows of at most `max(n, 4096)` cells (one host read buffer sized by the largest window; rows are
  reordered into `buf_dst` and each tensor is written once, unchanged).  Polish on integration: `size_t` for
  `max_rows` / `n_read` and the span arithmetic, and the comment states the real bound.
- Block `0012`'s commit message carries the r670 note; `patches/0012`..`0300` and `rdna-boosts-all.patch` were
  regenerated and `release.json` derived.

## Local verification (gfx1201 / ROCm 10.2)

**Reproduction of the scattered-compaction claim:** Qwen3.5-4B Q8_0, 2-GPU `-sm tensor`, `-c 32768 -np 4 -kvu`,
`-ctk/-ctv q8_0`, four slots generating concurrently (the contributor's `kvil.py` shape) then slot 0 continuing
alone (`cache_prompt: true`, `LLAMA_KV_PARK_DEBUG=1` confirming `seq_compact: seq 0 compacted`):

| 4 slots x | solo turn, r669 baseline | solo turn, r670 patched |
|---|---:|---:|
| 400 tokens | 0.70 s | 0.30 s |
| 1,000 tokens | 1.45 s | 0.43 s |

Turn 2 (already compact) read 0.16-0.17 s on both builds.  The contributor's Flash-Next UD-IQ4_XS 2x R9700
table (4 slots x 4,000 tokens: solo turn 6.38 -> 1.83 s, compaction 4.36 -> 0.04 s; gate-park-idle-slots PASS)
is theirs; the mechanism and direction reproduce here on a different model.  Cells move only, no arithmetic
changes, so the same-seed greedy text is unmoved.

**Release gates on tree `f415707fb23657526116e97435e3bfabcad4edc9`:**

- `scripts/validate-set.sh` PASS: strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17
  within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 254 rows /
  0 debt, numeric register 64 rows.
- Whole-set `all` build rc 0 at the release tree on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); strict
  21/21 apply on both remote boxes (tree/tip match).
- `scripts/gate-park-idle-slots.sh` PASS on 3-GPU tensor default (8 park / 6 unpark moves, post-concurrency
  compaction traced, E == lazyoff, journal clean).
- `scripts/gate-ckpt-reuse.sh` PASS (3 restored checkpoints kept, 5 vs 8 created, A1-A4 byte-identical, journal
  clean); `scripts/gate-state-pipe.sh` PASS (7 arms, 5/5 cycles byte-identical, banded 28 bands, pipe 0.41x the
  synchronous arm).
- Canonical `scripts/gate-prefill-logits.sh` **0.000000 / 100.000 %** PASS (Qwen3.8-27B Q8_0, journal clean).
- Coherence: Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 (`fingon`)
  9B `116 chars sha=0fcee4c7c9cb`; gfx1151 (`halo`) 4B `111 chars sha=7e6229b260f6`.
- `test-kv-cache` rc 0 on all three boxes; `scripts/check-offline-tests.sh` PASS (4 environment-exempt);
  `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-windows-paths.sh` and
  `check-windows-portability.sh` clean; `build-containers.sh --check-module --force` covers all 11 image arches;
  GPU journal clean.

**Gate evidence** recorded on tree `f415707fb23657526116e97435e3bfabcad4edc9` for `validate-set`,
`gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-state-pipe`, `gate-prefill-logits`, `coherence`,
`cross-arch-coherence`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests`,
`build-containers-check-module`.
