# PR #671 resolution -- unified-KV scattered compaction reads cells in windows (r670, 2026-12-27)

**Outcome:** accepted and integrated into existing block `0012`.  No block added, renumbered or retired; no new
environment variable, CLI option, `#define`, arithmetic change or numeric register row.  The PR branch was merged
into `main` for the formal merged-PR acknowledgement, then the `cells_move()` change was folded into block
`0012` and the submission directory moved whole here (no stub).

## What shipped

- `llama_kv_cache::cells_move()` (block `0012`, `src/llama-kv-park.cpp`): when a moved sequence's cells are
  scattered with gaps up to 256 cells, read them through in windows of at most `max(n, 4096)` cells instead of
  falling back to one synchronous read per consecutive run when the old `2 * n` read-ahead cap was exceeded.
  A window is the contiguous source range `[first, last)`; the moved rows are reordered in host memory into
  `buf_dst` and each tensor is written once (the write side is unchanged).  The host read buffer is sized by the
  largest window (`n_read * rs_max`), allocated before any write as before.
- Polish applied during integration: `max_rows` / `n_read` are `size_t` (no `size_t` -> `uint32_t` narrowing),
  the window span uses `size_t` arithmetic, and the comment states the real bound (`max(n, 4096)` cells).
- Block `0012`'s commit message carries the r670 note; patches `0012`..`0300` and `rdna-boosts-all.patch`
  regenerated, `release.json` derived (`v20-9c6a37dab-r670`, tree
  `f415707fb23657526116e97435e3bfabcad4edc9`, derived tip `c71283b2f`).
- Records: `CONTRIBUTORS.md` PR #671 row (`register`), `patches/README.md` 261227.025, `INVARIANTS.md` r670,
  `WORKLOG.md` 261227.025, `benchmarks/2026-12-27-pr671-kv-park-windowed-reads.md`, `benchmarks/README.md`,
  `wip/CAMPAIGNS.md`.

## Assessment of the PR's claims

The defect and mechanism are exactly as described.  On the r669 tree `cells_move()` built ranges with a 256-cell
gap and then fell back to `max_gap = 0` (one range per consecutive run) whenever the coalesced read exceeded
`2 * n`.  With three or four slots generating side by side a sequence's cells are interleaved enough that the
coalesced span exceeds that cap, so the fallback emitted one synchronous `ggml_backend_tensor_get` per run per
layer per K/V tensor.  The patch removes the `2 * n` cap, keeps reading through gaps up to 256 cells, and splits
the read into windows of at most `max(n, 4096)` cells, which bounds the host buffer to the largest window while
still collapsing a thinly interleaved layout into a handful of reads.

Local reproduction on gfx1201 / ROCm 10.2 (Qwen3.5-4B Q8_0, 2-GPU `-sm tensor`, `-c 32768 -np 4 -kvu`, q8_0 KV,
four interleaved slots then a solo turn, `LLAMA_KV_PARK_DEBUG=1` confirming `seq_compact: seq 0 compacted`):

| 4 slots x | solo turn, r669 baseline | solo turn, r670 patched |
|---|---:|---:|
| 400 tokens | 0.70 s | 0.30 s |
| 1,000 tokens | 1.45 s | 0.43 s |

The second (already compact) solo turn read 0.16-0.17 s on both builds.  The contributor's Flash-Next
UD-IQ4_XS 2x R9700 table (solo turn 6.38 -> 1.83 s at 4,000 tokens; compaction 4.36 -> 0.04 s) is theirs; the
mechanism and direction reproduce here.  The patch moves cells only and changes no arithmetic; coherence and the
canonical prefill-logit gate are unmoved.

## Validation (tree `f415707fb23657526116e97435e3bfabcad4edc9`, derived tip `c71283b2f`, release `v20-9c6a37dab-r670`)

- `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17
  within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 254 rows /
  0 debt, numeric register 64 rows).
- Whole-set `all` build rc 0 at the release tree on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); strict
  21/21 apply on both remote boxes (tree/tip match).
- `scripts/gate-park-idle-slots.sh` PASS on 3-GPU tensor default (8 park / 6 unpark moves, post-concurrency
  compaction traced, E == lazyoff, journal clean).
- `scripts/gate-ckpt-reuse.sh` PASS (3 restored checkpoints kept, 5 vs 8 created, A1-A4 byte-identical,
  journal clean); `scripts/gate-state-pipe.sh` PASS (7 arms, 5/5 cycles identical, banded 28 bands).
- Canonical `scripts/gate-prefill-logits.sh` **0.000000 / 100.000 %** PASS (Qwen3.8-27B Q8_0, journal clean).
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU tensor; gfx1100 (`fingon`) 9B
  `116 chars sha=0fcee4c7c9cb`; gfx1151 (`halo`) 4B `111 chars sha=7e6229b260f6`.
- `test-kv-cache` rc 0 on gfx1201, gfx1100 and gfx1151; `scripts/check-offline-tests.sh` PASS (4
  environment-exempt); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-windows-paths.sh` and
  `check-windows-portability.sh` clean; `build-containers.sh --check-module --force` covers all 11 image arches;
  GPU journal clean.
