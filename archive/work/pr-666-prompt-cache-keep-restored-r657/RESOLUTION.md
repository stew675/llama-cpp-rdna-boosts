# PR #666 resolution -- a restored prompt stays in the prompt cache while its slot runs (r660, 2026-12-27)

**Outcome:** accepted and integrated into existing block `0016`.  No block added, renumbered or retired; one
new environment kill-switch (`LLAMA_SERVER_CACHE_KEEP`, default on), no CLI option, `#define`, arithmetic
change or numeric register row.  The PR branch was merged into `main` first (`4fd34f19`) for the formal
merged-PR acknowledgement, then the change was folded into block `0016` and the submission directory moved
whole here (no stub).

## What shipped

- `tools/server/server-slot-sched.cpp` (block `0016`): `prompt_cache_keep()` (default on;
  `LLAMA_SERVER_CACHE_KEEP=0` restores consume-on-restore) and the `server_prompt_cache::load()` branch that
  gives the slot a `clone()` of the matching entry and splices the entry to the front of `states` (the first
  to be evicted).  The entry's state buffers stay in the cache and remain counted against `--cache-ram`; the
  next save of the slot removes the entry when contained (`alloc()` recycles its buffers).  The `-lv 4` line
  names a kept restore (`(entry kept)`).  `take()` logs `prompt cache spare buffer reused` at `-lv 4` so the
  pool census stays non-vacuous when keep leaves recycle and `take()` inside one save.
- `tools/server/tests/unit/test_kv_keep_only_active.py`: `test_restored_prompt_serves_second_request`
  (`keep=1` restores the second request; `keep=0` reads all 400 prompt tokens) plus the fixture's env cleanup.
- `scripts/gate-cache-ram.sh`: `keep` / `keepoff` arms (two requests on one cached conversation, the second
  arriving while the first request's slot still runs; default must restore `>= 599` of 600 tokens and log
  `(entry kept)`, `=0` must restore `0` with no kept line).
- `scripts/gate-server-text-reuse.sh`: the multi-slot isolation assertion now requires the pinned slot not to
  splice (`prompt_n > tail + 2`) instead of reading the exact full canonical prompt: with keep default on the
  shared prompt cache legitimately serves the entry the auto request just restored (measured `pin1 = 9` of
  `3058`, `tail = 5`).
- `DIAGNOSTIC.md` section 15 row; `MANIFESTS.md` gate 62 text and block table; `scripts/README.md`;
  `patches/README.md`; `INVARIANTS.md` r660; `CONTRIBUTORS.md` PR #666 row; `benchmarks/` record.

## Assessment of the PR's claims

The defect and the mechanism are as described: `load()` moved the entry out (`prompt = std::move`), erased it
from `states` and recycled its buffers, so a second request on the same conversation arriving while the first
request's slot was still running found nothing and re-processed the whole prompt.  The clone/keep/splice
branch is contained in `load()` after both state restores have succeeded, changes no model arithmetic, and is
bounded by the existing `--cache-ram` accounting (the kept state's `capacity()` stays in `states`).  Verified
locally on gfx1201 / ROCm 10.2 with Qwen3.5-4B Q8_0: the gate's `keep` arm restores 600 cached tokens on the
concurrent second request (`prompt_n = 3`) and the `keepoff` arm restores 0 (`prompt_n = 603`); the full
`gate-cache-ram.sh` run passes with the cache bound enforced (`limit` worst 2016.4 of 2048 MiB; `evict` worst
983.6 of 1024 MiB; `reuseoff` 1622.6 of 2048 MiB) and the kept entry never exceeded the per-entry reservation
limit.  The contributor's own 148,690-token / 412 s and 7900 XTX 56,676-token -> 23-token numbers are theirs;
the mechanism and the second-request restore reproduce here.  Minor notes: with the delivery's held-entry
path a stale shorter entry can remain beside the kept one until the next save/eviction (bounded by the cache
limit), and the disk cache's `save()` skips an entry already on disk as the contributor read.  The PR's test
file addition is kept verbatim apart from the fixture's env cleanup.

## Validation (tree `dd3dec988ebb718113901efdf5326fbc885f6e81`, derived tip `7b94f9c5d`, release `v20-9c6a37dab-r660`)

- `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17
  within ratchet 32, block syntax 73 within 76, rung 0 unexplained / 1 new env, hub churn 0, credit 66 handles
  / 247 rows / 0 debt, numeric register 62 rows, Windows/system-header/macro-brace/tree-hygiene OK).
- Whole-set `all` build rc 0 at derived tip `7b94f9c5d` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`);
  all three report applied tree `dd3dec988ebb718113901efdf5326fbc885f6e81` (strict 21/21 apply).
- `scripts/gate-cache-ram.sh` full PASS (limit/evict/reuseoff/keep/keepoff; reuse census 5/7/0; journal clean).
- `scripts/gate-cache-disk.sh` PASS 18/18; `scripts/gate-park-idle-slots.sh` PASS (3-GPU tensor default:
  8 park / 6 unpark, post-concurrency compaction traced, E == lazyoff, journal clean);
  `scripts/gate-ckpt-reuse.sh` PASS (3 restored kept, 5 vs 8 created, A1-A4 identical, journal clean);
  `scripts/gate-server-text-reuse.sh` PASS 20/20 (multi-slot pin1 9 of 3058, no splice); `scripts/gate-kv-admit.sh`
  PASS (all arms, 10 prompt-cache restores, journal clean).
- `scripts/gate-prefill-logits.sh` **-0.000000 / 100.000 %** (NemoChonk MXFP4 2-device tensor q8_0 `--ctx 512
  --chunks 2 --ub 2048`, pinned, base `r657-prefill-r656.kld`, journal clean).
- Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 9B
  `116 chars sha=0fcee4c7c9cb`; gfx1151 4B `111 chars sha=7e6229b260f6`.
- `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-windows-paths.sh` (8165 paths) and
  `check-windows-portability.sh` PASS; `build-containers.sh --check-module` covers all 11 image arches;
  `gate-optional-build.sh` SKIP (0 optional artifacts); `check-offline-tests.sh` PASS (4 environment-exempt).
