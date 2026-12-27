# PR #670 resolution -- a restored prompt kept in the prompt cache is the last to be evicted (r665, 2026-12-27)

**Outcome:** accepted and integrated into existing block `0016`.  No block added, renumbered or retired; no new
environment variable, CLI option, `#define`, arithmetic change or numeric register row (`LLAMA_SERVER_CACHE_KEEP=0`
still turns the feature off).  The PR branch was merged into `main` (`33e16984`) for the formal merged-PR
acknowledgement, then the one-line order change and the contributor's test were folded into block `0016`, and the
submission directory moved whole here (no stub).

## What shipped

- `tools/server/server-slot-sched.cpp` (block `0016`): in `server_prompt_cache::load()`'s keep branch,
  `states.splice(states.begin(), states, it_best)` becomes `states.splice(states.end(), states, it_best)`.  The
  comment now names the eviction order: the restored entry is the LAST to be evicted, so with a full cache the
  `update()` right after the restore evicts an older conversation instead of the entry that just served it.
  `LLAMA_SERVER_CACHE_KEEP` and its `=0` kill switch are unchanged.
- `tools/server/tests/unit/test_kv_keep_only_active.py`: `test_restored_prompt_stays_in_full_cache` (the
  contributor's test, kept verbatim).
- `scripts/gate-cache-ram.sh` (gate 62): new `keepfull` arm -- default dense 4B, `-c 8192`, `--cache-ram 400`,
  three sequential 600-token prompts; the full-cache `update()` must fire (`cache size limit reached`) and the
  second request must still restore `>= 599` tokens.  `keep` (`--cache-ram 512`) had room and could not see this
  class; `keepfull` fails with the front splice and passes with the back splice.
- Block `0016` commit message carries the r665 note; patches `0012`..`0300` and `rdna-boosts-all.patch`
  regenerated (the unchanged blocks before `0016` differ only in the informational `From` SHA); `release.json`
  derived (`v20-9c6a37dab-r665`, tree `0fe53d25116996fc944bab6c54f8cc39840997c0`, derived tip `f610b2f7c`).
- Records: `CONTRIBUTORS.md` PR #670 row (`register`), `patches/README.md` 261227.013, `INVARIANTS.md` r665,
  `DIAGNOSTIC.md` §15, `MANIFESTS.md` gate 62, `scripts/README.md`, `benchmarks/2026-12-27-pr670-prompt-cache-keep-last.md`,
  `benchmarks/README.md`, `wip/CAMPAIGNS.md`, `WORKLOG.md` 261227.013.

## Assessment of the PR's claims

The defect and the mechanism are exactly as described.  `load()` is called from `update_prompt_cache()` before
`prompt_cache->update()`; with the kept entry at `states.front()` and the cache full, `update()`'s
`while (!states.empty() && capacity() > limit_size)` loop called `pop_oldest()` and dropped the kept entry
immediately.  Splice to `states.end()` puts the restored entry at the back (the last to be evicted), so the drop
takes the oldest other conversation.  No arithmetic is touched and the change is architecture-independent.

Reproduced on gfx1201 / ROCm 10.2:

- Unit model (tinyllama2 preset, 4096 ctx, `--cache-ram 1`, prompts 700/800/500, slot 0 then slot 1): pre-fix
  (r664 tree) logs `cache size limit reached, removing oldest entry`, second request `cache_n=0 prompt_n=603`
  (the streamed first request restored A, `cache_n=700`, `predicted_n=1000`) -> FAIL.  Fixed: second request
  `cache_n=700`, stream `cache_n=700 predicted_n=1000`, `(entry kept)` logged -> PASS.  `KEEP=0` reads
  `cache_n=0` and logs no kept line.
- `pytest unit/test_kv_keep_only_active.py`: **9/9 PASS** fixed; the new test alone FAILS pre-fix (1 failed, 8
  deselected) and passes fixed (1 passed).  Run in an isolated copy of the test harness with only the tiny preset
  warmed (the upstream `load_all` session fixture downloads many unrelated presets); no delivery or llama.cpp test
  source was changed beyond the PR's own patch.
- New gate arm `keepfull` (Qwen3.5-4B Q8_0, 1 GPU): pre-fix 1 restore / 1 kept / 1 full-cache eviction, second
  request `cache_n=0 prompt_n=603` -> FAIL; fixed 2 restores / 2 kept / 1 full-cache eviction, `cache_n=600
  prompt_n=3` -> PASS.
- The contributor's own 2x R9700 / ROCm 10.2 Flash-Next table (second request 64,375 tokens / 19.9 s under
  `KEEP=0` vs 26 tokens / 0.2 s with the fix) and their pytest run remain theirs; the mechanism and the full-cache
  failure reproduce here.  The disclosed tradeoff (with a full cache the oldest other conversation is evicted in
  place of the kept entry) is the natural LRU order for a restored entry, remains bounded by `--cache-ram`, and
  is accepted as the contributor described it.

## Placement and adaptations

- Folded into block `0016` (the layer that owns `server-slot-sched.cpp` and its test) by amending block `0016`'s
  commit and replaying blocks `0017`..`0300` (clean; the tree delta against r664 is exactly the PR's two files).
- No code adaptation was needed beyond the comment wording; the contributor's test is verbatim.
- Added the non-vacuous `keepfull` arm to gate 62, updated the `LLAMA_SERVER_CACHE_KEEP` row's eviction-order
  description and the gate 62 docs.  No `TODO.md` item, no numeric register row, no new env var or option.

## Validation (tree `0fe53d25116996fc944bab6c54f8cc39840997c0`, derived tip `f610b2f7c`, release `v20-9c6a37dab-r665`)

- `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17
  within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 252 rows /
  0 debt, numeric register 63 rows).
- Whole-set `all` build rc 0 at tree `0fe53d25...` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`).
- Gate 62 `gate-cache-ram.sh` full PASS (6 arms: `limit` worst 2044.1/2048 MiB, `evict` 870.0/1024 MiB with 30
  evictions, `reuseoff` 2043.3/2048 MiB, `keep` `cache_n=600 prompt_n=3`, `keepoff` `cache_n=0 prompt_n=603`,
  `keepfull` `cache_n=600 prompt_n=3`, journal clean); `gate-cache-disk.sh` PASS 18/18; `gate-park-idle-slots.sh`
  PASS; `gate-ckpt-reuse.sh` PASS (3 restored kept, 5 vs 8 created, A1-A4 identical); `gate-server-text-reuse.sh`
  PASS 20/20; `gate-kv-admit.sh` PASS (10 prompt-cache restores).
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, journal clean).
- Coherence: Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 (`fingon`) 9B
  `116 chars sha=0fcee4c7c9cb`, gfx1151 (`halo`) 4B `111 chars sha=7e6229b260f6`.
- `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt);
  `check-windows-paths.sh` (8183 paths), `check-windows-portability.sh` (1456 files), `check-macro-brace-init.py`,
  `check-tree-hygiene.sh`, `check-credit.sh` PASS; `build-containers.sh --check-module --force` covers all 11
  image arches; `gate-optional-build.sh` SKIP (0 optional artifacts).
- Gate evidence recorded on tree `0fe53d25116996fc944bab6c54f8cc39840997c0` for `gate-cache-ram`,
  `gate-cache-disk`, `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-server-text-reuse`, `gate-kv-admit`,
  `gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests` and
  `build-containers-check-module`.
