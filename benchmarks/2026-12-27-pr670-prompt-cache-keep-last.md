# r665: a restored prompt kept in the prompt cache is the last to be evicted -- PR #670

**Submission:** GitHub PR #670 (`@briansp2020`, `register`) -- `wip/prompt-cache-keep-last-r662`, a correction to
the contributor's own r666 (`LLAMA_SERVER_CACHE_KEEP`).  The kept entry was spliced to the FRONT of `states`
("the first to be evicted"); with a full cache, `update_prompt_cache()` calls `prompt_cache->update()` right after
the restore, and its `capacity() > limit_size` loop pops `states.front()` -- so the kept entry was evicted at once
and a second request on the same conversation still re-processed the whole prompt.

**Tree:** `0fe53d25116996fc944bab6c54f8cc39840997c0` (derived tip `f610b2f7c`, release `v20-9c6a37dab-r665`).
**Blocks changed:** `0016` only (`tools/server/server-slot-sched.cpp`,
`tools/server/tests/unit/test_kv_keep_only_active.py`).  No new block, env var, CLI option, `#define`, arithmetic
or numeric register row.

## Delivered

- `server_prompt_cache::load()` (block `0016`): the keep branch splices the restored entry to `states.end()` (the
  last to be evicted) instead of `states.begin()`; the keep comment says why.  An older conversation is evicted
  instead, and the kept entry serves the second request.
- `tools/server/tests/unit/test_kv_keep_only_active.py`: `test_restored_prompt_stays_in_full_cache` (the
  contributor's test, kept verbatim).
- `scripts/gate-cache-ram.sh`: new `keepfull` arm (gate 62, sixth arm).  Default dense 4B at `-c 8192`, a
  600-token entry reserves ~170 MiB, so `--cache-ram 400` holds two entries and not three: three sequential
  600-token prompts leave A and B cached, continuing A saves C (with A held out, two states fit) and restores A
  kept, then the update sees three states and must evict an older conversation (`cache size limit reached` must
  fire and the second request must restore `>= 599` tokens).  `keep` (`--cache-ram 512`) had room and passes both
  the front and the back splice, so `keepfull` is the arm that actually grades this defect.

## Assessment of the PR's claims

The defect and the mechanism are exactly as described: pre-fix reproduces the failure, and the one-line order
change fixes it with no arithmetic change and no new knob.  The contributor's tradeoff note (an older conversation
is evicted instead of the just-restored clone) is the natural LRU order for a restored entry, remains bounded by
`--cache-ram`, and is disclosed; it is not a blocker.

- **Contributor's unit test (tinyllama2 model, 4096 ctx, `--cache-ram 1`, prompts 700/800/500):** pre-fix (r664)
  `cache size limit reached` fires, second request reads `cache_n=0 prompt_n=603` (the streamed first request
  itself restored A, `cache_n=700`) -> FAIL.  Fixed: second request `cache_n=700`, stream `cache_n=700
  predicted_n=1000`, `(entry kept)` logged -> PASS; `LLAMA_SERVER_CACHE_KEEP=0` reads `cache_n=0` and logs no
  kept line.  `pytest unit/test_kv_keep_only_active.py`: **9/9 PASS** with the fix; the new test alone FAILS
  pre-fix (1 failed / 8 deselected).  (Run on an isolated copy of the test harness with only the tiny preset
  warmed; the delivery/tree's test source is the PR's test verbatim.)
- **New gate arm `keepfull` (Qwen3.5-4B Q8_0, 1 GPU, gfx1201/ROCm 10.2):** pre-fix (r664) 1 restore, 1 kept,
  1 full-cache eviction, second request `cache_n=0 prompt_n=603` -> FAIL; fixed 2 restores, 2 kept, 1 full-cache
  eviction, second request `cache_n=600 prompt_n=3` -> PASS.
- **Contributor's own numbers** (2x R9700, ROCm 10.2, Qwen3.8 Flash-Next UD-IQ4_XS, `--cache-ram 10240`,
  `LLAMA_SERVER_LAZY_IDLE_SLOTS=0`, 45 tool-call conversations; second request 64,375 tokens / 19.9 s under
  `KEEP=0` vs 26 tokens / 0.2 s with the fix) are theirs; the mechanism and the full-cache failure reproduce
  here, and the server-side code path is architecture-independent.

## Local verification (gfx1201 / ROCm 10.2)

- `scripts/validate-set.sh` PASS: strict 21/21 fresh-tarball apply, tree match, whitespace check 15, closure 17
  within ratchet 32, block syntax 73 within 76, rung 0 unexplained, hub churn 0, credit 66 handles / 252 rows /
  0 debt, numeric register 63 rows.
- Whole-set `all` build rc 0 at tree `0fe53d25...` on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`).
- Gate 62 `gate-cache-ram.sh` full PASS (6 arms): `limit` worst reserved **2044.1 of 2048 MiB** (5 reuses, 7
  restores, 11 evictions), `evict` **870.0 of 1024 MiB** (30 evictions, 26 reuses), `reuseoff` **2043.3 of
  2048 MiB** (0 reuses, max spare 0), `keep` `cache_n=600 prompt_n=3`, `keepoff` `cache_n=0 prompt_n=603`,
  `keepfull` 2 restores / 2 kept / 1 full-cache eviction / `cache_n=600 prompt_n=3`; GPU journal clean.
- `gate-cache-disk.sh` PASS 18/18; `gate-park-idle-slots.sh` PASS (3-GPU tensor 8 park / 6 unpark,
  post-concurrency compaction, E == lazyoff); `gate-ckpt-reuse.sh` PASS (3 restored kept, 5 vs 8 created, A1-A4
  identical); `gate-server-text-reuse.sh` PASS 20/20 (multi-slot pin1 9 of 3058, no splice); `gate-kv-admit.sh`
  PASS (10 prompt-cache restores).
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %** (Qwen3.8-27B Q8_0, journal clean).
- Coherence: Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on 1 GPU and 3-GPU `-sm tensor`; gfx1100 (`fingon`)
  9B `116 chars sha=0fcee4c7c9cb`; gfx1151 (`halo`) 4B `111 chars sha=7e6229b260f6`.
- `check-gen-docs.sh` PASS; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4 environment-exempt);
  `check-windows-paths.sh` (8183 paths), `check-windows-portability.sh` (1456 files), `check-macro-brace-init.py`,
  `check-tree-hygiene.sh`, `check-credit.sh` PASS; `build-containers.sh --check-module --force` covers all 11
  image arches; `gate-optional-build.sh` SKIP (0 optional artifacts).

**Gate evidence** recorded on tree `0fe53d25116996fc944bab6c54f8cc39840997c0` for `gate-cache-ram`,
`gate-cache-disk`, `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-server-text-reuse`, `gate-kv-admit`,
`gate-prefill-logits`, `check-gen-docs`, `check-shlib-symbols`, `check-offline-tests` and
`build-containers-check-module`.
