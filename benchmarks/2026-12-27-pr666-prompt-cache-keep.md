# r660: a restored prompt stays in the prompt cache while its slot runs -- PR #666

**Submission:** GitHub PR #666 (`@briansp2020`, `register`) -- `wip/prompt-cache-keep-restored-r657`:
`server_prompt_cache::load()` moved the matching entry out of the cache, so a second request on the same
conversation that arrived while the first slot still ran re-processed the whole prompt.  The contributor's
agent log: 148,690 tokens / 412 s; their 7900 XTX / ROCm 10.1 Muse Glimmer 1.5 30B two-request measurement:
`LLAMA_SERVER_CACHE_KEEP=0` second request 56,676 tokens / 47.8 s vs patch 23 tokens / 0.6 s.

**Tree:** `dd3dec988ebb718113901efdf5326fbc885f6e81` (derived tip `7b94f9c5d`, release
`v20-9c6a37dab-r660`).  **Blocks changed:** `0016` only (`tools/server/server-slot-sched.cpp`,
`tools/server/tests/unit/test_kv_keep_only_active.py`).

## Delivered

- `prompt_cache_keep()` (default on, `LLAMA_SERVER_CACHE_KEEP=0` restores consume-on-restore) and the
  `load()` branch: the slot gets `it_best->prompt.clone()`, the entry is spliced to the front of `states` (the
  first to be evicted), its state buffers stay in the cache and counted against `--cache-ram`; the next save
  of the slot removes it when contained.  `-lv 4` logs `(entry kept)`.
- `take()` logs `prompt cache spare buffer reused` at `-lv 4` (the pool census when keep leaves recycle and
  `take()` in one save).
- `test_kv_keep_only_active.py`: `test_restored_prompt_serves_second_request` (`keep=1` vs `0`).
- `gate-cache-ram.sh`: `keep` / `keepoff` arms; `gate-server-text-reuse.sh`: multi-slot isolation allows a
  shared prompt-cache restore on the pinned slot (no splice: `prompt_n > tail + 2`).

## Local verification (gfx1201 / ROCm 10.2)

`gate-cache-ram.sh` full (5 arms): `limit` worst reserved **2016.4 of 2048 MiB** (31 footprint lines, 158
state lines, 0 excess over 2x, 5 reuses, 7 restores, 7 evictions); `evict` **983.6 of 1024 MiB** (28
evictions, 7 reuses); `reuseoff` **1622.6 of 2048 MiB** (0 reuses, max spare 0); `keep`: 2 restores, 2 kept,
second request `cache_n=600 prompt_n=3`; `keepoff`: 1 restore, 0 kept, second request `cache_n=0
prompt_n=603`; GPU journal clean.

Other gates: `validate-set.sh` PASS (strict 21/21, tree `dd3dec...`, closure 17/32, syntax 73/76, rung 0
unexplained / 1 new env, hub churn 0, credit 0 debt, numeric 62 rows); whole-set `all` build rc 0 on
gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`); `gate-cache-disk.sh` PASS 18/18; `gate-park-idle-slots.sh`
PASS (8 park / 6 unpark, post-concurrency compaction, E == lazyoff); `gate-ckpt-reuse.sh` PASS (3 kept, 5 vs 8
created, A1-A4 identical); `gate-server-text-reuse.sh` PASS 20/20 (pin1 9 of 3058, no splice);
`gate-kv-admit.sh` PASS; `gate-prefill-logits.sh` **-0.000000 / 100.000 %** (NemoChonk MXFP4 2-device tensor
q8_0 `--ctx 512 --chunks 2 --ub 2048`, pinned, base `r657-prefill-r656.kld`, journal clean); coherence
Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU and 3-GPU tensor), gfx1100 9B `116 chars
sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; `check-gen-docs.sh`, `check-shlib-symbols.sh`
16/16, `check-windows-paths.sh`, `check-windows-portability.sh`, `build-containers.sh --check-module` (11
arches) and `check-offline-tests.sh` (4 environment-exempt) PASS.

The contributor's own 148K-token / 412 s log, their gfx1100/ROCm 10.1 table, and the python `pytest` run of
the new paper arm on their host remain theirs; the new arm is in the tree and the shipping-model keep/keepoff
oracle is the `gate-cache-ram.sh` arm above.
