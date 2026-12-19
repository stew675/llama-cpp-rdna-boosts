# PR #567 — resolved: FOLDED into blocks `0000` + `0012` + `0016` at r574

The submission (`wip/fix-moe-cache-takeover-repair-promises-r565/` in PR #567, `@zhq445078388`) was assessed and
**accepted** on its six-hazard diagnosis and fix, with two review adjustments by current line ownership.

| what | where |
|---|---|
| block note | `patches/README.md` 261219.019 amendment + blocks `0000`/`0012`/`0016` |
| contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #567, `register`) |
| docs | `DIAGNOSTIC.md` §1.2 (`MOE_EXPERT_TAKEOVER_FAULT` values, new `MOE_EXPERT_CACHE_SELFTEST`) |
| engineering facts | `INVARIANTS.md` r574 |
| release record | `WORKLOG.md` 261219.019 |

## What was submitted

Five files, +531 / -75 (`ggml-cuda.cu`, `mm.cu`, `mmvq.cu`, `moe-expert-cache.{h,cu}`), patch SHA-256
`81ad0a7cdf66a20dec19f39def7445032fef0560d985f40a1dd275abc2c65680` (byte-identical to the `.AS-SUBMITTED` file
here; applies cleanly to the r573 tree).

- `B1` `stand_down_table_locked` erased the active promise's `g_alias_to_id` entry, so `moe_cache_repair_copy`
  could not find the shrunk table. Preserves the alias and scans `g_tables` by `(device, taken_cpy)` as a
  fallback.
- `B2` `moe_cache_release_arena` sets `g_enabled = false`; the consumer/fusion hooks skipped the still-live
  promise. Funnels every `t.taken_cpy` mutation through `set_taken_cpy_locked` with atomic
  `g_pending_promises` (`moe_cache_has_pending_promises()`), and checks pending promises in `repair_copy`,
  `fusion_serve`, `ggml_cuda_mul_mat_id` and the RDNA3_5 weighted-down gate (`C-W1`).
- `B3` `moe_cache_pass_end(device)` cleared every promise on the device when Meta `-sm tensor` child subgraph 0
  finished, dropping promises still needed by subgraphs `i >= 1`. `moe_cache_pass_end(device, cgraph)` clears
  only promises referenced by `cgraph` nodes; `ggml_backend_cuda_graph_compute` passes its `cgraph`.
- `C-GTT` `moe_cache_repair_copy` installs `device_guard`, uses `expert_host_src` + `copy_slot_from_src` +
  `expert_src_done(retire=false)` and falls back to a pageable 1-D/per-row `copy_slot_pageable` when the pinned
  tier refuses.
- `C-MIXED` fused lane probing uses `moe_cache_get_table_locked(..., consume_promise=false)`; only
  `moe_cache_redirect_fused` consumes both lane promises atomically under one lock.
- Verification hooks: `MOE_EXPERT_TAKEOVER_FAULT` accepts `1|slab`, `2|shrink`, `3|release`;
  `MOE_EXPERT_CACHE_SELFTEST=1` is wired in `moe_cache_init` and runs the B1/B2/B3 GPU byte-verify sub-tests.

## Review findings fixed in the fold

1. **`moe_cache_release_arena` did not decrement the resident accounting.** The B2 selftest exposed it: the
   arena bytes for every released table were zeroed in `t.slots` without `arena_bytes_delta`, so the exit
   census read `resident=0.1 MiB` with `tables=0`. Fixed by updating `arena_bytes_delta` in the release loop.
2. **The selftest assumed a clean cache.** Called while tables are live, the submitted flow registered a
   synthetic table keyed by a stack object and never dropped it. It now skips with an INFO line when
   `g_tables` is non-empty; on a clean init it leaves zero residual tables and `resident=0.0 MiB`.
3. **Block placement.** The submission named `0000`, `0001`+`0008`+`0012`, `0016`. The
   `moe_cache_has_pending_promises()` declaration must be in block `0000` for the block-`0000` `mm.cu`/`mmvq.cu`
   callers (closure 0), while the implementation and all `moe-expert-cache.cu` changes — including the
   `moe_cache_pass_end` declaration/comment update — sit in block `0012`; `ggml-cuda.cu`'s pass guard sits in
   block `0016`. Closure stays 0; syntax 66 == ratchet; rung reconciliation 0 unexplained / 1 new env.

## Verification on the r574 tree (gfx1201, ROCm 10.2)

Whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree
`77b56e7540ed8f8a3997a4c22a72e8f97e2502f5`, closure 0, syntax 66, rung 0 unexplained / 1 new env, credit OK,
hub-header OK); `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `MOE_EXPERT_CACHE_SELFTEST=1` PASS
(`B1=PASS B2=PASS B3=PASS`, exit census `tables=0 resident=0.0 MiB`); `gate-moe-promise.sh` PASS (`seq`
`broken=0 repaired=0 stale=2256`; `fault` `broken=240 repaired=240`, one text `c16ca3874bc2`);
`gate-prefill-logits.sh` PASS `0.000017 / 99.922 %`; `gate-host-expert-text.sh --quick` PASS 2/2
`337 chars sha=bed4f0c88454`; `gate-host-pool.sh` 61/61; `gate-moe-residency-repro.sh` PASS (8/8
`86b796d314e3`, rows-host 4/4, controls agree); `gate-meta-slot.sh` PASS (plain/fused/chain 568
`50ef4385ff0b`, role control diverges); `test-backend-ops -o MUL_MAT_ID` 1617/1617 (ROCm0);
`test-arg-parser` all tests OK; `TAKEOVER_FAULT=2|3` on 3-GPU `-sm tensor` read the same 595-char text
`c16ca3874bc2` with `broken=repaired>0`; GPU journal clean.  Remote builds: gfx1100 (`fingon`) and gfx1151
(`halo`) built the r574 tree, `MOE_EXPERT_CACHE_SELFTEST=1` PASS (`B1/B2/B3`) on both, and the 35B-A3B
host-expert `MOE_EXPERT_TAKEOVER_FAULT=0/2/3` arms read one text `73 chars sha=86b7f9b5aa80` on both.  The
contributor's Windows 11 / 2x R9700 arms remain theirs.
