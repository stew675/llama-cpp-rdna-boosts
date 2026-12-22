# RESOLUTION — PR #579, sub-mirror device remap fast path (promoted r596)

**Status: PROMOTED (2026-12-22, r596) into existing blocks `0008` + `0012`.**  Contributor PR #579 (`@zhq445078388`,
`yikuaier <445078388@qq.com>`) adds `GGML_MOE_DEVREMAP_SUBMIRROR` (default `1`, kill switch `=0`) and the sub-mirror
single-block device-remap path in `ggml/src/ggml-cuda/moe-expert-cache.cu`.  The promotion review added the
Linux-reachability correction: the path is not Windows-WDDM-only; it is reachable on any table with neither a pinned
host master nor a covering host pool (for example the partial host-pool shape `-ncmoe 24 -lme 8`), while mirror tables
(`table_cold_ok(t) || t.dr_pool_ok`) keep the pre-existing asynchronous path unchanged.  The Windows-only parts are
the WDDM queue flush and periodic stream re-kick; the kernel/map/repair logic compiles and runs on Linux.

**Placement.**  Block `0008` carries the completion-word flags, globals, sub-mirror predicate, alloc/free fields,
miss-repair function and teardown telemetry; block `0012` carries the host-pool generation increments, the
`devremap_prep_locked` map/lag-replay changes and the `moe_cache_remap_dev` batch/sub-mirror launch branch (current
line ownership).  Block `0016` only replayed context around its `dr_last_ids` field insertion; no new block was
created, renumbered or retired.  #584 wires `MOE_EXPERT_CACHE_DEDUP` into the promoted repair path and the
`devremap_prep_locked` lag replay; see `../moe-submirror-decode-dedup-synergy-r578/RESOLUTION.md`.

**Validation (Linux gfx1201 / ROCm 10.2, tree `8bc179090863b24c9587c5b43caec30d347f0ad6`).**  Coherence on
Qwen3.6-35B-A3B Q8_0 (`-ncmoe 24 -lme 8`) reads one text `271 chars sha=8d733a56c740` on 1 GPU `-sm layer` and 3 GPU
`-sm tensor` across default / `GGML_MOE_DEVREMAP_SUBMIRROR=0` / `MOE_EXPERT_CACHE_DEDUP=1`; the `-lv 4` teardown reads
`device remap sub-mirror: submirror_hits=3902 submirror_repairs=847 submirror_fallbacks=0 (hit=82.16%, sync_free=100.00%,
timeouts=0, enabled=1)`; `gate-host-pool` 61/61, `gate-moe-residency-repro` PASS (8/8 claim `86b796d314e3`),
`gate-gather-mask` 10/10, `gate-fusion-alias-copy` PASS, `gate-moe-promise` seq PASS (`broken=0 repaired=0
stale=2256`; fault arm pre-existing abort reproduced identically on the r595 tree), canonical prefill-logit
0.000000 / 100.000 %.  The Windows 11 WDDM target arms in the original README are the contributor's evidence; no
Windows branch is claimed as run here.

**Credit.**  `@zhq445078388` (`yikuaier <445078388@qq.com>`), PR #579, `register` row in `CONTRIBUTORS.md`; record
`WORKLOG.md` 261222.026, `INVARIANTS.md` r596, `patches/README.md` 261222.026, release `v20-6a72ead81-r596`.
