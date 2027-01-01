# TRAPS — what has already been paid for

**Binding trap lists (carried unchanged):**
* [`archive/work/upstream-rebase-261206/TRAPS.md`](../../archive/work/upstream-rebase-261206/TRAPS.md) (T-1…T-78)
* [`archive/work/upstream-rebase-261220/TRAPS.md`](../../archive/work/upstream-rebase-261220/TRAPS.md) (T-100…T-110)
* [`archive/work/upstream-rebase-261224/TRAPS.md`](../../archive/work/upstream-rebase-261224/TRAPS.md) (T-200…T-211)
* [`archive/work/upstream-rebase-261227/TRAPS.md`](../../archive/work/upstream-rebase-261227/TRAPS.md) (T-300…T-308)

## Delta-specific notes (2027-01-01, 139 commits, 87 shared files)

* **T-80 carries**: `ggml/src/ggml-cuda/fusion.cu` / `fusion.cuh` are delivery-deleted; upstream modifies them
  in `8899c4972`, `0447d8f3f`, `46974534e` (fusion debug API for test-fusion).  Port into
  `ggml-cuda-try-fuse.*` and keep the deletion (`git rm`), never resurrect the file.
* **T-62 carries**: upstream `src/llama-moe-cache.cpp` disk-backed host cache (`df263f8d2`) stays separate and
  dormant from the delivery CUDA `moe-expert-cache.{cu,h}`; union the CLI surface, keep delivery defaults.
* **T-42**: the snapshot is pinned at `2836c22f3`; re-check `origin/master` at session start.
* **T-43**: `preserve.py --after <upstream>` must be the ladder position, never `master`'s tip.
* **T-25**: `test-backend-ops` default mode is correctness, `perf` is timing.
* **T-20/T-21/T-23**: `-lv` per arm; pin `HIP_VISIBLE_DEVICES`; `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/B.
* **T-87 carries**: draft compute-buffer sharing (delivery r563 Meta decline + kill switch) vs `f9400339c` /
  `f7415fd02` / `9965d267d`.
* **T-6**: append-only positional initialisers (`llama_cparams.h`, `common_params`, model classes).
* **`vendor/cpp-httplib` + vendor update** (`850262008`, 790 lines) — upstream-only, no delivery overlap.
* **`9965d267d` graph arenas per topology (`#31156`)** — near the tip (ordinal 138); inspect for structural
  conflict (compute-buffer sharing, `llama-graph.*`, `llama-context.*`) and expect a ping-pong re-cut there.
* **`f9400339c` DFly2 native drafting (ordinal 100)** — 15 shared files across speculative/context/graph/models;
  likely the first structural stop; union with adaptive MTP and do not drop the delivery bucketing budget.
