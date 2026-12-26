# PR #645 resolution -- CPU-miss MoE expert pool (r642, 2026-12-25)

**Outcome:** integrated into blocks `0001`, `0012` and `0016` as an **opt-in feature, default OFF**
(`MOE_CPU_MISS_POOL` unset/`0` = off; `auto`/`1` = enable).  No block was added, renumbered or retired.

## What shipped

- New pure-C++17 planner/worker/AVX2+scalar kernels in block `0001`:
  `moe-cpu-pool-base.h` (the PR's `moe-cpu-pool-plan.h`), `moe-cpu-pool-kernels.h`,
  `moe-cpu-pool.{h,cu}`, and the offline unit test `tests/test-moe-cpu-pool.cpp` (+ `tests/CMakeLists.txt`).
- Engine wiring in block `0012`: `moe-expert-cache.{cu,h}` (per-table `cpu_ids`, devremap L2-miss
  partitioning, fused `glu_q8`/`red_dst` delegation, telemetry census, `moe_cache_get_cpu_pool_table`)
  and `mmvq-moe.cu` (mapped-doorbell publish/wait-and-accumulate brackets).
- Graph-pass lifecycle hooks in block `0016`: `ggml-cuda.cu` (include + `moe_cpu_pool_pass_*` around
  graph compute/launch).
- Default changed to **OFF** in `moe_cpu_pool_parse_config()` (unset/empty/`0` => OFF).  The adaptive
  writer's dead `moe_cpu_pool_arena_active` helper was removed and two generic member/function names
  (`cv_work_`, `workers_`, `worker_loop`) were renamed to keep block closure at its pre-amendment 9.

## Why default OFF

- **Numerics are intentionally not greedy-identical while active.**  CPU AVX2/scalar accumulation
  differs from the GPU kernel path.  On gfx1201 / ROCm 10.2, Qwen3.6-35B-A3B UD-Q4_K_M, 1 GiB arena,
  1024-token greedy `code-python` generation: off `36.9 t/s` (`3915 chars sha=f319c7f8056b`), opt-in
  `44.9 t/s` (`3805 chars sha=a3ca4c8b15f5`) — a real win and a real text divergence.  The maintainer's
  decision (2026-12-25) is to accept that greedy purity is not guaranteed while the CPU assist is active.
- **The automatic calibration is not yet robust.**  The r642 assessment found:
  * calibration windows can all be consumed during prefill while `avg_rows > batch_dma_max_rows` blocks
    the DMA-only stand-down, then `updates_ >= 4` freezes a bad hybrid `pcie_frac`;
  * the metric measures only batch CPU GB/s, not wall-step time including the host round trip;
  * the host dispatcher parks in `wait_for(5 ms)` while the GPU spin-waits, adding up to ~5 ms of
    wake latency and making repeated synthetic runs timing-dependent (36.8 vs 57.9 t/s on the same
    `llama-bench -p 512 -n 1024` command);
  * a captured graph bakes `pcie_frac`/masks, and runtime dormancy/stand-down/fault does not
    invalidate that graph; a timeout/fault leaves delegated rows zeroed in the current token rather
    than falling back to GPU; one doorbell page per device is shared across streams/contexts; the CPU
    worker read is not fenced against host-pool slot eviction.
- **No gates or docs existed in the PR** and the contributor noted Linux ROCm 10.2 / slab gates were
  not run.  Gate 87 (`scripts/gate-moe-cpu-pool.sh`), docs §69, numeric register row and these
  records were added with the integration.

## Remaining work (invited from the submitter)

1. **A benefit oracle for the auto policy**: sample CPU and GPU generations periodically and pick the
   winner, or benchmark CPU throughput at startup and fall back to it only when the GPU sample falls
   below that threshold; never freeze a share from prefill windows; include wait latency in the
   decision.  Keep `MOE_CPU_MISS_POOL` default OFF until it is validated on real text and synthetic
   shapes across gfx1201/gfx1100/gfx1151.
2. **Graph-capture and fault safety**: invalidate or re-capture graphs when the pool arms/stands
   down/faults; make a timeout/fault recompute the delegated rows (or abort cleanly) instead of
   zeroing them; ensure per-device doorbell pages are reentrant across concurrent streams/contexts.
3. **Host-pool slot lifetime** for CPU reads (fence against pool eviction/write), and validation of
   the feature under `-sm layer` multi-device and server concurrency.
4. **The campaign's remaining items** (`wip/moe-cpu-overlap/README.md`): the prefill-side role,
   long-context coherence at 32K/128K, acceptance/two-slot purity, and the full upstream/PLE
   overlap questions; this PR lands a useful opt-in overlay, not the campaign's complete answer.
5. Linux/ROCm 10.2 gate validation on all three arches and a cost-record gate with explicit
   `MOE_CPU_MISS_POOL_PCIE_FRAC` arms before any default-on proposal.
