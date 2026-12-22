# RESOLUTION — PR #580, parallel prefill span reads and pageable span upload, promoted r599

**Status: PROMOTED (2026-12-22, r599) into existing block `0012`.**  Contributor PR #580 (`@zhq445078388`,
`yikuaier <445078388@qq.com>`) adds `MOE_HOST_POOL_STAGE_SPAN_PARALLEL` (default `1`, kill switch `0`) in
`ggml/src/ggml-cuda/moe-expert-cache.cu`:

- parallel span reads through the existing persistent `pf_read_pool` worker pool, up to `pool_fill_qd()` with
  two-deep batch pipelining and fail-soft per-expert fallback;
- one contiguous H2D per span when source and destination expert layouts are contiguous;
- `SPAN_MIN = 1` so isolated missing experts also take parallel span reads instead of the synchronous per-expert
  bounce path;
- non-blocking span-ring reuse through `cudaEventQuery` before ring growth/blocking wait;
- a pageable-upload fallback that serves expert-aligned unsplit ranges from the L1 arena + L2 host pool via
  `moe_cache_stage_kernel` on the owning compute stream, recording `pool_slot_event` on every L2 slot read
  (preserving the PR #577 drain contract);
- telemetry extended to `parallel=on/off`, `qd`, ring depth, `bounce_ms`, `ring_wait_ms`.

**Placement.**  Block `0012` only; no block created, renumbered or retired.  `0` restores the pre-change serial
behaviour.

**Validation (Linux gfx1201 / ROCm 10.2, tree `26c88d9fccdab307fad642c1ef60daaa14900bac`, derived tip
`69cb5b593`).**  Whole-set build rc 0; text identity on the 2-GPU layer host-expert shape
(Qwen3.6-35B-A3B Q8_0, `-ncmoe 24 -lme 8`, arena 2048 MiB, `MOE_EXPERT_HEATMAP=load`,
`ROCBLAS_USE_HIPBLASLT=0`): default == all-switches-off == r598 on the prose prompt and on the long-context
prompt; `-lv 4` census on the long-prefill arm (58 691 tokens, `-b/-ub 2048`) reads
`coalesced prefill reads (buffered pread, parallel=on qd=8 ring=32): 93834 reads, 159942.4 MiB ... 7465.0 ms
waiting for a ring buffer, fallbacks=0`.  A/B on that shape at `-b/-ub 2048`, `-c 65536`, `-n 32` read prompt
~2019 t/s default vs ~1990 t/s switches-off vs ~1990 t/s r598, identical text `143 chars sha=82df396a1b72`.
The contributor's Windows 11 / ROCm 10.0 arms remain theirs.

**Credit.**  `@zhq445078388` (`yikuaier <445078388@qq.com>`), PR #580, `register` row in `CONTRIBUTORS.md`;
record `WORKLOG.md` 261222.033, `INVARIANTS.md` r599, `patches/README.md` 261222.033.
