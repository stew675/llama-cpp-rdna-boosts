# PR #657 resolution -- CPU-miss MoE expert pool hardening (r648, 2026-12-26)

**Outcome:** integrated into blocks `0001`, `0012` and `0016` on the r647 tree as a hardening amendment of
the existing opt-in CPU-miss MoE expert pool (PR #645).  No block was added, renumbered or retired; no hub
header touched; `MOE_CPU_MISS_POOL` remains **opt-in, default OFF**.

## What shipped

- **Block `0001`**: wall-step `us_per_pass` ABBA auto-policy oracle (400 ms warmup, `A1/A2` drift retry,
  one conservative backoff, 30 s reprobe cooldown, rolling high-hit stand-down, unbounded EMA decode-only
  calibrator, live mapped `live_pcie_q16`), 48 MiB L3-evicting startup CPU micro-bench across 5 quants,
  Dekker `seq_cst` wakeup / 50 ms hot window, 4-slot per-stream doorbell slot state machine, host-pool slot
  fence view, shared host/device fallback-lane resolver, the 16 B VRAM fallback flag and conditional
  `moe_cpu_pool_fallback_red_dst` kernel, and `MOE_CPU_MISS_POOL_INJECT_FAULT`.
- **Block `0012`**: Dekker host-pool slot eviction fencing (`cpu_readers` / `fence_slot_expert`, deferred
  async-D2H fence promotion, multi-GPU shared-pool lifetime guard), per-stream doorbell slots and graph
  invalidation on `STEADY_DMA_ONLY` enter/exit + dormancy/fault/teardown, live mapped `pcie_q16` read in
  `moe_cache_remap_kernel`, cold-source guards and fail-closed launch checks, and the conditional GPU true
  fallback launch in `mul_mat_vec_q_moe`.
- **Block `0016`**: the graph-pass guard scans `MUL_MAT_ID` token width once per pass while the pool is
  active and passes it to `moe_cpu_pool_pass_begin`.

## Adaptations in the fold

- The submission was cut against r646; it applied cleanly onto r647.  All hunks were folded on a rebuilt
  r647 chain (base `9c6a37dab`), preserving block line ownership.
- `tests/test-moe-cpu-pool.cpp`'s new local `stood_down` was renamed `hit_standdown`: the closure checker
  registered it as a FIELD inversion against block `0008` and would have grown the closure count 9 -> 10.
- `scripts/gate-moe-cpu-pool.sh` (gate 87) extended with an auto-oracle arm and `timeout`/`invalid`/
  `overflow` fault-injection census + 0-ULP text arms.
- `ENVIRONMENT.md` §69 / `DIAGNOSTIC.md` §69 updated; `MOE_CPU_MISS_POOL_INJECT_FAULT` documented as a
  diagnostic test hook.  `MANIFESTS.md` gate 87, `scripts/README.md`, `patches/README.md` 261226.004,
  `INVARIANTS.md` r648, `CONTRIBUTORS.md`, `WORKLOG.md` 261226.004 and
  `benchmarks/2026-12-26-pr657-moe-cpu-overlap-hardening.md` record the work.
- Default stays **OFF** (maintainer decision r642; the remaining 128K coherence, two-slot purity and
  `-sm layer`/`-sm tensor` acceptance matrix are still open for any default-on proposal).

## Evidence

Linux ROCm 10.2 / gfx1201: unit suite 12/12 + `--falsify` RC=1; 3-arch compile rc 0 / 0 warnings;
gate 87 PASS (default/off `e378db26a5fb`, auto oracle `cpu_bench=77.2 GB/s -> init pcie_frac=0.10`,
`gpu=0.673` vs `cpu=0.580 ms/pass` +16.1 % -> `STEADY_ACTIVE`, timeout/invalid/overflow each `status=6/1/4`
+ `gpu_fallbacks=1` and OFF hash `0c2291183d46` at 64 tokens, GPU journal clean); `gate-host-pool.sh`
56/56; `gate-moe-devremap-partial.sh` PASS; `validate-set.sh` PASS (tree
`508e9488310edcfae0b9c97e51d5e534a04b7bef`, closure 9, hub churn 0, credit 0 debt); whole-set `all`
build rc 0; `check-offline-tests.sh` PASS; `gate-moe-promise.sh` PASS (120/120 repaired, `c16ca3874bc2`); `gate-moe-residency-repro.sh --quick` PASS (acceptance 0.68836); `gate-mwr-exact.sh` PASS (`175fec3fe943`); canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %;
coherence 4B `7e6229b260f6`.  Cross-arch: gfx1100 (`fingon`) build rc 0 + gate 87 PASS
(default/off `0cc705e2ff62`, fault arms 0-ULP); gfx1151 (`halo`) build rc 0 + unit/falsify +
4B coherence `7e6229b260f6` + 35B `auto` dormant (APU).  The contributor's Windows 11 / 2x R9700 arms remain theirs.
