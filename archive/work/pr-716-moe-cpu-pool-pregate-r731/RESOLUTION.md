# PR #716 resolution -- CPU-miss MoE pool auto-policy pre-gate and oracle hardening (r731, 2027-01-01)

**Submission.** Contributor PR #716 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/moe-cpu-pool-v71-pregate-r722`), one commit adding `wip/moe-cpu-pool-v71-pregate-r722/` (README +
an 15,187-line patch cut against r722).  Merged into `main` for merged-PR acknowledgement; the whole
directory moved here (no `wip/` stub).

**Outcome:** accepted and adapted onto r730 as an **opt-in improvement, default `MOE_CPU_MISS_POOL=0`
unchanged**.  No block was added, renumbered or retired; no hub header, TODO or numeric class row was
added.  The submission's core claims check out against the code and reproduce on Linux/gfx1201: the
default/off arms remain inert, the lazy `auto` pre-gate (`auto` mode) and the L2/L3 bounded-influence
winsorized Page CUSUM work, the low-threshold admission arm arms and benches once, and the worker-pool
helper fail-soft tests pass.  The contributor's Windows 11 / dual-R9700 silicon arms remain theirs.

## What shipped

- **Block `0001`** (`ggml/src/ggml-cuda/moe-cpu-pool-{plan,kernels}.h`, `moe-cpu-pool.{h,cu}`,
  `tests/test-moe-cpu-pool.cpp`, new `tests/test-moe-cpu-pool-oracle.cpp`): lazy pre-gate dormant startup
  (`PREGATE_DORMANT`), OS external-CPU/idle-core sampler and dynamic thread budget, low-priority worker
  pool with immutable per-generation helper set and fail-soft partial/zero spawn, bounded-influence
  winsorized Page CUSUM (`K_min = 4`, subnormal `H/4` guard), exact `n_tok`/prefill isolation,
  multi-token routing telemetry, `fast_skip` settled-oracle stride, full DMA-only dirty-clear guard and
  `moe_cpu_pool_*` dirty-count API shared with the expert cache.
- **Block `0012`** (`ggml/src/ggml-cuda/mmvq-moe.cu`): dirty `cpu_ids_dev` fail-safe GPU fallback arm.
- **Block `0016`** (`ggml/src/ggml-cuda/moe-expert-cache.{cu,h}`): per-device dirty/staged-dirty counts
  through the pool API, `n_tok`/remap-lag accounting, passive L2/L3 cold traffic telemetry, and
  per-table cold lookup; keeps PR #711's RAII init rollback and PR #712's route/order seams.
- **Block `0018`** (`tests/CMakeLists.txt`): registers `test-moe-cpu-pool-oracle` (301 checks, 11
  `--falsify*` RC=1, scalar build PASS), added to the required offline ctest list (twelve delivery tests).
- **Block `0019`** (`ggml/src/ggml-cuda/ggml-cuda.cu`): `moe_cpu_pool_pass_begin_fast_skip` pass guard.

## Polish and fixes made here

1. **Rebased onto r730** (the submission was cut against r722 and overlaps #711/#712): preserved #711's
   `alloc_all_locked` RAII init/sync/rollback, #712's route/order/multi-wave GPU-GLU/9984-float route
   isolation, and both test suites; every `moe_cpu_pool_max_jobs_for_shape` / bench-cache call carries
   #712's route + order key.
2. **Static-gate fixes**: `#ifdef SCHED_BATCH` replaced with the enclosing `__linux__` guard (the
   `check-system-headers.py` rule-G finding in `moe-cpu-pool.cu` and `moe-cpu-pool-kernels.h`), added
   `<system_error>` in `moe-cpu-pool-kernels.h`, and explicit `uint8_t`/enum casts for GCC 16's
   `-Werror=extra` conditional warnings.
3. **Block-closure preserved at 22**: moved the dirty/staged-dirty counters from `moe-expert-cache.cu`
   (block 0016) into `moe-cpu-pool.cu` (block 0001) behind `moe_cpu_pool_*` APIs so blocks 0001/0012 no
   longer reference block-0016 symbols; renamed a test-local `stood_down` to avoid the block-0008 field
   collision.
4. **Test hygiene**: renamed `test_perf_17kperf.cpp`/`test_perf_17kperf` to
   `test-moe-cpu-pool-oracle.cpp`/`test-moe-cpu-pool-oracle`; added `T35` exercising the helper-thread
   fail-soft hook (partial E1 / zero E2 spawn) that the submission's README claimed via a standalone
   `test_worker_pool_dynamic_limit` file not present in the patch; cleaned a duplicate comment; required
   offline ctest (`scripts/check-offline-tests.sh` + `scripts/README.md`, twelve delivery tests).
5. **Gate and docs**: gate 87 `scripts/gate-moe-cpu-pool.sh` updated for the r731 `auto` pre-gate: the
   auto arm must start `pregate_dormant_init` and stay dormant (`pregate_admits=0
   pregate_cpu_bench_calls=0`, no `armed`/`batches=`/`cpu_bench=`/fault), `MOE_CPU_PREGATE_DISABLE=1`
   restores the legacy immediate oracle/bench, and a low-threshold `MOE_CPU_PREGATE_L2_*` arm must admit
   `tier=L2` and run one lazy bench.  `ENVIRONMENT.md` §69 documents the tuning values;
   `DIAGNOSTIC.md` §69 documents `MOE_CPU_PREGATE_DISABLE` and the census lines; numeric row
   `r642-moe-cpu-miss-pool` records the note (class stays `opt-in` default OFF, maintainer decisions
   2026-12-25/27 and 2027-01-01 unchanged).

## Validation (tree `0015cd45800e8d654cc7e7110953f2c743310b8f`, derived tip `7ce444991`, release `v20-2836c22f3-r731`, base `2836c22f3`)

`validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace OK, closure 22 within
ratchet 32, block syntax 73 within 76, rung 0 unexplained / 0 moved / 13 new, hub churn 0, credit 68
handles / 292 rows / 0 debt, numeric 119 rows); whole-set `all` builds rc 0 on gfx1201 (`soar`/local),
gfx1100 (`fingon`) and gfx1151 (`halo`); `check-shlib-symbols.sh` 16/16 all three; `check-gen-docs.sh`
OK; `check-offline-tests.sh` PASS (4 environment-exempt, `test-moe-cpu-pool-oracle` required);
`test-moe-cpu-pool-oracle` 301/301 + 11 `--falsify*` RC=1 + scalar PASS and `test-moe-cpu-pool` PASS +
2 falsify RC=1 on gfx1201/gfx1100/gfx1151; canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**;
gate 87 `gate-moe-cpu-pool.sh` **PASS** on gfx1201 (default/off `e378db26a5fb`, opt-in `e378db26a5fb`,
auto dormant + legacy auto + low-threshold admit arms, fault arms 0-ULP, clean journal) and gfx1100
(default/off `0cc705e2ff62`, opt-in `e378db26a5fb` non-exact expected, all arms PASS); gfx1151 APU
`MOE_CPU_MISS_POOL=auto` dormant (0 armed, rc 0); live gfx1201 pre-gate run (Qwen4 Q4_K_M, 1 GPU,
`-ncmoe 40`, 1024 MiB arena) admitted `tier=L2` at `est_tokens=92`, `cpu_bench=69.5 GB/s`, then ABBA
stood down cleanly; `gate-host-pool.sh` **64/64** (`83d058e8af9c`, tsplit `e8e834bc572a`);
`gate-moe-promise.sh` PASS (`c16ca3874bc2`); `gate-host-expert-text.sh` 3/3 (`6081bf0ddec4`, pin
`bed4f0c88454`); `gate-moe-residency-repro.sh --quick` PASS (`5b864cccc2a1`, evictions 9355, acceptance
0.67568); `gate-fusion-alias-copy.sh`, `gate-state-pipe.sh`, `gate-spec-purity.sh --no-probe
--no-four-axis` (q8_0 `0fc94bf844e5`, bf16 `9fde951db8b9`), `gate-moe-cache-cli.sh --no-prefix`,
`gate-optional-build.sh` SKIP PASS; MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU,
`-n 3000`, bf16 KV, draft-mtp n3 vs none) `none == draft-mtp` all axes (R `9274 87870767ff66`,
P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`, K `2173 b99f18798b64`); `llama-batched-bench -npp 16
-ntg 32 -npl 1,4,8` rc 0 (27B Q8_0 3-GPU tensor q8_0 KV, TG 32.16 / 137.49 / 220.20 t/s); coherence 4B
`111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor), gfx1100 9B `116 chars sha=0fcee4c7c9cb`
(`fingon`), gfx1151 4B `111 chars sha=7e6229b260f6` (`halo`); GPU journals clean all three.  Not run:
Windows/MSVC real-silicon arms (the contributor's); NVIDIA/CUDA compile (no NVIDIA host).

## Records

`WORKLOG.md` 270101.021; `INVARIANTS.md` r731; `patches/README.md` 270101.021; `CONTRIBUTORS.md`
(PR #716, `register`); `MANIFESTS.md` current delivery + gate 87 + r731 row; `scripts/README.md` +
`scripts/check-offline-tests.sh` (twelve delivery tests); `ENVIRONMENT.md`/`DIAGNOSTIC.md` §69;
`scripts/numeric-defaults.tsv` row note; `benchmarks/2027-01-01-pr716-moe-cpu-pool-pregate.md`;
`archive/work/pr-716-moe-cpu-pool-pregate-r731/`; `wip/CAMPAIGNS.md`.
