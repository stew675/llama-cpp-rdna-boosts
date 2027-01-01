# PR #716 -- CPU-miss MoE pool `auto` pre-gate and oracle hardening (r731, 2027-01-01)

**Submission:** contributor PR #716 (`@zhq445078388`, `wip/moe-cpu-pool-v71-pregate-r722`), cut against
r722 (15,187-line patch) and adapted onto r730.  Opt-in feature, default `MOE_CPU_MISS_POOL=0` OFF unchanged.

## Assessment summary

- **Sound, with polish.**  The active `auto` path gains a dormancy pre-gate (`PREGATE_DORMANT`, no startup
  micro-bench/threads/dispatcher until sustained decode-band cold traffic passes L2/L3 winsorized Page CUSUM
  and OS idle-core gates), exact `n_tok`/prefill isolation, a low-priority immutable-generation dynamic worker
  pool with fail-soft spawn, lockstep dual-GPU bench/transition coordination, settled `fast_skip`, and a
  true GPU fallback for dirty `-1` `cpu_ids_dev` masks.  Default/off inertness is preserved.
- **Static gates/phases:** two `#ifdef SCHED_BATCH` findings (system-header rule G) fixed with OS guards,
  `<system_error>` added, GCC 16 enum-cast warnings fixed; closure kept at 22 by moving dirty-count state
  behind block-0001 `moe_cpu_pool_*` APIs; test renamed to `test-moe-cpu-pool-oracle` and T35 added for the
  helper fail-soft hook the submission's README claimed via an unshipped standalone file.
- **Gate 87 updated** for the r731 auto semantics: auto arm stays `pregate_dormant_init` on the short run
  (`pregate_admits=0 pregate_cpu_bench_calls=0`), `MOE_CPU_PREGATE_DISABLE=1` restores the immediate
  auto oracle/bench, and a low-threshold `MOE_CPU_PREGATE_L2_*` arm admits `tier=L2` with one lazy bench.

## Reproduction on Linux (gfx1201 / ROCm 10.2 unless named)

- `test-moe-cpu-pool-oracle`: 301/301 checks (clang++/g++ -Wall -Wextra -Werror, default + scalar), all 11
  `--falsify*` modes RC=1; `test-moe-cpu-pool`: PASS + `--falsify`/`--falsify-policy9` RC=1.
- Whole-set `all` builds rc 0 and `check-shlib-symbols.sh` 16/16 on gfx1201, gfx1100 (`fingon`) and
  gfx1151 (`halo`).
- Gate 87 `gate-moe-cpu-pool.sh`: **PASS** on gfx1201 (default/off `e378db26a5fb`, opt-in `e378db26a5fb`,
  auto pregate dormant, legacy auto, low-threshold admit, fault arms 0-ULP, clean journal) and on gfx1100
  (default/off `0cc705e2ff62`, opt-in `e378db26a5fb`, all arms PASS); gfx1151 APU `MOE_CPU_MISS_POOL=auto`
  dormant (0 armed, rc 0).
- Live gfx1201 pre-gate run (`Qwen4-35B-A3B Q4_K_M`, 1 GPU, `-ncmoe 40`, `MOE_EXPERT_CACHE_MIB=1024`,
  `MOE_CPU_MISS_POOL=auto`, `-n 512`): `pregate_admit tier=L2` at `est_tokens=92`,
  `l2_mib_per_tok=277.9`, `cpu_bench=69.5 GB/s`, `init_pcie_frac=0.20`, then ABBA probe LOG `+2.7 %`
  backoff / frac 0.60 `-8.6 %` -> `STEADY_DMA_ONLY`, 0 timeouts/overflows, 3240 batches / 8534 jobs.
- Canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; `gate-host-pool.sh` 64/64 (hashes
  `83d058e8af9c` / `e8e834bc572a`); `gate-moe-promise.sh`, `gate-host-expert-text.sh` 3/3,
  `gate-moe-residency-repro.sh --quick` (acceptance 0.67568, evictions 9355), `gate-fusion-alias-copy.sh`,
  `gate-state-pipe.sh`, `gate-spec-purity.sh --no-probe --no-four-axis` (`0fc94bf844e5` / `9fde951db8b9`),
  `gate-moe-cache-cli.sh --no-prefix`, `gate-optional-build.sh` SKIP -- all PASS.
- MTP four-axis Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, draft-mtp n3 vs none):
  `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`,
  K `2173 b99f18798b64`); `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0 3-GPU tensor
  q8_0 KV, TG 32.16 / 137.49 / 220.20 t/s); coherence 4B `111 chars sha=7e6229b260f6` (1/3-GPU),
  gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; GPU journals clean.
- `validate-set.sh` PASS (strict 21/21, tree `0015cd45800e8d654cc7e7110953f2c743310b8f`, derived tip
  `7ce444991`, closure 22/32, syntax 73/76, rung 0 unexplained / 0 moved / 13 new, credit 68/291/0,
  numeric 119 rows); `check-offline-tests.sh` PASS (4 environment-exempt, twelve delivery tests).

## Not run / limits

- Windows/MSVC and dual-R9700 silicon arms are the contributor's; not run here.
- NVIDIA/CUDA compile not run (no NVIDIA host).
- The feature remains **opt-in, default OFF**; no default-on promotion is claimed or made.
