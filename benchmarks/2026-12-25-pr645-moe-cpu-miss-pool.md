# PR #645 -- CPU-miss MoE expert pool assessment (r642, 2026-12-25)

**Model shape (unless noted):** Qwen3.6-35B-A3B UD-Q4_K_M, 1 x R9700 (gfx1201), ROCm 10.2,
`-ngl 99 -ncmoe 40 -fa on -t 8`, `MOE_EXPERT_CACHE_MIB=1024`, `MOE_EXPERT_HEATMAP=load`,
`ROCBLAS_USE_HIPBLASLT=0`; `llama-cli -f prompts/code-python.txt` (542 prompt tokens, 1024 greedy
generation tokens) for the realistic-text arm; `llama-bench -p 512 -n 1024` for the synthetic arm.

## Assessment results (r642 build, default OFF)

- Patches applied cleanly with `--whitespace=error` to the r642 tree; whole-set `all` build rc 0 on
  gfx1201; `test-moe-cpu-pool` PASS (AVX2 vs scalar `max_ulp=0` all 5 formats; mock doorbell/pool).
- Default arm (unset) and `MOE_CPU_MISS_POOL=0` arm: no `moe_cpu_pool:` census, same greedy hash
  (`e378db26a5fb` at 32 tokens in gate 87); feature completely inert.
- Opt-in arm (`MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2` on 1024 MiB arena):
  `moe_cpu_pool: dev 0 armed ... doorbell=57984 B`, batches/jobs > 0, `gpu_timeouts=0`,
  `gpu_overflows=0`, `l2_ram=99.7%` in pool-backed mode.

### Realistic text (1024 tokens)

| arm | Prompt | Generation | greedy text |
|---|---:|---:|---|
| `MOE_CPU_MISS_POOL=0` | 646.0 t/s | 36.9 t/s | 3915 chars `sha=f319c7f8056b` |
| `MOE_CPU_MISS_POOL=auto` | 642.0 t/s | **44.9 t/s (+21.7%)** | 3805 chars `sha=a3ca4c8b15f5` |

Arena sweep on the same text (auto vs off, generation t/s): 2048 MiB 45.6/45.6, 4096 MiB 57.9/57.8,
8192 MiB 76.2/75.5 — the pool is neutral/dormant once the arena covers the active set.

### Synthetic random tokens (`llama-bench -p 512 -n 1024`)

- off ~50 t/s; auto 36.8 t/s (-26%) on repeated non-verbose runs; the same command with `-v` read
  57.9 once and 36.8 the next time (calibration updates 3 vs 1), i.e. timing-dependent.
- explicit `pcie_frac`: 0.95 -> 52.1, 0.80 -> 33.2, 0.20 -> 36.8, 0.0 -> 36.8 t/s.

### Numeric point (opt-in, explicit share)

`gate-prefill-logits.sh --model Qwen3.6-35B-A3B-UD-Q4_K_M --extra "-ncmoe 40" --pin
"MOE_EXPERT_CACHE_MIB=1024,MOE_EXPERT_HEATMAP=load,ROCBLAS_USE_HIPBLASLT=0" --ctx 128 --chunks 4 --ub 8
--candidate-env "MOE_CPU_MISS_POOL=auto MOE_CPU_MISS_POOL_PCIE_FRAC=0.2" --ab ""`:
base PPL 7.7226, **mean KLD 0.001368 / same-top-p 98.413 %** (within rounding limits, but the
active path is not greedy-identical; shipped opt-in).

## Decision and remaining work

Maintainer decision (2026-12-25): land as an **opt-in, default OFF** implementation of the
`wip/moe-cpu-overlap/` campaign direction; invite the submitter to pursue the auto-policy work
(periodic CPU/GPU sampling or startup CPU benchmark with a GPU-time threshold, and fall back when the
CPU no longer helps), graph/fault/doorbell concurrency safety, host-pool lifetime fencing, and the
campaign's remaining long-context/acceptance items.  See
`archive/work/pr-645-moe-cpu-miss-pool-r635/RESOLUTION.md`.
