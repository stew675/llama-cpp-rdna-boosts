# PR #720 resolution -- RDNA4 wave32 exact CPU-vs-GPU parity kernels for Q6_K (VDR2) and Q8_0 (VDR4) in `MOE_CPU_MISS_POOL` (r739, 2027-01-02)

**Submission.** Contributor PR #720 (`@zhq445078388` / `yikuaier <445078388@qq.com>`, branch
`wip/moe-cpu-pool-rdna4-q6k-q80-r732`), one commit adding `wip/moe-cpu-pool-rdna4-q6k-q80-r732/` (README +
a 1,413-line patch cut against r732).  Merged into `main` (`8c537ea9`); the whole directory moved here (no
`wip/` stub).

**Outcome:** accepted and adapted onto r738 as an **opt-in improvement, default `MOE_CPU_MISS_POOL=0`
unchanged**.  No block was added, renumbered or retired; no hub header, TODO or numeric class row was
added.  The submission's claims check out against the code and reproduce on Linux/gfx1201: the Q6_K and
Q8_0 CPU kernels match the RDNA4 wave32 GPU vec-dot arithmetic bit-for-bit, and the old parity gap is
gone -- the all-Q6_K model's pool-active KLD falls from **0.001158 / 96.825 %** (r738/r728) to
**0.000001 / 100.000 %**, the all-Q8_0 model's from **0.005188 / 98.413 %** to **-0.000001 / 100.000 %**.
The contributor's Windows 11 / MSVC / dual-R9700 arms remain theirs.

## What shipped

All 5 files are owned by **block `0001`** (last-touch owner for the 4 modified files; the new header is an
explicit `0001` owner -- no old block touches it).

- `ggml/src/ggml-cuda/moe-cpu-pool-q6k-q80-rdna4.h` *(new)*: pure C++17 scalar and AVX2+FMA exact kernels
  for the RDNA4 wave32 MoE `mul_mat_vec_q_moe` arithmetic:
  - **Q6_K (VDR2, `n_groups = 2`, 16 sublanes per 256-element superblock)**: per sublane 4 explicit
    `i = 0..3` FMAs of the exact int32 `dot4 * sc` scaled by `d8[i&1]`, outer `fmaf(d, sumf, acc_g[kbx&1][s])`,
    and the GPU's `16 -> 8 -> 4 -> 2 -> 1` XOR butterfly (`Z_2` row-phase invariant).
  - **Q8_0 (VDR4, `n_groups = 16`, 2 sublanes per 32-element block)**: sign-extended 16-bit
    `cvtepi8_epi16 + madd_epi16` int32 dot (zero `-128 * -128` sign-wrap overflow), strict left-associative
    `d = dw * da`, outer FMA into `acc_g[kbx & 15][s]`, and the `16 -> 8 -> 4 -> 2 -> 1` butterfly
    (`Z_16` row-phase invariant), with bounds-checked `+64` AVX2 prefetch.
- `ggml/src/ggml-cuda/moe-cpu-pool-plan.h`: adds `moe_cpu_q6k_order` / `moe_cpu_q80_order` and the
  RDNA4 route selection for `MOE_CPU_QTYPE_Q6_K` / `MOE_CPU_QTYPE_Q8_0` (concrete `gfx1200`/`gfx1201`
  wave32, matching build flags, 16->8->4->2->1 reduction; non-RDNA4 / wave64 / upstream-reduction-order
  builds stay on `MOE_CPU_ROUTE_GENERIC_CPU` with `*_ORDER_DEFAULT` and the legacy 8192-float `out_buf`),
  plus the order fields in `moe_cpu_task_route`, `moe_cpu_bench_cache_key`, the GPU-GLU requirement and the
  micro-bench helpers.
- `ggml/src/ggml-cuda/moe-cpu-pool-kernels.h`: dispatches the RDNA4 orders to the AVX2+FMA or scalar
  kernels and threads `q6k_order` / `q80_order` through the GEMV helpers and host-GLU validation.
- `ggml/src/ggml-cuda/moe-cpu-pool.cu`: plumbs both orders through `moe_cpu_op_desc`, the doorbell
  execution, the CPU bench cache key and `moe_cpu_pool_publish` (including the multiwave GPU-GLU
  requirement for Q6_K/Q8_0, so a fused GLU never silently runs CPU `std::exp`).
- `tests/test-moe-cpu-pool.cpp`: updates the RDNA4 route-isolation checks (`Q6_K`/`Q8_0` -> `RDNA4_V1`,
  `glu_requires_gpu_act = true`), adds 0-ULP bit-exact tests against an independent 32-lane wave32
  reference (including `Z_2`/`Z_16` row phases, `-128 * -128` extremes, the `prod == 0`/negative-`d8`
  `+0.0f` sign case and catastrophic-cancellation counterexamples), and adds the deterministic negative
  controls `--falsify-q6k-order` / `--falsify-q80-order` (nine `--falsify*` modes total, all RC=1).

## Adaptation / polish

1. **Rebased from r732 onto r738.**  The submission was cut before the r738 v8 L3 / sync-rescue work; the
   only textual conflict was the context of the `moe_cpu_op_desc` field insertion (r738 added the v8
   descriptor fields after the fences), resolved cleanly.  The two r738 v8 host-rescue task-construction
   sites (`moe_cpu_pool_v8_check_or_rescue` and `moe_cpu_pool_v8_rescue_dirty_l3`) now propagate
   `q6k_order`/`q80_order` from the descriptor / route as well, so a rescue recomputes the same arithmetic
   order as the normal path instead of falling back to the generic CPU kernels.
2. **No new environment variable, CLI option, `#define`, hub-header edit, TODO or numeric-register row**;
   `MOE_CPU_MISS_POOL` keeps its opt-in default OFF and the numeric row `r642-moe-cpu-miss-pool` stays class
   `opt-in` (note updated).
3. All 5 files folded into block `0001` with `scripts/fold-into-blocks.py --fix-whitespace` onto r738
   (`base` `2836c22f3`, old tip `7381cefbc`): the four modified files' last-touch owner is `0001` and the
   new `moe-cpu-pool-q6k-q80-rdna4.h` is an explicit `0001` owner.

## Claim verification (Linux / ROCm 10.2; gfx1201 local, gfx1100 `fingon`, gfx1151 `halo`)

- **Static / offline:** `check-gen-docs.sh` OK; `check-offline-tests.sh` PASS (4 environment-exempt,
  `test-moe-cpu-pool` runs inside ctest); `test-moe-cpu-pool` default PASS + 9/9 `--falsify*` RC=1 on all
  three boxes (including `--falsify-q6k-order`, `--falsify-q80-order`); `test-moe-cpu-pool-oracle` 301/0 +
  11/11 falsify RC=1; `test-moe-cpu-pool-v8` 141/141 + 13/13 falsify RC=1; `test-moe-cpu-ids-init` 64/0 +
  3/3 legacy RC=1; whole-set `all` builds rc 0 on gfx1201, gfx1100 and gfx1151; `check-shlib-symbols.sh`
  16/16 on all three.
- **Real-silicon RDNA4 parity (gfx1201, `llama-perplexity -c 128 --chunks 2 -ub 8 -b 8 -ncmoe 40`,
  `MOE_EXPERT_CACHE_MIB=1024`, pinned `MOE_EXPERT_HEATMAP=load` / `ROCBLAS_USE_HIPBLASLT=0`; base = pool
  OFF, candidate = `MOE_CPU_MISS_POOL=1 MOE_CPU_MISS_POOL_PCIE_FRAC=0.2`, pool active confirmed by the
  `-lv 4` census):**

  | model (expert tables) | pre-fix r738 pool ON | r739 pool ON | pool census (r739) |
  |---|---|---|---|
  | `Qwen3.6-35B-A3B UD-Q6_K-requant` (123 Q6_K) | mean KLD **0.001158 ± 0.000199 / 96.825 %** | **0.000001 ± 0.000001 / 100.000 %** | batches=2601 jobs=9664, timeouts/overflows 0 |
  | `Qwen3.6-35B-A3B Q8_0` (123 Q8_0) | mean KLD **0.005188 ± 0.004008 / 98.413 %** | **-0.000001 ± 0.000001 / 100.000 %** | batches=2604 jobs=10214, timeouts/overflows 0 |
  | `Qwen3.6-35B-A3B UD-Q4_K_M` (Q4_K + Q5_K + 3 Q6_K down) | **0.000161 ± 0.000027 / 99.206 %** (r728 record) | **0.000000 ± 0.000001 / 100.000 %** | batches=1368 jobs=4896, timeouts/overflows 0 |
  | `Qwen4-35B-A3B Q4_K_M` (120 Q4_K, regression) | 0.000002 / 100.000 % (r728 floor) | **0.000002 ± 0.000001 / 100.000 %** | batches=2485 jobs=7479, timeouts/overflows 0 |

  The r738 binary reproduces the recorded r728 Q6_K number exactly (`0.001158 / 96.825 %`), confirming the
  measurement point.  The pre-fix r738 Q8_0 arm is measured here for the first time (`0.005188 / 98.413 %`).
- **v8 L3 rescue path, Q6_K:** on `Qwen3.6-35B-A3B UD-Q6_K-requant` with `-lme 2` the normal pool arm
  reads `l3_inplace_jobs=28 l3_promote_ok=3`, and `MOE_CPU_MISS_POOL_INJECT_FAULT=timeout` latches and
  executes the host rescue (`l3_host_rescues=2 l3_fault_latched=1`) with the same greedy text as OFF
  (`580 chars sha=f15b4aadf56d`) on both arms.
- **Gate 87 / release ladder:** see `benchmarks/2027-01-02-pr720-moe-cpu-pool-q6k-q80.md` and the
  `WORKLOG.md` 270102.007 entry.  Contributor's Windows 11 / MSVC / dual-R9700 silicon arms remain theirs;
  NVIDIA/CUDA compile and gfx1200 silicon were not run.

## Records

`release.json` (`v20-2836c22f3-r739`, base `2836c22f3`, tree `c14ff39ac3cc210610e1e2b40163640dd01bd9cc`,
derived tip `86c1d4abd`), `WORKLOG.md` 270102.007, `patches/README.md` 270102.007, `INVARIANTS.md` r739,
`CONTRIBUTORS.md` (PR #720, `register`), `MANIFESTS.md` current delivery + gate 87 + r739 row,
`scripts/README.md` gate 87, `ENVIRONMENT.md` §69, `scripts/numeric-defaults.tsv` row note,
`benchmarks/2027-01-02-pr720-moe-cpu-pool-q6k-q80.md`, `wip/CAMPAIGNS.md`.
