# PR #720 -- RDNA4 wave32 0-ULP CPU-vs-GPU parity kernels for Q6_K (VDR2) and Q8_0 (VDR4) in `MOE_CPU_MISS_POOL` (r739, 2027-01-02)

**Submission:** contributor PR #720 (`@zhq445078388`).  **Outcome:** accepted and adapted onto r738 as an
opt-in improvement of `MOE_CPU_MISS_POOL` (default `MOE_CPU_MISS_POOL=0` unchanged, inert); no block added,
renumbered or retired; all five files belong to block `0001`.  Records in
`archive/work/pr-720-moe-cpu-pool-rdna4-q6k-q80-r739/RESOLUTION.md`.

**Tree:** `c14ff39ac3cc210610e1e2b40163640dd01bd9cc`, derived tip `86c1d4abd`, release
`v20-2836c22f3-r739`, base `2836c22f3`.

## What the contributor claimed (Windows 11 / dual R9700 gfx1201)

- New pure-C++17 scalar + AVX2+FMA exact kernels (`moe-cpu-pool-q6k-q80-rdna4.h`) for RDNA4 wave32
  `Q6_K` VDR2 (`n_groups = 2`) and `Q8_0` VDR4 (`n_groups = 16`), matching the GPU vec-dot, K-block
  accumulation and `16 -> 8 -> 4 -> 2 -> 1` butterfly bit-for-bit; route selection/order plumbing in
  `moe-cpu-pool-{plan.h,kernels.h,cu}`; 0-ULP tests including `Z_2`/`Z_16` row-phase invariance,
  `-128 * -128`, `+0.0f` sign and cancellation counterexamples, and `--falsify-q6k-order` /
  `--falsify-q80-order`.
- Default `MOE_CPU_MISS_POOL=0` unchanged (zero pool init); 5 files (all block `0001`), 0 hub headers,
  0 new env vars; patch hygiene clean; 3-arch Windows compile warning parity; offline tests PASS
  (69/69 negative controls); a real-silicon `gfx1201` 24-case / 1,185-row HIP-vs-CPU probe read 0/1,185
  mismatches (`max_ulp=0`) vs the generic baseline 754/1,185; dual-R9700 `Qwen4-35B-A3B-Q4_K_M` E2E
  non-regression with equal token/content SHAs.
- Linux builds/runs were not executed by the contributor (gfx1100/gfx1151 compile-checked only).

## Independent validation here (Linux, ROCm 10.2)

- **Offline:** `test-moe-cpu-pool` default PASS + 9/9 `--falsify*` RC=1 (including
  `--falsify-q6k-order`, `--falsify-q80-order`) on gfx1201/gfx1100/gfx1151;
  `test-moe-cpu-pool-oracle` 301/0 + 11/11 falsify RC=1; `test-moe-cpu-pool-v8` 141/141 + 13/13 falsify
  RC=1; `test-moe-cpu-ids-init` 64/0 + 3/3 legacy RC=1; `check-gen-docs.sh` OK; `check-offline-tests.sh`
  PASS (4 environment-exempt); `check-shlib-symbols.sh` 16/16 on all three boxes.
- **Whole-set `all` build:** rc 0 on gfx1201 (local), gfx1100 (`fingon`) and gfx1151 (`halo`).
- **Real-silicon RDNA4 parity (gfx1201, `llama-perplexity -c 128 --chunks 2 -ub 8 -b 8 -ncmoe 40`,
  `MOE_EXPERT_CACHE_MIB=1024`, pinned `MOE_EXPERT_HEATMAP=load`/`ROCBLAS_USE_HIPBLASLT=0`; base = pool OFF,
  candidate = `MOE_CPU_MISS_POOL=1 MOE_CPU_MISS_POOL_PCIE_FRAC=0.2`, pool active confirmed in the `-lv 4`
  census):**

  | model (expert tables) | pre-fix r738 pool ON | r739 pool ON | pool census (r739) |
  |---|---|---|---|
  | `Qwen3.6-35B-A3B UD-Q6_K-requant` (123 Q6_K) | 0.001158 ± 0.000199 / 96.825 % | **0.000001 ± 0.000001 / 100.000 %** | batches=2601 jobs=9664, timeouts/overflows 0 |
  | `Qwen3.6-35B-A3B Q8_0` (123 Q8_0) | 0.005188 ± 0.004008 / 98.413 % | **-0.000001 ± 0.000001 / 100.000 %** | batches=2604 jobs=10214, timeouts/overflows 0 |
  | `Qwen3.6-35B-A3B UD-Q4_K_M` (Q4_K + Q5_K + 3 Q6_K down) | 0.000161 / 99.206 % (r728 record) | **0.000000 ± 0.000001 / 100.000 %** | batches=1368 jobs=4896, timeouts/overflows 0 |
  | `Qwen4-35B-A3B Q4_K_M` (120 Q4_K, regression) | 0.000002 / 100.000 % (r728 floor) | **0.000002 ± 0.000001 / 100.000 %** | batches=2485 jobs=7479, timeouts/overflows 0 |

  The r738 binary reproduces the r728 Q6_K value (`0.001158 / 96.825 %`) exactly, confirming the point.
- **v8 L3 rescue on Q6_K:** `Qwen3.6-35B-A3B UD-Q6_K-requant` `-lme 2` normal arm
  `l3_inplace_jobs=28 l3_promote_ok=3 l3_fault_latched=0`; `MOE_CPU_MISS_POOL_INJECT_FAULT=timeout` arm
  `l3_host_rescues=2 l3_fault_latched=1`, same greedy text as OFF (`580 chars sha=f15b4aadf56d`).
- **Gate ladder (tree `c14ff39ac3cc210610e1e2b40163640dd01bd9cc`):** `validate-set.sh` PASS (strict 21/21
  fresh-tarball apply, tree match, whitespace OK, closure 22/32, block syntax 73/76, rung 0 unexplained /
  0 moved / 0 new, hub churn 0, credit 69 handles / 296 rows / 0 debt, numeric 119 rows, host-alloc clean);
  canonical `gate-prefill-logits.sh` **0.000000 / 100.000 %**; gate 87 `gate-moe-cpu-pool.sh` **PASS** on
  gfx1201 (default/off/opt-in `e378db26a5fb`; v8 L3 jobs/promote, kill switch suppresses, timeout
  latch+rescue, fault arms 0-ULP, journal clean) and gfx1100 (`0cc705e2ff62` default/off, `e378db26a5fb`
  opt-in non-exact expected, v8 arms PASS); gfx1151 APU `MOE_CPU_MISS_POOL=auto` dormant rc 0;
  `gate-host-pool.sh` **64/64** (`83d058e8af9c`); `gate-moe-promise.sh` PASS (`c16ca3874bc2`);
  `gate-host-expert-text.sh` 3/3 (`6081bf0ddec4`, pin `bed4f0c88454`); `gate-moe-residency-repro.sh
  --quick` PASS (`5b864cccc2a1`, evictions 9348, acceptance 0.67568); `gate-fusion-alias-copy.sh`,
  `gate-state-pipe.sh`, `gate-spec-purity.sh --no-probe --no-four-axis` (q8_0 `0fc94bf844e5`, bf16
  `9fde951db8b9`), `gate-moe-cache-cli.sh --no-prefix`, `gate-optional-build.sh` SKIP PASS; MTP four-axis
  Protocol A (Qwen3.6-35B-A3B UD-Q4_K_M, 1 GPU, `-n 3000`, bf16 KV, `-b/-ub 1024`, draft-mtp n3 vs none)
  `none == draft-mtp` all axes (R `9274 87870767ff66`, P `6226 83c8ddd5aac7`, C `12654 8a6a5dbf15cb`,
  K `2173 b99f18798b64`; MTP 209.3 / 208.1 / 230.1 / 250.4 t/s vs plain 115.2 / 112.7 / 115.2 / 116.2);
  `llama-batched-bench -npp 16 -ntg 32 -npl 1,4,8` rc 0 (27B Q8_0, 3-GPU tensor, q8_0 KV, TG
  32.15 / 137.12 / 232.06 t/s); coherence 4B `111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor),
  gfx1100 9B `116 chars sha=0fcee4c7c9cb`, gfx1151 4B `111 chars sha=7e6229b260f6`; GPU journals clean all
  three boxes.
- **Not run:** Windows/MSVC/dual-R9700 silicon (the contributor's), NVIDIA/CUDA compile, gfx1200 silicon.
