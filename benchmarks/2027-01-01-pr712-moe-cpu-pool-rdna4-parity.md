# PR #712 — RDNA4 CPU-miss pool exact parity and route isolation (r728)

Contributor PR #712 (`@zhq445078388` / `yikuaier <445078388@qq.com>`), folded into blocks `0001` +
`0016` as an opt-in improvement (default `MOE_CPU_MISS_POOL=0` unchanged).  Merged into `main`
`e1de1527`; submission archived at
`archive/work/pr-712-moe-cpu-pool-rdna4-parity-r728/`; release `v20-2836c22f3-r728`
(tree `0a9dd24b56616c0d1720c144b7cec35935a9334f`, derived tip `ae1bafa1e`).

## What was verified here (gfx1201 / ROCm 10.2)

| check | result |
| --- | --- |
| patch hygiene | SHA-256 `5d41d3ec…e509836`, 8 files +2163/-154; clean `git apply --whitespace=error` on r727 |
| whole-set `all` build | rc 0 on gfx1201 (`soar`), gfx1100 (`fingon`), gfx1151 (`halo`) |
| `tests/test-moe-cpu-pool` | default PASS on all three boxes; `--falsify`, `--falsify-q4k-order`, `--falsify-iq-order`, `--falsify-route`, `--falsify-glu-fallback`, `--falsify-generic-cap` all RC=1 on all three; scalar build PASS |
| gate 87 `gate-moe-cpu-pool.sh` | PASS on gfx1201 (default/off silent, same hash `e378db26a5fb`; opt-in/auto/fault arms armed, `gpu_timeouts=0 gpu_overflows=0`, 0-ULP fault fallback) |

## Live RDNA4 parity (`MOE_CPU_MISS_POOL=0` vs `=1`, explicit share 0.2, pool confirmed active by census)

| model (expert table types) | topology / shape | evidence |
| --- | --- | --- |
| `Qwen4-35B-A3B Q4_K_M` (120 Q4_K tables) | 1 GPU, `-ncmoe 40`, 1024 MiB arena | 128-token and 256-token greedy hashes identical OFF vs ON; `llama-perplexity -c 128 --chunks 2 -ub 8`: mean KLD `0.000002 ± 0.000001` / 100.000 % same-top-p, identical to the OFF-vs-OFF self-comparison floor (batches 2485 / jobs 7473) |
| `Qwen4-35B-A3B-IQ3_S` (123 IQ3_S tables) | 1 GPU, `-ncmoe 40`, 1024 MiB arena | 256-token greedy hash identical; `-ub 8` KLD `-0.000001 ± 0.000001` / 100.000 % (batches 2473 / jobs 7266) |
| `Qwen4-35B-A3B-IQ3_S` | 2 devices `-sm tensor`, `-ncmoe 40` | 128-token greedy hash identical; both devices armed (`batches=3090 jobs=8652`, `gpu_timeouts=0 gpu_overflows=0`) |
| `Qwen3.8-Flash-Next IQ3_S` (IQ3_S/IQ2_S gate+up delegated; IQ4_NL/Q2_0/IQ3_XXS unsupported) | 1 GPU, `-ncmoe 48`, PLE on CPU, 1024 MiB arena | 128-token greedy hash identical (`1113 chars sha=4423f1b8e34b`); `-ub 8` KLD `0.000000 ± 0.000001` / 100.000 % (batches 965 / jobs 3157) |

## Remaining non-exactness (not claimed fixed; follow-up PRs)

| model / shape | active pool result |
| --- | --- |
| `Qwen3.6-35B-A3B UD-Q6_K` (all Q6_K experts) | `-ub 8` mean KLD **0.001158 ± 0.000199**, same-top-p **96.825 %** (batches 2598 / jobs 9642) |
| `Qwen3.6-35B-A3B UD-Q4_K_M` (Q4_K gate/up, Q5_K + 3 Q6_K down) | `-ub 8` mean KLD **0.000161 ± 0.000027**, same-top-p **99.206 %** (batches 2680 / jobs 9524; Q5_K is unsupported and stays on GPU, the 3 Q6_K down tables are delegated and divergent) |
| `gfx1100` / `gfx1151` | generic route (`GENERIC_CPU`), legacy 8192-float cap, original divergent kernels (r662 numbers stand) |
| `gfx1200` | allowlisted as the RDNA4 sibling target (same wave32 kernels), not validated on silicon here |

## Default and policy

`MOE_CPU_MISS_POOL` remains **opt-in, default OFF** (maintainer decision 2027-01-01; r662 decision
unchanged), numeric register row `r642-moe-cpu-miss-pool` stays class `opt-in`.  The submitter has
follow-up PRs planned for the remaining parity gaps (`Q6_K`/`Q8_0`, non-RDNA4 routes).

## Gate ladder at r728 (tree `0a9dd24b56616c0d1720c144b7cec35935a9334f`)

See `WORKLOG.md` 270101.015 and `MANIFESTS.md` r728 row for the recorded ladder results.
