# Wave 1 PR-1: Collapse Prefill MoE `up+gate` Micro-Splits to Unlock WMMA SwiGLU Fusion

Base: `v20-6a72ead81-r617` (`6a72ead81` + `rdna-boosts-all.patch` @ `a9dbc1af`, `tree d29c824d681e15d79e8c58552b49c83586ee690f`, `all_patch` SHA-256 `dad868e4c5ad3977cfd61b30979604f5a5ed02a4ed4f7848a976943ea0480292`)

Patch: `0001-ggml-sched-merge-prefill-MoE-up-gate-splits-to-unloc.patch`
- Size: `16,972` bytes
- SHA-256: `635986908464E435C2508E42ECFEE1F2F0B8B50DE82A002C006334BABA2F2579`
- Hygiene: pure LF, no BOM, 100% ASCII, `git diff --check` clean

## Problem

Under `-cmoe`, the ggml backend scheduler places the CPU-backed expert cache lookup/staging nodes between `ffn_moe_gate` and `ffn_moe_up` (and downstream SwiGLU ops). On a 48-layer `qwen4exp` model this creates 144 prefill splits (`145` on `-sm layer` with MTP), splitting `up`, `gate`, and `SwiGLU` into separate GPU subgraphs so the `ggml-cuda` INT8-WMMA `up+gate+SwiGLU` fusion (`pair=`) never fires (`0/0`).

## Mechanism

1. Pure planner header `ggml/src/ggml-sched-moe-merge-plan.h` classifies eligible prefill MoE `up+gate` split pairs while keeping lane/backend boundaries strict (`mixed_lanes=0`).
2. `ggml/src/ggml-backend.cpp` and `ggml/src/ggml-backend-meta.cpp` merge eligible adjacent prefill MoE `up+gate` splits when `GGML_SCHED_PREFILL_MOE_MERGE` is enabled (default ON; `=0` disables for A/B).
3. Both identity (full-VRAM `in_place`) and overflow (`staged`) paths are supported.

## Safety & Invariants

- Non-MoE models and decode splits are untouched (`TG` split count stays `50` on tensor/1x and `51` on `-sm layer`).
- `GGML_SCHED_PREFILL_MOE_MERGE=0` restores the exact legacy split layout.
- `GGML_SCHED_PIPELINE_BUFS=1` guard tested cleanly (`Arm6`: `0` errors, `0` corruption, `pair=0/376`, `splits=97/50`).
- Zero P2-1 staging refusals across all 11 verification runs (including `-sm layer` and `1x`).
- Standalone host unit test (`test_pr1_plan.cpp`): `93/93` checks pass; `--falsify` detects deliberate mismatch (`RC=1`).

## Real-Silicon Verification (2x / 1x AMD Radeon AI PRO R9700, `gfx1201`)

Verified on `v20-6a72ead81-r604` (`Qwen3.8-Flash-Next` `IQ3_S` / `Q4_K_M`, ~6.3K prompt, `ctx=32768`, KV `q8_0`, `-fa on -np 1 -cmoe -lme auto --seed 42`, `temperature=0`, `MOE_EXPERT_CACHE_STATS=1`, `MOE_EXPERT_HEATMAP=load`).

`test-backend-ops.exe test -o MUL_MAT_ID -b ROCm0`: `1793/1793` passed (`RC=0`).

| Arm | Mode | PP mean (t/s) | PP delta | TG mean (t/s) | TG delta | Splits (PP/TG) | `pair=` (in_place/staged) | `mixed_lanes` | SHA-256 Parity |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2x IQ3_S -sm tensor -ub 6144` No-MTP | `M0` | 3385.91 | - | 58.05 | - | `144/50` | `0/0` | 0 | - |
| | `M1` | 3460.07 | +2.19% | 59.05 | +1.72% | `97/50` (-47) | `564/0` | 0 | 3/3 bit-exact |
| `2x IQ3_S -sm layer -ub 2048` MTP | `M0` | 2679.02 | - | 99.03 | - | `145/51` | `0/0` | 0 | - |
| | `M1` | 2813.16 | +5.01% | 100.37 | +1.35% | `98/51` (-47) | `576/0` | 0 | 3/3 bit-exact |
| `2x Q4_K_M -sm tensor -ub 6144` No-MTP | `M0` | 56.89 | - | 19.81 | - | `144/50` | `0/0` | 0 | - |
| | `M1` | 59.03 | +3.76% | 19.98 | +0.86% | `97/50` (-47) | `0/564` | 0 | char 19/122 variance (overflow) |
| `2x Q4_K_M -sm layer -ub 6144` No-MTP | `M0` | 1115.94 | - | 27.02 | - | `145/51` | `0/0` | 0 | - |
| | `M1` | 1148.34 | +2.90% | 26.38 | -2.37% | `98/51` (-47) | `0/282` | 0 | char 19/493 variance (overflow) |
| `1x IQ3_S -ub 6144` MTP | `M0` | 1063.78 | - | 42.94 | - | `144/50` | `0/0` | 0 | - |
| | `M1` | 1169.61 | +9.95% | 44.59 | +3.84% | `97/50` (-47) | `0/288` | 0 | 3/3 bit-exact |

Note: All 9 `IQ3_S` requests matched SHA-256 bit-for-bit (`0-ULP`). On overflow `Q4_K_M` arms, both `M0` and `M1` produce coherent summaries with early word variation from non-identity execution and fused rounding (even `Arm3_M0` vs `Arm4_M0` with `MERGE=0` differs at char 585). The ~57-59 t/s `Q4_K_M -sm tensor` rate was pre-existing `r604` bounce-read behavior prior to `#613/#614`.

## Reproduction

```sh
git apply 0001-ggml-sched-merge-prefill-MoE-up-gate-splits-to-unloc.patch
GGML_SCHED_PREFILL_MOE_MERGE=0 llama-server ... # baseline
GGML_SCHED_PREFILL_MOE_MERGE=1 llama-server ... # default ON
```


_Note: All real-silicon benchmarks above were collected on Windows 11 / 2x Radeon AI PRO R9700 / 64 GiB RAM (`v20-6a72ead81-r604` baseline); Linux ROCm 10.2 / `GGML_CUDA_SLAB=1` gates were not run on this host._
