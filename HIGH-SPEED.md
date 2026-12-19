# HIGH-SPEED.md — the fastest (lossy) prefill and decode configurations

**This repository exists to bring RDNA performance work to `llama.cpp` without silently changing what the model
computes.**  Its defaults are **numeric fidelity over speed**: every block is enabled out of the box with exact
(or the closest known-rounding) arithmetic, no environment variables are required, and the driving rule is
*"Any change that trades speed for correctness must never be enabled by default."*  Every lossy path is therefore
an explicit, documented opt-in (`ENVIRONMENT.md`, `DIAGNOSTIC.md`).

This file is for the opposite trade: people who just want to benchmark or run for the **highest possible
numbers** and do not care about logit fidelity, greedy-text reproducibility, or the delivery's prefill-logit
limits (mean KLD <= 0.005, same-top-p >= 98.0 %).  **These switches change the model's numerics and can flip
greedy tokens;** they are not the supported default configuration, and any correctness result obtained with
them is a property of the lossy arm, not of the delivery.  Read `ENVIRONMENT.md` and `DIAGNOSTIC.md` before
using them in production.

## Copy-paste one-liner

```bash
export GGML_CUDA_ALLREDUCE=q8ce LLAMA_SEQPAR_GATHER_BF16=1 GGML_CUDA_MMB_BF16_LEGACY=1 GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_I8=1 GGML_CUDA_MOE_KQ_F16=1 GGML_CUDA_MOE_KQ_F16_IQ=1 GGML_CUDA_MMB_HC16=1
```

Every variable is architecture- and model-gated, so the same line is safe on every supported box: the RDNA4-only
arms are inert elsewhere, the RDNA3_5-only arm is inert elsewhere, and the multi-GPU arm is inert on a single
device.  `GGML_CUDA_MMB_BF16_LEGACY=1` only takes effect on RDNA4 while `ROCBLAS_USE_HIPBLASLT=0` is pinned; on
Windows, sequence parallelism is off by default, so also set `LLAMA_SEQPAR=1` if you want its qwen4exp prefill
split (and its bf16 gather wire) there.

**RDNA4 dense note:** `GGML_CUDA_MMB_I8=1` takes precedence over `GGML_CUDA_MMB_FP8=1` when both are set.  I8 is
faster on `Q6_K` and has better accuracy; drop `GGML_CUDA_MMB_I8=1` to let the FP8 arm run instead (FP8 is faster
on `Q8_0` and `UD-Q4_K_M`).  They serve the same quantized dense layers.

## What each option does

| Option | What it does |
|---|---|
| `GGML_CUDA_ALLREDUCE=q8ce` | Lossy 8-bit wire for multi-GPU large all-reduce: faster tensor-split prefill, decode unchanged. |
| `LLAMA_SEQPAR_GATHER_BF16=1` | Lossy bf16 wire for sequence-parallel gathers: about 4% faster qwen4exp prefill on non-Windows. |
| `GGML_CUDA_MMB_BF16_LEGACY=1` | Legacy WMMA BF16 dense path: faster on RDNA4 with `ROCBLAS_USE_HIPBLASLT=0`, lossy. |
| `GGML_CUDA_MMB_FP8=1` | RDNA4 FP8 E4M3 dense prefill GEMMs: large prefill speedup, lossy; faster on Q8_0/Q4_K_M. |
| `GGML_CUDA_MMB_I8=1` | RDNA4 FWHT int8 dense prefill GEMMs: large speedup, lossy, better accuracy; faster on Q6_K. |
| `GGML_CUDA_MOE_KQ_F16=1` | Legacy f16 WMMA for routed Q4_K/Q5_K/Q6_K experts: faster prefill, lossy. |
| `GGML_CUDA_MOE_KQ_F16_IQ=1` | Legacy f16 WMMA for routed IQ experts: much faster prefill, lossy. |
| `GGML_CUDA_MMB_HC16=1` | RDNA3_5 hyper-connection BF16 side copies: faster long-prompt prefill, lossy, inert elsewhere. |

The lossy switches above mainly buy **prefill** speed; the delivery's default-on decode paths are already at full
speed (the routed-expert f16 kernels also serve decode where their shapes match).  Decode is not traded by the
dense MMB arms, which only activate above their token-count floors (128 or 512 tokens).

## Other lossy switches that are NOT in the one-liner

These exist and are lossy, but are omitted because on the current tree they are slower than the exact default or
are A/B/diagnostic arms rather than speed options:

* `GGML_CUDA_MMB_DENSE=1` — the legacy generic BF16 dense tile; it is slower than the current exact per-32
  INT8-WMMA defaults on RDNA3/RDNA3.5, and on RDNA4 its dense set and exact paths are unaffected.
* `GGML_CUDA_MMB_ROUTED=1` — the legacy BF16 routed path (RDNA4's opt-in row); not a measured win over the
  default on RDNA4, and RDNA3/RDNA3.5 already default to the exact routed path.
* `LLAMA_HC_GATEMIX=2` — a numeric opt-in arm (BF16 hyper-connection gate mix on RDNA4), not a general speed
  switch.
* `GGML_CUDA_MMB_BF16_DENSE=1` — forces the exact-order BF16 dense path even with hipBLASLt on (A/B only; it
  moves the output there without being a general speed option).

For the full catalogue see [`ENVIRONMENT.md`](ENVIRONMENT.md) and [`DIAGNOSTIC.md`](DIAGNOSTIC.md); the
correctness-divergence record that motivated keeping all of these strictly opt-in is in
[`archive/work/correctness-audit-2026-12-15/`](archive/work/correctness-audit-2026-12-15/README.md) and
GitHub issue #558.
