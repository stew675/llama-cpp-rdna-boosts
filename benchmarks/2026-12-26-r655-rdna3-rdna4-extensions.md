# r655 — TODO #496: r621's dense k-quant, routed MXFP4 and fused FFN-activation optimizations extended to RDNA3_0 and RDNA4

**Date:** 2026-12-26.  **Boxes:** gfx1201 (R9700, ROCm 10.2), gfx1100 (`fingon`, 7900 XTX, 24 GiB, ROCm 10.2),
gfx1151 (`halo`, Strix Halo APU, ROCm 10.2).  **Tree:** `de2ca0be3fd4a010c9e234e7c6e64129886b31a2`, derived tip
`b03bdd0ac`, release `v20-9c6a37dab-r655`.  **Blocks:** `0006` + `0012` + `0016`; no new block, no new env var or
option.

## What changed

* **Dense exact per-32 Q4_K/Q5_K/Q6_K INT8-WMMA** (`GGML_CUDA_MMB_KQUANT_I8`, default ON): runtime scope extended
  from RDNA3_5 to RDNA3_0/RDNA3_5/RDNA4.  Admission asks the arch's own `ggml_cuda_should_use_mmq(t, cc, T, 0)`
  instead of a fixed `Q6_K T <= 256`: RDNA3_5 Q6_K `T <= 256`, RDNA3_0 Q6_K `T <= 128` (`GGML_CUDA_Q6K_MMQ=1`
  extends only where it routes MMQ), RDNA4 declines its default Q4_K/Q6_K `ne11 >= 1536` hipBLASLt-BF16 route and
  serves those only under `ROCBLAS_USE_HIPBLASLT=0` where stock is MMQ again.  The gfx12 8-byte WMMA fragment
  shim was already in the kernel.
* **Routed MXFP4 exact per-32 INT8-WMMA** (`GGML_CUDA_MMB_ROUTED`): enabled on RDNA3_0 (was RDNA3.5-only) via
  the routed predicates; RDNA4 keeps `routed=0` and stock MMQ (routed MXFP4 on RDNA4 deliberately deferred; not
  added to `mmq-moe-kq-f16.cu`).
* **Fused FFN activation** (`GGML_CUDA_MMB_FFN_ACT_Q8_1` / `GGML_CUDA_FFN_ACT_F32`): matcher and helper now
  accept RDNA3_0/RDNA3_5/RDNA4; the RDNA4 decode-side MMVQ `GGML_CUDA_FFN_ACT_Q8_1` fuse stays first and
  unchanged.

## Prefill-logit exactness (`scripts/gate-prefill-logits.sh`, pins `ROCBLAS_USE_HIPBLASLT=0`)

| arch | point / A/B | result | base PPL |
|---|---|---|---:|
| gfx1100 | Qwen3.8-27B Q4_K_M `ub512` vs `GGML_CUDA_MMB_KQUANT_I8=0` | **-0.000011 / 100.000 %** | 5.8988 |
| gfx1100 | Qwen3.5-4B Q5_K requant `ub512` vs `KQUANT_I8=0` | **-0.000012 / 100.000 %** | 8.7371 |
| gfx1100 | Qwen3.5-4B Q6_K requant `ub128` vs `KQUANT_I8=0` | **0.000001 / 100.000 %** | 8.5580 |
| gfx1100 | NemoChonk MXFP4 `-ncmoe 32` `ub512` vs `GGML_CUDA_MMB_ROUTED=0` | **0.000000 / 100.000 %** | 5.4410 |
| gfx1100 | gpt-oss-20B-MXFP4_MOE `ub512` vs `ROUTED=0` | **-0.000000 / 99.902 %** | 445.9936 |
| gfx1100 | NemoChonk MXFP4 `-ncmoe 32` `ub512` vs FFN pair off | **0.000000 / 100.000 %** | 5.4410 |
| gfx1201 | Qwen3.8-27B Q4_K_M `ub512` vs `KQUANT_I8=0` | **-0.000000 / 100.000 %** | 5.8688 |
| gfx1201 | Qwen3.8-27B Q5_K_M `ub512` vs `KQUANT_I8=0` | **0.000001 / 100.000 %** | 5.8127 |
| gfx1201 | Qwen3.8-27B Q6_K `ub256` vs `KQUANT_I8=0` | **-0.000000 / 100.000 %** | 5.7926 |
| gfx1201 | NemoChonk UD-Q4_K_XL 3-device tensor `ub512` vs FFN pair off | **-0.000000 / 100.000 %** | 5.4504 |

All runs pin `ROCBLAS_USE_HIPBLASLT=0` and (MoE) `MOE_EXPERT_HEATMAP=load`; GPU journal clean in every run.
The gpt-oss point's 99.902 % is one near-tie on a base PPL 445.99 wikitext point; the NemoChonk routed point is
the 100.000 % exact row.  The Q5_K/Q6_K 4B points are local requantizations of Qwen3.5-4B-Q8_0 with
`llama-quantize` (the gfx1100 fleet has no Q6_K model; the Q5_K result matches the dense gfx1201 point).

## Performance (same-build `llama-bench`, idle box, pin `ROCBLAS_USE_HIPBLASLT=0`)

| arch | model | test (arm) | off | default | delta |
|---|---|---|---:|---:|---:|
| gfx1100 | Qwen3.8-27B Q4_K_M (`-b/-ub 2048`) | pp512 / pp2048 vs `KQUANT_I8=0` | 1159.50 / 1221.92 | **1160.25 / 1229.93** | +0.1 % / +0.7 % |
| gfx1201 | Qwen3.8-27B Q4_K_M (`-b/-ub 2048`) | pp512 / pp2048 vs `KQUANT_I8=0` | 1444.03 / 1463.11 | **1463.26 / 1464.66** | +1.3 % / +0.1 % |
| gfx1100 | gpt-oss-20B-MXFP4_MOE (`-ub 512`) | pp512 / pp2048 vs `ROUTED=0` | 4499.89 / 5293.84 | **5657.00 / 6044.84** | **+25.7 % / +14.2 %** |
| gfx1100 | NemoChonk MXFP4 `-ncmoe 32` (`-ub 512`) | pp512 vs FFN pair off | 371.87 | **373.74** | +0.5 % |

RDNA4's default large-T Q4_K/Q6_K route is hipBLASLt-BF16 (r483) and is untouched: the exact arm declines there,
so the measurement above is the pinned `ROCBLAS_USE_HIPBLASLT=0` point where stock is MMQ and the arm runs.

## Op matrices, builds and coherence

* `test-backend-ops` full `-o MUL_MAT` **3796/3796** and `-o MUL_MAT_ID` **1805/1805** on both gfx1100 and
  gfx1201; filtered `MUL_MAT type_a=q4_K/q5_K/q6_K` pass on gfx1100 (185/116/96), gfx1201, and gfx1151;
  `MUL_MAT_ID type_a=mxfp4` 134/134 on gfx1100 and gfx1151.
* Whole-set `all` builds rc 0 on gfx1201, gfx1100 (`fingon`) and gfx1151 (`halo`).
* Coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` on gfx1201 1 GPU and 3-GPU `-sm tensor`, and on
  gfx1151 (`halo`, 4B); gfx1100 (`fingon`) 9B Q8_0 `116 chars sha=0fcee4c7c9cb`.
* `scripts/validate-set.sh` PASS (strict 21/21, tree `de2ca0be3fd4a010c9e234e7c6e64129886b31a2`, closure 9
  within ratchet 32, block syntax 74 within 76, rung 0 unexplained, hub churn 0, credit 0 debt, numeric
  register 44 rows); `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` PASS;
  `check-offline-tests.sh` PASS (4 environment-exempt); Windows/header/macro-brace lints PASS.

## Records

`WORKLOG.md` 261226.022; `patches/README.md` 261226.022; `INVARIANTS.md` r655; `TODO.md` #496 retired;
`scripts/numeric-defaults.tsv` r655 rows; `ENVIRONMENT.md` §10.10; `DIAGNOSTIC.md` §10.11.
