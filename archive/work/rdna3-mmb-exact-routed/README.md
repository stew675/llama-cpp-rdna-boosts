# RDNA3 / RDNA3.5 exact routed MMB IQ4 path (A7) — resolved r558

**Status: RESOLVED at r558 (2026-12-18), extended default-on to RDNA3_0 at r559.**  On RDNA3/RDNA3_5 the MMB routed (`MUL_MAT_ID`) path no
longer serves the divergent BF16 dequantising tile.  It now dispatches exact per-32 `Q8_1 x IQ4_NL/IQ4_XS`
INT8-WMMA GEMM and fused `gate+up+SwiGLU` kernels on the gfx11 fragment shim, and every other routed
weight type stands the MMB routed path down to stock MMQ (`GGML_CUDA_MMB_ROUTED=0` remains the stock
fallback).  The r557 default measured **0.017507 / 97.764 %** on the gfx1151 IQ4_XS MoE point; the
r558 default measures **-0.000004 / 100.000 %** against the same-base `MMB_ROUTED=0` arm.

## What changed (block `0006`)

* `ggml/src/ggml-cuda/mmb.cu`: exact routed INT8-WMMA kernels for `IQ4_NL` and `IQ4_XS` (standalone and
  fused GLU), with big `BM=128/BN=128` and small `BM=64/BN=32` descriptor tiles, register prefetch
  overlapped with the WMMA loop, the existing exact Q8_1 per-32 activation cache/quantiser, and the
  same gfx11 16-byte WMMA fragment map as r557's exact dense kernels.  On RDNA3 the routed predicate
  admits only these exact types; RDNA4's opt-in routed BF16 row is unchanged (default off).
* RDNA3/RDNA3_5 default `glu_thresh = routed_thresh = 64` (RDNA4 keeps 32).  At r559 the RDNA3_0 default `c.routed` flips 0 -> 1 as well: on gfx1100 the exact routed path reads -0.000004 / 100.000 % vs stock MMQ and is +7.1 / +6.8 % at pp2048/4096.
* RDNA3/RDNA3_5 default `c.routed = 1` for the exact path; other routed types stand down to stock MMQ; RDNA4 keeps its routed row off by default.
* `tests/test-backend-ops.cpp`: `MUL_MAT_ID` and `MUL_MAT_FUSION` cases for IQ4_NL/IQ4_XS at `n=512`
  (big/small expert buckets, skip=0/1, routed fused GLU).
* No new environment variable.  `GGML_CUDA_MMB_ROUTED=1/0` remains the switch; the census is
  `MMB_ROUTED_EXACT_CENSUS` under `GGML_CUDA_MMB_LOG=1` (`MMB_GLU fused` still prints for the fused lane).

## Verification (tree `d9f6759c548b332f2a87776b6473fb76ef2f6e39`, derived tip `186f10240`)

* **Baseline reproduced** (r557 build, `halo` gfx1151, `Qwen3.6-35B-A3B-IQ4_XS.gguf`, corpus
  `prompts/kld-corpus-35b-in-domain.txt`, ctx 2048 x 8 chunks, ub 2048, 1 device,
  `ROCBLAS_USE_HIPBLASLT=0`, base = `GGML_CUDA_MMB_ROUTED=0`): default **0.017507 / 97.764 % FAIL**.
  (The original Ornith-1.5-35B-A3B IQ4_XS file is no longer on the gfx11 boxes; a 35B-A3B IQ4_XS
  requant of the delivery's Qwen3.6 Q4_K_M model was used, preserving the weighted-expert class and
  the same routed MMB code path.)
* **r558 exact fallback**: default vs `GGML_CUDA_MMB_ROUTED=0`: **-0.000004 / 100.000 % PASS**;
  same-seed greedy text `5fe88dd55819...` on both arms.
* **Census**: `MMB_ROUTED_EXACT_CENSUS dev=0 exact_per32=1 launches=32`
  `iq4nl=(gemm_big=4,gemm_small=4,glu_big=4,glu_small=4)` `iq4xs=(gemm_big=4,gemm_small=4,glu_big=4,glu_small=4)`
  on the targeted `MUL_MAT_ID`/`MUL_MAT_FUSION` cases.
* **Opcodes**: `test-backend-ops -o MUL_MAT_ID` **1617/1617** on gfx1151; targeted
  `MUL_MAT_ID`+`MUL_MAT_FUSION` **16/16** (both types, big/small tiles, skip=0/1, fused GLU).
* **Performance** (`llama-bench -ngl 99 -fa 1 -p 512,2048,4096 -n 0 -b 2048 -ub 2048 --lazy-mode off`,
  `ROCBLAS_USE_HIPBLASLT=0`, gfx1151, 3 rounds; t/s):

| arm (gfx1151) | pp512 | pp2048 | pp4096 |
|---|---:|---:|---:|
| r557 default (divergent BF16 routed) | 2220.47 | 2695.07 | 2622.12 |
| **r558/r559 default (exact routed)** | **2279.14** | **2690.39** | **2626.59** |
| `GGML_CUDA_MMB_ROUTED=0` (stock MMQ) | 2021.33 | 2382.92 | 2321.88 |

  r558/r559 default vs r557 default: **+2.6 / -0.2 / +0.2 %** (pp2048 parity inside noise); vs stock fallback:
  **+12.7 / +12.9 / +13.1 %**.  gfx1100 (`fingon`, r559 default vs stock MMQ): pp512 5249.46 vs 5020.95,
  pp2048 **7553.06 vs 7045.04 (+7.2 %)**, pp4096 **7375.29 vs 6862.37 (+7.5 %)**; gate default **-0.000004 /
  100.000 % PASS**.
* **RDNA4 / delivery**: canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**;
  `gate-mmb-fp8.sh` PASS; `gate-mmb-i8.sh` PASS (21/0/3); coherence `Qwen3.5-4B Q8_0` `d1d2fff70670`;
  `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean;
  whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match, closure 0, credit clean,
  rung 0 unexplained / 0 new).

Raw logs: `logs/`.  Record: `WORKLOG.md` 261218.012-.013; `INVARIANTS.md` r558/r559; `DIAGNOSTIC.md` §10.1;
`ENVIRONMENT.md` §10; `patches/README.md` 261218.012; `benchmarks/2026-12-18-rdna3-mmb-exact-routed.md`;
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A7.md`.
