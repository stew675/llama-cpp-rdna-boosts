# r558 — exact gfx11 routed MMB path for IQ4_NL/IQ4_XS (A7)

Date: 2026-12-18 (r558, tree `d9f6759c548b332f2a87776b6473fb76ef2f6e39`, derived tip `186f10240`).
Block: `0006` (`ggml/src/ggml-cuda/mmb.cu`, `tests/test-backend-ops.cpp`).
Predecessor: r557 (exact gfx11 dense Option B, routed MMB skip-slot zeroing).

## Finding and fix

On RDNA3/RDNA3_5 the routed MMB path (`GGML_CUDA_MMB_ROUTED=1`, default on gfx1151) served all routed
types through the BF16 dequantising tile.  On an IQ4_XS 35B-A3B point the r557 default measured
**0.017507 / 97.764 %** vs `GGML_CUDA_MMB_ROUTED=0` (limits 0.005 / 98.0 %).  r558 adds exact per-32
`Q8_1 x IQ4_NL/IQ4_XS` INT8-WMMA routed GEMM and fused `gate+up+SwiGLU` kernels using the gfx11
16-byte fragment shim and the existing exact per-32 activation quantiser/cache, with big
`BM=128/BN=128` and small `BM=64/BN=32` descriptor tiles and register prefetch.  On RDNA3 the routed
predicate accepts only these two exact types; every other routed type stands down to stock MMQ.
RDNA4's opt-in BF16 routed row is unchanged (default off).  `GGML_CUDA_MMB_ROUTED=0` remains the
exact stock fallback; RDNA3/RDNA3_5 defaults `glu_thresh`/`routed_thresh` to 64.

## Exactness (gfx1151, `Qwen3.6-35B-A3B-IQ4_XS.gguf`)

Point: `prompts/kld-corpus-35b-in-domain.txt`, `-c 2048 --chunks 8 -ub 2048`, 1 device,
`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`, base arm `GGML_CUDA_MMB_ROUTED=0`.

| arm | mean KLD | same-top-p | verdict |
|---|---:|---:|---|
| r557 default vs base | 0.017507 | 97.764 % | FAIL |
| r558 default vs base | **-0.000004** | **100.000 %** | **PASS** |

Same-seed greedy text (`prose-rdna-boosts.txt`, seed 42, temp 0, n=24, `-c 4096`):
default == `GGML_CUDA_MMB_ROUTED=0` = `5fe88dd55819...`.

Census (`GGML_CUDA_MMB_LOG=1`):
`MMB_ROUTED_EXACT_CENSUS dev=0 exact_per32=1 launches=32 iq4nl=(gemm_big=4,gemm_small=4,glu_big=4,glu_small=4) iq4xs=(gemm_big=4,gemm_small=4,glu_big=4,glu_small=4)`.

## Performance

`llama-bench -ngl 99 -fa 1 -p 512,2048,4096 -n 0 -b 2048 -ub 2048 -r 3 -t 8 --lazy-mode off`,
`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`, gfx1151; t/s:

| arm | pp512 | pp2048 | pp4096 |
|---|---:|---:|---:|
| r557 default | 2220.47 ± 6.32 | 2695.07 ± 1.60 | 2622.12 ± 6.83 |
| **r558 default** | **2279.14 ± 9.87** | **2690.39 ± 6.16** | **2626.59 ± 2.66** |
| r558 `MMB_ROUTED=0` | 2021.33 ± 8.10 | 2382.92 ± 13.38 | 2321.88 ± 11.67 |

r558 default vs r557 default: +2.6 / -0.2 / +0.2 % (pp2048 parity within noise); vs stock fallback:
+12.7 / +12.9 / +13.1 %.

## Oracles and delivery checks

* `test-backend-ops -o MUL_MAT_ID`: **1617/1617** on gfx1151.
* Targeted `MUL_MAT_ID`/`MUL_MAT_FUSION` IQ4_NL/IQ4_XS at n=512 (big/small tiles, skip=0/1, fused
  GLU): **16/16**, with the census above proving every kernel family fired.
* RDNA4: canonical `gate-prefill-logits.sh` **0.000017 / 99.922 % PASS**; `gate-mmb-fp8.sh` PASS;
  `gate-mmb-i8.sh` PASS (21/0/3); coherence Qwen3.5-4B Q8_0 `d1d2fff70670`; `check-shlib-symbols.sh`
  16/16; `check-gen-docs.sh` OK; `check-gpu-faults.sh` clean; whole-set `all` build rc 0;
  `validate-set.sh` PASS (strict 21/21, tree match, closure 0, rung 0 unexplained / 0 new).

Raw logs: `archive/work/rdna3-mmb-exact-routed/logs/`.  Record: `WORKLOG.md` 261218.012;
`INVARIANTS.md` r558; `DIAGNOSTIC.md` §10.1; `ENVIRONMENT.md` §10; `patches/README.md` 261218.012.
