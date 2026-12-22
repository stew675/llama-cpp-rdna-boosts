# HIGH-SPEED one-liner ubatch sweep and I8 break-even (discussion #600, TODO #493)

**Date** 2026-12-22.  **Box** one Radeon AI PRO R9700 (gfx1201, 32 GiB), Ryzen 9 9950X3D, ROCm 10.2.0,
`HIP_VISIBLE_DEVICES=0`.  **Tree** `~/llama.cpp` `rdna-boosts` @ `7ff751287` (release tree
`95406a8cf31e0ece3912127f07a806b54a41866f`, r593), built with `~/bin/build-llama-rocm` (`build-rocm`).
**Status:** measurement behind `TODO` #493 and the `HIGH-SPEED.md` / `ENVIRONMENT.md` §10.4 corrections.

## What this measures

Discussion #600 reported that the `HIGH-SPEED.md` one-liner loses at `-ub 256` (median `-2.92 %`, range
`-14.44..+0.82 %`) and loses `-24.9 %` on a single-card gfx1201 `Q8_0` model (minicpm-2b).  The one-liner sets
both `GGML_CUDA_MMB_FP8=1` and `GGML_CUDA_MMB_I8=1`; the dense arms admit from `T >= 128`, and I8 takes
precedence over FP8.  This sweep parses the dense arms individually on single-card gfx1201 to find which arm
causes the loss and where I8 actually breaks even.

Command (per arm, sequential, one run at a time):

```
HIP_VISIBLE_DEVICES=0 env <arm env> ./build-rocm/bin/llama-bench \
  -m MODEL -ngl 99 -p 2048 -n 0 -b 2048 -ub <UB> -r 3 -t 8
```

Values are prefill `pp2048` t/s (mean over 3 repetitions).  `ROCBLAS_USE_HIPBLASLT` is unset (library default)
unless marked pinned; no other delivery/feature env is set for the arm rows.  The model paths are the local
`/llm/models/Qwen3.8/27B/{Q8_0,Q4_K_XL,Q6_K}` files; the regression's exact model (minicpm-2b) is not present
locally, and this box is same-arch single-card gfx1201 like the reporter's `ROCm0` single-device arm.

## Arm-by-arm results

### Qwen3.8-27B `Q8_0` (27.04 GiB)

| ub | default | FP8 | I8 | FP8+I8 (one-liner behaviour) | FP8 vs default | I8 vs default | both vs default |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1566.67 | 1876.08 | 1025.93 | 1017.04 | **+19.8 %** | -34.5 % | -35.1 % |
| 512 | 1672.21 | 2049.09 | 1426.29 | 1418.40 | **+22.5 %** | -14.7 % | -15.2 % |
| 1024 | 1670.28 | 2087.88 | 1757.92 | 1753.15 | **+25.0 %** | +5.2 % | +5.0 % |
| 2048 | 1666.66 | 2070.30 | 1941.53 | 1952.84 | **+24.2 %** | +16.5 % | +17.2 % |

### Qwen3.8-27B `UD-Q4_K_XL` (16.34 GiB)

| ub | default | FP8 | I8 | FP8+I8 | FP8 vs default | I8 vs default | both vs default |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1313.33 | 1699.29 | 1010.47 | 1007.81 | **+29.4 %** | -23.1 % | -23.2 % |
| 512 | 1438.39 | 1897.91 | 1435.19 | 1441.57 | **+32.0 %** | -0.2 % | +0.2 % |
| 2048 | 1440.08 | 1922.98 | 1919.26 | 1920.05 | **+33.5 %** | +33.2 % | +33.3 % |

### Qwen3.8-27B `Q6_K` (21.30 GiB)

| ub | default | FP8 | I8 | FP8+I8 | FP8 vs default | I8 vs default | both vs default |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 256 | 1049.62 | 1557.15 | 957.86 | 958.95 | **+48.4 %** | -8.7 % | -8.7 % |
| 512 | 1162.68 | 1751.55 | 1397.12 | 1400.59 | **+50.6 %** | +20.1 % | +20.4 % |
| 1024 | 1161.28 | 1793.87 | 1736.73 | 1734.84 | **+54.5 %** | +49.6 % | +49.4 % |
| 2048 | 1425.93 | 1775.84 | 1921.06 | 1923.77 | **+24.5 %** | **+34.7 %** | +34.9 % |

### Full old vs proposed HIGH-SPEED one-liner, Qwen3.8-27B `Q8_0`, `-ub 256`

| arm | pp2048 t/s | vs exact default |
|---|---:|---:|
| exact default | 1566.67 | - |
| old one-liner (with I8), hipBLASLt default | 1013.27 | -35.3 % |
| old one-liner (with I8), `ROCBLAS_USE_HIPBLASLT=0` | 999.20 | -36.2 % |
| new one-liner (I8 removed), hipBLASLt default | 1815.10 | **+15.8 %** |
| new one-liner (I8 removed), `ROCBLAS_USE_HIPBLASLT=0` | 1812.10 | **+15.7 %** |

## Conclusions

1. **The `-ub 256` regression is `GGML_CUDA_MMB_I8=1`.**  FP8 is a win at every ubatch and every weight type
   measured; I8 loses on `Q8_0` at `-ub 256` (-34.5 %) and `-ub 512` (-14.7 %), loses `UD-Q4_K_XL` at `-ub 256`
   (-23.1 %), and is only a win from `-ub 1024` (and its big win is `Q6_K` at `-ub 2048`: +34.7 % vs exact
   default and +8.2 % over FP8).  Because I8 takes precedence over FP8, the one-liner's `both` arm reproduced
   the loss (`-35.1 %` on `Q8_0` at `-ub 256`), while removing I8 from the one-liner turns the same `-ub 256`
   point into `+15.8 %` (full line).
2. **The default `GGML_CUDA_MMB_I8_MIN_T=128` is below I8's break-even.**  At 512 it is a ~15 % loss on `Q8_0`
   and neutral on `UD-Q4_K_XL`; setting `GGML_CUDA_MMB_I8_MIN_T=1024` (or not using I8) avoids the small-ubatch
   regression.  Raising the default is a delivery-patch decision for a future re-cut; the doc/guidance correction
   is applied here.
3. **`HIGH-SPEED.md` now omits `GGML_CUDA_MMB_I8=1` from the copy-paste one-liner**, documents the mixed-arch
   `q8ce` unavailability (#492), and says to add I8 explicitly only for `Q6_K` at `-ub 2048` (with
   `GGML_CUDA_MMB_I8_MIN_T=1024`).  `ENVIRONMENT.md` §10.4 records the measured break-even on the MIN_T row.

## Not run / limits

* The reporter's minicpm-2b model and the RDNA3+RDNA4 mixed pair are not available on this box; the single-card
  gfx1201 dense `Q8_0` shape is the same arm set that produced the reporter's `-24.9 %`, and the mechanism
  (`I8` precedence at `T=256`) is visible directly.
* This is a prefill throughput sweep only.  The KLD costs of FP8/I8 are already recorded in
  `benchmarks/2026-12-12-pr488-mmb-fp8.md`, `benchmarks/2026-12-13-pr497-mmb-i8.md` and `ENVIRONMENT.md`
  §§10.3-10.4; no numerics changed in this work.
* `GGML_CUDA_MMB_BF16_LEGACY=1` is inert on these quantized dense files (there are no BF16 dense GEMMs in the
  `Q8_0`/`Q4_K_XL`/`Q6_K` files); its RDNA4 pinned cost is recorded in `benchmarks/2026-12-19-mmb-bf16-exact-order.md`.

Record: `TODO.md` #493 (resolved), `HIGH-SPEED.md`, `ENVIRONMENT.md` §10.4, `WORKLOG.md` 261222.015.
