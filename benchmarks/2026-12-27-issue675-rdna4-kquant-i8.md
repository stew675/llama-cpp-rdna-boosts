# issue #675 — the dense exact k-quant INT8-WMMA arm is slower than stock MMQ on RDNA4

**Date:** 2026-12-27.  **Box:** gfx1201 (1x Radeon AI PRO R9700 32 GiB, ROCm 10.2.0, idle).
**Tree:** pre-fix `364d7b91410a0654af02ce933303a2a29085cca6` (r668); fixed `b513fe42506b616a427d84fe894acca3ff54571a`
(r669, `v20-9c6a37dab-r669`).  **Block:** `0006` only (`mmb_kquant_i8_supported_mm`).

## Reporter and reproduction

GitHub issue #675 (`@DanoPTT`, one R9700, gfx1201): Qwen3.8-27B UD-Q5_K_XL (Q6_K 9.35 GiB, Q5_K 7.63 GiB,
Q8_0 1.72 GiB, small IQ4_XS/Q4_K), `ROCBLAS_USE_HIPBLASLT=0`, `-ub 512 -b 1024`, q8_0 KV, `-fa on`, MTP
n-max 3, fresh server per arm, two reversed rounds.  Default was 1.2-5.6 % slower in prefill than
`GGML_CUDA_MMB_KQUANT_I8=0`, with identical generated text.  The r655 worklog timed Q4_K_M only; Q5_K and Q6_K
had exactness checks but no timing.

Reproduced locally with `llama-bench` on one R9700, `HIP_VISIBLE_DEVICES=0`, `ROCBLAS_USE_HIPBLASLT=0`,
`-ngl 99 -fa on -ctk q8_0 -ctv q8_0 -b 1024 -ub 512 -p 512,2048 -n 0`.  The two pure models were requantized
from `Qwen3.8-27B-Q8_0` with `llama-quantize --allow-requantize --pure` so each weight class is isolated (the
stock `Q5_K_M`/`Q4_K_M` files are mixtures):

| tensor bytes (GiB) | Q4_K | Q5_K | Q6_K | other |
|---|---:|---:|---:|---|
| Qwen3.8-27B UD-Q4_K_M | 3.92 | 4.50 | 1.69 | 5.21 |
| Qwen3.8-27B UD-Q5_K_M | 1.08 | 8.24 | 7.95 | 1.12 |
| Qwen3.8-27B UD-Q5_K_XL (reporter) | 0.31 | 7.63 | 9.35 | 2.14 |
| Qwen3.8-27B Q6_K | - | - | 19.66 | 1.65 |
| pure Q4_K / pure Q5_K (local) | 14.32 / - | - / 17.50 | - | - |

## Pre-fix (r668): default vs `GGML_CUDA_MMB_KQUANT_I8=0`

`t/s` (llama-bench mean ± sd, r=3; order default-then-off and off-then-default agreed within ~0.5 %).  Positive
loss % = `(1 - default/off) * 100`.

| model | -ub | pp512 off | pp512 default | loss | pp2048 off | pp2048 default | loss |
|---|---:|---:|---:|---:|---:|---:|---:|
| pure Q4_K | 512 | 1435.69 | 1425.61 | -0.7 % | 1364.98 | 1350.45 | -1.1 % |
| pure Q5_K | 512 | 1372.65 | 1365.77 | -0.5 % | 1316.21 | 1309.96 | -0.5 % |
| Qwen3.8-27B Q6_K | 512 | 1173.97 | 1117.90 | **-4.8 %** | 1119.07 | 1070.84 | **-4.3 %** |
| Qwen3.8-27B UD-Q5_K_XL (reporter) | 512 | 1287.64 | 1222.85 | **-5.0 %** | 1228.01 | 1192.22 | **-2.9 %** |
| Qwen3.8-27B UD-Q5_K_M | 512 | 1318.59 | 1282.62 | -2.7 % | 1259.53 | 1229.36 | -2.4 % |

Other widths, pre-fix (default vs off, one pair each):

| model | -ub / -p | pp off | pp default | loss |
|---|---|---:|---:|---:|
| pure Q4_K | 256 / 256 | 1294.62 | 1246.83 | -3.7 % |
| pure Q5_K | 256 / 256 | 1239.44 | 1197.08 | -3.4 % |
| Qwen3.8-27B Q6_K | 256 / 256 | 1057.86 | 1009.25 | -4.6 % |
| Qwen3.8-27B Q6_K | 128 / 128 | 843.88 | 809.27 | -4.1 % |
| pure Q4_K | 2048 / 512,2048 | 1428.85 / 1425.19 | 1414.59 / 1422.19 | -1.0 % / -0.2 % |
| pure Q5_K | 2048 / 512,2048 | 1372.11 / 1380.04 | 1366.94 / 1383.74 | -0.4 % / +0.3 % |
| Qwen3.8-27B Q6_K | 2048 / 512,2048 | 1174.24 / 1152.30 | 1120.36 / 1104.99 | **-4.6 % / -4.1 %** |

The dense k-quant arm is slower than the stock MMQ route on every type and every tested width on gfx1201;
Q6_K loses the most, and the reporter's Q5_K_XL model jumps straight to the Q6_K-class loss at pp512 because
Q6_K is its largest tensor class.  The Q4_K_M +1.3 % / +0.1 % recorded at r655 did not reproduce on the
current tree: pure Q4_K and the mixture both read neutral-to-slower there (the mixture also carries Q5_K and
Q6_K, which lose).

## Fix and post-fix (r669): `mmb_kquant_i8_supported_mm` declines RDNA4

The r655 change had extended the arm to `GGML_CUDA_CC_IS_RDNA4(cc)` (`mmb.cu`, block `0006`).  r669 changes
the arch gate back to `GGML_CUDA_CC_IS_RDNA3(cc)` only; RDNA3_0/RDNA3_5 keep the arm (their r621/r655
measurements and cutoffs are unchanged), and gfx12 keeps its own MMQ path (or the large-T hipBLASLt route where
`ggml_cuda_should_use_mmq()` already routes it).  `GGML_CUDA_MMB_KQUANT_I8` remains the kill switch on gfx11
and is inert on gfx12.  No arithmetic changes and no new env var/option/block.

Post-fix A/B on the same box (`-ub 512`, r=3, off-then-default):

| model | pp512 off | pp512 default | pp2048 off | pp2048 default |
|---|---:|---:|---:|---:|
| pure Q4_K | 1437.25 | 1431.82 | 1367.06 | 1359.40 |
| pure Q5_K | 1368.95 | 1368.53 | 1311.74 | 1308.92 |
| Qwen3.8-27B Q6_K | 1169.36 | 1168.28 | 1114.10 | 1115.92 |
| Qwen3.8-27B UD-Q5_K_XL | 1280.09 | 1281.38 | 1219.79 | 1222.77 |

Default and switch-off are now the same stock path (within ±0.5 % noise), and the pre-fix default's
-4.5..-5.6 % on Q6_K/Q5_K_XL is gone.  `GGML_CUDA_MMB_LOG=1` on gfx1201 prints zero `MMB_KQUANT` lines post-fix
(the launcher is not reached).  The `GGML_CUDA_MMB_KQUANT_I8=0` and default greedy text are identical (the same
stock kernel), and the canonical release gates/coherence on the r669 tree are recorded in `WORKLOG.md`
261227.024.

Records: `WORKLOG.md` 261227.024; `patches/README.md` 261227.024; `INVARIANTS.md` r669; `ENVIRONMENT.md`
§10.10; `DIAGNOSTIC.md` §10.11; `CONTRIBUTORS.md` issue #675; `scripts/numeric-defaults.tsv` (the two stale
r655 RDNA4 dense-kquant rows removed).
