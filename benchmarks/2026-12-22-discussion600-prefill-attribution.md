# Discussion #600: r512 to r584 prefill regression attribution (TODO #494)

**Date** 2026-12-22.  **Box** 3x Radeon AI PRO R9700 (gfx1201, 32 GiB each), Ryzen 9 9950X3D, ROCm 10.2.0.
**Status:** reproduction and arm-by-arm attribution for TODO #494.  No delivery patch or default arithmetic
changed.

## What was reported

Discussion #600 (@kapitalmouse) reported two large fork-vs-fork prefill drops from r512 to r584:

* **Glimmer 30B Q4_K**, `pp2048 -ub 2048 -sm layer -ts 16/24`: r512 1662.49 -> r584 1377.36 t/s (-17.15 %);
  HIGH-SPEED 1506 (+9.4 %); upstream 8e821c729 -> 6a72ead81 reported as 1327.53 -> 1306.72.
* **Qwen4-35B-A3B Q6_K**, `pp2048 -ub 2048 -sm tensor -ts 16/24`: r512 4088 -> r584 3582 t/s (-12.4 %);
  HIGH-SPEED 4025 (+12.4 %); upstream 2990 -> 3288.
* The grid used `-ctk q8_0 -ctv q8_0` (the reporter matched the recommended all-reduce engine), `-ngl 99 -p 2048
  -b 2048 -ub 2048`, depths 0 and 32768.  The reporter's box is mixed-architecture RDNA4 (RX 9070 XT, gfx1201,
  16 GiB) + RDNA3 (RX 7900 XTX, gfx1100, 24 GiB), and the report notes that `GGML_CUDA_ALLREDUCE=q8ce` became a
  no-op with their multi-arch build by r584 (fixed and documented in TODO #492).

## Reproductions

**Builds compared** (all at exact release trees):

| label | tree / tip |
|---|---|
| upstream 8e821c729 | base commit `8e821c729` (patched delivery base for r512) |
| r512 | `bc285e2d67233afcdd3dad5cf93fc2f88c1775d2` / `0a1b92307` |
| upstream 6a72ead81 | base commit `6a72ead81` (patched delivery base for r584) |
| r584 | `c66b4121efffc0724ba2bbae68e40d321e570e42` / `e02fdd77c` |
| r593 (maintained) | `95406a8cf31e0ece3912127f07a806b54a41866f` / `7ff751287` |

All builds: `-DGGML_HIP=ON -DGGML_HIP_RCCL=1 -DGPU_TARGETS=gfx1201` on ROCm 10.2.0 (`-gfx120X`); `llama-bench`
target only.  Local models are the closest equivalents available here: Muse-Glimmer-1.5-30B-UD-Q4_K_XL and
Qwen4-35B-A3B-UD-Q4_K_XL plus Qwen3.6-35B-A3B-UD-Q6_K (all-Q6_K proxy for the reporter's all-Q6_K Qwen4 file;
the reporter's exact Qwen4 Q6_K and minicpm/Glimmer files are not on this box).

Commands (two devices `HIP_VISIBLE_DEVICES=0,2`, `-r 3 -t 8`, never parallel):

```
# Glimmer: layer split, 16/24 tensor split, q8_0 KV
llama-bench -m Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf -ngl 99 -sm layer -ts 16/24 \
  -ctk q8_0 -ctv q8_0 -p 2048 -n 0 -b 2048 -ub 2048 -r 3 -t 8
# Qwen4: tensor split, 16/24, q8_0 KV
llama-bench -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -ngl 99 -sm tensor -ts 16/24 \
  -ctk q8_0 -ctv q8_0 -p 2048 -n 0 -b 2048 -ub 2048 -r 3 -t 8
```

Box note: a desktop session was active during these runs, and repeat runs varied by up to ~5-8 % on Qwen4; treat
small deltas as noise and only the large arm gaps as attribution evidence.

### Glimmer 30B UD-Q4_K_XL, `-sm layer -ts 16/24`, q8_0 KV, pp2048 ub2048

| build / arm | t/s | vs r512 | vs r593 default |
|---|---:|---:|---:|
| upstream 8e821c729 | 1344.47 | - | - |
| **r512 default** | **1476.62** | - | - |
| upstream 6a72ead81 | 1315.97 | - | - |
| **r584 default** | **1471.79** | -0.3 % | +0.1 % |
| **r593 default** | **1470.10** | -0.4 % | - |
| r593 `GGML_CUDA_MMB_FP8=1` | 2181.39 | +47.7 % | **+48.4 %** |
| r593 `GGML_CUDA_MMB_I8=1` | 2001.89 | +35.6 % | **+36.2 %** |
| r593 HIGH-SPEED old one-liner | 2007.30 | +35.9 % | +36.5 % |

Glimmer with f16 KV (no q8_0 KV) reproduced the same flat r512/r584/r593 default (1532.43 / 1523.05 / 1519.43)
and showed `ROCBLAS_USE_HIPBLASLT=0` costs ~7 % on the default (1417.78) with `MMB_BF16_LEGACY=1` inert
(1414.42); that pin is a separate documented default-path choice, not an r512-to-r584 move.

### Qwen4-35B-A3B UD-Q4_K_XL, `-sm tensor -ts 16/24`, q8_0 KV, pp2048 ub2048

| build / arm | t/s | vs r512 | vs r593 default |
|---|---:|---:|---:|
| upstream 8e821c729 | 4078.05 | - | - |
| **r512 default** | **5805.97** | - | - |
| upstream 6a72ead81 | 4202.84 | - | - |
| **r584 default** | **5836.13** | +0.5 % | -0.4 % |
| **r593 default** | **5857.87** | +0.9 % | - |
| r593 HIGH-SPEED old one-liner | 6481.90 | +11.6 % | **+10.7 %** |

Arm-by-arm on r593 (separate run; same command, default 5997.90 in that run and repeat noise ~5 %):

| arm | t/s | vs default in that run |
|---|---:|---:|
| default | 5997.90 | - |
| `GGML_CUDA_ALLREDUCE=q8ce` | 5875.77 | -2.0 % (not a win on this homogeneous pair) |
| `GGML_CUDA_MOE_KQ_F16=1` (old f16 routed) | 6344.21 | **+5.8 %** |
| `LLAMA_SEQPAR_GATHER_BF16=1` (old BF16 seqpar wire) | 6259.28 | **+4.4 %** |
| `GGML_CUDA_MMB_FP8=1` | 6207.62 | **+3.5 %** |

### Qwen3.6-35B-A3B UD-Q6_K (all-Q6_K proxy for the reporter's Q6_K file), `-sm tensor -ts 16/24`, q8_0 KV

| build / arm | t/s | vs r512 |
|---|---:|---:|
| r512 default | 10355.58 | - |
| r584 default | 10166.79 | -1.8 % |
| r593 default | 10191.37 | -1.6 % |
| r593 `GGML_CUDA_MOE_KQ_F16=1` | 10522.85 | +1.6 % vs r512 (+3.2 % vs r593 default) |
| r593 HIGH-SPEED old one-liner | 11693.00 | +12.9 % |

### Cross-arch spot check (remote gfx1100 `fingon`, single 7900 XTX)

Qwen4-35B-A3B Q4_K_S, `-sm layer`, q8_0 KV, pp2048 ub2048: r513 build 4414.21 t/s vs r593 build 4361.16 t/s
(-1.2 %), no single-arch gfx1100 regression.

## Findings

1. **The reported default regression does not reproduce on this box.**  On homogeneous 2x gfx1201 with the local
   UD models, r512 -> r584 default prefill is flat (Glimmer 1476.62 -> 1471.79, -0.3 %; Qwen4 5805.97 -> 5836.13,
   +0.5 %), and r593 is flat too.  The all-Q6_K proxy is -1.8 % (10166.79 vs 10355.58), not -12.5 %.  Upstream
   base movement on this box is also small (Glimmer 1344.47 -> 1315.97, -2.1 %; Qwen4 4078.05 -> 4202.84,
   +3.1 %).  No unintended delivery kernel regression is present on the maintained tree for these points.
2. **The remaining delta is specific to the reporter's mixed-architecture setup or exact files.**  Their own note
   that `q8ce` went from active to a no-op "now with multi-arch builds" by r584 indicates the r512 and r584
   comparisons may have used different build shapes (fat multi-arch vs per-arch libraries + multi-ar), and a
   tensor split on mixed libraries runs the mixed comm domain instead of the per-library chain.  In addition,
   the lossy dense arms in HIGH-SPEED (`MMB_FP8`, `MMB_I8`) are RDNA4-only, so on their mixed layer split only
   the gfx1201 layers can take them; locally, where all layers are gfx1201, HIGH-SPEED reads +36-48 % on Glimmer,
   versus their +9.4 %.  That difference is consistent with a mixed pair only receiving the lossy arm on part of
   the layers.
3. **The default-vs-HIGH-SPEED gap is the documented exactness set, not a lost default path.**  On Qwen4 the three
   opt-in arms that carry the lossy default before r555-r569 each recover +3.5 % to +5.8 % locally (old f16 routed
   ~A4, BF16 seqpar wire ~A5, FP8 dense), matching the r584 HIGH-SPEED recovery (+10.7 to +12.4 %).  On Glimmer
   the dense FP8/I8 arms recover the large +36-48 % at full RDNA4.  `GGML_CUDA_ALLREDUCE=q8ce` is not a win on
   the local homogeneous pair in this point (and is unavailable on the reporter's mixed split), so it is not part
   of the r593 attribution.
4. **Exact-path recovery status.**  The only open exact-default recovery campaign remains
   `archive/work/seqpar-gather-overlap/` (the ~4 % F32 seqpar gather link gap, A5).  A4's exact routed k-quant path is
   already +10.6 % / +9.6 % over stock routed MMQ and its residual 3.5-3.8 % below the old f16 arm is the recorded
   exactness cost; A6's -18.4 % pinned BF16 dense arm is at the measured scalar FMA ceiling with no exact WMMA
   option (near-exact arms failed ~0.013 KLD and were removed); A1/A2/A3 exact costs are ~1-4 % or within noise
   depending on arch.  No additional exact-path lead was identified for the two reported points.

## Disposition

TODO #494 closes with no delivery code change.  Re-entry: a reproducible r512-to-r584 default prefill regression
on the maintained box or on a mixed-arch pair, the reporter supplying the exact r512/r584 build shapes and model
files, or any change to A4/A5/A6 defaults or the prefill-logit gate base.
