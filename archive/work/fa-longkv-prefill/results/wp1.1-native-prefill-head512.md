# WP1.1 — shape-aware native q8_0 prefill read for head > 256 on RDNA4 (2026-12-30)

Status: **implemented on WIP branch `~/llama.cpp:fa-longkv-exp`, commit `4635fe3fb` (on r697
`1dce914f4`); nothing folded into delivery `patches/`, no new env var/option/block/TODO.**

Patch snapshot: `patches/wp1.1-native-prefill-head512.patch` (source only, 2 files); full branch
snapshot incl. WP0 harness: `patches/fa-longkv-exp-2026-12-30.patch`.

## Change

`ggml_cuda_fa_prefill_stages(cc, head_dim)` in `ggml/src/ggml-cuda/fattn-common.cuh`:
```c
return !GGML_CUDA_CC_IS_RDNA3_5(cc) && !(GGML_CUDA_CC_IS_RDNA4(cc) && head_dim > 256);
```
Used by `launch_fattn` (`prefill_stages` -> `native_width`) and by the scheduler's
`ggml_cuda_flash_attn_ext_stage_eligible` in `fattn.cu` (the same predicate, so the staging arena
and the read path cannot disagree).  On RDNA4 heads ≤ 256 (e.g. Gemma4 SWA head 256, Qwen3.8 27B
head 256) keep the existing staged whole-prefix F16 arena; heads > 256 (Gemma4's 5 global
head-512 layers) read the q8_0 cache natively in-kernel.  RDNA3_5 was already native at every
depth; RDNA3_0 is untouched by this change.

Same arithmetic: the native q8_0 loader dequantizes each staged chunk to the same F16 values the
whole-prefix conversion produces.  No new env var; the diagnostic `GGML_CUDA_FA_KV_NATIVE=0` still
forces the classic non-native path, and `GGML_CUDA_FA_STAGE_MAX_MB` semantics are unchanged.

## Pre-change A/B (r697 build, env-forced native vs staged default)

Command (both arms sequential on idle `radix`, `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`):
```
llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  -d 0,16384,65536 -p 512,2048,8192 -n 128 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 1
```
staged = default; native = `GGML_CUDA_FA_STAGE_MAX_MB=1`.

| point | Gemma4 staged | Gemma4 native env | delta |
|---|---:|---:|---:|
| pp512 @ d0 | 5284.32 | 5231.61 | -1.00 % |
| pp2048 @ d0 | 6627.03 | 6617.58 | -0.14 % |
| pp8192 @ d0 | 5620.98 | 5722.74 | +1.81 % |
| pp512 @ d16384 | 2830.90 | 3024.46 | **+6.84 %** |
| pp2048 @ d16384 | 3381.59 | 3635.43 | **+7.51 %** |
| pp8192 @ d16384 | 3128.92 | 3395.87 | **+8.53 %** |
| pp512 @ d65536 | 1239.29 | 1392.18 | **+12.34 %** |
| pp2048 @ d65536 | 1367.28 | 1554.47 | **+13.69 %** |
| pp8192 @ d65536 | 1326.89 | 1507.30 | **+13.60 %** |
| tg128 @ d0 / d16384 / d65536 | 150.82 / 137.62 / 119.74 | 150.85 / 137.54 / 119.74 | unchanged |

Raw logs: `results/raw/wp1.1-gemma-{staged,native}.log`.

Head-256 cross-model check (Qwen3.8-27B Q4_K_M, same command except model):
| point | staged | native env | delta |
|---|---:|---:|---:|
| pp512 @ d0 | 1689.76 | 1685.12 | -0.27 % |
| pp2048 @ d0 | 1678.91 | 1677.68 | -0.07 % |
| pp8192 @ d0 | 1635.64 | 1643.22 | +0.46 % |
| pp512 @ d16384 | 1503.17 | 1501.35 | -0.12 % |
| pp8192 @ d16384 | 1458.46 | 1462.41 | +0.27 % |
| pp512 @ d65536 | 1125.83 | 1127.42 | +0.14 % |
| pp8192 @ d65536 | 1107.54 | 1109.83 | +0.21 % |
Raw logs: `results/raw/wp1.1-qwen27-{staged,native}.log`.  Head-256 is flat within noise here, so
the shape rule keeps the existing staged path for it (conservative, no cross-model change); the
head > 256 shape is where native clearly wins.

## Post-change default validation

Gemma4 (same command, new default):
| point | pre-change staged | post-change default | gain vs staged |
|---|---:|---:|---:|
| pp512 @ d0 | 5284.32 | 5335.49 | +0.97 % |
| pp2048 @ d0 | 6627.03 | 6749.56 | +1.85 % |
| pp8192 @ d0 | 5620.98 | 5841.41 | +3.92 % |
| pp512 @ d16384 | 2830.90 | 3107.39 | **+9.77 %** |
| pp2048 @ d16384 | 3381.59 | 3696.52 | **+9.31 %** |
| pp8192 @ d16384 | 3128.92 | 3449.10 | **+10.23 %** |
| pp512 @ d65536 | 1239.29 | 1402.08 | **+13.13 %** |
| pp2048 @ d65536 | 1367.28 | 1564.38 | **+14.42 %** |
| pp8192 @ d65536 | 1326.89 | 1515.35 | **+14.20 %** |
| tg128 @ d0 / d16384 / d65536 | 150.82 / 137.62 / 119.74 | 151.25 / 137.60 / 120.01 | decode unchanged |

Post-change default vs the pre-change *native-env* arm (all heads native) is +0.5..2.7 %, i.e.
keeping the head-256 SWA layers staged does not lose to forcing native on them.

Qwen3.8-27B Q4_K_M post-change default: pp512/2048/8192 d0 1696.80/1692.73/1643.79, d16384
1504.08/1491.94/1461.62, d65536 1126.80/1122.08/1107.11; tg 33.96/32.08/29.56 — within noise of
the pre-change staged log (no regression).

Numeric proof (exact):
- Calibrated campaign base recorded pre-change on r697 at
  `~/.cache/rdna-boosts/gates/fa-longkv/prefill-logit-gfx1201-gemma-4-26B_q4_0-it-kvq8_0-ch3-rocm-10.2.0-gfx120X.kld`
  (`--model gemma-4-26B_q4_0-it.gguf --corpus prompts/fa-family-switch-gemma4-26B-A4B.txt --ctx 2048
  --chunks 3 --kv q8_0`; PPL 2.1436, build `1dce914f4`, sha256 `c80dd34c…85d4e`).
- Post-change default vs that base: **mean KLD 0.000000, same-top-p 100.000 % — PASS**
  (`results/raw/wp1.1-kld-compare.log`).
- `test-backend-ops test -o FLASH_ATTN_EXT -p 'hsk=512,hsv=512,nh=2,nr23=[8,1].*type_K=q8_0'`
  (new WP0 causal packed/derived head-512 cases at kv 8192/16384, nb 32/77/512 + existing cases):
  **13/13 PASS** (`results/raw/wp1.1-fa-test-all.log`).

## Notes / next

- Not promoted; this is an exact default-on candidate for the campaign but a delivery change needs
  the maintainer's approval (it also would need the `numeric-defaults.tsv` exact row and the full
  release ladder).  No new env/option/block/TODO.
- The head-512 op is still ~18-22 TF vs Vulkan ~50 TF; WP1.1 recovers the staging overhead only.
  Next is WP1.2 exact/family-switch generic-row config experiments and WP1.3 block-order/L2 hints,
  then WP2 the dedicated head-512/GQA-8 PP kernel (Q in LDS).
