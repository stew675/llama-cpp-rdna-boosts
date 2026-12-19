# r565 — correctness audit A4: exact INT8-WMMA k-quant routed-expert path default ON

**Date** 2026-12-18.  **Box** gfx1201, 3x Radeon AI PRO R9700, Ryzen 9 9950X3D, 91 GiB RAM, **ROCm 10.2.0**
(`-gfx120X`).  **Tree** `b5fb04620ccea7c08ef494a8e84771ce1a9d987e` (derived tip `b547ebf67`), blocks `0006` +
`0012` amended, blocks `0000`-`0005`, `0007`-`0011`, `0013`-`0019`, `0300` replayed strictly.  **Reaching models**
Qwen4-35B-A3B UD-Q4_K_XL (mixed Q4_K/Q5_K/Q6_K routed experts) and all-Q6_K Qwen3.6-35B-A3B UD-Q6_K.

## 1. What changed

`mmq-moe-kq-f16.cu` (block `0006`) gains an exact-integer `mkqk_*` INT8-WMMA family for routed Q4_K / Q5_K / Q6_K:
exact `quantize_mmq_q8_1` activation quantization (DS4 half2 `(d, sum)` for Q4_K/Q5_K and D4 float `d` for Q6_K),
register-resident integer weight codes and exact half2 scale pairs, `v_wmma_i32_16x16x16_iu8`, the MMQ
accumulation order, J=32/J=64 non-GLU tiles and a fused gate+up+SwiGLU kernel.  Default ON on RDNA4;
`GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` restores stock routed MMQ (and disables the in-mmq int8 kernel);
`GGML_CUDA_MOE_KQ_GEMM_CHECK=1` keeps the old Q4_K/Q5_K bit-for-bit check arm; `GGML_CUDA_MOE_KQ_F16=1` keeps the
old divergent f16 arm, which still reads 0.007674 / 97.434 % on the confident point.  `GGML_CUDA_MOE_KQ_I8_IQ=0`,
`GGML_CUDA_MOE_KQ_F16_IQ=1`, `GGML_CUDA_MOE_KQ_F16_GLU=0` and `GGML_CUDA_MOE_KQ_F16_J64=0` keep their meanings.

## 2. Confident-point exactness (`ROCBLAS_USE_HIPBLASLT=0` pinned)

| model / point | arm | mean KLD | same-top-p | verdict |
|---|---|---:|---:|---|
| Qwen4-35B-A3B UD-Q4_K_XL, ctx 2048 x 8, ub 2048, 2 devices `-sm layer` | exact default vs exact-chain base | **0.000000** | **100.000 %** | **PASS** |
| same | old f16 opt-in (`GGML_CUDA_MOE_KQ_F16=1`) | **0.007674** | **97.434 %** | **FAIL** (recorded cost reproduced) |
| Qwen3.6-35B-A3B UD-Q6_K (all-Q6_K), same point | exact default vs base | **0.000000** | **100.000 %** | **PASS** |
| Qwen3.8-Flash-Next GSQ-RCO-IQ3_S, ctx 2048 x 2, ub 2048, 3 devices `-sm layer` | exact IQ default vs `GGML_CUDA_MOE_KQ_I8_IQ=0` | **0.000000** | **100.000 %** | **PASS** |

## 3. Oracles, census and gates

* `test-backend-ops -o MUL_MAT_ID`: **1617/1617**.
* `test-logits-width-probe` Qwen4 UD-Q4_K_XL, `prompts/prose-rdna-boosts.txt`, P=1024 ub=512 f16 split layer:
  flat and boundary **width_purity=PASS**, worst maxdiff **0**.
* Greedy 256-token text (`-f prose-rdna-boosts.txt -c 8192 -b 2048 -ub 2048 --temp 0 --seed 42`): Qwen4 exact
  default == `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` == `GGML_CUDA_MOE_KQ_F16_GLU=0` (`1070 chars
  sha=20aff136f206`); Qwen3.6 all-Q6_K default == disabled (`859 chars sha=0e1e59e500e8`); MTP plain ==
  `draft-mtp` n64 (`251 chars sha=c3edb08344b5`).
* `GGML_CUDA_MOE_KQ_CENSUS=1` (Qwen4, 5246-token prefill): default `dev0 f16=126 f16_declined=0 f16_glu=63
  int8=0`, `dev1 f16=108 f16_glu=54`; `GLU=0` `f16_glu=0`; `DISABLE=1` `f16=0 f16_declined=126/108 mmq_j=63/54
  mmq_other=126/108 int8=0`; `F16=1` same call counts, divergent output.
* `GGML_CUDA_MOE_KQ_GEMM_CHECK=1` (new path off, old checker arm): Q4_K/Q5_K calls logged **0 differing values**,
  max |diff| 0.
* Canonical `gate-prefill-logits.sh`: **0.000017 / 99.922 % PASS**.
* Delivery: whole-set `all` build rc 0; `validate-set.sh` PASS (strict 21/21, applied tree
  `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, closure 0, block syntax 66 == ratchet); `check-rung-file-sets.py
  --old v20-c4b6890f8-r564` 0 unexplained / 0 moved; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK;
  `check-gpu-faults.sh` clean.  `mmq-moe-kq-f16.cu` compiles clean for gfx1100 and gfx1151 (RDNA4-gated path;
  no non-RDNA4 runtime change).

## 4. Performance (`--lazy-mode off`, never parallel)

`llama-bench -m <Qwen4 UD-Q4_K_XL> -ngl 99 -sm layer -fa 1 -p 512,2048 -n 64 -r 5 -t 8 --lazy-mode off`,
`HIP_VISIBLE_DEVICES=0,1`, `ROCBLAS_USE_HIPBLASLT=0`:

| arm | pp512 t/s | pp2048 t/s | tg64 t/s |
|---|---:|---:|---:|
| r564 exact chain (pre-change tree, measured fresh) | 4263.20 ± 47.56 | 4295.32 ± 22.28 | 77.40 ± 0.68 |
| **r565 exact default (final tree)** | **4489.48 ± 79.98 (+5.3 %)** | **4506.67 ± 14.04 (+4.9 %)** | **77.52 ± 0.89 (flat)** |
| old opt-in `GGML_CUDA_MOE_KQ_F16=1` | 4651.99 ± 96.74 | 4683.83 ± 15.21 | 77.75 ± 0.25 |
| `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` (stock routed MMQ) | 4060.10 ± 42.87 | 4112.91 ± 14.73 | 77.16 ± 1.08 |

The exact default is **+10.6 % / +9.6 %** over stock routed MMQ and **-3.5 % / -3.8 %** below the old divergent
f16 arm (the retained cost of exactness), decode flat.  `llama-batched-bench -npp 512 -ntg 128 -npl 1,4,8 -ctk q8_0
-ctv q8_0 -fa on -ngl 99 -sm layer -lzm off` (Qwen4, 2 devices):

| arm | B=1 PP / TG | B=4 PP / TG | B=8 PP / TG |
|---|---|---|---|
| **exact default** | **3897.00 / 71.60** | **4083.87 / 210.86** | **4091.92 / 300.35** |
| old opt-in f16 | 3977.97 / 72.05 | 4225.37 / 211.64 | 4309.87 / 299.57 |
| `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` | 3052.56 / 72.31 | 3720.02 / 210.94 | 3776.49 / 298.33 |

## Reproduce

```bash
# exactness: default vs recorded exact-chain base (Qwen4 and all-Q6_K); F16=1 vs same base is the recorded FAIL
BASE=/home/stew675/.cache/rdna-boosts/gates/prefill-logit-gfx1201-Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-pROCBLAS-USE-HIPBLASLT-0-dev0-1-smlayer-ub2048-ch8-rocm-10.2.0-gfx120X.kld
./scripts/gate-prefill-logits.sh --base "$BASE" --model /llm/models/Qwen4/35B-A3B/Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --corpus prompts/kld-corpus-35b-in-domain.txt --ctx 2048 --chunks 8 --ub 2048 --device 0,1 --sm layer --pin "ROCBLAS_USE_HIPBLASLT=0"
# performance
HIP_VISIBLE_DEVICES=0,1 ROCBLAS_USE_HIPBLASLT=0 ./build-rocm/bin/llama-bench -m <Qwen4 UD-Q4_K_XL> \
  -ngl 99 -sm layer -fa 1 -p 512,2048 -n 64 -r 5 -t 8 --lazy-mode off
```

Record: `INVARIANTS.md` r565; `DIAGNOSTIC.md` §53; `ENVIRONMENT.md` §53; `patches/README.md` 261218.029;
`WORKLOG.md` 261218.029; `archive/work/correctness-audit-2026-12-15/RESOLUTION-A4-EXACT.md`.
