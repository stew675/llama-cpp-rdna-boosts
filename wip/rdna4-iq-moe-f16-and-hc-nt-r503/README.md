# RDNA4 IQ/Q2_0 Routed MoE F16 WMMA (`J=64` Warp-Split) + HyperConn NT Stores

Split from PR #491 so the zero-KV-pairing compute/memory optimizations can be reviewed and merged independently of `campaign/fa-tu-decoupling` (zero FlashAttention or KV cache files touched; zero compile-time impact on FA TUs).

Target baseline: **`v19-8e821c729-r503`** (`origin/main` `77551e42`, default tree `73c425e5f5b33c489ba6ac6a23f0b16cce900b34`).  
Both patches are `git format-patch` artifacts verified with strict `git apply --check --whitespace=error` and clean `git am --whitespace=error` (`rc=0`, zero fuzz, zero offset, zero whitespace warnings) on `v19-8e821c729-r503` (resulting tree `6b9f1321a32cbcf31fa1a17adb294378399da9fc`).

---

## Patch Series

1. **`0001-rdna4-extend-MOE_KQ_F16-WMMA-to-IQ2_S-IQ3_XXS-IQ3_S-.patch`** (`mmq-moe-kq-f16.cu`, `mmq-moe-kq-f16.cuh`, `mmq.cu`)
   - Extends RDNA4 `MOE_KQ_F16` WMMA routed MoE prefill to `IQ2_S`, `IQ3_XXS`, `IQ3_S`, `IQ4_XS` (256-superblock) and `IQ4_NL`, `Q2_0` (128-K) with fused `gate+up+SwiGLU`.
   - Adds **`mkqf_iq256_glu_j64_kernel`** (`J=64`, 4+4 warp-split: warps `0..3` compute `gate`, warps `4..7` compute `up` for the same 64 rows, exchanging `acc_g` via the dead `ytile` LDS union at epilogue with zero extra LDS; `126-135` VGPRs, 0 spills, 2 WGs/CU). On 512-expert `-ub 2048` prefill (avg 40 tokens/expert), `J=32` splits 89% of experts across 2 M-tiles (`1.89x` GDDR6 weight reads + `2x` dequant ALU); `J=64` cuts weight traffic to `1.00x`.
   - Adds **`mkqf_iq128_j64_kernel<QT, NT=2, ASRC=1>`** + **`mkqf_flat_to_f16`** contiguous F32->F16 pre-pass for `down` (`IQ4_NL`, `Q2_0`), halving activation memory traffic and N-blocks (`I=256`).
   - Kill switches: `GGML_CUDA_MOE_KQ_F16_IQ=0` (disables IQ/Q2_0 F16 WMMA), `GGML_CUDA_MOE_KQ_F16_J64=0` (disables J=64), existing `GGML_CUDA_MOE_KQ_F16_GLU=0` (unfused).

2. **`0002-rdna4-use-non-temporal-streaming-stores-and-float4-l.patch`** (`hyperconn.cu`)
   - Uses bit-identical `GGML_CUDA_NT_STORE` for `out_res` and `out_xn` in `hc_combine_norm_f32` (avoiding ~15.6 GB of RFO L2/L3 cache pollution per 2048-token prefill on `Qwen3.8-Flash-Next`) plus aligned 128-bit `float4` loads.

---

## Verification & Benchmarks (`2× AMD Radeon AI PRO R9700`, `gfx1201`, Windows 11)

### 1. Multi-Arch Compilation on `r503` (`gfx1100`, `gfx1151`, `gfx1201`)
All 3 modified `.cu` files (`mmq-moe-kq-f16.cu`, `mmq.cu`, `hyperconn.cu`) compiled cleanly (`rc=0`) across `gfx1100`, `gfx1151`, and `gfx1201` on `v19-8e821c729-r503`.

### 2. Accuracy Gates (`Qwen3.8-Flash-Next IQ3_S`, `llama-perplexity --kl-divergence`, `-c 3072 -b 2048 -ub 2048 --chunks 2`)
| Comparison | Mean KLD | Max Δp | Same top-p |
| --- | ---: | ---: | ---: |
| `IQ=1 GLU=0` vs `IQ=1 GLU=1` (`J=64` fused SwiGLU identity) | **`-0.000000 ± 0.000000`** | `0.005%` | **`100.000 ± 0.000%`** |
| `IQ=0` (MMQ baseline) vs `IQ=1 GLU=1` (F16 WMMA `J=64`) | **`0.012965 ± 0.000511`** | `20.005%` | **`94.886 ± 0.398%`** |

### 3. Performance (`Qwen3.8-Flash-Next IQ3_S`, 2× R9700, `-c 32768 -b 2048 -ub 2048 -fa on`, 15,461-tok prompt, rep2 steady-state)
- **`OP_TIMING` routed MoE (2048 tok)**: `286.8 -> 186.0 ms` (**`-35.1%`**; `IQ2_S` `-46.4%`, `IQ3_XXS` `-26.9%`, `IQ3_S` `-22.8%`, `IQ4_NL` `-26.1%`, `Q2_0` `-39.1%`, standalone `GLU` `11.3 -> 0.0 ms`). `hyperconn` `NT_STORE`: `-9.1 ms` steady-state (`FUSED REPEAT` `56.8 -> 54.1 ms`).
- **End-to-end `llama-server` (`-sm layer`, `Q8_0/Q8_0`, no-MTP, `FP8=0`)**:
  - Baseline (`IQ=0`): `pp15461 = 2,726.6 t/s`, `tg48 = 58.25 t/s`
  - **With this PR (`IQ=1`)**: **`pp15461 = 3,115.8 t/s (+14.3%)`**, **`tg48 = 58.69 t/s`**

*(Note: Linux `gate-prefill-logits.sh` / `test-backend-ops` and `gfx1100`/`gfx1151` runtime tests were not run on this Windows gfx1201 host and are left for upstream gates.)*
