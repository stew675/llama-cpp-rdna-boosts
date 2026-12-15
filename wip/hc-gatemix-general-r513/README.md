# Opt-In Generalized `hc_gate_mix` (`LLAMA_HC_GATEMIX=2`) with Exact Per-32 INT8-WMMA for `IQ4_NL`/`Q8_0` (Rebased on `r527`)

- **Base**: `v19-8e821c729-r527` (`4c391996`, canonical `llama.cpp` tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`)
- **Patched tree** (`git am --whitespace=error` verified): `a0b33dd5f85a73412c767e4651ed3acaf84684a8`
- **Patch**: `0001-mmb-hyperconn-generalize-hc-gate-mix-bf16-quants-f32.patch` (LF-only, `43,046` bytes, `769` lines, SHA-256 `44be4036762a3b83513da6623cf40a46f8deabbb567eb555563496922053711a`)
- **Files in patch**: `ggml/src/ggml-cuda/hyperconn.cu`, `ggml/src/ggml-cuda/mmb.cu`, `ggml/src/ggml-cuda/mmb.cuh`, `tests/test-backend-ops.cpp` (`+537 / -61`)
- **Companion repo updates**: `scripts/gate-hc-fusions.sh`, `ENVIRONMENT.md` (§10.6), `DIAGNOSTIC.md` (§10.7)

## Root Causes Found & Exact Fixes (Addressing Review #6344463626)

1. **Generalized admission is now OFF by default on every architecture (`LLAMA_HC_GATEMIX=2` opt-in)**:
   - Changed `gen_ok` from `GGML_CUDA_CC_IS_RDNA4(cc) || mode >= 2` to `mode >= 2` (resolved per device via `mmb_gatemix_mode_for_device(ctx.device)`).
   - At shipping default (`mode=1` on RDNA3.5/RDNA4, `mode=0` on RDNA3.0), `ggml_cuda_hc_gate_mix()` reproduces `r527` admission (`IQ4_NL` + cached `xn16` + 2D `xn` + `T >= mmb_min_t()`), `mmb_bf16_activation(..., producer_ok=false)`, unconditional MMB slot 3 reserve, and non-FMA epilogue (`eff_fma = gen_ok && use_fma` is `false`, `scale * s + bias`).
   - Verified `mode=1` vs `mode=0` reads `0.000000` mean KLD / `100.000 %` same-top-p with silent census on `Qwen4-35B-A3B`, `Heretic`, and `Flash-Next`.

2. **Root cause of `IQ4_NL` (`0.039846` KLD) and `Q8_0` (`0.023136` KLD at `HLT=0`) precision loss, and exact INT8-WMMA fix**:
   - **Root cause**: The previous patch routed `IQ4_NL` and `Q8_0` through the 7-bit-mantissa BF16 WMMA `hc_gate_mix_kernel`, whereas `r527` runs them through exact per-32 `Q8_1` integer dot (`MMQ` / `GGML_CUDA_MMB_Q80_I8`). On `Qwen4-35B-A3B Q4_K_M` (`40x Q8_0 + 40x BF16`), even under `ROCBLAS_USE_HIPBLASLT=0`, routing `Q8_0` through BF16 WMMA caused `Mean KLD = 0.023136 / Same top p = 93.039 %` and `+0.023` worse PPL.
   - **Fix**: Added `hc_gate_mix_i8_kernel<4, WTYPE>` (`WTYPE=0` `IQ4_NL`, `WTYPE=1` `Q8_0`) on RDNA4 (`gfx1201`) for live F32 `xn`, reusing `mmb_q80_quant_act_kernel` (exact MMQ D4 per-32 `Q8_1`) and `v_wmma_i32_16x16x16_iu8` with `fmaf((float) ic[e] * dA, dB[e], acc[c][e])`.
   - **Result**: On `Qwen4-35B-A3B Q4_K_M` (`HLT=0`), `Mean KLD` dropped from `0.023136 (93.039 %)` to **`0.000000 ± 0.000000 (100.000 ± 0.000 %)`** (`Max KLD = 0.000055`, `PPL 11.715190 vs 11.715181`).
   - **Caveat**: I do not have an `IQ4_NL` GGUF locally to run real-model `IQ4_NL` KLD end-to-end; `IQ4_NL` exact per-32 INT8-WMMA is verified on `test-backend-ops` (`test_hc_gate_mix`, `i8_exact` active) and uses the same `kvalues_iq4nl` `v_perm_b32` mapping as merged PR #499 (`mkqi_iq4nl_i4`). Live `IQ4_NL` model KLD remains to be confirmed on Linux.

3. **Root cause of `BF16` (`Flash-Next`, `Heretic`, `Qwen4`) KLD under `HLT=1` vs `HLT=0`**:
   - Under `ROCBLAS_USE_HIPBLASLT=0` (`r527` runs `mmb_bf16_dense` + `dsv4_hc_pre`), `mode=2` vs `mode=0` reads **`0.000000` mean KLD / `100.000 %` same-top-p** across all three models (`Flash-Next` 48L `BF16`, `Heretic` 40L `BF16`, `Qwen4` 40L `Q8_0+BF16`), and `GGML_CUDA_BF16_PRODUCER=2` reports `0` mismatches across `5001` cache hits.
   - Under shipping default (`HLT=1`), `r527` runs `BF16` `hc_*_up` via hipBLASLt, whose reduction order differs from `mmb_wmma_bf16`; on these deep MoE models, even unmodified stock `r527` shows the same magnitude of KLD between `-ub 256` and `-ub 512` (same kernel) and between `HLT=1` and `HLT=0` (tables below). Because shipping-default `HLT=1` KLD still exceeds `0.005`, generalized admission stays opt-in (`LLAMA_HC_GATEMIX=2`).

4. **Dropped unvalidated `Q5_K` and `Q5_0`**:
   - Removed `Q5_K` (`WTYPE=3`), `Q5_0` (`WTYPE=4`), `gm_ld_u32_2b`, `gm_dq_row_q5_0_2b`, their census slots, and their `test_hc_gate_mix` cases. Only `IQ4_NL`, `Q8_0`, and `BF16` remain.

5. **Root cause of `79/80` (and `1G 75/80`, `Flash-Next 95/96`) mixer decline, and fix**:
   - **Root cause**: `LLAMA_HC_GATEMIX_DEBUG=1` logged `HC_GATEMIX hyperconn overlap: w=blk.0.hc_attn_up.weight ov_lo=1 ov_s0=0` (and `blk.0..1` = 4 mixers on 1G). In the unfused graph `lo` dies after `MUL_MAT(w, lo)`, so `ggml_gallocr` legitimately recycled `lo`'s buffer for `pre` (`dst`), tripping `!overlaps(pre, lo)`.
   - **Why `overlaps(pre, lo)` is safe**: Both paths (`mmb_q80_quant_act_kernel` -> `lo_q`, `mmb_bf16_activation` -> `lo16`) copy/quantize `lo->data` into a separate pool buffer *before* `hc_gate_mix_*_kernel` writes `dst->data`. Only `dst` aliasing live `xn` is a read/write hazard.
   - **Fix**: Removed `!overlaps(pre, lo)` while keeping `!overlaps(pre, pre->src[0])` and `!overlaps(pre, xn)`.
   - **Result**: `Qwen4-35B-A3B` now fires **`640/640`** (`80/80` per chunk x 8 chunks) on both 2G and 1G (with `1G` directly exercising the `ov_lo=1` layers `blk.0..1` at `Mean KLD = -0.000000 / Same top p = 100.000 %`). Note: in single-output prefill (`n_outputs=1`, e.g., `llama-bench` / `llama-completion`), `qwen4exp.cpp` gathers `inp_out_ids` before `blk.(n_layer-1).hc_ffn_up`, so that final FFN mixer runs at `T=1` (79 prefill mixers expected, not 80).

6. **`gfx1151` / `gfx1100` preservation & honest scope**:
   - `eff_fma = gen_ok && use_fma` ensures `mode=1` on `gfx1151`, `gfx1100`, and `gfx1201` never changes epilogue arithmetic vs `r527` (`use_fma=false`, `scale * s + bias`).
   - `mmb.cu` cross-compiled cleanly (`rc=0, 0 errors`) for `gfx1201`, `gfx1151`, and `gfx1100`.
   - **Hardware boundary**: Contributor machine only has Windows 11 + 2x R9700 (`gfx1201`, ROCm 10.0). Live runtime verification on `gfx1151` and `gfx1100` has not been run here.

7. **Long-prompt (`T >= 256`) census arm and docs**:
   - Added a long-prompt (`~360` tokens, `-ub 512`, `-n 1`, `-lv 4`) `hc_gate_mix` census section to `scripts/gate-hc-fusions.sh` (`bash -n` verified) testing `mode=2` firing, `mode=1` `f32_xn` silence, and `mode=0` complete silence.
   - Added `ENVIRONMENT.md` §10.6 and `DIAGNOSTIC.md` §10.7.

## Verification (Windows 11 WDDM, 2x Radeon AI PRO R9700 `gfx1201`, ROCm 10.0, `r527`)

### 1. Kernel Metadata (`llvm-readobj --notes` on linked `ggml-hip.dll`, `gfx1201`)
- `hc_gate_mix_kernel<4, 0..2, 0..1>` (all 6 BF16-WMMA instantiations): `private_segment_fixed_size = 0 B`, `VGPR = 147..155`, `SGPR = 24..30`, LDS `27,648 B`
- `hc_gate_mix_i8_kernel<4, 0>` (`IQ4_NL` exact INT8-WMMA): `private_segment_fixed_size = 12 B`, `VGPR = 93`, `SGPR = 38`, LDS `15,360 B`
- `hc_gate_mix_i8_kernel<4, 1>` (`Q8_0` exact INT8-WMMA): `private_segment_fixed_size = 12 B`, `VGPR = 138`, `SGPR = 34`, LDS `15,360 B`

### 2. `test-backend-ops` (`ROCm0`)
- Default (`LLAMA_HC_GATEMIX=1`): `DSV4_HC_PRE` **24/24 PASS** (census silent)
- Opt-in (`LLAMA_HC_GATEMIX=2`): `DSV4_HC_PRE` **24/24 PASS**, `hc_gate_mix: dev=0 mode=2 calls=6 (bf16_xn=0, f32_xn_2d=3, f32_xn_3d=3, i8_exact=4) wtype=(iq4_nl=2, q8_0=2, bf16=2)`
- Off (`LLAMA_HC_GATEMIX=0`): `DSV4_HC_PRE` **24/24 PASS** (census silent)
- `DSV4_HC_POST`: **19/19 PASS**

### 3. Real-Model KLD (`llama-perplexity -c 512 --chunks 8 -fa on -ctk f16 -ctv f16`, local 45 KB English `DIAGNOSTIC.md` corpus; Flash-Next 2-chunk for bisect arms)

| Model & HC Weights | Comparison | Mean KLD | Max KLD | Same top p | Census / Notes |
|---|---|---:|---:|---:|---|
| `Qwen4-35B-A3B Q4_K_M` (2G, `40x Q8_0 + 40x BF16`) | `HLT=0`: `mode=2` vs `mode=0` | **`0.000000`** | `0.000055` | **`100.000 %`** | `calls=640 (i8_exact=320, q8_0=320, bf16=320)` |
| `Qwen4-35B-A3B Q4_K_M` (1G, `ov_lo=1` on `blk.0..1`) | `HLT=0`: `mode=2` vs `mode=0` | **`-0.000000`** | `0.000069` | **`100.000 %`** | `calls=640 (i8_exact=320, q8_0=320, bf16=320)` |
| `Qwen4-35B-A3B Q4_K_M` (2G) | `HLT=1`: `mode=1` (default) vs `mode=0` | **`0.000000`** | `0.000058` | **`100.000 %`** | silent |
| `Qwen4-35B-A3B Q4_K_M` (2G) | `HLT=1`: `mode=2` vs `mode=0` | `0.020851` | `0.562833` | `94.118 %` | `calls=632..640` |
| `Qwen4-35B-A3B Q4_K_M` (2G, **stock `r527` control**) | `HLT=1` vs `HLT=0` (`mode=0`) | `0.020987` | `0.418437` | `93.235 %` | stock hipBLASLt vs `mmb_bf16_dense` |
| `Qwen4-35B-A3B Q4_K_M` (2G, **stock `r527` control**) | `HLT=1`: `-ub 256` vs `-ub 512` | `0.022914` | `1.082165` | `92.794 %` | same-kernel batch-width control |
| `Qwen4-35B-A3B Q4_K_M` (2G, **stock `r527` control**) | `HLT=0`: `-ub 256` vs `-ub 512` | `0.020993` | `0.625484` | `92.108 %` | same-kernel batch-width control |
| `Heretic Q4_K_M` (2G, `80x BF16`) | `HLT=0`: `mode=2` vs `mode=0` | **`0.000000`** | `0.000056` | **`100.000 %`** | `calls=640 (bf16=640)` |
| `Heretic Q4_K_M` (2G) | `HLT=1`: `mode=1` (default) vs `mode=0` | **`-0.000000`** | — | **`100.000 %`** | silent |
| `Heretic Q4_K_M` (2G) | `HLT=1`: `mode=2` vs `mode=0` | `0.024989` | — | `91.520 %` | PPL `11.770` vs `11.781` |
| `Heretic Q4_K_M` (2G, **stock `r527` control**) | `HLT=1`: `-ub 256` vs `-ub 512` | `0.025817` | — | `91.912 %` | same-kernel control |
| `Flash-Next IQ3_S` (2G `-ncmoe 24`, `96x BF16`, 8 ch) | `HLT=0`: `mode=2` vs `mode=0` | **`-0.000000`** | `0.000056` | **`100.000 %`** | `RMS Δp = 0.001 %` |
| `Flash-Next IQ3_S` (2G, 2 ch) | `HLT=1`: `mode=1` (default) vs `mode=0` | **`0.000000`** | `0.000045` | **`100.000 %`** | silent |
| `Flash-Next IQ3_S` (2G, 2 ch) | `HLT=1`: `mode=2` vs `mode=0` | `0.027582` | `0.530471` | `90.980 %` | `BF16_PRODUCER=2`: `0` mismatches / `5001` hits |
| `Flash-Next IQ3_S` (2G, 2 ch, **stock `r527` control**) | `HLT=1`: `-ub 256` vs `-ub 512` | `0.025676` | `0.442338` | `89.608 %` | same-kernel control |
| `Flash-Next IQ3_S` (2G, 2 ch, **stock `r527` control**) | `HLT=1`: `MMB_BF16_DENSE=1` (`mode=0`) | `0.026168` | `0.366073` | `93.137 %` | stock `mmb_bf16_dense` vs hipBLASLt |

### 4. Interleaved Throughput (`llama-bench -fa 1 -ub 2048 -ngl 99`, Windows 11 WDDM, R9700)

| Model & Split | Env | Metric | `mode=1` (default / `r527`) | `mode=2` (opt-in) | Delta |
|---|---|---|---:|---:|---:|
| 1G `Qwen4-35B-A3B Q4_K_M` | `HLT=1` | `pp2048` / `tg64` | `6156.2` / `120.4` | **`6513.9`** / `120.1` | **`+5.8 %`** / flat |
| 2G `-sm tensor` `Qwen4-35B-A3B Q4_K_M` (post-unroll-fix, r=3 interleaved) | `HLT=1` | `pp2048` | `5200.6` | **`5493.8`** | **`+5.6 %`** |
| 2G `-sm tensor` `Qwen4-35B-A3B Q4_K_M` | `HLT=0` | `pp512` / `pp2048` | `3977.0` / `5768.1` | **`4083.9`** / **`6524.1`** | **`+2.7 %`** / **`+13.1 %`** |
| 2G `-sm tensor` `Heretic Q4_K_M` (`80x BF16`) | `HLT=1` | `pp2048` | `5882.5` | **`6514.6`** | **`+10.7 %`** |
| 2G `-sm tensor` `Heretic Q4_K_M` (`80x BF16`) | `HLT=0` | `pp2048` | `5489.6` | **`6256.8`** | **`+14.0 %`** |

*(Windows WDDM clock/paging variance across separate invocations affects absolute t/s, e.g. 2G `mode=1` read `6175` in one session and `5201` in a later session; all deltas above are strictly paired interleaved comparisons within the same session.)*
