# RDNA4 Zero-Weight-LDS Direct-Register F16 WMMA Dense GEMM & Fused SwiGLU (6 Quants, Rebased on `r525`)

- **Base**: `v19-8e821c729-r525` (canonical tree `8ad9bbc1a685d71567389c00d7500a07cadcf5c2`)
- **Patched tree** (`git am --whitespace=error` verified): `53e4ccc97d8c36c2daf83c4b821401cb9acebdf8`
- **Patch**: `0001-ggml-hip-rdna4-zero-weight-lds-f16-wmma-dense-and-glu.patch` (LF-only, `66,968` bytes, SHA-256 `85cd11f695c2ed29b2f6393fc29fe46e30eb611071ef6cff7dd188789c5c4302`)
- **Files**: `ggml/src/ggml-cuda/mmb.cu`, `tests/test-backend-ops.cpp` (`+1023 / -30`)
- **Target block**: `0006` (MoE/MMB dense prefill family) + `tests/test-backend-ops.cpp`

## Summary of Review Fixes (vs Initial `r513` Submission)

1. **Rebased onto `v19-8e821c729-r525` with strict subordination & per-type/arm dense-GLU precedence**:
   - Strictly subordinate to `GGML_CUDA_MMB=0`, opt-in `GGML_CUDA_MMB_I8=1`, and opt-in `GGML_CUDA_MMB_FP8=1`.
   - `Q8_0` is not admitted by `F16_R4` and stays exclusively on the exact default-on `GGML_CUDA_MMB_Q80_I8` path (`0.000000` KLD).
   - `ggml_cuda_mmb_supported_dense_glu()` and `ggml_cuda_mul_mat_mmb_dense_glu()` evaluate `i8 -> fp8 -> q80_i8 -> f16_r4` per type/arm so `mmb_q80_i8_enabled()` never disables non-`Q8_0` fused GLU and `F16_R4` never shadows `Q8_0`.
2. **Narrowed default-on admission to the 6 strictly-better-NMSE layouts; removed "lossless" / "15-18x" wording**:
   - Admits **only** the 6 quant layouts where F16 WMMA (11-bit significand = 10 stored fraction bits + 1 implicit bit, FP32 accumulation; approximate with nonzero KLD, deterministic) has **strictly lower op-level NMSE vs CPU than stock MMQ** (1.58x–3.66x lower, per `r525` delivery-line measurement at `m=193, n=257, k=320/512`):
     - `Q4_K` (`1.58e-5` vs stock `5.74e-5`, 3.63x closer)
     - `Q5_K` (`1.53e-5` vs stock `5.60e-5`, 3.66x closer)
     - `Q6_K` (`1.56e-5` vs stock `2.47e-5`, 1.58x closer)
     - `IQ4_XS` (`1.54e-5` vs stock `2.43e-5`, 1.58x closer)
     - `Q4_1` (`1.42e-5` vs stock `3.64e-5`, 2.56x closer)
     - `Q5_1` (`1.47e-5` vs stock `4.41e-5`, 3.00x closer)
   - Removed `Q8_0`, `IQ4_NL`, `Q4_0`, and `Q5_0` completely (along with all hardcoded `IQ4_NL` shape exclusions), keeping those types on exact `Q80_I8` and their higher-accuracy stock arms (`GREEDY-PURITY.md` §47).
3. **Eliminated all unaligned 16-byte vector loads (zero alignment UB)**:
   - Removed `mmb_r4_ld_u4_off2` and all unaligned `reinterpret_cast<const uint4 *>`.
   - Every weight load matches the layout's provable block stride and `mmb_f16_r4_walign()`:
     - `Q4_K` (144 B) / `Q5_K` (176 B): 16-byte `uint4` (base verified 16 B aligned)
     - `IQ4_XS` (136 B) / `Q5_1` (24 B): 8-byte `uint2` via `mmb_r4_ld_u4_8b` (base verified 8 B aligned)
     - `Q4_1` (20 B): 4-byte `uint32_t` via `mmb_r4_ld_u4_4b` (base verified 4 B aligned)
     - `Q6_K` (210 B): 2-byte `uint16_t` via `mmb_r4_ld_u4_2b` (base verified 2 B aligned)
   - `mmb_cvt_f32_f16_kernel` reads `x[i..i+3]` as 4-byte-aligned floats (safe for arbitrary 4 B-aligned views) and writes 8-byte-aligned `uint2` into the 256 B-aligned pool buffer.
4. **Predicate guards**:
   - `mmb_f16_r4_supported_mm()` checks `src0->buffer != nullptr`, `ggml_backend_buffer_get_usage(src0->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE`, per-type `src0->data` alignment via `mmb_f16_r4_walign()`, and 4-byte alignment of `src1->data` and `dst->data`.
   - Hardcoded `IQ4_NL` exclusions removed.
5. **Gate verifiability — census & permanent `tests/test-backend-ops.cpp` coverage**:
   - Added `MMB_F16_R4_CENSUS` riding `GGML_CUDA_MMB_LOG=1` (matching `MMB_Q80_CENSUS` / `MMB_FP8_CENSUS` / `MMB_I8_CENSUS` at context teardown); tracks per-type `dense` & `glu_pairs`, `act_cvt`/`act_hit`/`act_glu_side`, and declined `fallback` breakdowns (`mmb_off`, `non_rdna4`, `shape(m_lt_128,k_not_mult,noncontig,rows,align)`, `short_t`). Completely silent when `GGML_CUDA_MMB_F16_R4=0`, `GGML_CUDA_MMB_LOG=0`, `GGML_CUDA_MMB_I8=1`, `GGML_CUDA_MMB_FP8=1`, or non-RDNA4 (`gemms==0 && fallback==0`).
   - Added permanent `make_test_cases_eval()` cases in `tests/test-backend-ops.cpp` covering all 6 admitted layouts for both dense `MUL_MAT` (`193x137x256`, `257x131x512`, plus `193x137x64` for `Q4_1`/`Q5_1`) and fused `MUL_MAT_FUSION` `SWIGLU` (`m=137, n=193, k=256`, plus `k=64` for `Q4_1`/`Q5_1`).
6. **Robustness**:
   - Fixed `mmb_cvt_f32_f16_kernel` launch grid to `((n + 3) / 4 + 255) / 256`.
   - Preserved unconditional `capturing` guard in `mmb_f16_r4_supported_mm()` and `ggml_cuda_mmb_supported_dense_glu()` so the arm can never enter a captured graph even if `GGML_CUDA_MMB_F16_R4_MIN_T` is lowered.

## Verification

### 1. `test-backend-ops` (`ROCm0`, `gfx1201`, Windows WDDM, ROCm 10.0)
- **New partial-`M/T` dense `MUL_MAT`**:
  - `m=193,n=137` (`K=256` all 6 + `K=64` `Q4_1`/`Q5_1`): **8/8 PASS** (`MMB_F16_R4_CENSUS`: `dense=8(q4k=1,q5k=1,q6k=1,iq4xs=1,q41=2,q51=2)`).
  - `m=257,n=131` (`K=512` all 6): **6/6 PASS** (`dense=6(q4k=1,q5k=1,q6k=1,iq4xs=1,q41=1,q51=1)`).
- **New partial-`M/T` fused `MUL_MAT_FUSION` (`SWIGLU`)**:
  - `m=137,n=193` (`K=256` all 6 + `K=64` `Q4_1`/`Q5_1`): **8/8 PASS** (`glu_pairs=8(q4k=1,q5k=1,q6k=1,iq4xs=1,q41=2,q51=2) act_glu_side=8`).
- **Full per-type dense `MUL_MAT` (`type_b=f32`, 10 quant types)**: **990/990 PASS**:
  - Admitted (hit `MMB_F16_R4_CENSUS`): `q4_K` 156/156, `q5_K` 109/109, `q6_K` 88/88, `iq4_xs` 73/73, `q4_1` 102/102, `q5_1` 59/59.
  - Non-admitted (`0` `MMB_F16_R4_CENSUS` lines): `q8_0` 125/125 (`MMB_Q80_CENSUS exact_per32=1 gemms=3`), `iq4_nl` 93/93, `q4_0` 122/122, `q5_0` 63/63.
- **Kill-switches, silence & subordination**:
  - `GGML_CUDA_MMB_F16_R4_GLU=0` (`m=137,n=193`): 8/8 PASS, `glu_pairs=0 dense=16 act_cvt=8 act_hit=8`.
  - `GGML_CUDA_MMB_F16_R4=0` + `GGML_CUDA_MMB_LOG=1`: 8/8 PASS, **0 census lines (silent)**.
  - `GGML_CUDA_MMB_LOG` unset: 8/8 PASS, **0 census lines (silent)**.
  - `GGML_CUDA_MMB=0` + `GGML_CUDA_MMB_LOG=1`: 8/8 PASS, `gemms=0 fallback=8(mmb_off=8)`.
  - `GGML_CUDA_MMB_I8=1` + `GGML_CUDA_MMB_LOG=1`: 8/8 PASS, `MMB_I8_CENSUS` only (**0 `MMB_F16_R4_CENSUS` lines**).
  - `GGML_CUDA_MMB_FP8=1` + `GGML_CUDA_MMB_LOG=1`: `MMB_FP8_CENSUS` only (**0 `MMB_F16_R4_CENSUS` lines**).

### 2. Performance & Numerics

#### Delivery-Line Reference (Linux `gfx1201`, ROCm 10.2, `r525` — from reviewer verification in #517)
- `Qwen3.8-27B Q4_K_M`: `pp512 +5.4 %`, `pp2048 +3.1 %`; `gate-prefill-logits` (`ctx 512 / 40 chunks`): mean KLD `0.002426` / same-top-p `98.176 %` (PASS)
- `Qwen3.8-27B Q5_K_M`: `pp512 +15.6 %`, `pp2048 +4.6 %`; KLD `0.001643` / `98.333 %` (PASS)
- `Qwen3.8-27B Q6_K`: `pp512 +31.3 %`, `pp2048 +1.4 %`; KLD `0.000610` / `98.980 %` (PASS)
- `Qwen4-35B-A3B UD-Q4_K_XL` (3-GPU `-sm tensor`): KLD `0.000104` / `99.392 %` (PASS)

#### Contributor Live Arms (Windows 11 WDDM, 2x Radeon AI PRO R9700 `gfx1201`, ROCm 10.0, `r525` baseline with PR #514)
| Model & Config | Metric | `F16_R4=0` (r525 stock) | `F16_R4=1` (default) | Delta | Census (`GGML_CUDA_MMB_LOG=1`) |
|---|---|---:|---:|---:|---|
| 1G `27B-Q4_K_M` (`-ub 2048`) | `pp512` / `pp2048` | `1394.35` / `1680.14` t/s | **`1687.81`** / **`1812.45`** t/s | **`+21.0%`** / **`+7.9%`** | `MMB_F16_R4_CENSUS` active |
| 1G `27B-Q6_K` (`-ub 2048`) | `pp512` / `pp2048` | `1151.67` / `1661.63` t/s | **`1585.88`** / **`1694.95`** t/s | **`+37.7%`** / **`+2.0%`** | `MMB_F16_R4_CENSUS` active |
| 2G `-sm tensor` `27B-Q4_K_M` | `pp512` / `pp2048` / `tg64` | `1866.91` / `1897.89` / `56.95` | **`1932.90`** / **`1971.22`** / `56.41` | **`+3.5%`** / **`+3.9%`** | `gemms=6352 dense=4336(q4k=3328,q6k=1008) glu_pairs=1008(q4k=1008) fallback=0` |
| 2G `-sm tensor` `27B-Q6_K` | `pp512` / `pp2048` / `tg64` | `1631.80` / `1652.56` / `45.30` | **`1651.19`** / **`1908.45`** / `44.76` | `+1.2%` / **`+15.5%`** | `gemms=4764 dense=3252(q6k=3252) glu_pairs=756(q6k=756) fallback=0` |
| 2G `-sm tensor` `27B-Q8_0` | `pp512` / `pp2048` / `tg64` | exact `Q80_I8` | `1669.34` / `2071.81` / `35.85` | unchanged | `MMB_Q80_CENSUS exact_per32=1 gemms=4764`; **0 `MMB_F16_R4_CENSUS` lines** |

- **Determinism** (`1G 27B-Q4_K_M`, `llama-perplexity --kl-divergence` run B vs run A, 8 chunks): `Same top p: 100.000 ± 0.000 %`.
- **Single-TU cross-compile (`mmb.cu`, Windows clang++ `--offload-arch=...`)**:
  - `gfx1201`: `rc=0`, 0 new warnings (20 pre-existing)
  - `gfx1100`: `rc=0`, 0 new warnings (30 pre-existing)
  - `gfx1151`: `rc=0`, 0 new warnings (30 pre-existing)
  - *(Note: contributor box has only `gfx1201` hardware; live runtime-inert verification on `gfx1100`/`gfx1151` remains to be confirmed on Linux RDNA3/3.5 hosts.)*

## Ready-to-Fold Documentation Drafts

### `ENVIRONMENT.md` (§10.6 `GGML_CUDA_MMB_F16_R4`)
> **RDNA4 zero-weight-LDS F16 WMMA dense prefill (default ON, approximate/deterministic, 6 quants).**
> Admits `Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q4_1`, `Q5_1` (`M >= 128`, `T >= GGML_CUDA_MMB_F16_R4_MIN_T`, `K % 256 == 0` for 256-superblock types and `K % 64 == 0` for `Q4_1`/`Q5_1`, contiguous, non-compute weight buffer, provably aligned pointers; RDNA4 only). Uses 11-bit-significand F16 WMMA with FP32 accumulation (approximate, nonzero KLD, deterministic; 1.58x–3.66x lower op-level NMSE vs CPU than stock MMQ across all 6 admitted layouts). Strictly subordinate to `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_I8=1`, and `GGML_CUDA_MMB_FP8=1`; `Q8_0` stays on exact `GGML_CUDA_MMB_Q80_I8`.
>
> | Variable | Default | Class | Effect |
> |---|---|---|---|
> | `GGML_CUDA_MMB_F16_R4` | **`1` (on)** | kill-switch (default-on) | `=0` disables the F16 WMMA dense path, restores stock MMQ, and keeps `MMB_F16_R4_CENSUS` silent. |
> | `GGML_CUDA_MMB_F16_R4_GLU` | **`1`** | kill-switch / tuning | `=0` keeps standalone dense GEMMs and disables only fused `gate+up+SwiGLU`. |
> | `GGML_CUDA_MMB_F16_R4_MIN_T` | **`128`** | tuning | Minimum token rows `T` admitted. Even if lowered, the unconditional `capturing` guard ensures the arm never enters a captured graph. |

### `DIAGNOSTIC.md` (§10.7 `GGML_CUDA_MMB_F16_R4`)
> - **Kill-switch & subordination order**: `GGML_CUDA_MMB_I8=1` > `GGML_CUDA_MMB_FP8=1` > `GGML_CUDA_MMB_Q80_I8` (`Q8_0`) > `GGML_CUDA_MMB_F16_R4` (`Q4_K`, `Q5_K`, `Q6_K`, `IQ4_XS`, `Q4_1`, `Q5_1`). `GGML_CUDA_MMB_F16_R4=0` restores stock MMQ and prints no census line. `GGML_CUDA_MMB=0` disables all MMB dense paths (`mmb_off > 0`).
> - **Captured-graph safety**: `mmb_f16_r4_supported_mm()` and `ggml_cuda_mmb_supported_dense_glu()` unconditionally reject `capturing == true` because the per-context 2-slot F16 activation cache lazily allocates from `ctx.pool()`. The arm must never enter a captured graph even when `GGML_CUDA_MMB_F16_R4_MIN_T` is lowered.
> - **Census (`GGML_CUDA_MMB_LOG=1`)**: One `MMB_F16_R4_CENSUS` line per device at context teardown, silent when `F16_R4=0`, `MMB_LOG=0`, `I8=1`, `FP8=1`, or non-RDNA4:
>   `MMB_F16_R4_CENSUS dev=0 mmb=1 glu=1 min_t=128 gemms=6352 dense=4336(q4k=3328,q5k=0,q6k=1008,iq4xs=0,q41=0,q51=0) glu_pairs=1008(q4k=1008,q5k=0,q6k=0,iq4xs=0,q41=0,q51=0) act_cvt=3056 act_hit=2288 act_glu_side=1008 fallback=0(...)`
