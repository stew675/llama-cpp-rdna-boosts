# WIP PR #517: RDNA4 Zero-Weight-LDS F16 WMMA Dense GEMM & Fused SwiGLU (`r541` Rework)

## Summary

Adds a zero-weight-LDS direct-register `F16` WMMA (11-bit significand, FP32 accumulate; deterministic, approximate) dense `MUL_MAT` and fused gate+up+SwiGLU (`MUL_MAT_FUSION`) path in `ggml/src/ggml-cuda/mmb.cu` for **RDNA4 (`gfx1201`)** only:

- **Default-ON (`GGML_CUDA_MMB_F16_R4=1`)**: admits **only `Q6_K` and `Q4_1`** (2 types / 4 kernel instantiations), the two layouts that clear the `>= 98.0%` delivery-line prefill-logit match floor while improving prefill speed across every tested batch width:
  - `Q6_K`: replaces MMQ for `128 <= T < 1536` (`pp512 +45.0%` on Windows ROCm `10.0.3688.0`; `+32.4%` on Linux ROCm 10.2) and r483 hipBLASLt BF16 for `T >= 1536` (`pp2048 +3.1%`, `pp4096 +2.5%`, using 11-bit F16 instead of 7-bit BF16).
  - `Q4_1`: replaces MMQ for `128 <= T < 512` and generic MMB BF16 dense for `T >= 512` (`pp512 +31.5%`, `pp2048 +23.1%`, `pp4096 +23.9%`, using 11-bit F16 instead of 7-bit BF16).
- **Opt-in extended mode (`GGML_CUDA_MMB_F16_R4=2`, default-off, cost-recorded)**: additionally admits **`Q4_K`, `Q5_K`, `Q5_1`** (+3 types / +6 instantiations; total 5 types / 10 instantiations). All three run faster than stock MMQ / r483 BF16 and have lower op-level NMSE vs CPU than stock MMQ, but sit below the `98.0%` default-on prefill-logit floor on the maintainer's ROCm 10.2 delivery-line gate (`Q4_K` `97.647%`, `UD-Q4_K_M` `97.990%`, `Q5_K` `97.451%`, `Q5_1` `97.569%`), so they remain strictly opt-in.
- **`IQ4_XS` removed completely**: dropped along with its LUT helper (`0` dead kernels, `0` dead code) following the maintainer's ROCm 10.2 measurement showing `-2.6% / -2.2%` speed regression vs stock.
- **Strict subordination & exact-arm isolation**: strictly subordinate to `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_I8=1`, and `GGML_CUDA_MMB_FP8=1`. Never touches `Q8_0`, `IQ4_NL`, `Q5_0`, or `IQ3_S` (which stay on their exact per-32 `Q8_1` INT8-WMMA arms).
- **Non-RDNA4 (`gfx1100` / `gfx1151`) completely inert and silent**: `ggml_cuda_mmb_fp8_note_declined` returns before checking `T < min_t` or `mmb_enabled_for_device`, and `ggml_cuda_mmb_fp8_log_census` gates printing on `GGML_CUDA_CC_IS_RDNA4`, so non-RDNA4 devices emit `0` lines across every prompt length.

## Baseline & Patch Provenance

| Item | Value |
|---|---|
| Target delivery baseline | `v20-8e821c729-r541` (`stew675/llama-cpp-rdna-boosts` `32b19b20`, canonical delivery tree `e8d93a4c8f2d1f0cb63375c69d9119574b03b2ac`) |
| Patch file | [`0001-ggml-hip-rdna4-zero-weight-lds-f16-wmma-dense-and-glu.patch`](0001-ggml-hip-rdna4-zero-weight-lds-f16-wmma-dense-and-glu.patch) |
| Patch size | `60,221` bytes |
| Patch SHA-256 | `a573ab9b508a6fda5e4eec8b96ce2b8b5190c910c2c5e410b8e9ff5169f1260d` |
| Diffstat | `2 files changed, 974 insertions(+)` (`ggml/src/ggml-cuda/mmb.cu`: `+954`, `tests/test-backend-ops.cpp`: `+20`) |
| Patched delivery tree SHA (`git am --whitespace=error` on `r541`) | `c20c6758de0468b0f719ab2a8f065b6067d90ee5` |

## Resolution of PR #517 Review Items (`#issuecomment-7744376657`)

1. **Clean `r541` rebase**: rebased cleanly onto `v20-8e821c729-r541`, integrating cleanly alongside `r526–r537`'s exact per-32 `Q8_1` INT8-WMMA arms (`Q8_0`, `IQ4_NL`, `Q5_0`, `IQ3_S`), alignment guards (`ptr != nullptr && ...`), per-`(ctx, stream_no)` F16 activation cache keyed on `(mmb_fp8_act_root(t), data, K, T)` with `cap` preservation + pointer-based `protect_ptr` + cross-stream output invalidation, and `hc_gate_mix`.
2. **Default-on admission narrowed to `Q6_K` + `Q4_1`**: `GGML_CUDA_MMB_F16_R4=1` (default) admits strictly `Q6_K` and `Q4_1`; `=2` opts into `Q4_K`, `Q5_K`, `Q5_1` with their accuracy/speed cost record; `IQ4_XS` deleted completely.
3. **Silent non-RDNA4 census across all prompt lengths**: `ggml_cuda_mmb_fp8_note_declined` checks `!GGML_CUDA_CC_IS_RDNA4(...)` before `T < min_t` and `mmb_enabled_for_device` (never incrementing `fb_short_t` or any other counter on `gfx1100`/`gfx1151`), and `ggml_cuda_mmb_fp8_log_census` guards emission on `is_rdna4`.
4. **Accurate per-`T`-band baseline attribution & refreshed documentation**: all stale `r513`/`r525`/`6-quant`/`10-quant`/`Q8_0`/`IQ4_XS`/`990/990` prose removed; baselines explicitly state MMQ vs generic MMB BF16 (`Q4_1`, `T >= 512`) vs r483 hipBLASLt BF16 (`Q6_K`, `T >= 1536`).

## Verification

### Host Environment

- **Host**: Windows 11, AMD Radeon AI PRO R9700 (`gfx1201`, 32 GiB), ROCm `10.0.3688.0`, Clang/LLVM `rocm_sdk_core`.

### Static Hygiene & 3-Arch Compilation

| Check | Result |
|---|---|
| `git am --whitespace=error` on clean `r541` worktree (`e8d93a4c...`) | **PASS** (tree `c20c6758de0468b0f719ab2a8f065b6067d90ee5`, `0` warnings) |
| `git diff --check` | **PASS** (`0` findings) |
| `scripts/check-system-headers.py --diff-from r541` | **PASS** (`2` delivered files, `974` inserted lines judged, `0` findings) |
| `scripts/check-windows-portability.sh --diff-from r541` | **PASS** (`2` C/C++ files scanned, `0` findings) |
| `scripts/check-windows-paths.sh` | **PASS** (`0` findings) |
| 3-arch compile (`mmb.cu`): `gfx1201` | **PASS** (`rc=0`, `6,396,613` B obj, `0` new warnings in patch lines) |
| 3-arch compile (`mmb.cu`): `gfx1100` | **PASS** (`rc=0`, `5,157,309` B obj, `0` new warnings in patch lines) |
| 3-arch compile (`mmb.cu`): `gfx1151` | **PASS** (`rc=0`, `5,142,205` B obj, `0` new warnings in patch lines) |

### `gfx1201` AMDGPU ISA Metadata (All 11 Kernels — 5 Dense + 5 Fused SwiGLU + F32->F16 Convert)

Extracted directly from `clang++ --cuda-device-only -S --offload-arch=gfx1201` `.amdgpu_metadata`:

| Kernel | Type | Mode | VGPR | SGPR | LDS (B) | Spill (B) |
|---|---|---|---:|---:|---:|---:|
| `mmb_dense_f16_r4_kernel<0>` | `Q6_K` | Default (`=1`) | `219` | `26` | `18,432` | `0` |
| `mmb_glu_f16_r4_kernel<0>` | `Q6_K` | Default (`=1`) | `216` | `26` | `18,432` | `0` |
| `mmb_dense_f16_r4_kernel<1>` | `Q4_1` | Default (`=1`) | `206` | `27` | `18,432` | `0` |
| `mmb_glu_f16_r4_kernel<1>` | `Q4_1` | Default (`=1`) | `203` | `27` | `18,432` | `0` |
| `mmb_dense_f16_r4_kernel<2>` | `Q4_K` | Opt-in (`=2`) | `201` | `24` | `18,432` | `0` |
| `mmb_glu_f16_r4_kernel<2>` | `Q4_K` | Opt-in (`=2`) | `198` | `24` | `18,432` | `0` |
| `mmb_dense_f16_r4_kernel<3>` | `Q5_K` | Opt-in (`=2`) | `213` | `25` | `18,432` | `0` |
| `mmb_glu_f16_r4_kernel<3>` | `Q5_K` | Opt-in (`=2`) | `210` | `25` | `18,432` | `0` |
| `mmb_dense_f16_r4_kernel<4>` | `Q5_1` | Opt-in (`=2`) | `213` | `27` | `18,432` | `0` |
| `mmb_glu_f16_r4_kernel<4>` | `Q5_1` | Opt-in (`=2`) | `210` | `27` | `18,432` | `0` |
| `mmb_cvt_f32_f16_kernel` | F32->F16 | Shared | `8` | `12` | `0` | `0` |

### `test-backend-ops` Matrix (1x R9700 `gfx1201`, `GGML_CUDA_MMB_LOG=1`)

| Arm | `MUL_MAT` | `MUL_MAT_FUSION` | `MMB_F16_R4_CENSUS` Proof |
|---|---|---|---|
| **Default (`F16_R4=1`)** | **3025/3025 PASS** | **1965/1965 PASS** | `MUL_MAT`: `mode=1 gemms=5 dense=5(q6k=2,q41=3,q4k=0,q5k=0,q51=0) fallback=0`; `MUL_MAT_FUSION`: `gemms=8 dense=2(q6k=2) glu_pairs=3(q6k=1,q41=2) act_glu_side=3 fallback=0` |
| **Extended (`F16_R4=2`)** | **3025/3025 PASS** | **1965/1965 PASS** | `MUL_MAT`: `mode=2 gemms=13 dense=13(q6k=2,q41=3,q4k=3,q5k=2,q51=3) fallback=0`; `MUL_MAT_FUSION`: `gemms=19 dense=5 glu_pairs=7(q6k=1,q41=2,q4k=1,q5k=1,q51=2) act_glu_side=7 fallback=0` |
| **Disabled (`F16_R4=0`)** | **3025/3025 PASS** | **1965/1965 PASS** | `0` census lines on both ops |
| **Subordinate (`MMB=0`)** | **3025/3025 PASS** | **1965/1965 PASS** | `MUL_MAT`: `gemms=0 fallback=5(mmb_off=5)`; `MUL_MAT_FUSION`: `0` census lines |
| **Subordinate (`I8=1`)** | **3025/3025 PASS** | **1965/1965 PASS** | `0` census lines on both ops (strict subordination) |
| **Subordinate (`FP8=1`)** | `3012/3025` (stock lossy FP8 NMSE) | **1965/1965 PASS** | `0` census lines on both ops (strict subordination) |

### Real-Model Hardware Measurements (1x R9700 `gfx1201`, Windows ROCm `10.0.3688.0`)

`llama-bench` (`-ngl 99 -fa 1 -b 4096 -ub 2048 -n 0 -r 3`) and `llama-perplexity --kl-divergence` on `prompts/kld-corpus-35b-in-domain.txt` (comparing candidate mode against stock `GGML_CUDA_MMB_F16_R4=0` on the same model):

| Model | Arm | `pp512` (t/s) | `pp2048` (t/s) | `pp4096` (t/s) | `Same top p` (`ub512` / `ub2048`) | `RMS Δp` (`ub512` / `ub2048`) | Census (`pp2048`) |
|---|---|---:|---:|---:|---:|---:|---|
| `Qwen3.8-27B-Q6_K` (`20.88 GiB`) | Stock (`=0`) | `1133.99 ± 1.61` | `1665.41 ± 7.11` | `1639.59 ± 2.96` | base (`PPL 3.1346 / 2.5542`) | — | `0` lines |
| `Qwen3.8-27B-Q6_K` (`20.88 GiB`) | **Default (`=1`)** | **`1644.81 ± 1.97` (`+45.0%`)** | **`1717.80 ± 2.12` (`+3.1%`)** | **`1680.76 ± 3.57` (`+2.5%`)** | **`99.216%` / `99.658%`** | `0.691%` / `0.558%` | `gemms=1588 dense=1084(q6k) glu_pairs=252(q6k)` |
| `Qwen3.8-27B-Q4_1` pure (`15.91 GiB`, requant from `Q8_0`) | Stock (`=0`) | `1370.23 ± 3.85` | `1514.73 ± 0.69` | `1471.75 ± 6.22` | base (`PPL 3.2782 / 2.7710`) | — | `0` lines |
| `Qwen3.8-27B-Q4_1` pure (`15.91 GiB`) | **Default (`=1`)** | **`1801.69 ± 2.19` (`+31.5%`)** | **`1864.85 ± 2.90` (`+23.1%`)** | **`1823.99 ± 1.66` (`+23.9%`)** | **`99.608%` / `99.609%`** | — | `gemms=1588 dense=1084(q41) glu_pairs=252(q41)` |
| `Qwen3.8-27B-Q4_K_M` (`15.65 GiB`) | Stock (`=0`) | `1366.29 ± 3.68` | `1646.87 ± 26.15` | `1642.56 ± 0.48` | base (`PPL 3.2212`) | — | `0` lines |
| `Qwen3.8-27B-Q4_K_M` (`15.65 GiB`) | **Default (`=1`)** | **`1460.78 ± 3.99` (`+6.9%`)** | `1659.20 ± 1.74` (`+0.7%`) | `1630.21 ± 2.24` (`-0.8%`) | **`98.922%`** (`ub512`) | `0.964%` | `gemms=252 dense=252(q6k=252,q4k=0) glu_pairs=0` |
| `Qwen3.8-27B-Q4_K_M` (`15.65 GiB`) | Opt-in (`=2`) | `1741.92 ± 3.48` (`+27.5%`) | `1812.59 ± 3.69` (`+10.1%`) | `1768.56 ± 3.63` (`+7.7%`) | `99.216%` (`ub512`)* | `0.777%` | `gemms=1588 dense=1084(q6k=252,q4k=832) glu_pairs=252(q4k)` |

*\*Opt-in `=2` cost record: on the maintainer's ROCm 10.2 delivery-line `gate-prefill-logits.sh` (`#issuecomment-7744376657`), `Q4_K` (`97.647%`, `UD-Q4_K_M` `97.990%`), `Q5_K` (`97.451%`), and `Q5_1` (`97.569%`) fall below the `98.0%` default-on floor, which is why `=2` is strictly opt-in while default `=1` admits only `Q6_K` and `Q4_1`.*

### Untested on This Host (For Maintainer Linux ROCm 10.2 Verification)

- Linux ROCm 10.2 build & `scripts/validate-set.sh` full patch-series CI
- Live `gfx1100` (`fingon`) and `gfx1151` (`halo`) runtime runs (3-arch compile-verified + code-audited inertness only on this Windows `gfx1201`-only host)
- Delivery-line Linux `gate-prefill-logits.sh` on `Q6_K`, `Q4_1`, `Q4_K`, `Q5_K`, `Q5_1`

---

## Ready-to-Fold Documentation Drafts

### `ENVIRONMENT.md` §10.10 Draft

```markdown
### 10.10 `GGML_CUDA_MMB_F16_R4` — RDNA4 zero-weight-LDS F16 WMMA dense prefill (default ON for `Q6_K` + `Q4_1`, opt-in `=2` for `Q4_K`/`Q5_K`/`Q5_1`)

**Default ON (`1`) on RDNA4 (`gfx1201`) for `Q6_K` and `Q4_1` only; inert on non-RDNA4.**  Runs a zero-weight-LDS
direct-register F16 WMMA (11-bit significand, FP32 accumulate; deterministic, approximate) dense `MUL_MAT` and
fused gate+up+SwiGLU kernel.  Strictly subordinate to `GGML_CUDA_MMB=0`, `GGML_CUDA_MMB_I8=1`, and
`GGML_CUDA_MMB_FP8=1`; never touches `Q8_0`, `IQ4_NL`, `Q5_0`, or `IQ3_S` (exact per-32 `Q8_1` INT8-WMMA arms).

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_MMB_F16_R4` | `1` (on) | **kill-switch / opt-in tier** | `0` disables completely; `1` (default) admits `Q6_K` and `Q4_1` only; `2` (opt-in, cost-recorded) additionally admits `Q4_K`, `Q5_K`, `Q5_1` (faster than stock MMQ / r483 BF16, but `<98.0%` delivery-line prefill-logit match). |
| `GGML_CUDA_MMB_F16_R4_GLU` | `1` (on) | kill-switch | `0` disables the fused gate+up+SwiGLU kernel while keeping dense `MUL_MAT` active. |
| `GGML_CUDA_MMB_F16_R4_MIN_T` | `128` | tuning | Minimum token count `T` for admission (never enters captured graphs regardless of `MIN_T`). |

*Diagnostics, census format, and ELF/op verification are in [`DIAGNOSTIC.md`](DIAGNOSTIC.md) §10.11.*
```

### `DIAGNOSTIC.md` §10.11 Draft

```markdown
### 10.11 `GGML_CUDA_MMB_F16_R4` — kill-switch order, census, and op coverage (block `0006`)

Precedence on RDNA4 (`gfx1201`): `GGML_CUDA_MMB=0` > `GGML_CUDA_MMB_I8=1` > `GGML_CUDA_MMB_FP8=1` > exact per-32
`Q8_1` INT8-WMMA arms (`Q8_0`/`IQ4_NL`/`Q5_0`/`IQ3_S`) > `GGML_CUDA_MMB_F16_R4` (`=1`: `Q6_K`/`Q4_1`; `=2`:
adds `Q4_K`/`Q5_K`/`Q5_1`).  On non-RDNA4 (`gfx1100`/`gfx1151`), both dispatch and census are completely inert
and silent across all prompt lengths.

Under `GGML_CUDA_MMB_LOG=1` on RDNA4 (when `F16_R4 > 0` and neither `I8=1` nor `FP8=1` is active), emits:

`MMB_F16_R4_CENSUS dev=<d> mode=<1|2> mmb=<0|1> glu=<0|1> min_t=<T> gemms=<G> dense=<D>(q6k=...,q41=...,q4k=...,q5k=...,q51=...) glu_pairs=<P>(...) act_cvt=<C> act_hit=<H> act_glu_side=<S> fallback=<F>(mmb_off=...,shape=...(m_lt_128=...,k_not_mult=...,noncontig=...,rows=...,align=...),short_t=...)`

Permanent op tests live in `tests/test-backend-ops.cpp` (`MUL_MAT` + `MUL_MAT_FUSION` `SWIGLU` across `Q6_K`,
`Q4_1`, `Q4_K`, `Q5_K`, `Q5_1` with partial-M/T tails `193x137`, `257x131`, `K=64/256/512`).
```
