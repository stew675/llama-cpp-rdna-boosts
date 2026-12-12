# RDNA4 Opt-In FP8 E4M3 WMMA Dense GEMM & Fused SwiGLU (`r496`, PR #488 / PR A)

Opt-in (default OFF) RDNA4 (`gfx1200`/`gfx1201`) native 16x16x16 FP8 E4M3 WMMA dense prefill GEMM and fused dense `gate+up+SwiGLU` for `Q4_K`, `Q6_K`, and `Q8_0` weights, delivered as a `git format-patch` cut against exact **`v19-8e821c729-r496`** (`tree 1de856c4e3049b676617bf61b8a10687f3cd77a3`) with zero offset and zero fuzz.

> **Opt-in only — cannot be enabled by default (purity verdict).** E4M3 weight + activation quantization introduces ~`0.0053–0.0076` mean KLD (`~94.5–95.8 %` same top-p), exceeding the delivery's `0.005` / `98.0 %` purity gate. Governed by the cost-record gate [`scripts/gate-mmb-fp8.sh`](../../scripts/gate-mmb-fp8.sh): default OFF remains bit-identical and silent, while the enabled arm records its measured KLD cost.

> **Architecture scope & known limits.**
> - **RDNA4 (`gfx1200`/`gfx1201`) only.** FP8 WMMA also exists on CDNA4 with different intrinsics and is not targeted here. On `gfx1100`, `gfx1150`/`gfx1151`, and other non-RDNA4 architectures all translation units compile cleanly (verified separately for `gfx1100`, `gfx1151`, and `gfx1201`) and the host predicate refuses dispatch on the calling context's device.
> - **Weight types covered:** dense `Q4_K`, `Q6_K`, and `Q8_0` with `K >= 256`, `K % 256 == 0`, `M >= 128`, `T >= GGML_CUDA_MMB_FP8_MIN_T` (default `128`). Other quantized dense types (e.g., `Q5_K`, `IQ4_XS`, `IQ4_NL` in mixed dynamic quants) fall back cleanly to the existing path and are reported by type name in `MMB_FP8_CENSUS`.
> - **E4M3 subnormal floor:** per-row static weight scaling `448 / amax` prevents overflow/clipping of the row maximum, while values below the E4M3 subnormal floor flush to zero.
> - **PR split:** Patch `0002` from PR #488 v1 (unrotated internal-chain FP8 AllReduce wire) is removed from PR A per review (`WORKLOG.md` 261212.009).

## Patch & Controls

- **`0001-rdna4-fp8-wmma-dense-and-swiglu.patch`** (`ggml/src/ggml-cuda/mmb.cuh`, `mmb.cu`, `ggml-cuda-try-fuse.cu`, `ggml-cuda.cu`)
  - Format: `git format-patch` (applies cleanly with `git am` on `r496` `tree 1de856c4e`, zero offset / zero fuzz).
  - **`GGML_CUDA_MMB_FP8`** (default **`0`**): opt-in master switch. `0`/unset restores the old kernels and old census identically.
  - **`GGML_CUDA_MMB_FP8_GLU`** (default **`1`** when `GGML_CUDA_MMB_FP8=1`): fused dense `gate+up+SwiGLU` tile; set `=0` to keep dense FP8 GEMMs and disable only the fused lane.
  - **`GGML_CUDA_MMB_FP8_MIN_T`** (default **`128`**): minimum token rows `T`; prompts below 128 tokens and decode/verify batches (`T <= 8`) stay completely inert with no census line.
  - **`GGML_CUDA_MMB=0`**: master kill-switch; `mmb_enabled_for_device()` is checked before FP8 admission in both `ggml_cuda_mmb_supported_mm()` and `ggml_cuda_mmb_supported_dense_glu()`.
  - **`GGML_CUDA_MMB_LOG=1`**: existing MMB log switch prints one per-device `MMB_FP8_CENSUS` line at teardown (when `GGML_CUDA_MMB_FP8=1` and at least one prefill-sized `T >= min_t` GEMM ran or fell back):
    ```text
    MMB_FP8_CENSUS dev=0 mmb=1 glu=1 min_t=128 gemms=794 dense=542(q4k=416,q6k=126,q80=0) glu_pairs=126(q4k=126,q6k=0,q80=0) wscale=397 act_cvt=508 act_hit=160 fallback=0(mmb_off=0,non_rdna4=0,type=0,shape=0,short_t=2)
    ```
  - **Device & buffer lifetime safety:** admission resolves the device from the calling context (`ctx.device`), with defense-in-depth `GGML_ASSERT(GGML_CUDA_CC_IS_RDNA4(...))` in both launchers. `g_mmb_fp8_wscale` is keyed on `(device, buffer, data, data_bytes, M, K, type)` and invalidated/freed immediately on `ggml_backend_cuda_*_free_buffer()`, `set_tensor()`, and `memset_tensor()` (guarded by a single relaxed atomic load when empty).

## Measured Benchmarks

### Reference Box (`@stew675`, Linux, ROCm 10.2.0-gfx120X, 3x R9700 `gfx1201`, `llama-bench -fa 1 -b 2048 -ub 2048 -p 2048 -n 0 -r 3`)

| Configuration | Default (`FP8=0`) | `GGML_CUDA_MMB_FP8=1` | Delta |
| --- | ---: | ---: | ---: |
| 1-GPU `Qwen3.8-27B Q4_K_M` | `1422.7 t/s` | `1532.3 t/s` | `+7.7 %` |
| 1-GPU `Qwen3.8-27B Q6_K` | `1390.1 t/s` | **`1732.8 t/s`** | **`+24.7 %`** |
| 1-GPU `Qwen3.8-27B Q8_0` | `1478.1 t/s` | **`2022.4 t/s`** | **`+36.8 %`** |
| 2-GPU `0,2` `-sm tensor` `27B Q4_K_M` (`default` CE) | `2379 t/s` | `2488 t/s` | `+4.6 %` |
| 2-GPU `0,2` `-sm tensor` `27B Q4_K_M` (`GGML_CUDA_ALLREDUCE=q8ce`) | `2450 t/s` | **`2599 t/s`** | **`+6.1 %`** (`+10.5 %` vs default) |
| 3-GPU `0,1,2` `-sm tensor` `27B Q4_K_M` | `2367 t/s` | `2488 t/s` | `+5.1 %` |

- Decode (`tg128`): `33.82` -> `33.85 t/s` (flat). Default prose greedy hash: `d765fa744575` (byte-identical to release build).

### Contributor Box (Windows 11 26300, 2x R9700 `gfx1201`, ROCm 10.0 / Adrenalin 26.11.2, `r495`, `-fa 1 -b 2048 -ub 2048 -p 2048 -n 0 -r 3 -ngl 99`)

Full GPU/ROCm environment: no `GGML_*`, `LLAMA_*`, `HSA_*`, or `AMD_*` vars set except the tested knob and explicit `ROCBLAS_USE_HIPBLASLT` (`1` vs `0`). Model 2D block weights: standard llama.cpp `Qwen3.8-27B-Q4_K_M.gguf` (`15.65 GiB`) = `438 x Q4_K` + `66 x Q6_K` (`100 %` covered, `fallback type=0`); `Q6_K` (`20.88 GiB`) = `504 x Q6_K`; `Q8_0` (`27.04 GiB`) = `504 x Q8_0`.

| Model (1-GPU, `HIP_VISIBLE_DEVICES=0`) | `ROCBLAS_USE_HIPBLASLT` | Default (`FP8=0`) | `GGML_CUDA_MMB_FP8=1` | Delta |
| --- | :---: | ---: | ---: | ---: |
| `Qwen3.8-27B-Q4_K_M` (`15.65 GiB`, `fallback type=0`) | `1` | `1,683.52 ± 37.90` | **`2,272.72 ± 77.02`** | **`+35.0 %`** |
| `Qwen3.8-27B-Q4_K_M` (`15.65 GiB`, `fallback type=0`) | `0` | `1,420.08 ± 27.96` | **`2,200.51 ± 16.76`** | **`+55.0 %`** |
| `Qwen3.8-27B-Q6_K` (`20.88 GiB`, `fallback type=0`) | `1` | `1,658.89 ± 22.32` | **`2,034.04 ± 27.67`** | **`+22.6 %`** |
| `Qwen3.8-27B-Q6_K` (`20.88 GiB`) | `0` | `1,146.98 ± 25.31` | — | — |
| `Qwen3.8-27B-Q8_0` (`27.04 GiB`, `fallback type=0`) | `1` | `1,667.32 ± 56.03` | **`2,268.35 ± 46.12`** | **`+36.0 %`** |

- Windows 2-GPU `-sm tensor` (`27B-Q4_K_M`, `pp2048`, `r=3`): default CE `1,506.40 -> 1,603.74` (`+6.5 %`); `GGML_CUDA_ALLREDUCE=q8ce` `1,592.92 -> 1,830.13` (`+14.9 %`, `+21.5 %` vs default).
- Decode (`tg128`): `34.41 ± 0.01` vs `34.18 ± 0.03` (flat; `MMB_FP8_CENSUS` silent).
- Short prompt (`pp64`, `< 128` tokens) with `GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1`: silent (0 `MMB_FP8_CENSUS` lines).
- Kill switch `GGML_CUDA_MMB=0 GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1`: `mmb=0 gemms=0 fallback=416(mmb_off=416,...)`.
- Sequential same-process reload (`llama-bench -m Q4_K_M -m Q6_K`): clean `wscale=397` per model via buffer-free invalidation.

## Quality / Purity Verdict & Chain Equivalence

- **Cost record vs default (`FP8=0`)**:
  - Reference box (`gate-prefill-logits.sh`, 27B ctx 512, 10 chunks, 1 device): `Q8_0` mean KLD **`0.007256`** / same top-p **`94.47 %`**; `Q4_K_M` mean KLD **`0.005306`** / same top-p **`95.77 %`**.
  - Contributor box (`llama-perplexity --kl-divergence`, 4 × 2048 = 8,192 tokens): `Q4_K_M` PPL `6.7500 -> 6.7810` (`+0.46 %`), mean KLD **`0.007639`**, same top-p **`95.31 %`**; `Q8_0` PPL `6.6718 -> 6.7184` (`+0.70 %`), mean KLD **`0.007644`**, same top-p **`95.11 %`**.
- **Chain equivalence (`GGML_CUDA_MMB_FP8_GLU=1` vs `=0`)**:
  - `Qwen3.8-27B-Q4_K_M`, `prompts/prose-rdna-boosts.txt`, ctx 512, 8 chunks (`glu_pairs=508` vs `0`, `gemms=3192` both): **`Same top p: 100.000 ± 0.000 %`**, **`Cor(ln PPL): 100.00 %`** (bit-equivalent K-order accumulation).
- **Coherence**: 2K needle-in-haystack (`ZETA-9482-OMEGA`, greedy): 100 % recalled; arithmetic (`347 * 289`): `100283` identical.
