# RDNA4 `GGML_CUDA_MMB_FP8` Extension to `Q5_K`, `IQ4_XS`, and `IQ4_NL` (**Depends on PR #488**)

> **Dependency:** This patch stacks strictly on top of **PR #488** (`wip/rdna4-fp8-dense-r496/0001-rdna4-fp8-wmma-dense-and-swiglu.patch`) over `v19-8e821c729-r500` (combined base tree `d7fd33b1dd8459986b246e64e93f7d1691095639`). It is intentionally submitted as a clean follow-up PR so PR #488 stays small and undisturbed during review.

## What It Changes

Single `git format-patch` (`0001-rdna4-extend-GGML_CUDA_MMB_FP8-dense-WMMA-to-Q5_K-IQ.patch`, verified strict `git am` + `git apply --whitespace=error` `rc=0` on `r500 + PR #488`) touching only `ggml/src/ggml-cuda/mmb.cu`:

- Extends `mmb_fp8_wtype_ok()`, `mmb_fp8_k_align()` (`64` for `Q8_0`/`IQ4_NL`, `256` for 256-superblock types so `K=640` `ffn_down_shexp` works), `mmb_fp8_wscale_kernel()`, `mmb_fp8_dq64_row()`, `mmb_dense_fp8_launch()`, `ggml_cuda_mul_mat_mmb_dense_glu()`, and `MMB_FP8_CENSUS` to:
  - **`Q5_K`** (`WTYPE=3`)
  - **`IQ4_XS`** (`WTYPE=4`)
  - **`IQ4_NL`** (`WTYPE=5`)
- Preserves all PR #488 safety invariants: default-off (`GGML_CUDA_MMB_FP8=0` bit-identical), `GGML_CUDA_MMB=0` kill-switch precedence, `ctx.device` host refusal + launcher assert, `g_mmb_fp8_wscale` invalidation, and `MMB_FP8_CENSUS` gated under `GGML_CUDA_MMB_LOG=1`.

## Verification (`2× AMD Radeon AI PRO R9700`, `gfx1201`, Windows 11)

- **Multi-arch compilation**: `mmb.cu` compiled cleanly (`rc=0`) for `gfx1100`, `gfx1151`, and `gfx1201`.
- **Census oracle on `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`** (`GGML_CUDA_MMB_FP8=1 GGML_CUDA_MMB_LOG=1`, `2× R9700 -sm layer`, `-ub 2048`):
  - Before (PR #488 only): `fallback=78(type=78(q5_K,iq4_nl,iq4_xs))` on dev0 + `fallback=76(type=76(q5_K,iq4_nl,iq4_xs))` on dev1 (**154 dense fallback GEMMs**).
  - After this patch:
    ```text
    MMB_FP8_CENSUS dev=0 mmb=1 glu=1 min_t=128 gemms=312 dense=280(q4k=46,q5k=24,q6k=114,q80=0,iq4xs=46,iq4nl=50) glu_pairs=16(q4k=4,q5k=4,q6k=4,q80=0,iq4xs=4,iq4nl=0) wscale=156 act_cvt=200 act_hit=96 fallback=0(mmb_off=0,non_rdna4=0,type=0,shape=0,short_t=0)
    MMB_FP8_CENSUS dev=1 mmb=1 glu=1 min_t=128 gemms=282 dense=250(q4k=26,q5k=36,q6k=118,q80=0,iq4xs=26,iq4nl=44) glu_pairs=16(q4k=6,q5k=0,q6k=8,q80=0,iq4xs=2,iq4nl=0) wscale=141 act_cvt=180 act_hit=86 fallback=0(mmb_off=0,non_rdna4=0,type=0,shape=0,short_t=8)
    ```
  - **All 154 dense type fallbacks eliminated (`fallback=0`)!**
- **End-to-end `Qwen3.8-Flash-Next IQ3_S` `llama-server`** (`2× R9700 -sm layer`, `-c 32768 -b 2048 -ub 2048`, 15,461-tok prompt, rep2 steady-state, stacked on PR #491):
  - `GGML_CUDA_MMB_FP8=0` (`Q8_0` / `K8V4`): `pp15461 = 3,115.8 / 3,147.4 t/s`
  - **`GGML_CUDA_MMB_FP8=1` (`Q8_0` / `K8V4`)**: **`pp15461 = 3,287.8 (+5.5%) / 3,316.1 (+5.4%) t/s`**, `tg48 = 59.14 / 57.33 t/s` (decode unchanged).
