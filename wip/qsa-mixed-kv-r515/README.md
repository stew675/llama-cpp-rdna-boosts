# `wip/qsa-mixed-kv-r515` — QSA/QSA3 Native Asymmetric KV (`K=q8_0 / V=q4_0|q5_1`), Compiled-Pair Context Gate, and Op-Matrix Oracle

Focused replacement for the QSA/QSA3 scope of closed PR #491, cleanly re-cut onto **`v19-8e821c729-r515`** (canonical tree `392cda2ce714d90426ba522d4df1856223cc1d7c`).

The independent `0101` fixes (`kv_pair_native_host`, TILE/MMA_F16 `get_alloc_size`, defensive `band_wmma_applies` guard) and the `--kv-window` asymmetric `cell_k`/`cell_v` support are split into a separate small focused PR (`wip/mixed-kv-alloc-and-window-r515`).

## Scope

1. **QSA/QSA3 asymmetric KV support (`K=q8_0` with `V=q4_0` or `V=q5_1`)** — does **not** touch `GGML_CUDA_FA_QUANTS` (all 7 default diagonal pairs stay untouched) and does **not** assume any mixed pair is compiled by default:
   - `ggml/src/ggml-cuda/fattn-qsa.cu`: templates `flash_attn_qsa` on `<D, type_K, type_V>`, adds native `K=Q8_0 / V=Q4_0|Q5_1` dequantization branches and `ggml_cuda_flash_attn_qsa_kv_pair_supported()`.
   - `ggml/src/ggml-cuda/fattn-qsa3.cu`: adds `qsa3_pack_values_q4_0_kernel` and `qsa3_pack_values_q5_1_kernel` and updates the pack-view predicate for `V=Q4_0|Q5_1` when `K=Q8_0`.
   - `ggml/src/ggml.c`: updates `ggml_flash_attn_qsa_set_packed()` assertion to allow `Q4_0`/`Q5_1` packed V views.
   - `src/models/qwen4exp.cpp`: separates `type_k`/`type_v` predicates in QSA/QSA3 graph builders and pack selection.
2. **Eliminate silent CPU fallback on uncompiled mixed pairs (`src/llama-context.cpp`)**:
   - Adds `llama_kv_mixed_pair_supported()` which probes each attention layer's assigned backend(s) via `ggml_backend_dev_supports_op()` for `GGML_OP_FLASH_ATTN_EXT` (and `GGML_OP_FLASH_ATTN_QSA` on `qwen4exp`).
   - Any mixed pair not compiled into the build's `GGML_CUDA_FA_QUANTS` (or disabled via `GGML_CUDA_FA_KV_MIXED=0`, or on CPU-only layers) is cleanly refused at context creation with `"models require the same K and V cache types"` instead of being accepted and silently routing every FlashAttention node to CPU.
   - Lifts the `LLM_ARCH_QWEN4EXP` exclusion while preserving the `is_mla()` / `DEEPSEEK32` / `DEEPSEEK4` / `DEEPSEEK41` exclusions.
3. **Op-matrix oracle (`tests/test-backend-ops.cpp`)**:
   - Extends `test_flash_attn_qsa` to accept independent `type_K` / `type_V` and adds 20 mixed `K=Q8_0 / V=Q4_0|Q5_1` cases covering both VEC decode/verify (`qsa3=0`, D=128/256, GQA=8/12, `n_tps=1/4/128`) and packed-block WMMA (`qsa3=1`, `n_tps=128/192`, GQA=8/12, directly exercising `qsa3_pack_values_{q4_0,q5_1}_kernel`) against the CPU reference `ggml_compute_forward_flash_attn_qsa_f32`.
4. **Gate update (`scripts/gate-mixed-kv.sh`)**:
   - Adds `test-backend-ops -o FLASH_ATTN_QSA` to arm 1, keeps `MIXED_QUANTS` aligned with delivery defaults (`q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3;q8_0-q4_0;q8_0-q5_1`), retains the non-256 head refusal arm (`--other-model`), and converts the `--qsa-model` arm from refusal to positive verification of `q8_0/q4_0` and `q8_0/q5_1` with zero CPU FlashAttention fallback.

## Baseline & Reproducibility

- **Base release**: `v19-8e821c729-r515` (llama.cpp fork point `8e821c729`, canonical tree `392cda2ce714d90426ba522d4df1856223cc1d7c`)
- **Clean apply**: `git am --whitespace=error wip/qsa-mixed-kv-r515/0001-*.patch` -> resulting tree **`3a5555da6863852dad6fcd1bdb92d1cfebed1fba`**
- **Compiled arch**: `gfx1201` (AMD Radeon AI PRO R9700, 32 GiB, Windows 11 WDDM, Clang 23 / ROCm HIP SDK)

## Verification

### 1. Default delivery build (7 diagonal `GGML_CUDA_FA_QUANTS`, untouched)
- `test-backend-ops -b ROCm0 -o FLASH_ATTN_QSA`: **`53/53 tests passed`** (`Backend ROCm0: OK`) — all 33 original diagonal cases + all 20 new mixed `K=q8_0 / V=q4_0|q5_1` VEC (`qsa3=0`) and QSA3 packed-block WMMA (`qsa3=1`) cases pass against CPU reference.
- Context-gate refusal (zero silent CPU fallback):
  - `Qwen3.8-27B-Q4_K_M`: `-ctk q8_0 -ctv q4_0` -> refused cleanly (`rc=1`, `cpu_fallback=False`); `-ctk q8_0 -ctv q5_1` -> refused cleanly (`rc=1`, `cpu_fallback=False`).
  - `Qwen4-35B-A3B-Q4_K_M` (`qwen4exp`): `-ctk q8_0 -ctv q4_0` -> refused cleanly (`rc=1`, `cpu_fallback=False`); `-ctk q8_0 -ctv q5_1` -> refused cleanly (`rc=1`, `cpu_fallback=False`); `-ctk q8_0 -ctv q8_0` control -> `rc=0`, `cpu_fallback=False`.

### 2. Mixed-pair build (`-DGGML_CUDA_FA_QUANTS="...;q8_0-q4_0;q8_0-q5_1"`, tested together with `wip/mixed-kv-alloc-and-window-r515`)
- `test-backend-ops -b ROCm0 -o FLASH_ATTN_QSA`: **`53/53 tests passed`** (`Backend ROCm0: OK`).
- `Qwen3.8-27B-Q4_K_M` (`-fa on -c 8192 --temp 0 -n 24`):
  - `q8_0/q4_0`: `rc=0`, accepted, zero CPU fallback.
  - `q8_0/q5_1`: `rc=0`, accepted, zero CPU fallback.
  - `q8_0/q4_0` with `GGML_CUDA_FA_KV_MIXED=0`: `rc=1`, cleanly refused, zero CPU fallback.
- `Qwen4-35B-A3B-Q4_K_M` (`qwen4exp`, `-fa on -c 8192 --temp 0 -n 24`):
  - `q8_0/q4_0`: `rc=0`, accepted, zero CPU fallback.
  - `q8_0/q5_1`: `rc=0`, accepted, zero CPU fallback.
- `bash -n scripts/gate-mixed-kv.sh`: PASS.
