# `wip/mixed-kv-alloc-and-window-r515` — Mixed-KV Native Host Query / F16-Scratch Alloc Fix & `--kv-window` Asymmetric `cell_k`/`cell_v`

Small focused split from closed PR #491, cleanly re-cut onto **`v19-8e821c729-r515`** (canonical tree `392cda2ce714d90426ba522d4df1856223cc1d7c`).

The QSA/QSA3 asymmetric KV support, compiled-pair context gate, op-matrix oracle, and `scripts/gate-mixed-kv.sh` update live in the companion focused PR (`wip/qsa-mixed-kv-r515`). Neither PR modifies the default `GGML_CUDA_FA_QUANTS` list (all 7 default diagonal pairs stay untouched).

## Scope (2 Independent Commits)

1. **`0001-ggml-cuda-fix-mixed-KV-native-host-query-and-F16-scr.patch`** (`ggml/src/ggml-cuda/fattn-rdna-policy.cu`, `ggml/src/ggml-cuda/fattn.cu`):
   - `ggml_cuda_fattn_kv_pair_native_host()`: return `true` for compiled mixed pairs (`K=q8_0` with `V=q4_0|q5_1`) instead of requiring `tile == type_k && tile == type_v`.
   - `ggml_cuda_flash_attn_ext_get_alloc_size()`: skip reserving whole-cache F16 conversion scratch on `BEST_FATTN_KERNEL_TILE` (non-indexed) and `BEST_FATTN_KERNEL_MMA_F16` when `ggml_cuda_fattn_tile_kv_mixed_ok(K, V)` is true.
   - `ggml_cuda_fattn_band_wmma_applies()`: adds a defensive `ggml_cuda_fattn_tile_kv_mixed_compiled(V->type)` guard matching `ggml_cuda_flash_attn_ext_supported()` (defensive only — `ggml_cuda_flash_attn_ext_supported()` already rejects uncompiled mixed pairs).

2. **`0002-kv-window-allow-asymmetric-K-V-row-sizes-K8V4-K8V5_1.patch`** (`src/llama-kv-region.cpp`):
   - Tracks uniform `cell_k` and uniform `cell_v` row strides separately in `kv_window_setup()` and the attendance-pool geometry check (`cell_sum += ck + cv`) instead of requiring `ck == cv`.
   - Allows `--kv-window` to compose cleanly with asymmetric KV caches (`K=q8_0 / V=q4_0|q5_1`), since the underlying VMM region (`ggml_backend_cuda_kv_region_grow_cells`) and triple-buffer KV stage ring (`ggml_cuda_kv_stage_fill`) already track per-tensor cell strides independently.

## Baseline & Reproducibility

- **Base release**: `v19-8e821c729-r515` (llama.cpp fork point `8e821c729`, canonical tree `392cda2ce714d90426ba522d4df1856223cc1d7c`)
- **Clean apply**: `git am --whitespace=error wip/mixed-kv-alloc-and-window-r515/000*.patch` -> resulting tree **`f7dc3ae200a453524715f52d227b0a8f9bb091e8`**
- **Compiled arch**: `gfx1201` (AMD Radeon AI PRO R9700, 32 GiB, Windows 11 WDDM, Clang 23 / ROCm HIP SDK)

## Verification

Tested on `gfx1201` with `-DGGML_CUDA_FA_QUANTS="q4_0-q4_0;q5_1-q5_1;q8_0-q8_0;bf16-bf16;f16-f16;iq4_nl-iq4_nl;f8_e4m3-f8_e4m3;q8_0-q4_0;q8_0-q5_1"` (alongside `wip/qsa-mixed-kv-r515`):
- `Qwen3.8-27B-Q4_K_M`: `-fa on -ctk q8_0 -ctv q4_0 -c 8192 --kv-window 4096 -n 24 --temp 0` -> `rc=0`, zero CPU fallback.
- `Qwen4-35B-A3B-Q4_K_M`:
  - `-fa on -ctk q8_0 -ctv q4_0 -c 16384 --kv-window 4096 -n 24 --temp 0 -v` -> `rc=0`, `kv_window_setup: WINDOWED KV ENABLED: the newest 4096 of up to 16384 cells stay in VRAM (38.6 MiB of 154.5 MiB), 115.9 MiB spilled`, zero CPU fallback.
  - `-fa on -ctk q8_0 -ctv q5_1 -c 8192 --kv-window 4096 -n 24 --temp 0` -> `rc=0`, zero CPU fallback.
