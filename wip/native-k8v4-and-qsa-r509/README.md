# Native `K8V4` (`-ctk q8_0 -ctv q4_0`) Promotion + `qwen4exp` QSA/QSA3 + `--kv-window` Asymmetric K/V Support (Re-cut onto `v19-8e821c729-r509`)

> **Unblocked & re-cut onto `r509` (`fa-tu-decoupling` S1+S2 closed)**: Now that `r508` (S1: `fattn-rdna-policy.{cu,cuh}`) and `r509` (S2: `common-rdna-{host,dev}.cuh`) have landed and `fa-tu-decoupling` is closed at S2, this PR has been cleanly re-cut onto **`v19-8e821c729-r509`** (`origin/main` `f566ffee`, canonical tree `ecf6d15c078f6ca7d36550b96da00ab40a2e99ce`). All non-KV items were already split out and merged into `r505` (#495) and `r506` (#496).

All 3 patches are `git format-patch` artifacts verified with sequential `git am --whitespace=error` directly on the exact canonical `r509` tree `ecf6d15c078f6ca7d36550b96da00ab40a2e99ce` (`rc=0`, resulting tree `ac9d4b178fbb32a97e258e2d9718929c3d03e99c`).

---

## Adaptation to `r508/r509` (`fa-tu-decoupling` S1+S2) & Exact TU Footprint

- **Policy TU split respected**: `fattn-rdna.cuh` is untouched (remains compile-time kernel shape only). All mixed-KV runtime predicates and selection arms live in `ggml/src/ggml-cuda/fattn-rdna-policy.cu`, with exported declarations in `ggml/src/ggml-cuda/fattn-rdna-policy.cuh`:
  - `ggml_cuda_fattn_tile_kv_mixed_compiled(const ggml_type type_V)` (exported because `fattn.cu` MMA_F16 scratch sizing calls it from its own TU)
  - `ggml_cuda_fattn_tile_kv_mixed_ok(const ggml_tensor * K, const ggml_tensor * V)` (exported, matching `optional/mixed-kv/0101-mixed-kv.patch`)
  - `ggml_cuda_fattn_tile_type_V(const ggml_tensor * K, const ggml_tensor * V, const int cc)` (exported, matching `0101`)
  - Future edits to mixed-KV runtime policy bodies inside `fattn-rdna-policy.cu` remain a **1-object / ~1.3s** incremental rebuild.
- **Exact compile-time TU footprint of adding 1 pair (`q8_0-q4_0`) to default `GGML_CUDA_FA_QUANTS`**:
  - Adds **24** FA instance TUs (`1` tile `fattn-tile-instance-q8_0-q4_0.cu`, `1` vec `fattn-vec-instance-q8_0-q4_0.cu`, `21` MMA-F16 `fattn-mma-f16-instance-q8_0-q4_0-ncols1_*.cu`, `1` band-wide `fattn-mma-f16-band-q8_0-q4_0-wide-ncols1_8-ncols2_8-dkq256-dv256.cu` — `171 -> 195` FA instance TUs, `+14.0%` full-build FA TUs).
  - Starved builds without `q8_0-q4_0` in `GGML_CUDA_FA_QUANTS` (`-DGGML_CUDA_FA_Q8_0_Q4_0=0`) are also compile-verified (`rc=0`).
  - If you prefer to keep `q8_0-q4_0` out of the default `GGML_CUDA_FA_QUANTS` list and keep `0101` optional (while folding the 3 `0101` staging/budgeter bugfixes + `0002` QSA/QSA3 + `0003` `--kv-window` asymmetric support), patches `0002` and `0003` are cleanly isolated and the `ggml/CMakeLists.txt` default-list line in `0001` is a 1-line toggle.

---

## Why `K8V4` (`Q8_0` Key + `Q4_0` Value) Is Theoretically the Most Balanced KV Pairing

Because adding arbitrary `N×N` KV pairings inflates FlashAttention TU compile times, the key design question is **which single asymmetric pair deserves first-class support**. Both theory and empirical KLD measurements converge uniquely on **`K8V4` (`-ctk q8_0 -ctv q4_0`)**:

1. **Fundamental mathematical asymmetry in scaled dot-product attention (`softmax(Q·K^T / √d) · V`)**:
   - **Keys (`K`) sit inside the nonlinear exponential `softmax()`**: quantization noise `ε_K` perturbs pre-softmax logits and gets **exponentially amplified** (`exp(Δlogit)`), distorting attention weights, long-context needle retrieval, RoPE phase alignment, and sparse-attention top-k selection. Keeping Keys at **`Q8_0`** preserves near-FP16 logit fidelity.
   - **Values (`V`) sit purely inside a bounded linear convex combination (`Σ_j p_j · V_j`, `p_j ≥ 0, Σ p_j = 1`)**: quantization noise `ε_V` is **linearly averaged and variance-damped** (never amplified exponentially; output noise variance scales by `Σ p_j^2 ≤ 1`). Quantizing Values to **`Q4_0`** halves Value memory and decode bandwidth with minimal output distortion.
2. **Unique Pareto knee across quality vs. VRAM/bandwidth**:
   - **`Q8_0 / Q8_0`**: near-lossless, but pays full 8-bit VRAM & bandwidth cost on Values where 8-bit precision is largely wasted.
   - **`Q4_0 / Q4_0`**: hits the `K`-softmax quality cliff (`Qwen3.8-Flash-Next` worst `Δp = -47.74%`, 99%-KLD `0.259`; `Qwen4-35B-A3B` 99.9% `Δp` jumps from `22.78%` to `37.59%`).
   - **`K8V4 (Q8_0 / Q4_0)`**: sits directly on the **Pareto knee** — eliminates **`-25.6%` mean KLD**, **`-35.8%` 99%-KLD**, and **`-36.9%` worst `Δp`** vs. `Q4_0/Q4_0` (on `35B-A3B`, 99.9% `Δp = 24.76%` nearly matches `Q8_0/Q8_0`'s `22.78%`), while reclaiming **`-23.5%` to `-25%`** KV VRAM and `--kv-window` spill bytes (`-1,024 MiB` @ 128K on 27B; `-384 MiB` @ 128K / `-1.5 GiB` @ 512K on `Flash-Next`).
   - Other asymmetric pairs are strictly worse trade-offs: `K4V8` combines the worst of both worlds; `F16/Q4_0` doubles Key VRAM vs. `Q8_0` for negligible quality gain; `K8V5_1` gives minor marginal quality gain at significantly smaller VRAM savings.
3. **Minimal compile-time footprint**:
   - Supporting just **this 1 asymmetric pair** (not `N×N`) captures virtually all practical value of asymmetric KV quantization.

---

## Patch Series (`wip/native-k8v4-and-qsa-r509/`)

1. **`0001-kv-promote-native-K8V4-q8_0-q4_0-and-fix-mixed-KV-F1.patch`** (`fattn-rdna-policy.cu`, `fattn-rdna-policy.cuh`, `fattn-tile.cu`, `fattn.cu`, `fattn-tile-instance-q8_0-{q4_0,q5_1}.cu`, `generate_cu_files.py`, `ggml/CMakeLists.txt`, `src/llama-context.cpp`)
   - Re-cut onto `r508/r509` policy TU split; adds `q8_0-q4_0` (1 pair) to default `GGML_CUDA_FA_QUANTS` and promotes `0101` native mixed-KV dispatch (`GGML_CUDA_FA_KV_MIXED=0` kill switch preserved).
   - Fixes 3 native-staging/budgeter bugs in `0101`:
     1. `ggml_cuda_fattn_kv_pair_native_host()` returns `true` for compiled mixed pairs so the MoE cache budgeter does not hold back imaginary F16 staging scratch (#367).
     2. `ggml_cuda_flash_attn_ext_get_alloc_size()` sets `need_f16_K = false; need_f16_V = false` for compiled mixed pairs in both `TILE` and `MMA_F16` paths (0 MiB F16 scratch reserved).
     3. `ggml_cuda_fattn_band_wmma_applies()` guards on `ggml_cuda_fattn_tile_kv_mixed_compiled(V->type)`.
2. **`0002-qwen4exp-support-native-mixed-K8V4-K8V5_1-in-QSA-dec.patch`** (`fattn-qsa.cu`, `fattn-qsa3.cu`, `ggml.c`, `src/models/qwen4exp.cpp`, `src/llama-context.cpp`)
   - Templates QSA decode on `<D, type_K, type_V>` and adds native zero-copy `qsa3_pack_values_q4_0_kernel` / `qsa3_pack_values_q5_1_kernel` in `fattn-qsa3.cu`; lifts the `LLM_ARCH_QWEN4EXP` exclusion while continuing to cleanly refuse unsupported mixed pairs (`rc=1`).
3. **`0003-kv-window-allow-asymmetric-K-V-row-sizes-K8V4-K8V5_1.patch`** (`src/llama-kv-region.cpp`)
   - Tracks uniform `cell_k` and `cell_v` separately in `kv_window_setup()` (and attendance-pool geometry check) so `--kv-window` composes natively with `K8V4` (`9.8 KiB/cell` vs `12.8 KiB/cell` on `Flash-Next`: `-23.5%` spill bytes / `+30.8%` more resident cells per VRAM window).

---

## Verification on `v19-8e821c729-r509` (`2× AMD Radeon AI PRO R9700`, `gfx1201`, Windows 11)

### 1. Mechanical Patch, 3-Arch Compile & Full Link Verification (`r509`)
- `git am --whitespace=error` on exact canonical `r509` tree `ecf6d15c078f6ca7d36550b96da00ab40a2e99ce` -> `rc=0`, tree **`ac9d4b178fbb32a97e258e2d9718929c3d03e99c`**.
- **3-arch compile (`gfx1100`, `gfx1151`, `gfx1201`)** of `fattn-rdna-policy.cu`, `fattn-tile.cu`, `fattn-qsa.cu`, `fattn-qsa3.cu` (`-DGGML_CUDA_FA_Q8_0_Q4_0=1`), plus `fattn.cu` (`gfx1201`, `rc=0`) and starved build check (`-DGGML_CUDA_FA_Q8_0_Q4_0=0` on `fattn-rdna-policy.cu` & `fattn-tile.cu`): **all `rc=0`, 0 new warnings**.
- **Full Windows DLL link** (`ggml-base.dll`, `llama.dll`, `ggml-hip.dll` including `fattn-rdna-policy.cu.obj` and all 24 `*q8_0-q4_0*.cu.obj` TUs): **all `rc=0`, zero undefined symbols**.

### 2. End-to-End Real GPU Verification on `r509` (`-ctk q8_0 -ctv q4_0 -fa on`)
- **`Qwen3.8-27B-Q4_K_M` (1× R9700, `-c 4096`)**: `rc=0`, coherent output, `ROCm0 KV buffer size = 104.00 MiB` (exact `-23.5%` vs `136 MiB` Q8/Q8, 0 MiB F16 staging, zero fallback warning), `33.8 t/s`.
- **`Qwen4-35B-A3B-Heretic-Q4_K_M` (2× R9700, `-sm layer`, `-c 32768 --kv-window 16384`)**:
  - Short prompt: `rc=0`, `kv_window_setup` `8.1 KiB/cell` (`130.00 MiB`/GPU), `100.4 t/s`.
  - Long prompt (`>3,000` tokens, exercising sparse QSA3 prefill + QSA decode `>2048` cells): `rc=0`, coherent output, `pp = 1,768.9 t/s`, `tg = 101.4 t/s`.
- **`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (2× R9700, `-sm layer`, `-c 32768 --kv-window 16384`)**: `rc=0`, `kv_window_setup` `9.8 KiB/cell` (`156.00 MiB`/GPU), `60.3 t/s`.
- **Unsupported pair refusal (`-ctk f16 -ctv q4_0`)**: cleanly refused (`rc=1`).

### 3. Prior KLD & Long-Context Measurements (Unchanged Arithmetic)
- **`Qwen4-35B-A3B` (`c=2048, chunks=6` vs. `F16/F16`)**:
  | KV Cache | Same top-p | 99.9% Δp | Projected VRAM @ `c=131072` |
  | --- | ---: | ---: | ---: |
  | `Q8_0 / Q8_0` | `92.717 ± 0.575%` | `22.779%` | `24,824 MiB` |
  | **`K8V4 (Q8_0 / Q4_0)`** | **`91.642 ± 0.612%`** | **`24.757%`** | **`24,504 MiB` (`-320 MiB`)** |
  | `Q4_0 / Q4_0` | `90.616 ± 0.645%` | `37.586%` | `24,264 MiB` (`-560 MiB`) |
- **`Qwen3.8-Flash-Next IQ3_S` (`c=3072, chunks=2`, dense FA `<=2048` + sparse QSA/QSA3 `>2048`, vs. `Q8_0/Q8_0`)**:
  | KV Cache | Mean KLD | 99.0% KLD | Worst Δp (min) | Same top-p | Projected VRAM @ `c=131072` |
  | --- | ---: | ---: | ---: | ---: | ---: |
  | **`K8V4 (Q8_0 / Q4_0)`** | **`0.022402 ± 0.000827`** | **`0.166`** | **`-30.10%`** | **`93.094 ± 0.458%`** | **`57,388 MiB` (`-384 MiB`)** |
  | `Q4_0 / Q4_0` | `0.030105 ± 0.000941` | `0.259` | `-47.74%` | `92.085 ± 0.487%` | `57,036 MiB` (`-736 MiB`) |
- `Qwen3.8-27B` @ `c=131072`: `22,778 -> 21,754 MiB` (**`-1,024 MiB`**, exact theoretical half = 0 MiB F16 scratch); `pp2048 = 2,258.9 -> 2,272.5 t/s (+0.6%)`, `tg64 = 34.15 vs 34.15 t/s`.
- `Qwen3.8-Flash-Next IQ3_S` (`2× R9700`, `-sm layer`, `c=524288` / 512K, `--kv-window 131072`, `K8V4`): all 49 layers 100% GPU resident (`-ngl 99`), `pp15461 = 3,271.3 t/s`, `tg48 = 57.30 t/s`.
