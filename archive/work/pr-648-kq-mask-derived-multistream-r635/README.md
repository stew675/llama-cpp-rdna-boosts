# Enable V3 Derived KQ Mask for Multi-Stream KV Caches (`n_stream > 1`)

Base: `v20-9c6a37dab-r635` (`870e8def`, upstream `9c6a37dab` + LF `rdna-boosts-all.patch` SHA-256 `599bcc3054b32b1973367df6373aa08a6f969b47f292e92117b8cc9231e6cbd0` -> tree `4fb9fb23bb5d1a52baf1f95f815add802a99836e`).
Minimal prerequisites: **zero** (standalone 2-patch series; forward and reverse `git apply --whitespace=error` return `RC=0` on pure `base-r635`).
Target fold blocks: **`0000`** (`ggml/src/ggml.c`), **`0004`** (`fattn-common.cuh`, `fattn-mma-f16.cuh`, `fattn-tile.cuh`, `fattn-tile-gqa6-fold.cuh`, `fattn-prefill-rdna4.cu`), and **`0012`/`0014`** (`llama-kv-cache.h`, `llama-kv-mask.cpp`, `llama-graph.cpp`, `llama-context.cpp`, `llama-context-mask.cpp`), plus standalone host unit test `tests/test-kq-derived-multistream.cpp` (maintainer may fold by line ownership).
Hub-header note: `include/llama.h`, `common/common.h`, `ggml/include/*.h`, and `ggml-cuda/common-context.cuh` are untouched. `ggml/src/ggml-cuda/fattn-common.cuh` and `ggml/src/ggml-cuda/fattn-mma-f16.cuh` (listed in `check-hub-header-churn.py`) contain **real functional code changes** (`cosmetic=False`), with zero cosmetic churn.

## Patches (2 files, pure LF, no BOM, 100% ASCII)

| File | Bytes | SHA-256 | Role |
| --- | ---: | --- | --- |
| `patches/0001-llama-ggml-cuda-enable-V3-derived-KQ-mask-for-multi-.patch` | `42,111` | `4cd8342bae72dfc8d531f813a29c3a8116ec0148c37f25cd1c037b1e576fcca1` | Enable V3 derived KQ mask for `n_stream > 1` KV caches (`11` files, `+317 / -77`) |
| `patches/0002-tests-add-standalone-host-unit-test-for-multi-stream.patch` | `23,843` | `46fd054c4f3e440b87118920e5e8e0d6755d51baceaa66b38bc4d760df9b3c43` | Standalone host unit test with `--falsify` negative check (`1` file, `+629`) |

Source commits on `w3/opt-np2-derived-mask-r635`: `15ef6ab8f` and `26bd4cc2c`.

## Touched Files & Resulting `r635` Blob Hashes (12 files)

| Path | Fold block | Delta (`+/-`) | Resulting blob on `r635` |
| --- | --- | --- | --- |
| `ggml/src/ggml.c` | `0000` | `+7 / -0` | `7690aaaa405792ba51d24018090db88ee37ef929` |
| `ggml/src/ggml-cuda/fattn-common.cuh` | `0004` | `+37 / -12` | `1fd63b22844e5922e4cb05649b9fa20dac1a566b` |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | `0004` | `+24 / -11` | `07f1992ea19d883fca723b38e318ef0145a3cb5e` |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | `0004` | `+10 / -4` | `c0148699104b0ebfe760bbed567adde1cfd09a2a` |
| `ggml/src/ggml-cuda/fattn-tile-gqa6-fold.cuh` | `0004` | `+10 / -4` | `70db9ca589241ab2b2af17be64cc357097ebde6a` |
| `ggml/src/ggml-cuda/fattn-prefill-rdna4.cu` | `0004` | `+7 / -2` | `bebe6a6aa0b07a10536cf7334744a0b4d7d89250` |
| `src/llama-kv-cache.h` | `0012`/`0014` | `+4 / -1` | `f9a12d8d9e6077f2e05cefd262240c79d8eff618` |
| `src/llama-kv-mask.cpp` | `0012`/`0014` | `+187 / -24` | `a489c02720e52bbc467727bacac7621811f3f86b` |
| `src/llama-graph.cpp` | `0012`/`0014` | `+7 / -2` | `b7dd3f3d3b06a628bd082e51e1eb0d1d1840e05f` |
| `src/llama-context.cpp` | `0012`/`0014` | `+20 / -16` | `e1211e82cd6f2eca4c227bc49cd8c39ce13efe4e` |
| `src/llama-context-mask.cpp` | `0012`/`0014` | `+4 / -1` | `6b7bfe179f24e952132a532f628d00e91f32fdbf` |
| `tests/test-kq-derived-multistream.cpp` | new test | `+629 / -0` | `615dd9e1aca79430f5a12bfa51f0663485ba12bd` |

## Problem

On non-unified multi-stream KV caches (`-np > 1` without `--kv-unified`), `resolve_fused_ops()` previously disabled V3 derived KQ masks outright (`n_stream == 1` gate). The scheduler therefore allocated the dense F16 KQ mask in the compute buffer (e.g., `+281.03 MiB` on `Qwen3.8-27B-Q4_K_M` at `131K -np 2`, vs. `--kv-unified`).

## Architecture & Mechanism

- **`sinfo` stream-width alignment (`get_n_stream()`)**: `llama_kv_cache_context::get_n_stream()` returns `s1 - s0 + 1` for the active `sinfo`. `kq_mask_derivable()` enforces `sinfo->s1 - sinfo->s0 + 1 == n_seqs_unq`, `seq_to_stream[seq_id_unq[s]] == s0 + s`, `n_tokens % n_seqs_unq == 0`, `n_tps > 8`, and grouped single-seq token layout, matching `get_k()` view slices and `build_attn_mha()` Q-stream layout. `build_attn_inp_kq_mask()` and `llm_graph_input_kq_derived::can_reuse()` validate `n_stream == mctx->get_n_stream()` and `cell_pos->ne[1] == tok_lo->ne[1] == tok_hi->ne[1] == n_stream`.
- **`resolve_fused_ops()` multi-stream probe**: Probes multi-stream caches with `probe.n_seqs = n_seqs` and `n_tokens_probe = 64 * n_seqs` (`ubatch_reserve(64, n_seqs)`), leaving DeepSeek4/4.1 multi-stream disabled as before.
- **`kq_mask_packed_reachable()` & `decode()` non-contiguous hole latch**: When multi-stream derived is enabled, `kq_mask_packed_reachable()` returns `false` on standard non-M-RoPE, non-ALiBi text contexts so the prefill reserve uses derived masks. Multi-seq batches `> 32` tokens with non-contiguous stream holes (or duplicates) are rejected by `kq_mask_derivable_seqs()` and latch `kq_mask_multiseq_seen = true` in `decode()`, triggering a safe re-reserve with packed masks.
- **Per-stream derived descriptors and CUDA/HIP kernels**: `ggml_flash_attn_ext_add_kq_derived()` admits `ne[1] > 1` with matching stream-dim assertions. `fattn-common.cuh` passes `cell_pos->ne[1]` in `ne33` when `mask == nullptr` (preserving `mask->ne[3]` when packed). `kq_derived_t::for_sequence()` selects row `s` for `cell_pos`, `tok_lo`, and `tok_hi`, feeding per-stream `flash_attn_kq_derived_blocks` and per-stream `kq_blocks_tile` in `fattn-mma-f16.cuh`, `fattn-tile.cuh`, and `fattn-tile-gqa6-fold.cuh`.
- **Chunked FA & `fattn-prefill-rdna4.cu` guards**: Guards chunked FA and the RDNA4 prefill fast path so multi-stream derived inputs are routed safely.
- **`LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY` parity alignment**: `set_input_kq_derived()` now applies the same `swa_type != NONE` causal adjustment used by packed `set_input_attn_mask()`.

## Kill Switch & Gate Compatibility

- **`LLAMA_KQ_MASK_DERIVED_MULTISTREAM=0`** (default ON = `1`): restores the pre-patch `n_stream == 1` gate across `kq_mask_derivable_seqs()`, `kq_mask_derivable()`, `resolve_fused_ops()`, `kq_mask_packed_reachable()`, `build_attn_inp_kq_mask()`, and `decode()`.
  - Note (`F-3`): the `LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY` causal fix in `set_input_kq_derived()` applies unconditionally, aligning single-stream LFM3 non-causal SWA layers with the packed reference even when the env var is `0`.
- Zero `scripts/gate-*.sh` env/log substring collisions.

## CPU-Only Verification Gates

- **Apply hygiene**: Detached `base-r635` (`4f378c929`) forward & reverse `git apply --whitespace=error` returned `RC=0`, empty `git status --short`, tree parity verified.
- **ROCm `clang++` 3-arch HIP compile parity**: **`15/15` `RC=0`**, `0` errors, `0` warnings on added/modified lines across `gfx1100`, `gfx1151`, and `gfx1201` for `fattn-prefill-rdna4.cu`, `fattn-mma-f16-instance-f16-f16-ncols1_1-ncols2_16.cu`, `fattn-tile-instance-f16-f16.cu`, `fattn-tile-gqa6-fold-dkq256-dv256-q8_0.cu`, and `fattn.cu`.
- **MSVC 2022 (`14.42.34433`) compile parity**: **`5/5` `RC=0`**, `+0` new warnings on changed lines (`llama-graph.cpp`, `llama-kv-mask.cpp`, `llama-context.cpp`, `llama-context-mask.cpp`, `ggml.c`).
- **Standalone host unit test (`tests/test-kq-derived-multistream.cpp`)**: Both ROCm `clang++` (`-Wall -Wextra -Werror`) and MSVC 2022 (`/W4 /WX`) built `RC=0`, passed `RC=0` (`PASS: test-kq-derived-multistream`), and failed `--falsify` as expected (`RC=1`, `FAIL [causal_dense]: s=1 ii=0 j=0 got=0 exp=1`).
- **Independent L3 Cross-Family Review R1**: **`PASS`** (`P0=0`, `P1=0`, `P2=2`, `P3=6`; advisory notes below).

## Real-Silicon Verification (Windows 11 / Radeon AI PRO R9700, `gfx1201`, `bin_r635_opt_np2`)

*(Note: Linux ROCm 10.2 gates were not run on this Windows host.)*

- **GPU Backend Unit Test (`ROCm0`)**:
  - `test-backend-ops.exe test -b ROCm0 -o FLASH_ATTN_EXT`: **`8042/8042` PASS** (`RC=0`, `507.26s`).
- **`Qwen3.8-27B-Q4_K_M` (`1x R9700`, standard `FLASH_ATTN_EXT`, `-ctk q8_0 -ctv q8_0 -fa on -b 2048 -ub 2048 --seed 42`)**:

| Group / Arm | Config | Derived Mask | `CompBuf ROCm0` (MiB) | `Delta` vs OFF | `PP` mean (t/s) | `TG` mean (t/s) | `sched_graph_realloc` (same / changed) | `errs` / `ALLOC_FAILED` |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **G-A `Q1_131k_np2_on`** | `131K -np 2` (`!kv_unified`) | ENABLED | **431.84** | **`-281.03` (`-39.4%`)** | **1657.04** | 33.33 | 3 (`3 / 0`) | 0 / 0 |
| **G-A `Q2_131k_np2_off`** | `131K -np 2` (`MULTISTREAM=0`) | DISABLED | 712.87 | baseline | 1649.93 | 33.46 | 5 (`3 / 2`) | 0 / 0 |
| **G-A `Q3_131k_np2_unified`** | `131K -np 2` (`--kv-unified`) | ENABLED | **431.84** | **`-281.03` (`-39.4%`)** | 1648.69 | 33.35 | 3 (`3 / 0`) | 0 / 0 |
| **G-B `Q4_131k_np2_conc_on`** | `131K -np 2` conc + 7-tok | ENABLED | **431.84** | **`-281.03` (`-39.4%`)** | - | - | 5 (`5 / 0`) | 0 / 0 |
| **G-B `Q5_131k_np2_conc_off`** | `131K -np 2` conc + 7-tok (`OFF`) | DISABLED | 712.87 | baseline | - | - | 10 (`6 / 4`) | 0 / 0 |
| **G-C `Q6_32k_np3_on`** | `32K -np 3` (`2048 % 3 != 0`) | ENABLED | **431.64** | **`-47.16` (`-9.8%`)** | - | - | 7 (`6 / 1`) | 0 / 0 |
| **G-C `Q7_32k_np3_off`** | `32K -np 3` (`MULTISTREAM=0`) | DISABLED | 478.80 | baseline | - | - | 10 (`6 / 4`) | 0 / 0 |

- **Highlights**:
  - `131K -np 2` (`!kv_unified`, default ON) recovers **`-281.03 MiB`** (`712.87 -> 431.84 MiB`, `-39.4%`), matching `--kv-unified` (`431.84 MiB`) **byte-for-byte**.
  - `changed size` graph reallocs dropped **`2 -> 0`** (Group A), **`4 -> 0`** (Group B incl. short 7-token `F-1` stress), and **`4 -> 1`** (Group C `32K -np 3`).
  - `PP` `+0.4%` (`1657.04 vs 1649.93 t/s`), `TG` parity (`33.33 vs 33.46 t/s`).
  - **`32K -np 3` (`2048 % 3 != 0`)**: **`-47.16 MiB`** (`478.80 -> 431.64 MiB`, `-9.8%`).
- **Exact SHA-256 Parity**: **`14/14` PASS** (`G-A: 3/3`, `G-B: 5/5` incl. true 2-slot concurrent + 7-token short prompt, `G-C: 5/5` incl. true 3-slot concurrent, `G-D: 1/1` `M7_seq` on `Qwen3.8-Flash-Next` MTP `-np 3` confirming `verify/1` `conc_b` `18 vs 28` token difference was concurrent batch-timing noise), **`0` errors**, **`0` `ALLOC_FAILED`**.
- **Scope Note (`Qwen3.8-Flash-Next` `verify/1`)**: On `Qwen3.8-Flash-Next` (`2x R9700`), `resolve_fused_ops` disables derived KQ mask on the **main target model** across all arms (including `-np 1` and `--kv-unified`), so `M1` vs `M2` showed `0.00 MiB` CompBuf change on that model; `--kv-unified` remains the immediate 0-LOC workaround there (`-281.78 MiB` CompBuf).

## Known Advisory Notes (from Independent L3 Review R1, non-blocking)

- **`F-1` (P2)**: Small non-derivable ubatches (`n_tps <= 8`) on multi-stream `-np > 1` non-unified fall back to packed masks relying on gallocr layout slack (tg reserve covers `n_tokens == n_seqs`). Safe (re-plan / grow-only, no wrong result); measured **`0` `changed size` reallocs** on `-np 2` including the 7-token short-prompt stress (`Q4`), though tight `--fit` OOM headroom could still trigger `ALLOC_FAILED`.
- **`F-2` (P2)**: Pre-existing `llm_attn_mask::block_uniform` SWA gap on DSpark/DFlash draft contexts (derived path uses per-token positions instead of `seq_first[seq_id]`). Newly reachable on `-np > 1 && !kv_unified` draft contexts; affects draft proposal quality only (target verifies every token).
- **`F-4` (P3)**: CPU reference `ggml/src/ggml-cpu/ops.cpp` (`kq_derived_mask_value`) stays 1D; unreachable through llama because derived KQ mask is gated to CUDA/HIP backends.
- **`F-6` (P3)**: `tests/test-kq-derived-multistream.cpp` is a standalone host simulator and is not yet registered in `tests/CMakeLists.txt`.
