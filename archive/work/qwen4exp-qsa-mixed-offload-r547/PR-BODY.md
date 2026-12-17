# Fix NULL dereference in `qwen4exp` QSA under partial GPU offload / mixed-device layers

- **Base**: `v20-8e821c729-r542` (canonical tree `a345d810baeaff9003d4f1e342f950b18703a34b`, PR repo `b189ebb2`)
- **Target fold block**: `0012` (`src/models/qwen4exp.cpp`)
- **Patch**: `0001-qwen4exp-mixed-device-qsa-derived-vis.patch` (1 file: `src/models/qwen4exp.cpp`, +67/-27)

## Symptom & Reproducer

On `qwen4exp` (`Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S`, 48 layers, 12 QSA layers with `dsv4_compress_ratios[il] == 4`), any partial GPU offload (`0 < ngl < n_layer`) crashes during `llama_context::graph_reserve` with `0xC0000005` (`SIGSEGV`) dereferencing `inp->q_vis` (`inp->q_vis->nb[0]` at `NULL + 0x30` / `nb[1]` at `NULL + 0x38`) in `llama_model_qwen4exp::graph::build_qsa_top_k()`:

```sh
# Both crash with 0xC0000005 on unpatched v20-8e821c729-r542:
llama-completion -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    -sm tensor -ngl 24 -c 4096 --fit off --temp 0 -p "Hi" -n 1

llama-completion -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    -sm layer -ngl 24 -ncmoe 48 -c 4096 --fit off --temp 0 -p "Hi" -n 1

# Also hit during --fit / llama-fit-params binary search on ngl_mid:
llama-fit-params -m Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf \
    -sm tensor -c 1048576 -ctk q8_0 -ctv q8_0
```

## Root Cause

`llama_model_qwen4exp::graph::qsa_inps` caches one `llm_graph_input_qsa` per compress ratio `r`, assuming all inputs computed before `qsa_inps.find(r)` are layer-independent. That assumption breaks whenever layers sharing a compress ratio sit on heterogeneous devices where `qsa_derived_vis_supported(model, hparams, il, ...)` differs across layers (for example, partial GPU offload places early layers on CPU where `qsa_derived_vis_supported == false` and later layers on ROCm/CUDA/Meta where it is `true`):

1. **CPU-first -> GPU-second (immediate NULL deref)**: The first CPU QSA layer creates `qsa_inps[r]` with `derived_vis = false`, leaving `cell_vis = q_vis = q_vis_col = nullptr` and `score_key_limits = {}`. When a later GPU QSA layer computes `derived_vis = true` and reuses `qsa_inps[r]`, `run_top_k()` immediately dereferences `inp->q_vis` (`nb[0]` at `NULL + 0x30` / `nb[1]` at `NULL + 0x38`).
2. **GPU-first -> CPU-second (OOB score trim / unsupported FA op)**:
   - `build_qsa_top_k()` unconditionally used `inp->score_key_limits` (which requires the derived-visibility cell-clamped top-k path) even on a later `!derived_vis` layer.
   - `build_attn_qsa()` unconditionally pulled `cell_vis`/`q_vis`/`q_vis_col` from `qsa_inps[r]` without checking `qsa_derived_vis_supported()` for the current layer `il`, handing the CUDA-only derived-visibility FA form (`kq_mask = nullptr, cell_vis != nullptr`) to a CPU / non-derived-vis layer.
3. **Opt-in `fused_kv_rows` mismatch**: If `self_attn_mask.rows != nullptr` (`n_kv_rows != n_kv`), a CPU layer passes `self_attn_mask.raw` (`blk_bias = false`) while a GPU layer passes `kq_mask = nullptr` (`blk_bias = true`), disagreeing on `set_input_qsa()`'s mutually exclusive `bias` vs `blk_idx`/`blk_tail` contract.

Note: Keeping a single `llm_graph_input_qsa` per ratio `r` (upgraded in place rather than creating a second input object) is intentional, because `llama_memory_hybrid_idx::set_input_qsa()` advances the derived indexer pool watermark (`pool_wm`) whenever `rng != nullptr`; duplicating `llm_graph_input_qsa` for the same ratio would double-advance `pool_wm`.

## Fix

In `src/models/qwen4exp.cpp`:

1. Make `llm_graph_input_qsa::derived_vis` and `vis_supported` mutable so the shared per-ratio input can be upgraded in place.
2. In `build_qsa_top_k()`:
   - On cache hit in `qsa_inps[r]`, reconcile `blk_bias`/`derived_bias`/`derived_vis` if `inp->blk_bias` disagrees with the current layer (opt-in `fused_kv_rows` guard) and assert `inp->blk_bias == blk_bias && inp->derived_bias == derived_bias`.
   - When `derived_vis && !inp->derived_vis`, upgrade `inp` in place: set `vis_supported = derived_vis = true`, allocate and mark `cell_vis`, `q_vis`, and (when `n_col > 1`) `q_vis_col` as graph inputs, and recompute `inp->score_key_limits`.
   - Emit the one-time `qsa derived visibility` census log after reconciliation.
   - Gate `score_blocks` trimming on `(derived_vis && !inp->score_key_limits.empty())` so `!derived_vis` layers always score all `n_blocks`.
3. In `build_attn_qsa()`: gate reading `cell_vis`/`q_vis`/`q_vis_col` from `qsa_inps[r]` on `qsa_sparse && qsa_derived_vis_supported(model, hparams, il, cparams.type_k, cparams.type_v)`.

## Verification (Windows 11, 2x AMD Radeon AI PRO R9700 `gfx1201`, ROCm 10.0.3688.0)

Model: `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S` (48 layers, QSA ratio 4, `-c 4096`).

| Case | Unpatched `r542` | Patched | Notes |
| --- | --- | --- | --- |
| `-sm tensor -ngl 24 --fit off -p Hi -n 8` | `0xC0000005` | `RC=0` | `graphs reused=7`, coherent output |
| `-sm tensor -ngl 24` long prompt (~260 tok, `>= 128`) + `LLAMA_QSA_DENSE_DECODE_UNTIL=0 -lv 4` | `0xC0000005` | `RC=0` | `columns 1` logged, `score_key_limits` + sparse decode + graph reuse |
| `-sm layer -ngl 24 -ncmoe 48` long prompt + `LLAMA_QSA_DENSE_DECODE_UNTIL=0` | `0xC0000005` | `RC=0` | `graphs reused=15`, coherent output |
| `-dev ROCm0 -ngl 24 -ncmoe 48` long prompt + `LLAMA_QSA_DENSE_DECODE_UNTIL=0` | N/A | `RC=0` | Single-GPU partial offload, `graphs reused=15` |
| Boundary `-sm layer -ngl 2 / 45 -ncmoe 48`, `-sm tensor -ngl 45` (`LLAMA_QSA_DENSE_DECODE_UNTIL=0`) | N/A | `RC=0` | Layer 47 only GPU / Layer 3 only CPU |
| `LLAMA_QSA_PREFILL_POOL=1` (`-sm tensor -ngl 24` and `-sm layer -ngl 24 -ncmoe 48`) | `0xC0000005` | `RC=0` | Single `rng` / `pool_wm` advance verified |
| `llama-fit-params -sm tensor -c 1048576 -ctk q8_0 -ctv q8_0` | `0xC0000005` | `RC=0` | Outputs `-c 1048576 -ngl 33 -ts 29499,29662` |
| Multi-seq `llama-server -sm layer -ngl 24 -ncmoe 48 -np 2 --kv-unified -lv 4` (`LLAMA_QSA_DENSE_DECODE_UNTIL=0`) | N/A | `RC=0` | `columns 2` logged (`q_vis_col` in-place upgrade), 2 concurrent HTTP 200 completions |
| Pure CPU `-dev none -ngl 0 -lv 4` | `RC=0` | `RC=0` | 0 derived-vis logs, coherent output |
| Full offload parity `-ngl 99 -ncmoe 48` (`-sm tensor` & `-sm layer`, long prompt + `LLAMA_QSA_DENSE_DECODE_UNTIL=0`, `-n 32`) | baseline | bit-exact match | Identical greedy output (`31` graphs reused) |

## Untested Scope / Known Separate Issues

- **Not tested on**: Linux ROCm, NVIDIA CUDA, RDNA3 (`gfx1100`/`gfx1151`), heterogeneous GPU+GPU setups (e.g. ROCm + Vulkan) with GPU layers ordered before non-derived-vis layers (covered by static code audit only), or opt-in `LLAMA_KV_ROWS_DISABLE=0` (`fused_kv_rows`) combined with partial offload.
- **Unrelated issue observed during testing**: `-sm tensor -ncmoe 48` combined with partial offload (`-ngl < n_layer`) hits a separate pre-existing assertion in `ggml/src/ggml-backend-meta.cpp:4614` (`GGML_ASSERT(i_start == cgraph->n_nodes)` when the last node of a Meta subgraph is a host-buffer view, block `0000`). That is unrelated to QSA and intentionally excluded from this patch.

