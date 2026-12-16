# wip/fix-qwen4exp-qsa-mixed-offload-r542

Fixes mixed-device (`GPU <-> CPU` partial offload) QSA derived-visibility NULL dereference and `fused_kv_rows` contract bugs in `src/models/qwen4exp.cpp` (`F-04`).

## Summary

- **Base**: `v20-8e821c729-r545` (`da8fc43b9fca0b653f5689a42c7cd98a55f2e7d5`, delivery tree `263860adbb3ed340387c919573c44a448387682d`, fork tip `5c0a68813`)
- **Target fold block**: `patches/0012-rdna-boosts-block-0012-the-model-loader-graph-contex.patch` (`block 0012`, `src/models/qwen4exp.cpp`)
- **Patch**: `0001-qwen4exp-mixed-device-qsa-derived-vis.patch` (`1 file changed, 148 insertions(+), 48 deletions(-)`)
- **Patch SHA-256**: `d1b4110e8637cb8de97146e2bbd545296ce654e3c905223e4f6c32ed7f65ef6b`
- **Root Causes Fixed**:
  1. Mixed-device partial offload (`-ngl < n_layer` or `-ot ...=CPU`) left `qsa_kq_mask` unallocated when `GGML_QSA_DERIVED_VIS=1` was probed on a GPU layer while CPU layers required a concrete visibility mask, causing NULL dereferences / aborts.
  2. Opt-in `fused_kv_rows` (`LLAMA_KV_ROWS_DISABLE=0`) mismatched mask/row extents under multi-sequence unified KV (`n_slices != n_stream`), multi-GPU `n_kv > 4096`, and dense FA fallback (`LLAMA_QSA_SPARSE_FA=0`).
  3. Unified per-layer visibility mask resolution across `build_attn_qsa`, `build_qsa_top_k`, and `graph_mtp` while keeping pure-GPU `derived_vis=1` fast path zero-allocation and preserving `r543` (`PR #510`) verify-band fused QSA indexer score / derived cache (`n_tps <= QSA_DECODE_BAND`).

## Verification (`v20-8e821c729-r545`, 2x R9700 `gfx1201`, Windows ROCm 7.2, `Qwen4-35B-A3B-Q4_K_M`)

- Pure-GPU (`-sm layer -ngl 99 -c 8192`, `LLAMA_QSA_DENSE_SHORTCUT=0 LLAMA_QSA_DENSE_DECODE_UNTIL=0`): `ref_gpu` vs `LLAMA_KV_ROWS_DISABLE=0` (`GGML_QSA_DERIVED_VIS=1` and `=0`) -> **bit-exact parity (`RC=0`, `297 B`)**.
- `r543` verify-band MTP (`llama-server -md mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-draft-n-max 4 -sm layer -ngl 99 -ngld 99 -c 8192`, `LLAMA_QSA_DENSE_SHORTCUT=0 LLAMA_QSA_DENSE_DECODE_UNTIL=0 GGML_QSA_DERIVED_VIS=1`): `LLAMA_KV_ROWS_DISABLE=0` vs `=1` (`drafted=53, accepted=17`) -> **HTTP 200, bit-exact parity, zero aborts**.
- Mixed GPU->CPU (`-dev ROCm0 -ngl 24`, `GGML_QSA_DERIVED_VIS=1`): `LLAMA_KV_ROWS_DISABLE=1` vs `=0` -> **bit-exact parity (`RC=0`, `205 B`)**, plus forced sparse QSA (`GGML_CUDA_QSA_INDEXER_SCORE=0 LLAMA_QSA_DENSE_SHORTCUT=0`) -> **`RC=0`**.
- Mixed CPU->GPU (`-dev ROCm0 -ngl 99 -ot 'blk\.([0-9]|1[0-9]|2[0-3])\..*=CPU'`, `LLAMA_KV_ROWS_DISABLE=0`) -> **bit-exact parity with GPU->CPU (`RC=0`, `205 B`)**.
- `>4096` KV cells (`-c 16384`, 5291-token prompt, `LLAMA_KV_ROWS_DISABLE=0`): both sparse QSA (`GGML_QSA_DERIVED_VIS=1`) and dense fallback (`LLAMA_QSA_SPARSE_FA=0`) -> **`RC=0`**.
- Multi-sequence unified KV (`llama-server -np 2 --kv-unified -c 8192`, `LLAMA_KV_ROWS_DISABLE=0`): 2 concurrent `/completion` requests -> **both HTTP 200 (`24` tokens each), zero aborts**.
