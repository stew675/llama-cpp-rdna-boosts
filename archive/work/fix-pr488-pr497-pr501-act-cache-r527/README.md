# Activation-cache key, view-chain root and pool-capacity fix for the RDNA4 quantized dense arms (`r527`)

- **Base**: `v19-8e821c729-r527` (`4c391996`, canonical `llama.cpp` tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`)
- **Patched tree** (submission): `33f2f1fc14f41ac3f794dda2d8f67ae603e3452d`
- **Patch**: `0001-mmb-key-RDNA4-quantized-activation-cache-on-root-dat.patch` (LF-only, 208 lines, SHA-256 `6e51022a9bcb15446e8052ea2114595f49ce9002d83e12dcc5a668dc4638fc1f`)
- **Files**: `ggml/src/ggml-cuda/mmb.cu` (`+55 / -16`)
- **Target block**: `0006`

## Root Causes & Fixes

1. **Missing `(K, T, kind)` in `mmb_fp8_act_entry` cache lookup** (`mmb_fp8_activation` from PR #488/#492,
   `mmb_i8_activation` from PR #497, default-on `mmb_q80_i8_activation` from PR #501):
   - The lookup matched only `(root, src1->data, total_bytes)`.  In `mmb_q80_i8_activation`
     (`x_bytes = T*K`, `n_pairs = (K>>6)*T`) and `mmb_i8_activation` (`n_scales = (K>>8)*T`), `total_bytes`
     depends solely on `T * K`; two reshaped views of the same root tensor with identical `T * K`
     (e.g. `[K=256, T=512]` vs `[K=512, T=256]`) collide on `n_bytes == total_bytes` and reuse quantized data
     with a transposed scale stride and wrong block boundaries.
   - **Fix**: store explicit `int K`, `int T`, and `mmb_act_kind kind` (`MMB_ACT_FP8`, `MMB_ACT_I8_FWHT256`,
     `MMB_ACT_Q8_1_PER32`) in `mmb_fp8_act_entry` and require all three on lookup.
2. **Single-hop `view_src` unwrap instead of full view chain**: the three helpers used
   `src1->view_src ? src1->view_src : src1`; the fix adds `mmb_fp8_act_root()` walking `while (r && r->view_src)`.
   (Delivery note: `ggml_new_tensor_impl` flattens nested views at creation, so this is defence-in-depth, not a
   separately reachable defect on tensors created through it.)
3. **LRU buffer-reuse capacity shrinkage**: evicting an entry for reuse (`old.n_bytes >= total_bytes`) overwrote
   `n_bytes = total_bytes` on re-push, permanently shrinking the tracked capacity of that buffer to the smaller
   tensor size and causing unnecessary evictions on subsequent larger activations.  The fix tracks `cap_bytes`
   separately and preserves `old.cap_bytes` on reuse.

## Submission Verification

- **Base**: `v19-8e821c729-r527` (tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`), patched tree
  `33f2f1fc14f41ac3f794dda2d8f67ae603e3452d`, `git am --whitespace=error` clean.
- **3-arch compile (0 errors)**: `gfx1201` (compiled + linked `ggml-hip.dll`), `gfx1151` and `gfx1100`
  (compile-tested only; runtime hardware on hand is `gfx1201` only).
- **`test-backend-ops`** (`ROCm0`, `gfx1201`): `MUL_MAT type_a=q8_0` (default `#501`) 127/127 PASS;
  `MUL_MAT type_a=q4_K` with `GGML_CUDA_MMB_I8=1` 159/159 PASS.
- **Real-model smoke** (`Qwen3.8-27B-Q8_0.gguf`, 1x `gfx1201`, `GGML_CUDA_MMB_LOG=1`):
  `pp512 = 1843.59 t/s`, `MMB_Q80_CENSUS`: `gemms=794 dense=542 glu_pairs=126 act_cvt=508 act_hit=160`.
