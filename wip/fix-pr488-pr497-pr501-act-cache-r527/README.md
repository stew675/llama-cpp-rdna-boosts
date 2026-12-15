# Precision / Correctness Fix for PR #488, PR #492, PR #497, and PR #501: RDNA4 Quantized Activation Cache Key, View-Chain Root, and Buffer Capacity

> **Context & note to maintainer:** This bug fix addresses numerical/caching defects we left behind in our own earlier PRs (**#488**, **#492**, **#497**, and default-on **#501**). Apologies for rushing feature work earlier and leaving legacy issues to clean up; we are slowing down and stepping back to audit and fix our own prior PRs one small, self-contained slice at a time. Thank you very much for spending your personal time reviewing and maintaining this repository.

## Base & Patch Application

- Base release: `v19-8e821c729-r527` (upstream `origin/main` `4c391996`, canonical `llama.cpp` tree `11718c9d8415fb70fe3b5f7be407e942ecc3f523`)
- Patched `llama.cpp` tree: `33f2f1fc14f41ac3f794dda2d8f67ae603e3452d`
- Verified with `git am --whitespace=error` on a clean `r527` worktree.
- Scope: `ggml/src/ggml-cuda/mmb.cu` only (`+55 / -16`), no default policy changes, no new env knobs.

## Root Causes & Fixes

1. **Missing `(K, T, kind)` in `mmb_fp8_act_entry` cache lookup (`mmb.cu`)**:
   - `mmb_fp8_activation` (#488/#492), `mmb_i8_activation` (#497), and default-on `mmb_q80_i8_activation` (#501) all matched cached entries solely on `(root, src1->data, total_bytes)`.
   - For both `mmb_q80_i8_activation` (`x_bytes = T*K`, `n_pairs = (K>>6)*T`) and `mmb_i8_activation` (`n_scales = (K>>8)*T`), `total_bytes` depends only on `T * K`. Two reshaped views of the same root tensor with identical `T * K` (e.g., `[K=256, T=512]` vs `[K=512, T=256]`) produce identical `total_bytes` and `scale_off`, causing a silent stale cache hit with transposed scale stride `S[kb64 * T + row]` and wrong per-32 / per-256 block boundaries.
   - **Fix**: Add explicit `int K`, `int T`, and `mmb_act_kind kind` (`MMB_ACT_FP8`, `MMB_ACT_I8_FWHT256`, `MMB_ACT_Q8_1_PER32`) to `mmb_fp8_act_entry` and require all three to match on lookup.

2. **Single-level `view_src` unwrap instead of full view chain**:
   - All three helpers used `src1->view_src ? src1->view_src : src1`, failing to canonicalize nested views (`view` of a `view`) to the underlying root tensor.
   - **Fix**: Add `mmb_fp8_act_root(const ggml_tensor * t)` walking `while (r && r->view_src) r = r->view_src;` and use it at all three sites.

3. **LRU buffer-reuse capacity shrinkage**:
   - When evicting the oldest entry to reuse its pool allocation (`if (old.buf && old.n_bytes >= total_bytes) reused = old.buf;`), re-pushing wrote `total_bytes` back into `n_bytes`, permanently shrinking the recorded capacity of that buffer to the smaller tensor size and causing unnecessary evictions on subsequent larger activations.
   - **Fix**: Rename `n_bytes` to `cap_bytes` and preserve `old.cap_bytes` across buffer reuse.

## Verification

- **Build (3 architectures, 0 errors)**:
  - `gfx1201`: compiled `mmb.cu` + linked `ggml-hip.dll` cleanly.
  - `gfx1151` and `gfx1100`: cross-compiled `mmb.cu` cleanly (`rc=0, errs=0`).
  - Note: Runtime testing was performed on `gfx1201` only (Windows 11, 2x Radeon AI PRO R9700, ROCm 10.0); `gfx1151` and `gfx1100` are compile-tested only.
- **Correctness (`test-backend-ops`, `ROCm0` `gfx1201`)**:
  - `MUL_MAT` `type_a=q8_0` (default-on `#501` path): **127/127 PASS**.
  - `MUL_MAT` `type_a=q4_K` with `GGML_CUDA_MMB_I8=1`: **159/159 PASS**.
- **Real-model smoke (`Qwen3.8-27B-Q8_0.gguf`, 1x `gfx1201`, `GGML_CUDA_MMB_LOG=1`)**:
  - `pp512`: `1843.59 t/s`; `MMB_Q80_CENSUS`: `gemms=794 dense=542 glu_pairs=126 act_cvt=508 act_hit=160`.
