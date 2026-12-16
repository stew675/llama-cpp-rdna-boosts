# wip/prompt-cache-l2-r526

L2 NVMe/disk prompt cache persistence with layout-derived fingerprint schema v4 (`F-09`).

## Summary

- **Base**: `v20-8e821c729-r545` (`da8fc43b9fca0b653f5689a42c7cd98a55f2e7d5`, delivery tree `263860adbb3ed340387c919573c44a448387682d`, fork tip `5c0a68813`)
- **Patch**: `0001-server-prompt-cache-l2-disk-spill-persistence.patch` (`31 files changed, 3,322 insertions(+), 134 deletions(-)`)
- **Patch SHA-256**: `b38e97333d1638c3b891217d2f0ac1aa569d916376fd8f1ac13496d6fdd79cfa`
- **Key Updates on `r545` (Schema v4)**:
  - Rebased cleanly onto `v20-8e821c729-r545`, preserving `r543` (`PR #510` `pool_invalidate_from` in `src/llama-memory-hybrid-idx.cpp/.h`), `r544` (`PR #512` `server-text-reuse` cached-token splice in `tools/server/server-context.cpp`), and `r545` (`issue #547` `-b == -ub` prompt progress fallback).
  - Layout-derived fingerprint covers model/KV/RoPE (including auto-YaRN, Linear, and `--override-kv <arch>.rope.scaling.type=longrope` `n_ctx_seq` on both target and draft contexts), `-ot` overrides, `--wmma-verify`, and all precision-affecting runtime env vars (`LLAMA_FUSED_DSV4_HC_POST`, `GGML_CUDA_MMB*`, `GGML_CUDA_MMB_I8_R4`, `GGML_CUDA_MMB_F16_R4`, `GGML_CUDA_RDNA4_CUBLAS_KQUANT`, `GGML_CUDA_WMMA_MMVQ`, `GGML_CUDA_RMS_NORM_VEC`, etc.).
  - Fixes default-canonicalization collisions between unset and explicit `"0"` on device/topology-dependent knobs and aligns POSIX `VAR=""` canonicalization with `r545` readers.
  - Preserves L2 hits across `-c` changes for non-scaled models while rejecting schema v3 files and corrupted payload/metadata checksums.

## Verification (`v20-8e821c729-r545`, 2x R9700 `gfx1201`, Windows ROCm 7.2)

- **Unit tests (`test-server-component.exe`)**: **66/66 tests, 518/518 assertions PASS** (`0` failures, `0` exceptions, `0` skipped), including `server_prompt_cache_l2` (241 assertions: spill/reload, schema v3->v4 rejection, `fingerprint_v4_precision_and_yarn` 114 assertions, LRU, UTF-8 path, payload/metadata checksum mismatch).
- **Live `llama-server` smoke test (`Qwen3.8-27B-Q4_K_M`, `-sm tensor -ngl 99 -c 2048 -np 1 --cache-ram 1 --cache-disk-path ... --cache-disk 512`)**:
  1. `GGML_CUDA_MMB_I8_R4=1` (with `r544` `LLAMA_SERVER_TEXT_REUSE=1` default): spilled `325.39 MiB` (`341,195,100 B`) `.kvcache` (`fp=fd7c0039c6975720`, `prompt_n=403`); follow-up turn coexisted cleanly (`prompt_n=13`).
  2. Restart with identical config (`GGML_CUDA_MMB_I8_R4=1`): `scanned=1 loaded=1 skipped=0 disk=325.4 MiB`, `prompt_cache_l2 restore hit (418 tokens, 1 ckpts, 325.39 MiB) took 244.94 ms`, `prompt_n=7`, followed by a re-sent turn (`prompt_n=6`) confirming coexistence with `r544` `server-text-reuse`.
  3. Restart with `GGML_CUDA_MMB_I8_R4=0`: `fp=eea888cd283592a9`, `scanned=1 loaded=0 skipped=1 disk=0.0 MiB`, `prompt_n=403` (clean schema v4 miss, existing `341,195,100 B` cache file preserved untouched).
