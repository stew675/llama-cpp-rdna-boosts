# QSA Multistream Prefill Query Stripping (`wip/qsa-multistream-strip-r711`)

## Base & Fold Target
- **Base release**: `v20-96585a55b-r711` (`a96deb26`, tree `a0ae2727969025a4e8f4adddc2b3b0dce5614ce2`)
- **Latest upstream compatibility check**: `v20-96585a55b-r712` (`058dfd49d0cde6fecc77dc266c72ae1c8e503566`, tree `15e297af2471ac981360b1306ee44ad9f9d57480`) touches only 5 disjoint CUDA files (`ggml-cuda-try-fuse.cu`, `mmvq.cu`, `mmvq.cuh`, `topk-moe.cu`, `unary.cu`); this patch passes `git apply --check --whitespace=error` (`RC=0`) on both `base-r711` and `base-r712`.
- **Branch**: `wip/qsa-multistream-strip-r711` (rebased from `fork/wip/qsa-multistream-strip-r635`)
- **Target fold block** (by last-touch ownership in `patches/`):
  - `ggml/src/ggml-cpu/ops.cpp` -> block `0012`
  - `ggml/src/ggml-cuda/indexer-topk.cu` -> block `0012`
  - `src/models/qwen4exp.cpp` -> block `0016`
  - `tests/CMakeLists.txt` -> block `0018`
  - `tests/test-qsa-multistream-strip.cpp` -> new test file (folded with `0018`)

## Summary
Enables QSA prefill query stripping (`qwen4exp_query_strip`) when `n_stream > 1` (e.g. `-np 2` / `-np 3` without `--kv-unified`), while fixing non-contiguous view stride handling in both `ggml/src/ggml-cuda/indexer-topk.cu` and `ggml/src/ggml-cpu/ops.cpp`:
- Derives `q_pos_s`, `q_col_s`, `blk_idx_s`, `blk_tail_s`, `add_s1`, and `add_ss` from real byte strides (`nb[1]/nb[2]/nb[3]`) instead of assuming contiguous `s * n_tps`.
- Keeps causal block trimming (`qwen4exp_score_key_limits`) explicitly disabled for `mctx->get_n_stream() != 1`, so per-strip scoring remains mathematically identical to unstripped scoring.
- Passes per-strip `n_query` to `lightning_indexer_op_supported`.
- Compatible with r702 always-fused `idx_score_wmma_threshold_bytes=0`, non-view `ggml_relu`, and r703 QSA3 (`n_stream == 1` guarded).

## Kill Switch & Scope
- Default **ON**.
- **`LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0`** restores exact `base-r711` behavior (`n_stream > 1 -> n_tokens`).
- Also obeys `LLAMA_QSA_SCORE_STRIP=0`.
- Zero hub headers modified (`include/llama.h`, `common/common.h` untouched).
- Zero top-level `DIAGNOSTIC.md` / `ENVIRONMENT.md` edits.
- Decode/verify band (`n_tps <= strip`) untouched.

## Patch Hygiene
- File: `0001-qsa-multistream-strip-r711.patch`
- Size: `45162` bytes
- SHA-256: `a63aed4a9796cecbda6e1499982b1f6c4474f26d5afb460f36222347e88d03a1`
- Diffstat: `5 files changed, 645 insertions(+), 37 deletions(-)`
- Format: pure LF (`CR=0`), no BOM, pure ASCII (`non_ascii=0`)
- `git diff --check`: `RC=0`
- Forward/reverse `git apply --check --whitespace=error` on exact `base-r711`: `RC=0` / `RC=0`
- Forward `git apply --check --whitespace=error` on exact `base-r712`: `RC=0`

## Offline & 3-Arch Verification
- **Release (`-DNDEBUG`) unit test `test-qsa-multistream-strip`**:
  - Clang++ `-std=c++17 -O2 -DNDEBUG -Wall -Wextra -Werror`: 0 warnings, `PASS RC=0`, `--falsify RC=1`
  - MSVC `/std:c++17 /EHsc /O2 /DNDEBUG /W4 /WX /utf-8`: 0 warnings, `PASS RC=0`, `--falsify RC=1`
  - Ninja-built `test-qsa-multistream-strip.exe`: `PASS RC=0`, `--falsify RC=1`
- **3-arch ROCm `clang++` & host warning audit (BASE vs PR)**:
  - `ggml/src/ggml-cuda/indexer-topk.cu`: `gfx1100` `RC=0` (8 == 8, +0 new), `gfx1151` `RC=0` (8 == 8, +0 new), `gfx1201` `RC=0` (8 == 8, +0 new)
  - `ggml/src/ggml-cpu/ops.cpp`: `RC=0` (6 == 6, +0 new)
  - `src/models/qwen4exp.cpp`: compiled via `unity_10_cxx.cxx` with 0 warnings (`RC=0`)

## Dual-R9700 (`gfx1201`) Real-Silicon Verification on `base-r711`
- Binaries (`pr2`):
  - `llama-server.exe`: `cdb08b43401ce5becf918ab0354d15ab9c3db38990d1fec14d6f1f723cc4bfbb`
  - `test-backend-ops.exe`: `166dd309a04f8185206d9e5fbb87cd51f96cd546815787b671aad39f3aa13022`
  - `ggml-hip.dll`: `58f6613d607238d6368e49fe1263bd2d66d156eebff436fe25e43e637783fcbf`
  - `ggml-cpu.dll`: `23ccfa92ec28e2c3719b6bf57d7def6fe2a83ef0095badc6b8c3b21e9d91898c`
  - `ggml-base.dll`: `38a8e8502e07265d0c5b0fd75bbb789ac960a66471ed68582781b0cdb3a44eef`
- `test-backend-ops.exe -b ROCm0`:
  - `INDEXER_TOPK`: `14/14 tests passed` (`RC=0`)
  - `LIGHTNING_INDEXER`: `374/374 tests passed` (`RC=0`)
- **`131K -np 2 -b 6144 -ub 6144` compute buffer reduction** (`Qwen3.8-Flash-Next GSQ-RCO IQ3_S`, without `--kv-unified`, `MOE_CPU_MISS_POOL=0`, read-only copy of frozen prior):
  - `OFF` (`LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0`) and unpatched `base-r711`:
    - `ROCm0 compute buffer size = 2524.65 MiB`, `ROCm1 = 2908.91 MiB` (total `5433.56 MiB`), `ROCm_Host = 370.28 MiB`
    - Arena `39454.4 MiB`, `60363` slots (`min/med/max=322/512/512`, `identity=38`, `promoted=21`, `loss=0.0419pp`)
    - Emitted `ggml_cuda_low_free_warn: 0.00 MiB free` on both GPUs
  - `ON` (default `LLAMA_QSA_SCORE_STRIP_MULTISTREAM=1`):
    - `ROCm0 compute buffer size = 2383.94 MiB`, `ROCm1 = 2768.12 MiB` (total `5152.06 MiB`, **`-281.50 MiB`**), `ROCm_Host = 370.28 MiB`
    - Arena `39594.3 MiB` (`+139.9 MiB`), `60621` slots (`+258` slots; `min/med/max=239/512/512`, `identity=39`, `promoted=22`, `loss=0.1127pp`)
    - Zero `low_free_warn`, zero `ALLOC_FAILED`, zero errors/asserts
- **Deterministic single-batch dual-stream multi-strip parity (`n_stream=2`, `n_tps=2500 > 2051`)**:
  - Because `LLAMA_QSA_DENSE_SHORTCUT` (`src/models/qwen4exp.cpp`) bypasses `build_qsa_top_k` when `n_kv <= width` (`width = indexer_top_k + r - 1 = 2051`), we validate multistream stripping with a deterministic C++ libllama driver feeding both sequences (`seq 0 = 2500` tokens, `seq 1 = 2500` tokens, total `5000 <= n_ubatch = 6144`) in a single shared `llama_batch` (`n_ctx=131072`, `n_seq_max=2`, `kv_unified=false`, `-fa on`, `-ncmoe 40`, `MOE_CPU_MISS_POOL=0`, chat continuation template) with lockstep greedy decode (`n_gen=96`) and `cb_eval` tensor capture (note: `cb_eval` forces F32 activations during reserve):
    - `base-r711`: `nodes = 6944 / 5050`, `ROCm0 = 2539.78 MiB`, `ROCm1 = 7155.19 MiB`; `LIGHTNING_INDEXER [640,2500,1,2]` x 12, `INDEXER_TOPK [2051,2500,1,2]` x 12 (1 unstripped pass)
    - `pr2` (`LLAMA_QSA_SCORE_STRIP_MULTISTREAM=0`): identical `nodes = 6944 / 5050`, `ROCm0 = 2539.78 MiB`, `ROCm1 = 7155.19 MiB`; `LIGHTNING_INDEXER [640,2500,1,2]` x 12, `INDEXER_TOPK [2051,2500,1,2]` x 12
    - `pr2` (`LLAMA_QSA_SCORE_STRIP_MULTISTREAM=1`): `nodes = 7160 / 5050` (+216), `ROCm0 = 2399.07 MiB` (`-140.71`), `ROCm1 = 7024.93 MiB` (`-130.26`, total `-270.97 MiB`); `LIGHTNING_INDEXER [640,1024,1,2]` x 24 + `[640,452,1,2]` x 12, `INDEXER_TOPK [2051,1024,1,2]` x 24 + `[2051,452,1,2]` x 12 (3 strips per layer: `1024 + 1024 + 452` cross-strip tail)
  - Exact greedy output match across all 3 arms (`base == pr2_off == pr2_on`, both streams non-empty; `tokens_sha256` is the SHA-256 of UTF-8 comma-joined decimal token IDs):
    - `seq 0` (`2500` prompt -> `96` gen tokens, `505` chars, `stop_reason=max_tokens`):
      - `text_sha256`: `3ea32686421e8b798317427f8e43a7b7b2deda37655ff3c27b787d1506e27926`
      - `tokens_sha256`: `b840e3235f7e7031c77d47575b17e5be6c2ba26e3a154fb238e368ebe8719e29`
    - `seq 1` (`2500` prompt -> `96` gen tokens, `523` chars, `stop_reason=max_tokens`):
      - `text_sha256`: `2b631ceebf2ab3687f7d3b2a1e27d2e69fad7b0bbaf4bbaab370738c00273269`
      - `tokens_sha256`: `f12ca8517b2f920a558513dcac6ec4f237856c97e1eae47c463912e54d61bd52`
  - **Note on earlier HTTP runs**: Earlier Stage 1 HTTP runs are not used as multistream stripping proof: sequential stream A returned empty text (`tokens_predicted=1`, `e3b0c442...`) without recorded stop reason or token IDs, and concurrent HTTP runs differed across arms without recorded per-ubatch shapes. The deterministic `2500+2500` shared-batch verification above directly captures runtime graph op shapes, full token sequences, stop reasons, and full UTF-8 text across all three arms.
- Frozen prior SHA-256 unchanged.
