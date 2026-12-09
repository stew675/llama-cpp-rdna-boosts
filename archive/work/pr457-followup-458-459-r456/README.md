<!-- Archived: the campaign was PROMOTED at r462 (PR #458), so the wip/ copy is gone.  Taken: all three patches.
     0001 + 0002's op-test and kernel hunks became amendments to blocks 0004 / 0007 (the FLASH_ATTN_QSA cases) and
     0010 (indexer-score.cu's fp-contract scopes + the YaRN mscale term, the CPU reference and the INDEXER_FILL
     cases) -- TODO #458 and #459 are closed.  0003 became the amendment to block 0016 that fixes issue #459 (the
     -DGGML_HIP_RCCL=OFF build).  The patch files below are the submission cut against r456 and are kept as the
     record, not as an applicable artifact.  The delivery's own numbers (op matrices, the prefill-pool KLD, both
     build configurations) and the block placement are in WORKLOG.md 261209.001. -->
# Follow-up to PR #457: Close TODO #458 (packed Q8_0/BF16 `qsa3` op tests) and TODO #459 (`indexer_fill` bit-exact chain match)

- **Base**: `v18-8e821c729-r456` (upstream `llama.cpp` `8e821c729` + `r456` patch stack)
- **Test box**: 2× AMD Radeon AI PRO R9700 (`gfx1201`, RDNA4, 32 GiB each), Windows 11, ROCm 7.11 clang/HIP, `-sm layer -dev ROCm0,ROCm1`
- **Model**: `Qwen4-35B-A3B-Heretic-Q4_K_M.gguf` (`D=256`, `GQA=8`, `r=4`, `indexer_top_k=2048`, `IMROPE`)

---

## Patches

### `0001-test-backend-ops-qsa3-native-q8_0-bf16-pack-cases.patch` — Closes TODO #458

- Updates `test_flash_attn_qsa::build_graph()` when `qsa3 == true` to allocate natural contiguous `[D, n_head_kv, n_kv, 1]` `k_nat`/`v_nat` views, derive `k`/`v = ggml_permute(..., 0, 2, 1, 3)` (matching `src/models/qwen4exp.cpp`), and pass `k_nat`/`v_nat` directly to `ggml_flash_attn_qsa_set_packed()` for `F16`, `BF16`, and `Q8_0` (replacing the previous `BF16 -> F32 -> F16` graph cast so `qsa3_pack_{keys,values}_{bf16,q8_0}_kernel` are directly exercised).
- Adds packed `Q8_0` cases (`GQA=12 n_tps=128`, `GQA=8 n_tps=128`, `GQA=8 n_tps=192`, plus `GQA=8` `VEC` control) and commits the `GQA=8` cases cleanly.

#### Op-level oracle (`test-backend-ops -b ROCm0 -o FLASH_ATTN_QSA`)

| Mode | Result | `qsa3=1` NMSE (`LLAMA_TEST_OP_NMSE=1`, limit `5e-4`) |
| --- | --- | --- |
| `GGML_CUDA_QSA3=1` (default) | **33/33 PASS** | `GQA=12`: `f16` `4.02e-8` / `4.56e-8`, `bf16` `4.16e-8`, **`q8_0` `8.38e-8`**<br>`GQA=8`: `f16` `4.14e-8`, `bf16` `4.48e-8`, **`q8_0` `7.89e-8` (`128`) / `7.99e-8` (`192`)** |
| `GGML_CUDA_QSA3=0` (non-vacuity check) | **25/25 PASS** | All 8 `qsa3=1` cases cleanly skipped (`33 - 8 = 25`), confirming all 8 packed `F16`/`BF16`/`Q8_0` cases executed `ggml_cuda_flash_attn_qsa3` |

#### In-domain family-switch KLD (`prompts/kld-corpus-35b-in-domain.txt`, `ctx=8192`, `chunks=4`, base `GGML_CUDA_QSA3=0 -ub 512`)

| KV type | Base PPL | Candidate (`GGML_CUDA_QSA3=1 -ub 512`) | Same-kernel control (`GGML_CUDA_QSA3=0 -ub 256`) |
| --- | --- | --- | --- |
| `f16` | `1.54` | Mean KLD **`0.005306 ± 0.000181`**, Same top p **`98.046 ± 0.108 %`** | Mean KLD `0.005503 ± 0.000125`, Same top p `97.937 ± 0.111 %` |
| `q8_0` | `1.54` | Mean KLD **`0.005170 ± 0.000117`**, Same top p **`97.967 ± 0.110 %`** | Mean KLD `0.005511 ± 0.000119`, Same top p `98.034 ± 0.108 %` |

---

### `0002-indexer-fill-fp-contract-off-cpu-ref-and-op-tests.patch` — Closes TODO #459

#### Root cause (direct tensor comparison on `Qwen4-35B-A3B` layers 3 & 23, `ctx=8192`, `f16`/`bf16`/`q8_0`)

Comparing `ggml_indexer_fill` output element-by-element against the per-op chain (`get_rows -> r-slice sum -> scale -> rms_norm -> mul(W) -> rope_multi`) isolated the exact divergence:

- **Pass 1 (dequant + block mean) & Pass 2 (`rms_norm * W`)**: **0 differing bits (`max_err = 0.0`)** on all unrotated channels (`c = 64..127`) across `f16`, `bf16`, and `q8_0`.
- **Pass 3 (`IMROPE` rotation, `c = 0..63`)**: **1-ULP drift (`max_err = 4.768372e-07`, ~15% of rotated channels)** because `ggml/src/ggml-cuda/rope.cu:17` disables FP contraction (`#pragma clang fp contract(off)`, issue `#67`), while `ggml/src/ggml-cuda/indexer-score.cu` did not — so clang fused `x0 * cos_theta - x1 * sin_theta` and `x0 * sin_theta + x1 * cos_theta` into FMA in both `indexer_fill_kernel` and `indexer_score_kernel`. Across 10 sparse QSA layers of hard `top_k = 2048` selection, that 1-ULP shift flipped borderline blocks and drove the `+0.0040 / +0.0055 / +0.0061` mean KLD.
- **Bonus YaRN fix**: `indexer_score_rope_yarn()` was also missing `mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);` for `ext_factor != 0.0f` (matching `rope.cu:47`).

#### Fix & op-level tests

- Scopes `#pragma clang fp contract(off)` (guarded by `#if defined(__clang__)`) to `indexer_score_rope_yarn()` and the Pass 3 rotation blocks of both `indexer_score_kernel` and `indexer_fill_kernel` (leaving Pass 4 `mmvf` contraction in `indexer_score_kernel` untouched).
- Adds multi-threaded CPU reference `ggml_compute_forward_indexer_fill` in `ggml-cpu`.
- Adds 22 `INDEXER_FILL` cases in `tests/test-backend-ops.cpp`:
  - Full `[0, 128)` and incremental `[32, 96)` sentinel-preservation checks vs CPU reference across `F32, F16, BF16, Q8_0, Q4_0, IQ4_NL`, multi-stream (`n_stream=2`), and YaRN (`ext_factor=1.0, freq_scale=0.25`).
  - `vs_chain=1` whole-graph equivalence checks (`ggml_sub(indexer_fill, per_op_chain)`) with a strict `5e-8` sub-1-ULP limit on ROCm/CUDA (catches any 1-ULP FMA regression `>= 1.19e-7`).
- **`test-backend-ops -b ROCm0 -o INDEXER_FILL`**: **22/22 PASS** — every single `vs_chain=1` case reads **`err = 0`** (bit-identical `0.0` across all 6 K types, multi-stream, and YaRN); **`-b CPU`**: **22/22 PASS**. Also verified `INDEXER_TOPK` **14/14 PASS** and `LIGHTNING_INDEXER` **321/321 PASS**.

#### End-to-end KLD (`LLAMA_QSA_PREFILL_POOL=1` vs `LLAMA_QSA_PREFILL_POOL=0`, `ctx=8192`, `-ub 512`)

| Arm | Corpus / PPL | Before fix (Mean KLD / Max KLD / Same top p) | After fix (Mean KLD / Max KLD / Same top p) |
| --- | --- | --- | --- |
| `f16` (self-check `POOL=0` vs `0`) | in-domain (`1.57`, 3 ch) | `-0.000000` / `0.000062` / `99.992%` | — |
| `f16` (`SCORE_WMMA=1`) | in-domain (`1.57`, 5 ch) | `0.000310` / `0.047169` / `99.658%` (3 ch) | **`-0.000000` / `0.000062` / `99.995%`** |
| `f16` (`SCORE_WMMA=0`) | in-domain (`1.57`, 2 ch) | `0.000589` / `0.071308` / `99.548%` | **`-0.000000` / `0.000071` / `100.000%`** |
| `bf16` | in-domain (`1.57`, 5 ch) | — | **`-0.000000` / `0.000061` / `100.000%`** |
| `q8_0` | in-domain (`1.57`, 5 ch) | — | **`0.000000` / `0.000067` / `100.000%`** |
| `q8_0` (high-PPL OOD) | repo `.md` (`7.31`, 4 ch) | — | **`-0.000000` / `0.000059` / `99.994%`** |

`LLAMA_QSA_PREFILL_POOL` remains opt-in (default OFF) as decided in the `r456` review; when enabled it is now bit-identical to the per-op chain.

---

### `0003-ggml-cuda-fix-no-nccl-build-r454.patch` — Bonus `-DGGML_HIP_RCCL=OFF` compile fix

On builds without `GGML_USE_NCCL` (e.g. Windows HIP `-DGGML_HIP_RCCL=OFF`), `r454`–`r456` failed to compile `ggml/src/ggml-cuda/ggml-cuda.cu` because:
1. `ggml_cuda_comm_rank_set_device()` was defined inside `#ifdef GGML_USE_NCCL` while called unconditionally in the non-NCCL comm path.
2. `ggml_backend_cuda_comm_nccl_probe()` referenced `nccl*` symbols without an `#ifdef GGML_USE_NCCL` guard.

This small independent patch fixes both cleanly.
