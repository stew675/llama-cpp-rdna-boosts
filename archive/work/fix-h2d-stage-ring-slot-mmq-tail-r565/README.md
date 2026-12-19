# wip/fix-h2d-stage-ring-slot-mmq-tail-r565

Fixes silent `"!!!!"` decode collapse (`Bug B6a`) and latent OOB / cross-entry overwrite (`Bug B6b`) in Meta and non-Meta H2D weight staging ring slots when quantized tensors with `ne[0] % MATRIX_ROW_PADDING != 0` are consumed in place by MMQ/MMVQ (`moe_cache_pass_view`).

## Summary

- **Base**: `v20-c4b6890f8-r565` (base llama.cpp `c4b6890f8`, delivery tree `b5fb04620ccea7c08ef494a8e84771ce1a9d987e`, fork tip `b547ebf67`, PR repo `ee258d21`)
- **Target fold blocks**:
  - `patches/0000-rdna-boosts-block-0000-foundational-iface-op-subtype.patch` (`src/llama-context.cpp`, `ggml/src/ggml-backend-meta.cpp`, `ggml/src/ggml-backend.cpp`)
  - `patches/0001-rdna-boosts-block-0001-CUDA-backend-scaffolding.patch` (`ggml/src/ggml-cuda/common-context.cuh`, `ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.{cu,cuh}`)
  - `patches/0012-rdna-boosts-block-0012-the-model-loader-graph-contex.patch` (`ggml/src/ggml-backend-impl.h`, `ggml/src/ggml-backend.cpp`, `ggml/src/ggml-cuda/common-context.cuh`)
  - `patches/0016-rdna-boosts-block-0016-the-server-prompt-admission.patch` (`ggml/src/ggml-backend-meta.cpp`)
  - `patches/0019-rdna-boosts-block-0019-two-lane-prefill-for-a-draft-.patch` (`ggml/src/ggml-backend.cpp`)
- **Patch**: `0001-ggml-cuda-meta-pad-and-zero-h2d-stage-ring-slot-tail.patch` (`7 files changed, 128 insertions(+), 44 deletions(-)`)
- **Patch SHA-256**: `dadeaffc74f746086264a517a1084071e02522d0a136591b614e0bd1c6d0dede`

## Upstream Delta `r557 -> r565` (re-verification scope)

- `r557 -> r564`: `r558`/`r559` changed only block `0006` (`mmb.cu`, `test-backend-ops.cpp`); `r560` + `r563` changed block `0000` `src/llama-context.cpp` (draft-only: narrow-2 slab pin for an unshared draft, HOP-11 compute-buffer sharing declines Meta `-sm tensor` splits); `r561` folded PR #559 (blocks `0012`/`0016`/`0019`); `r562` changed block `0012` `moe-expert-cache.cu` (issue #556: 2 MiB THP pool VMA + Linux `MOE_HOST_POOL_KFD_REARM`, Linux-guarded); `r564` changed blocks `0010`/`0012` (exact fused Q6_K hc mixer).
- `r564 -> r565` (`debe9a73`, correctness audit A4, blocks `0006` + `0012`): the exact INT8-WMMA k-quant routed-expert path (`mkqk_*`, Q4_K/Q5_K/Q6_K on RDNA4) is now default ON: `ggml_cuda_moe_kq_i8_k_enabled()` (r565 `mmq-moe-kq-f16.cu:72-79`), entry `ggml_cuda_moe_kq_f16_mul_mat_id` (`:4826-4842`) -> `mkqf_mul_mat_id` (`:4656`) -> `mkqk_mul_mat_id` (`:4476`, `:4721`), dispatched from `ggml_cuda_mul_mat_q` (`mmq.cu:812`) and the gate/up pair (`mmq.cu:469`, `:497`). `mkqk` reads the expert weights straight from `w->data` (`mmq-moe-kq-f16.cu:4534-4535`, `:4559`) and allocates only `ctx.pool()` activation/descriptor buffers (`:4490-4522`). `common-context.cuh` (`:737-743`, +1 line), `mmq.cu`, `mmq-moe-kq.cuh` and `mmq-moe-kq-f16.cuh` change comments only.
- **Impact on this patch**: Files: `r565` changes only a comment in `common-context.cuh` (`:737-743`), so the `H2D_STAGE_TAIL_RESERVE` hunk shifts by +1 line (refreshed `index`); the staging code (`ggml-backend-meta.cpp`, `ggml-backend.cpp`, `ggml-backend-impl.h`, `ggml-cuda-moe-cache-hooks.{cu,cuh}`) and the `llama-context.cpp` transport-unit hunk (`:1291`) are unchanged. Dependence: `r565` changes, OS-independently, which kernel consumes the staged Q4_K/Q5_K/Q6_K experts on RDNA4 (`mkqk` reads `w->data` directly). The fix pads and zero-fills the slot tail at staging time, independent of the consumer, so it stays correct and still covers MMQ/MMVQ (the B6a `ffn_down_exps` Q5_0/Q8_0 tensors are not k-quants and still go to MMQ). Verdict: bug still present; fix correct; re-port = `+1` offset and `index` lines only. The Bug B GPU gates were re-run on `r565`.

## Root Cause & Fix

1. **`Bug B6a` (Unzeroed `MATRIX_ROW_PADDING` tail under `moe_cache_pass_view`)**: Under `-sm tensor` on 2 GPUs, quantized `ffn_down_exps` (`ne[0]=640`, `Q5_0`/`Q8_0`) splits as `ne[0] in {256, 384}` (not multiples of `MATRIX_ROW_PADDING=512`), requiring trailing zeroed padding past `ggml_nbytes(tensor)`. When `moe_cache_pass_view` serves a staged ring slot in place, `ggml_cuda_mul_mat_id` (`mm.cu`) sets `src0c.buffer = nullptr`, causing MMQ/MMVQ to skip their compute-buffer tail clear. Stale bytes from a prior larger layer in the reused ring slot can contain FP16 NaN scales (`0.0f * NaN = NaN`), poisoning GDN recurrent state and collapsing decode to `"!!!!"`.
2. **`Bug B6b` (Under-allocated ring slots & packed pipeline offsets)**: `ggml_backend_meta_stage_input` and non-Meta `sched_pipe_split_set` / `sched_pipe_issue` sized and packed offsets from raw `ggml_nbytes()` without target-device `get_alloc_size` tail padding; `h2d_stage_bound` (`common-context.cuh`) and `llama-context.cpp` slab transport unit headroom reserved only `+512 B`.
3. **Fix**: Query target-device `buft->get_alloc_size` in `ggml_backend_meta_stage_input` and `ggml-backend.cpp` (`sched_pipe_split_set` / `sched_pipe_issue`), pass `tail_zero = alloc_bytes - copy_bytes` through `stage_upload` / `stage_gather` (`ggml-backend-impl.h`, `ggml-cuda-moe-cache-hooks.{cuh,cu}`) with `CUDA_CHECK(cudaMemsetAsync((char *) dst + payload, 0, tail_zero, copy_stream))` strictly before `cudaEventRecord(done_ev, copy_stream)`, and raise `H2D_STAGE_TAIL_RESERVE` (`common-context.cuh`) and slab transport unit headroom (`src/llama-context.cpp`) from `512 B` to `2048 B`.

## Verification (2x AMD Radeon AI PRO R9700 `gfx1201`, Windows WDDM / ROCm TheRock `7.18.26482`)

Rows tagged **`r565`** were measured on `v20-c4b6890f8-r565` with `A..E` co-applied; rows tagged **`r557`** were measured on `v20-c4b6890f8-r557` and are carried forward per the delta analysis above (identical patch code).

| Gate / Check | Status | Measured Result |
|---|---|---|
| Patch hygiene & `git apply --check --whitespace=error` | **PASS** | **`r565`**: Pure LF (`CR=0`), no BOM, ASCII-only, `git diff --check` clean; standalone + co-applied `A..E` / `E..A` on `r565` (`b5fb0462`) identical tree `af57d0f8f2140cc1e85ff64fdd9b0dd89a3675e9` |
| Windows/HIP full Release build (`-DLLAMA_BUILD_TESTS=ON`) | **PASS** | **`r565`**: `539/539` (`BUILD_RC=0`, fresh build dir, `-j4`, `-DLLAMA_BUILD_TESTS=ON`): `ggml-hip.dll`, `llama-server`, `llama-fit-params`, `llama-completion`, `test-backend-ops`, `test-arg-parser` linked; 0 new warnings in touched files |
| 3-arch HIP compile (`ggml-cuda-moe-cache-hooks.cu`) | **PASS** | **`r555`** (not re-run on `r565`; `gfx1201` covered by the `r565` build): `gfx1100` (`2.6s`), `gfx1151` (`2.5s`), `gfx1201` (`2.5s`) -> `3/3 RC=0` (verified on identical TU at r555) |
| `test-arg-parser` & `test-backend-ops -o MUL_MAT_ID` | **PASS** | **`r565`**: `all tests OK`; `MUL_MAT_ID` `1617/1617` on `ROCm0`, `1617/1617` on `ROCm1` |
| Test B-1 (`-sm tensor -c 131072 -ncmoe 22 --moe-cache-mib 6144 -lme auto -n 64`, `Qwen3.8-Flash-Next-Q4_K_M`, 3,411 tok) | **PASS** | **`r565`**: `RC=0`, 0 `"!!!!"`, `staged in-place: set=52 served=52 declined=0`, `prefill fills: ok=52`, `broken=0`, `PP=40.09`, `TG=12.49 tok/s`, SHA-256 `d19c67c6ec3d1b59` (`282 B`) (bit-identical to `r557`); `GGML_CUDA_MOE_KQ_CENSUS=1` probe on the same command: `f16=136 f16_glu=52 f16_declined=94` per device, `mmq_*=0` (the `r565` exact INT8-WMMA k-quant path serves the routed experts), output unchanged |
| Test B-2 (`-sm tensor -c 131072 -ncmoe 24 --moe-cache-mib 6144 -lme auto -n 64`, same prompt) | **PASS** | **`r565`**: `RC=0`, 0 `"!!!!"`, `staged in-place: set=138 served=138 declined=0`, `prefill fills: ok=138`, `broken=0`, `PP=37.31`, `TG=9.55 tok/s`, SHA-256 `d19c67c6ec3d1b59` (`282 B`) (bit-identical to B-1 and to `r557`) |
| Test B-3 (3-turn disjoint 4K `llama-server -sm tensor -ncmoe 22`, co-verified with Bug D) | **PASS** | **`r565`**: Turn 1 (`3,434 tok`): `PP=51.47`, `TG=12.62`; Turn 2 (`3,629 tok`): `PP=76.28`, `TG=12.61`; Turn 3 (`3,806 tok`): `PP=91.04`, `TG=11.96 tok/s`; all HTTP 200, 0 `"!!!!"`, 0 `low_free_warn`, 0 `GGML_ASSERT`, 0 error lines |
| Test B-4 (non-Meta `-sm layer -ts 16,32 -c 32768 -ncmoe 20 --moe-cache-mib 8192 -lme auto -n 32`) | **PASS** | **`r565`**: `RC=0`, 0 `"!!!!"`, coherent output, `broken=0`, `PP=51.69`, `TG=10.39 tok/s`, SHA-256 `39265a0616d6d2fb` (`129 B`) (bit-identical to `r557`) |
| Linux ROCm 10.2 delivery gates (incl. `scripts/gate-prefill-logits.sh`) | **not run** | No Linux host |
