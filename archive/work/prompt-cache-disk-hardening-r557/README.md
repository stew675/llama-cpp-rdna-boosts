# PR #559 — disk prompt-cache hardening on upstream `--cache-disk`

**Status: PROMOTED at r561 (2026-12-18) into blocks `0012` + `0016` + `0019` (no new block).**
Contributor: [@zhq445078388](https://github.com/zhq445078388) (`yikuaier <445078388@qq.com>`), register row
in [`CONTRIBUTORS.md`](../../../CONTRIBUTORS.md).  Release tree `c93487d89b95953e215972f38e0d4e1cded946af`,
derived tip `0e181848c`, release `v20-c4b6890f8-r561`.

The submission (`SUBMISSION-README.md`, the two `.AS-SUBMITTED` patches and
`gate-cache-disk.sh.AS-SUBMITTED` beside this file) targeted r557 and was retargeted to r560.  Its core
design is sound and was verified here: resolved-context/indexer-RoPE compat id, header-v3 streaming XXH3-64
payload checksum over main/drft/checkpoints, 64 MiB chunked I/O, sleep L1 RAM release, corruption removal,
shared-prefix reuse, and the end-to-end gate.

## Corrections at the fold

1. **Environment compat list was incomplete.**  The "209 audited live env vars" allow-list omitted
   `MOE_EXPERT_CACHE_MIB`, `MOE_EXPERT_CACHE_MIB_TOTAL`, `MOE_EXPERT_HEATMAP`, `MOE_EXPERT_PREFILL_IN_PLACE`,
   `MOE_HOST_POOL_MIB`, `GGML_CUDA_CUBLAS_WS_MIB`, `GGML_CUDA_ROCBLAS_DEVMEM_MIB`,
   `GGML_HIP_FA_TILE_GQA6_FOLD` (documented as not bit-identical by construction) and
   `LLAMA_SPEC_ALIGN_WIDTH_BAND` among others.  Replaced with a sorted scan of the runtime environment
   namespaces (`GGML_*`, `LLAMA_*`, `MOE_*`, `MTP_*`, `MTMD_*`, `HIP_*`, `ROCR_*`, `ROCBLAS_*`, `HSA_*`,
   `AMD_*`, `GPU_*`, `CUDA_*`, `ROCM_*`, `OMP_*`, `KMP_*`, `HCC_*` plus loader/cache path variables), so a new
   numeric/kernel-selection/layout knob cannot silently bypass the id.  Extra `test-server-component` probes
   and three gate arms cover the previously missing switches.
2. **Dynamic MoE residency is not hashed.**  The heat-map sidecar and auto-sized arena remain outside the
   fingerprint; `ENVIRONMENT.md` §15 now states the cross-restart pin (`MOE_EXPERT_HEATMAP=load` plus an
   explicit `MOE_EXPERT_CACHE_MIB`, `GREEDY-PURITY.md` §89).
3. **Wrong issue reference.**  The shared-prefix gate arm tagged `issue #538`, which in this repo is the
   interleaved-request issue; the tag was removed and the arm renamed `arm6_shared_prefix`.
4. **Layer ownership / closure.**  The two-lane fields (`cparams.prefill_lanes`, `params.two_lane_prefill`)
   are introduced by block `0019`, so their compat lines and test live in block `0019` (block closure stays
   **0**); the rest folds into `0012`/`0016`.
5. **Gate defaults.**  `MODEL_QWEN4EXP` now defaults to the local `Qwen4-35B-A3B-Q4_K_M` shard and prints a
   visible SKIP if absent; the submission's "15/15" becomes **18/18** with the three added compat arms.

## Verification (r561, gfx1201/ROCm 10.2 unless noted)

`validate-set.sh` PASS (strict 21/21, closure 0, syntax 66, rung 0 unexplained); `test-server-component`
76/76 (554 assertions, 0 failures, disk suite extended); `scripts/gate-cache-disk.sh` PASS 18/18;
block-0016 server gates (`gate-cache-ram`, `gate-park-idle-slots`, `gate-ckpt-reuse`, `gate-kv-admit`,
`gate-prefill-fairness`, `gate-prefill-duty`, `gate-prefill-progress`, `gate-server-text-reuse`), whole-set
build, coherence, canonical prefill-logit and gfx1100/gfx1151 builds recorded in `WORKLOG.md` 261218.016.
