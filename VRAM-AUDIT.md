# VRAM-AUDIT — who allocates the VRAM the slab headroom has to keep free

**Status: CLOSED (2026-12-31, r710).**  Consolidated summary of the closed
[`wip/vram-headroom-audit`](archive/work/vram-headroom-audit/README.md) campaign.  Full record, instrument and
raw measurements: [`archive/work/vram-headroom-audit/`](archive/work/vram-headroom-audit/README.md) and its
[`RESOLUTION.md`](archive/work/vram-headroom-audit/RESOLUTION.md).

## One-line result

The "~1 GiB kept free" is not one mystery reservation.  It is `--fit`'s 1024 MiB/device `--fit-target` margin on
a dense run, or the movable-boundary slab's `GGML_CUDA_SLAB_HEADROOM_MIB` account (1408 + 128 × n_gpu MiB =
1536 / 1664 / 1792 MiB) on a host-expert MoE run.  The outside demand on the 1-card host-expert 35B-A3B shape is
~600 MiB and is now fully accounted for: the 512 MiB one-shot H2D calibration probe is served from the slab arena
(not raw `cudaMalloc`) since r710, the rocBLAS/llama cuBLAS workspaces are bounded since r496, and the remaining
hipBLASLt internals are a fixed, shape-gated, library-owned one-shot.  No unbounded dependency remains.

Box: 1× R9700 (gfx1201, 32 GiB) + Raphael iGPU, Ryzen 7 9800X3D, ROCm 10.2.0, `~/bin/build-llama-rocm`.

## What the headroom is

| account | default | who consumes it |
|---|---|---|
| `--fit-target` | 1024 MiB/device | `--fit`'s dense sizing margin; on a host-expert MoE it gains the slab headroom + arena estimate |
| `GGML_CUDA_SLAB_HEADROOM_MIB` | 1408 + 128 × n_gpu MiB (1536 / 1664 / 1792) | the movable-boundary slab's withheld account: mapping headroom, outside transients, mid-run graph reserves |
| `MOE_EXPERT_CACHE_AUX_RESERVE_MIB` / transport region | derived | draft/borrowed context compute+KV, H2D staging ring inside the slab |

## Findings and disposition

| id | finding (measured on the campaign's 1-card box) | disposition |
|---|---|---|
| **F1** | The 512 MiB H2D bandwidth calibration probe (`ggml_backend_cuda_stage_h2d_gbps` → `cuda_h2d_gbps`) ran at the first prefill *after* priming sizing had filled the slab arena, asked `ggml_cuda_slab_arena_alloc` first, got `nullptr`, and fell back to raw `cudaMalloc`: invisible to `outside_max`/`outside_failed`/`GGML_CUDA_MIN_FREE_MIB`, and the low-water driver (free 1548 → 1036 MiB). | **FIXED in r710, block `0012`.** `ggml_backend_cuda_moe_cache_register()` runs the cached probe while the slab exists and `moe_cache_pending()` is true — at table registration, before the priming sizing.  Calibration now logs `from the slab arena`; the probe is no longer an outside `hipMalloc`; `free_min` rises to 1312/1408 MiB on the probe arm; no arithmetic/text change. |
| **F2** | rocBLAS's own device memory is real, one-shot, and boundable: 32 MiB per context, 32→8 MiB via `ROCBLAS_DEVICE_MEMORY_SIZE` with same text and speed. | **SHIPPED r496** as `GGML_CUDA_ROCBLAS_DEVMEM_MIB` (default 8, exported from `ggml_cuda_init()`; a user export wins). |
| **F3** | hipBLASLt's internal 25 + 8 MiB are library-owned, one-shot, shape-gated (absent at `-ub 4096`), no size knob. | **ACCEPTED LIMITATION** — fixed 33 MiB per context; covered by the headroom default. |
| **F4** | llama's per-(device,stream) rocBLAS workspace was a raw `cudaMalloc` of 32 MiB, worst case 256 MiB/device outside the slab and every census. | **SHIPPED r496** as `GGML_CUDA_CUBLAS_WS_MIB` (default 8 MiB, `=0` restores 32). |
| **F5** | The slab headroom default is 2-3× the 1-card staging shape's measured demand; a 1536→256 MiB sweep completed every arm with `outside_failed=0`. | **KEEP THE DEFAULT.** It is sized for the recorded shapes (second-context graph reserve 741 MiB in one allocation, 400 MiB Meta all-reduce temp, draft/aux region), not for this 1-card shape. |
| **F6** | Post-slab, the workspace pool's outside high-water is 0.4-8 MiB, FA staging is slab-served (`FA_STAGE ... slab=1`), wide band serves prefill pops. | **HOLDS** (the earlier slab-transient-absorption work). |
| **F7** | `--fit` on a host-expert model logs `reserving the slab headroom plus the expert-cache arena` and adds the arena estimate to the 1 GiB base. | **DOCUMENTED** — dense `--fit-target` and host-expert slab headroom are distinct accounts. |

## Other measured conclusions

* **Per-session growth (`llama-server`, Flash-Next GSQ-RCO-IQ3_S, `-ncmoe 48`, `--spec-type draft-mtp`,
  80k/8k/80k/16k `cache_prompt:false` series): bounded, grow-to-max-then-flat, no per-session leak.**  The
  workspace pool high-water grows once (first prefill; `mul_mat_q`, `bf16_src1_cache_put`, `hc_combine_norm`,
  chunked-GDN, `qsa3_scratch`, etc.) and the FA staging arena grows 16 → ~66 MiB in `n_kv` steps; the host
  pinned allocations (`output_reserve` ~321 MiB, gallocr ~400 MiB, state_stage 128 MiB/checkpoint) are
  replacements, not accumulations.  The bound is the largest request seen, not the session count.  Per-slot
  state is fixed at `--parallel 1`.
* **QSA3 scratch at headroom 256 + 80k (§5d): not reproducible on r709's default VMM build.**  The 83 936-token
  Flash-Next server arm completes (`free_min=124 MiB`, `wide[... aux_refused=0]`); the wide band is armed before
  the QSA3 workspace request and failed VMM pool growths fall back to the slab wide band instead of aborting.
  The earlier `pool_leg` hard-abort stack was not re-tested on a legacy-pool build: `ggml_cuda_pool_leg::alloc`
  still has no OOM fail-soft, so on a non-VMM/pool-leg build a low headroom relies on keeping
  `GGML_CUDA_SLAB_HEADROOM_MIB >= 1024` or setting `GGML_CUDA_QSA3=0`.  The small first-prefill FA-staging
  refusal (`SLAB_WIDE_AUX ... 16.0 MiB refused: slab=1 wide_armed=0`) remains a 16 MiB transient before the band
  arms, not the failure driver.
* **Instrument:** `hipalloc-trace.so` (LD_PRELOAD interposer over HIP/CUDA-driver allocation entry points with
  caller stacks + free-VRAM sampler) and `symbolize.py` live in the archived campaign directory.  Traces/logs
  live outside the repo in `~/.cache/rdna-boosts/allocaudit/`.

## Validation of the r710 fix

Folded into existing block `0012` only (`ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cu`); no block added,
renumbered or retired, `0300` unchanged, no new env/option/`#define`/TODO/numeric row.  Release prepared:
`v20-96585a55b-r710` (base `96585a55b`, tree `123261af42169a4a44599607ddb24f8bf40be64f`, derived tip
`5bd421d39`).

* `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, whitespace, closure 17/32,
  block syntax 73/76, rung 0 unexplained / 0 moved / 0 new, hub churn 0, credit 0 debt, numeric register 110).
* Whole-set `all` build rc 0 (gfx1201); `scripts/check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK.
* Coherence 4B Q8_0 `111 chars sha=7e6229b260f6` on 1-GPU layer and 3-GPU tensor; canonical
  `scripts/gate-prefill-logits.sh` **0.000000 / 100.000 %**.
* `scripts/gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`); GPU journal clean.
* Probe arm: 35B-A3B Q8_0 `-ncmoe 40 -c 8192 -b/-ub 4096` (host experts, slab active): calibration
  `H2D bandwidth calibration: 28.7 GB/s (512 MiB x3 in 56.21 ms, from the slab arena)`; free low-water 1036
  MiB before → 1312 MiB wide-drop / 1408 MiB wide-arm after; actual generated text identical.

Release actions (tag/push, fork refresh, GitHub Release, container image verify) are owed pending maintainer
approval and were not performed here.

## Archived campaign

* Campaign directory: [`archive/work/vram-headroom-audit/`](archive/work/vram-headroom-audit/)
* Campaign record: [`archive/work/vram-headroom-audit/README.md`](archive/work/vram-headroom-audit/README.md)
* Resolution: [`archive/work/vram-headroom-audit/RESOLUTION.md`](archive/work/vram-headroom-audit/RESOLUTION.md)
