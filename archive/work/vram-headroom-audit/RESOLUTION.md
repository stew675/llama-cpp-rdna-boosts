# vram-headroom-audit — RESOLUTION (closed 2026-12-31, r710)

Campaign opened 2026-12-09 as an investigation campaign: "who allocates the VRAM that the slab headroom has to
keep free".  Consolidated summary: [`../../../VRAM-AUDIT.md`](../../../VRAM-AUDIT.md).  Campaign record moved whole
from `wip/vram-headroom-audit/` to this directory (no stub left).

## Outcome

| id | outcome | release |
|---|---|---|
| `F1` — 512 MiB H2D calibration probe outside the slab | **FIXED**: the probe now runs in `ggml_backend_cuda_moe_cache_register()` while the slab exists and before the priming sizing fills the arena; served from the slab arena, not raw `cudaMalloc`.  Measured `from the slab arena`; `free_min` 1036 → 1312/1408 MiB; coherence `7e6229b260f6` (1 GPU and 3-GPU tensor), prefill-logit 0.000000 / 100.000 %. | r710, block `0012` |
| `F2` — rocBLAS internal device memory | **SHIPPED** as `GGML_CUDA_ROCBLAS_DEVMEM_MIB` / `ROCBLAS_DEVICE_MEMORY_SIZE` (default 8 MiB). | r496 |
| `F3` — hipBLASLt internals (25 + 8 MiB) | **ACCEPTED** one-shot library transient, no knob. | — |
| `F4` — llama's per-context rocBLAS workspace | **SHIPPED** as `GGML_CUDA_CUBLAS_WS_MIB` (default 8 MiB, kill-switch `=0`). | r496 |
| `F5` — headroom default | **KEPT** at 1536/1664/1792 MiB; sweep showed 256 MiB completes on the 1-card shape but the default is sized for recorded late transients. | — |
| `F6` — slab-transient campaign work | **HOLDS** (pool outside high-water 0.4-8 MiB; FA staging slab-served). | r86 |
| `F7` — `--fit` margin | **DOCUMENTED** as a separate account from slab headroom. | — |
| `§5c` per-session growth | **BOUNDED** — grow-to-max-then-flat, no per-session leak; replaces, not accumulates. | — |
| `§5d` QSA3 scratch at headroom 256 + 80k | **NOT REPRODUCED on r709 default-VMM build** (server arm completes, `free_min=124 MiB`, `aux_refused=0`, VMM pool growth falls back to wide band).  Legacy `pool_leg` build not re-tested; low headroom on non-VMM still relies on headroom >= 1024 or `GGML_CUDA_QSA3=0`. | — |

## Delivery change

Folded into existing block `0012` via `scripts/fold-into-blocks.py --fix-whitespace` (no block added,
renumbered or retired, `0300` unchanged, no new env/option/`#define`/TODO/numeric row):
`ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cu`.

Release prepared: `v20-96585a55b-r710` (base `96585a55b`, tree
`123261af42169a4a44599607ddb24f8bf40be64f`, derived tip `5bd421d39`).  Validation: `validate-set.sh` PASS;
whole-set `all` build rc 0; `check-shlib-symbols.sh` 16/16; `check-gen-docs.sh` OK; coherence 4B Q8_0
`111 chars sha=7e6229b260f6` (1-GPU layer and 3-GPU tensor); canonical `gate-prefill-logits.sh`
**0.000000 / 100.000 %**; `gate-host-pool.sh` **64/64** (`156 chars sha=83d058e8af9c`); GPU journal clean.
Release actions (tag/push, fork refresh, GitHub Release, container publish/verify) are owed pending maintainer
approval; none was performed here.

## Records

`VRAM-AUDIT.md` (repo root summary), `archive/work/vram-headroom-audit/README.md` + this file,
`WORKLOG.md` 261231.006, `INVARIANTS.md` r710, `patches/README.md` 261231.006, `wip/CAMPAIGNS.md` archived note.
