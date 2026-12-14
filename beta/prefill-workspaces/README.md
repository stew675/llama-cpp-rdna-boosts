# `beta/prefill-workspaces`: persistent prefill workspaces for QSA3 attention and the indexer top-k

**In one sentence:** qwen4exp's QSA3 prefill attention and the indexer top-k took their scratch from the CUDA pool
per call.  It grows with context depth, and the pool keeps every older, smaller block cached.  This patch gives
each context one block per kernel, sized once for the cache's full length.

> **Status (2026-12-13): beta candidate, RE-CUT against r513** (`v19-8e821c729-r513`, tree `ba30d475`; r513 smoke 2026-12-13 vs the r509 cut: identical decode text, draft acceptance and image fingerprint, same speed; r509 checks 2026-12-13, all seven candidates stacked, QFN: KLD gate vs the r473 cut 0 at widths 1/4/256/512 (placement and doorbell-only arms, explicit and companion defaults; run on `752d4ccb9`, before the guard-only audit fixups), then on the final tree: decode text md5 `b315f659`, wide-read fingerprint `bc428b8b` and image fingerprint `e4590df507bd` all equal to the r473 cut; no agentic pass on r509; how much of this candidate's path those short checks reach was not measured).  Earlier: cut against r473 on 2026-12-10 (`v19-8e821c729-r473`).  Default **on**;
> `GGML_CUDA_QSA3_WS=0` restores the per-call pool path.  The numbers come from dev commit `239169bc5` (r437,
> 2026-12-06), whose r462 port needed one hand merge in `fattn-qsa3.cu` (r462's Q8_0/BF16 pack dispatch and
> `uint32_t` block index kept; the workspace carve follows them).  Not re-measured on r473.  Applies alone; shares
> `ggml-cuda.cu` with `../host-moe-doorbell/` (different hunks).  Contributed by Andrew Ward (GitHub `ioctlLR`), the
> patch's author.  Nothing here is part of `patches/`, `release.json` or `rdna-boosts-all.patch`.

## Files

| file | what | sha256 |
|---|---|---|
| `prefill-workspaces.patch` | 4 files (`common.cuh`, `fattn-qsa3.cu`, `indexer-topk.cu`, `ggml-cuda.cu`), +152/−27 | `8ef12b6d84b67917b5080e1137d55116e85321bc133f46166e605bc3e4642931` |

`git am` on the r513 tip (`4dcf295bd`) -> tree **`915b917b56ede252a604c496decb6389feda9230`**.  `apply-all.sh
--include-beta` (all seven candidates) -> **`cdbacd92c5c02d85fb8801de40c218d109317389`** (verified 2026-12-13).

## A/B (2026-12-13, all candidates stacked, r509 cut; the r513 cut gives the same text and speed)

1 x R9700 (gfx1201, 32 GiB), Ryzen 9 9950X3D, 60 GB RAM, ROCm 10.1.0.  Fresh server per arm per round, medians of the
warm rounds (first dropped), `ROCBLAS_USE_HIPBLASLT=0` on every arm, fixed expert map with `GGML_CUDA_HOST_MOE_ADAPT=0`
where placement is on.  QFN = Qwen3.8-Flash-Next UD-IQ4_XS (`-c 131072`, shared Q4_K_M MTP head); Qwen4 =
Qwen4-35B-A3B (unsloth Q8_0 / UD-Q4_K_XL, Q8_0 MTP head).

| model | baseline | result |
|---|---|---|
| QFN | `GGML_CUDA_QSA3_WS=0`, doorbell only `-ncmoe 32`, one 122,880-token read | VRAM peak **29,942 vs 32,100 MiB (−2.1 GiB)**, same read speed |
| Qwen4 Q8_0 | same, doorbell only `-ncmoe 41`, one 57K-token read | VRAM peak **9,696 vs 10,026 MiB (−330 MiB)**, same read speed |


## Why and what it measured (1 x R9700, Qwen3.8-Flash-Next, `-c 131072`, q8_0 KV, MTP draft; r437, 2026-12-06)

An allocation logger (LD_PRELOAD shim) on a replayed agentic session showed the legacy pool caching QSA3 prefill
scratch that grew with depth, to a 2.3 GiB peak, until free VRAM hit 0.  Then an OOM flush and retry followed.  With
the workspaces: output identical (including a 120K-token read and an image prompt), VRAM peak 32.5 -> 31.0 GiB, no
flushes.  The draft context gets its own blocks (QSA3 288 MiB + top-k 80 MiB at 131K).  Their uses never overlapped
with the main context's in a 5,000-call probe at `-np 1`, so sharing them would save ~0.37 GiB.  That is not built.

**Not run:** other qwen4exp models, `-np` > 1, CUDA.

## Variables

| variable | default | class | what it does |
|---|---|---|---|
| `GGML_CUDA_QSA3_WS` | `1` | kill switch | `0` = per-call pool scratch, as in r513 |
| `GGML_CUDA_QSA3_WS_NK` | unset | test hook | override the cache length the workspace is sized for |
