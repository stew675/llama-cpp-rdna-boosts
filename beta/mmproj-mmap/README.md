# `beta/mmproj-mmap`: map CPU projector weights from the file instead of reading them into memory

**In one sentence:** with the multimodal projector on the CPU (`--no-mmproj-offload`), mtmd read its weights into an
anonymous buffer (~0.85 GiB for a BF16 mmproj) that the kernel can never drop; this patch maps the file instead, so
the pages are file-backed and reclaimable.

> **Status (2026-12-13): beta candidate, cut against r513** (`v19-8e821c729-r513`, tree `ba30d475`; r513 smoke 2026-12-13 vs the r509 cut: identical decode text, draft acceptance and image fingerprint, same speed; r509 checks 2026-12-13, all seven candidates stacked, QFN: KLD gate vs the r473 cut 0 at widths 1/4/256/512 (placement and doorbell-only arms, explicit and companion defaults; run on `752d4ccb9`, before the guard-only audit fixups), then on the final tree: decode text md5 `b315f659`, wide-read fingerprint `bc428b8b` and image fingerprint `e4590df507bd` all equal to the r473 cut; no agentic pass on r509; this candidate's path ran in the image check (RssAnon 1,402 MiB)).
> New in this cut.  Default **on** where it applies; `MTMD_MMAP=0` restores the read path.  The numbers come from dev
> commit `2004211ce` (r473, 2026-12-11).  Independent of the other candidates (no common file; applies alone).
> Contributed by Andrew Ward (GitHub `ioctlLR`), the patch's author.  Nothing here is part of `patches/`,
> `release.json` or `rdna-boosts-all.patch`.

## Files

| file | what | sha256 |
|---|---|---|
| `mmproj-mmap.patch` | `mtmd_map_cpu_weights()` in `tools/mtmd/mtmd-model.cpp`, called from `load_tensors` before the allocation; 2 files (`mtmd-model.{h,cpp}`), +95/−3 | `02019337f837b88cda865256f3a636d398aabbee46916263a7509956cf47f53f` |

`git am` on the r513 tip (`4dcf295bd`) -> tree **`e3712d6a2ea9eeb434d63b0ae3a5f22d4d743871`**.  `apply-all.sh
--include-beta` (all seven candidates) -> **`30dae08e1db5dcff7e6bf977da57ed6d8eb72d9b`** (verified 2026-12-14).

## How it works

* Only when the projector's buffer type is the CPU device's default one (looked up with
  `ggml_backend_dev_by_type(CPU)`: the CPU buffer type carries no device pointer) and that device can wrap a host
  pointer.  Linux and macOS only; other builds keep the read path.
* Every tensor of the projector context must have a file offset and sit at the buffer type's alignment inside the
  mapping, else the whole context falls back to the read path (nothing half-mapped).
* `mmap(PROT_READ | PROT_WRITE, MAP_PRIVATE)`: a later in-place write would get its own copy of the page instead of a
  fault.  None was found (the one write in `mtmd.cpp` targets a tensor llama owns).
* The mapping is held by `mtmd_model::data_map` (a `shared_ptr` that unmaps), declared before the context and the
  buffer so it is released last.

## A/B (2026-12-13, all candidates stacked, r509 cut; the r513 cut gives the same text and speed)

1 x R9700 (gfx1201, 32 GiB), Ryzen 9 9950X3D, 60 GB RAM, ROCm 10.1.0.  Fresh server per arm per round, medians of the
warm rounds (first dropped), `ROCBLAS_USE_HIPBLASLT=0` on every arm, fixed expert map with `GGML_CUDA_HOST_MOE_ADAPT=0`
where placement is on.  QFN = Qwen3.8-Flash-Next UD-IQ4_XS (`-c 131072`, shared Q4_K_M MTP head); Qwen4 =
Qwen4-35B-A3B (unsloth Q8_0 / UD-Q4_K_XL, Q8_0 MTP head).

| model | baseline | result |
|---|---|---|
| QFN | `MTMD_MMAP=0`, projector on the CPU, 1280x720 image | RssAnon **1,408 vs 2,272 MiB (−864 MiB)**, identical image fingerprint |
| Qwen4 Q8_0 + BF16 mmproj | same, 2 rounds | RssAnon **1,230 vs 2,092 MiB (−862 MiB)**, identical fingerprint, same encode time |


## Measured (1 x R9700, Qwen3.8-Flash-Next + its BF16 mmproj on the CPU, 1280x720 screenshot = 941 tokens)

| arm | RssAnon | 48-token greedy fingerprint |
|---|---|---|
| mmap (default), r473 dev commit | 1,454 MiB | `e4590df507bd` |
| `MTMD_MMAP=0` (read path) | 2,319 MiB | `e4590df507bd` |
| r509 cut, in the stacked smoke test (2026-12-13) | 1,411 MiB | `e4590df507bd` |

Encode time unchanged.

**Not run:** the misalignment fallback; a cold first image after the page cache dropped the file (it is re-read from
disk, ~0.9 GB here); macOS; a GPU-offloaded projector (not affected: different buffer type).

## Variables

| variable | default | class | what it does |
|---|---|---|---|
| `MTMD_MMAP` | on | kill switch | `0` = read the weights into memory, as in r513 |

The log line that reports the mapping is an mtmd INFO line, which the server filters at default verbosity; RssAnon
is the visible evidence.

## Credit

Patch author: Andrew Ward `<1795310+ioctlLR@users.noreply.github.com>` (the `From:` line), with
`Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
