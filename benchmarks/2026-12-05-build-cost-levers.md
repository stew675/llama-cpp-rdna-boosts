# Build-cost levers measured (TODO #418), 2026-12-05

Box: Ryzen 9800X3D (8C/16T), ccache 65 % hit rate, ROCm 10.2 line. Nothing here is a delivery change on its own;
it closes the *measurements* `TODO` #418 asks for so the row can be retired with numbers instead of intent.

## The levers #418 lists, and where each stands

| # | lever | verdict |
|---|---|---|
| 1 | prune the `fattn-mma-f16-instance` tiling axis (21 `ncols1/ncols2` shapes per K/V pair) | **already at the reachable set — nothing to prune.** See below |
| 2 | `-G Ninja` / `.dockerignore` | done earlier (r401 and 2026-12-01); `ninja` only when the base image has it |
| 3 | collapse `light` + `server` into one runtime target | **done** (r402): `full` is the only published image, `light`/`server` buildable on request |
| 4 | measure `GGML_CPU_ALL_VARIANTS=ON` | **measured, and it is FORCED, not a choice** — see below |
| 5 | ship `rocblas/library` for every arch | the runtime stage is `FROM rocm/dev-ubuntu-*`, which carries `rocblas` + its `Tensile` archives for the distro's arch list; nothing to add |

## Lever 1 — the tiling axis is already reachability-pruned

`generate_cu_files.py` writes one TU per `(ncols, ncols2)` with `ncols1 = ncols/ncols2`, `ncols ∈ {8,16,32,64}` per
K/V pair, and skips `ncols2` per head size. Enumerating what the dispatch can actually instantiate
(`ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2` + `switch_ncols1` + `switch_head_size` in `fattn.cu`):

| head (DKQ/DV) | path | selectable `(ncols1, ncols2)` | emitted by the generator |
|---|---|---|---|
| 40…128, 256, 512 (generic) | `ncols2` from `get_ncols2` capped at 8 | `ncols2 ∈ {1,2,4,8}` × `ncols1 ∈ {8,16,32,64}/ncols2` | **same set** (512 correctly omits `ncols2=1`: `switch_ncols2`'s `case 1` is `GGML_ABORT` for `DKQ > 256`) |
| 128, 256 | band-WMMA | `(2,8)`, `(4,8)`, 256 also `(8,8)` wide | `(1,2,4,8 × …)` plus these — subsets |
| 192 (DV 128) | straight to `switch_ncols1` | `ncols2 ∈ {8,16}`; `ncols1 ∈ {1,2,4,8}` for 8, `{1,2,4}` for 16 | **exactly** `ncols2 ∈ {8,16}` |
| 320 (DV 256) | `ncols2 = 32` only | `(1,32)`, `(2,32)` | **exactly** `ncols2 = 32`, `ncols ∈ {32,64}` |
| 576 (DV 512) | sparse / gqa-20 NVIDIA / `gqa%16` / else | `ncols2 ∈ {4,16,32}` | **exactly** those three |

So every emitted `(head, ncols1, ncols2)` is selectable, and every TU carries at least one reachable head. The
head-size `continue` rules *are* the reachability prune (`preserve.py`'s method), applied when the typed set was
introduced. The row's "1:1 compile-time" win does not exist on this base; what remains of the 21-shape axis is the
per-K/V-pair multiplier, which is a **packaging** decision (`#411`, closed r401/r404: the image ships five pairs, a
source build nine), not a build-time one.

**The other shape of the same question** (fewer TUs by merging heads back into one TU per `ncols2`) was NOT taken:
it needs a `DECL_FATTN_MMA_F16_CASE` grouping the delivery does not have, and upstream's own 21-TU-per-set form is
what the instance list, the `all` branch of `ggml_cuda_fattn_instances()` and `FATAL_ERROR` checks are written
against. Re-issue it as a new handle if a build-time reason ever appears.

## Lever 4 — `GGML_CPU_ALL_VARIANTS=ON` is forced by the per-arch image split

Upstream's CMake **rejects** `GGML_BACKEND_DL=ON` without `GGML_CPU_ALL_VARIANTS=ON`
(`ggml/src/CMakeLists.txt`: "GGML_BACKEND_DL requires GGML_CPU_ALL_VARIANTS"), and r401's one-`ggml-hip`-library-per-arch
image needs `GGML_BACKEND_DL` (that is how the per-arch `.so` is selected). So the pair is a single decision, and the
CPU portability comes bundled with the arch split.

Measured on this box (Release, `-j 14`, warm ccache; the image's config is the `ON` row):

| config | ggml-cpu objects | CPU-backend build |
|---|---:|---:|
| `GGML_BACKEND_DL=OFF`, `GGML_CPU_ALL_VARIANTS=OFF` (the delivery's local `build-rocm`) | **17** | **1.3 s** |
| `GGML_BACKEND_DL=ON`, `GGML_CPU_ALL_VARIANTS=ON` (the image) | **252** | **91.4 s** |

The extra 235 objects are the per-SIMD CPU variants (`libggml-cpu-{haswell,icelake,sapphirerapids,…}.so`). 91 s
against a ~12 min cold per-arch HIP compile is ~12 % of one arch's image cost, and it buys a CPU backend that runs on
a host whose SIMD level differs from the builder's — which matters for a container. **Conclusion: keep it; the cost
is measured and bounded, and it is not separable from the arch split.** A cold ccache scales both rows together.

## What is left of #418 after this

Nothing that shortens a build. The remaining items the row lists are the **arch matrix** (2-3 groups of <=6 arches
per image, so one arch can be rebuilt alone and each attempt is a fraction of the length) and the per-family image
split — both *packaging* shapes that need the worker watcher, `--prune` and the tag matrix changed together, and both
explicitly "let one arch be rebuilt alone / parallelise the day there is a second worker", i.e. not a compile-time win
on a single worker. The tiling prune written into the row is refuted above; the pair prune is `#411` (closed).
