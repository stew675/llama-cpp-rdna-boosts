# LAYER-MAP-TABLES — the measured file/symbol assignment (GENERATED, do not edit)
Regenerate: `python3 measure.py && python3 render_map.py`.  Owner layer per file, and the
delivery symbols each layer owns (a symbol's layer is its defining file's layer, overridden by
`LAYER-RULES.tsv` where the code belongs to another layer, and by the "lowest layer that reads it"
rule for env vars / CLI options — `LAYER-MAP.md` §2).

## F0 — ggml core plumbing  (34 files: 1 owned TUs, 33 upstream files with seams, 0 deleted; 132 symbols)
**Owned TUs (1).**

```
tests/test-backend-meta-plan.cpp   # Meta split-state plan oracle
```
**Upstream files with seams (33, by directory).**

| dir | files | seam layers |
|---|---:|---|
| `ggml/src/` | 5 | F1 F2 F3 F5 F6 |
| `ggml/include/` | 4 | F1 F3 F5 F6 |
| `ggml/src/ggml-vulkan/` | 3 |  |
| `tests/` | 3 |  |
| `ggml/src/ggml-virtgpu/` | 2 |  |
| `ggml/src/ggml-vulkan/vulkan-shaders/` | 2 |  |
| `ggml/` | 1 |  |
| `ggml/cmake/` | 1 |  |
| `ggml/src/ggml-blas/` | 1 |  |
| `ggml/src/ggml-cann/` | 1 |  |
| `ggml/src/ggml-et/` | 1 |  |
| `ggml/src/ggml-hexagon/` | 1 |  |
| `ggml/src/ggml-metal/` | 1 |  |
| `ggml/src/ggml-opencl/` | 1 |  |
| `ggml/src/ggml-openvino/` | 1 |  |
| `ggml/src/ggml-rpc/` | 1 | F1 |
| `ggml/src/ggml-sycl/` | 1 |  |
| `ggml/src/ggml-webgpu/` | 1 |  |
| `ggml/src/ggml-zdnn/` | 1 |  |
| `ggml/src/ggml-zendnn/` | 1 |  |

*Contended (more than one block touches it), file by file:*

| file | blocks | seam layers |
|---|---|---|
| `ggml/src/ggml-backend-meta.cpp` | 00,0300,09,10,11,12,13,14,15 | F1,F3,F5,F6 |
| `ggml/src/ggml.c` | 03,05,09,10,11,12,14 | F2,F3,F5 |
| `ggml/include/ggml.h` | 03,05,10,11,12,14 | F1,F3,F5,F6 |
| `ggml/include/ggml-backend.h` | 0300,09,12,14,15 | F1,F3,F6 |
| `ggml/src/ggml-backend.cpp` | 09,10,11,12,15 | F1,F3,F6 |
| `tests/CMakeLists.txt` | 02,06,09,11,13 |  |
| `ggml/src/ggml-alloc.c` | 00,09,10,12 |  |
| `ggml/src/ggml-backend-impl.h` | 09,10,12,15 | F1,F3 |
| `ggml/include/ggml-alloc.h` | 09,10,12 | F1 |
| `ggml/include/ggml-rpc.h` | 11,12,14 |  |
| `ggml/src/ggml-rpc/ggml-rpc.cpp` | 09,12,15 | F1 |

## F1 — CUDA backend scaffolding  (37 files: 14 owned TUs, 23 upstream files with seams, 0 deleted; 320 symbols)
**Owned TUs (14).**

```
ggml/src/ggml-cuda/allreduce-hip.cu   # the hybrid all-reduce (transport)
ggml/src/ggml-cuda/cpy-batch.cu   # batched copy
ggml/src/ggml-cuda/cpy-batch.cuh
ggml/src/ggml-cuda/ggml-cuda-arena.cu   # arena accounting
ggml/src/ggml-cuda/ggml-cuda-arena.cuh
ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cu   # the h2d-gbps + cache hook surface
ggml/src/ggml-cuda/ggml-cuda-moe-cache-hooks.cuh
ggml/src/ggml-cuda/ggml-cuda-slab.cu   # slab: the staging foundation every family calls down into
ggml/src/ggml-cuda/ggml-cuda-vmm-region.cu   # VMM region/pool
ggml/src/ggml-cuda/ggml-cuda-vmm-region.h
ggml/src/ggml-cuda/ggml-cuda-vmm.h
ggml/src/ggml-cuda/kv-pool.cu   # the per-context KV/arena pool
ggml/src/ggml-cuda/kv-pool.cuh
ggml/src/ggml-cuda/wddm-mem.cu   # Windows memory accounting
```
**Upstream files with seams (23, by directory).**

| dir | files | seam layers |
|---|---:|---|
| `ggml/src/ggml-cuda/` | 10 | F2 F3 F4 F6 |
| `ggml/src/ggml-cpu/` | 5 |  |
| `ggml/src/ggml-cuda/vendors/` | 2 |  |
| `ggml/include/` | 1 | F0 |
| `ggml/src/ggml-cpu/amx/` | 1 |  |
| `ggml/src/ggml-cpu/arch/x86/` | 1 |  |
| `ggml/src/ggml-cpu/llamafile/` | 1 |  |
| `ggml/src/ggml-cpu/spacemit/` | 1 |  |
| `ggml/src/ggml-hip/` | 1 |  |

*Contended (more than one block touches it), file by file:*

| file | blocks | seam layers |
|---|---|---|
| `ggml/src/ggml-cuda/ggml-cuda.cu` | 00,01,02,04,05,06,07,08,09,10,11,12,14,15,17 | F2,F3,F4,F6 |
| `ggml/src/ggml-cuda/common.cuh` | 04,07,08,09,10,11,17 | F2,F3 |
| `ggml/src/ggml-cpu/ggml-cpu.cpp` | 09,11,12,14,15 |  |
| `ggml/src/ggml-cpu/ggml-cpu.c` | 11,12,14 |  |
| `ggml/src/ggml-cpu/ops.cpp` | 05,08,11 |  |
| `ggml/src/ggml-cuda/vendors/hip.h` | 00,09,14 |  |
| `ggml/src/ggml-hip/CMakeLists.txt` | 05,09,11 |  |
| `ggml/src/ggml-cuda/allreduce.cu` | 01,10 |  |
| `ggml/src/ggml-cuda/cpy.cu` | 10,14 |  |
| `ggml/src/ggml-cuda/graph.cuh` | 09,10 |  |
| `ggml/src/ggml-cuda/vendors/musa.h` | 00,09 |  |

## F2 — quantize / dispatch API  (24 files: 7 owned TUs, 17 upstream files with seams, 0 deleted; 94 symbols)
**Owned TUs (7).**

```
ggml/src/ggml-cuda/mmf32.cu   # the F32 GEMM that claims hipBLASLt's shapes
ggml/src/ggml-cuda/mmf32.cuh
ggml/src/ggml-cuda/mmvq-rdna-params.cuh
ggml/src/ggml-cuda/mmvq-rdna.cuh   # the MODEL SEAM (RDNA policy, returns 0)
ggml/src/ggml-cuda/mmvq-vecdot.cuh
ggml/src/ggml-cuda/mmvq-wmma.cu   # the opt-in MMVQ WMMA arm
ggml/src/ggml-cuda/mmvq-wmma.cuh
```
**Upstream files with seams (17, by directory).**

| dir | files | seam layers |
|---|---:|---|
| `ggml/src/ggml-cuda/` | 16 | F3 F4 |
| `tests/` | 1 |  |

*Contended (more than one block touches it), file by file:*

| file | blocks | seam layers |
|---|---|---|
| `ggml/src/ggml-cuda/mmq.cu` | 06,07,08,10,14 | F3,F4 |
| `ggml/src/ggml-cuda/mmvq.cu` | 07,08,09,10,17 | F3,F4 |
| `ggml/src/ggml-cuda/mmid.cu` | 00,06,08,14 | F3 |
| `ggml/src/ggml-cuda/mmvq.cuh` | 08,09,10 | F3 |
| `ggml/src/ggml-cuda/dequantize.cuh` | 05,17 |  |
| `ggml/src/ggml-cuda/mmf.cu` | 06,08 | F3 |
| `ggml/src/ggml-cuda/mmid.cuh` | 06,14 |  |
| `ggml/src/ggml-cuda/mmq-vec-dot.cuh` | 07,08 |  |
| `ggml/src/ggml-cuda/mmq.cuh` | 08,10 | F3 |
| `ggml/src/ggml-cuda/mmvf.cu` | 07,10 | F3,F4 |
| `ggml/src/ggml-cuda/quantize.cuh` | 08,10 | F3 |

## F3 — kernel families  (389 files: 327 owned TUs, 38 upstream files with seams, 24 deleted; 719 symbols)
**Owned TUs (327).**

```
ggml/src/ggml-cuda/fattn-qsa.cu   # the QSA attention family
ggml/src/ggml-cuda/fattn-qsa.cuh
ggml/src/ggml-cuda/fattn-qsa3.cu
ggml/src/ggml-cuda/fattn-rdna.cuh   # the RDNA tile/mma policy header
ggml/src/ggml-cuda/fattn-tile-gqa6-fold.cuh   # the padded GQA-6 fold (block 05)
ggml/src/ggml-cuda/gated_delta_net_chunked.cu   # GDN chunked prefill
ggml/src/ggml-cuda/gated_delta_net_chunked.cuh
ggml/src/ggml-cuda/gated_delta_net_chunked_bf16.cu
ggml/src/ggml-cuda/gated_delta_net_chunked_bf16_gfx11.cu
ggml/src/ggml-cuda/gdn-conv-store.cu
ggml/src/ggml-cuda/gdn-conv-store.cuh
ggml/src/ggml-cuda/gdn-conv.cu   # GDN conv (with the vendored radiance kernels)
ggml/src/ggml-cuda/gdn-conv.cuh
ggml/src/ggml-cuda/gtt-expert-store.cu   # the UMA GTT store/arena
ggml/src/ggml-cuda/gtt-expert-store.cuh
ggml/src/ggml-cuda/hc-mix.cu
ggml/src/ggml-cuda/hc-mix.cuh
ggml/src/ggml-cuda/hyperconn.cu   # qwen4exp hyper-connection kernels
ggml/src/ggml-cuda/hyperconn.cuh
ggml/src/ggml-cuda/indexer-score.cu
ggml/src/ggml-cuda/indexer-score.cuh
ggml/src/ggml-cuda/indexer-topk.cu
ggml/src/ggml-cuda/indexer-topk.cuh
ggml/src/ggml-cuda/mmb.cu   # the MMB quantized prefill GEMM family
ggml/src/ggml-cuda/mmb.cuh
ggml/src/ggml-cuda/mmvq-ksplit-body.inc   # the GDN ksplit epilogue body
ggml/src/ggml-cuda/mmvq-moe.cu   # the routed decode family
ggml/src/ggml-cuda/mmvq-moe.cuh
ggml/src/ggml-cuda/moe-expert-cache.cu   # the expert-cache engine (host-resident MoE)
ggml/src/ggml-cuda/moe-expert-cache.h
ggml/src/ggml-cuda/norm-gated.cu
ggml/src/ggml-cuda/norm-gated.cuh
ggml/src/ggml-cuda/ple-conv.cu
ggml/src/ggml-cuda/ple-conv.cuh
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-band-fetch-ahead-ncols1_4-ncols2_8-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-band-fetch-ahead-ncols1_8-ncols2_8-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-band-wide-fetch-ahead-ncols1_8-ncols2_8-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-band-wide-ncols1_8-ncols2_8-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_16-dkq192-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_16-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_32-dkq320-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_32-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq192-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_16-dkq192-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_16-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_32-dkq320-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_32-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq192-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_16-dkq192-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_16-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq192-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq576-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq112-dv112.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq128-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq192-dv128.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq256-dv256.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq40-dv40.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq512-dv512.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq64-dv64.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq72-dv72.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq80-dv80.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8-dkq96-dv96.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-gqa6-fold-dkq256-dv256-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq112-dv112-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq128-dv128-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq192-dv128-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq256-dv256-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-bf16-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-f16-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-f8_e4m3-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-bf16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-f16.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-f8_e4m3.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-q4_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-q4_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-q5_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-q5_1.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-iq4_nl-q8_0.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q4_0-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q4_1-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q5_0-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q5_1-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/template-instances/fattn-vec-instance-q8_0-iq4_nl.cu   # FA/MMQ/MMF instantiations: instances, not families
ggml/src/ggml-cuda/tq.cu   # TQ1_0/TQ2_0 ternary + its fusor
ggml/src/ggml-cuda/tq.cuh
ggml/src/ggml-moe-weighted-reduction.h   # the MoE weighted-reduction contract
tests/test-logits-width-probe.cpp   # the width-purity oracle (ACCEPTANCE arm 8)
tests/test-recurrent-state-depth.cpp   # the GDN state-depth oracle
```
**Upstream files with seams (38, by directory).**

| dir | files | seam layers |
|---|---:|---|
| `ggml/src/ggml-cuda/` | 30 | F4 |
| `ggml/src/ggml-cuda/template-instances/` | 6 |  |
| `src/` | 1 | F5 |
| `tests/` | 1 | F2 |

*Contended (more than one block touches it), file by file:*

| file | blocks | seam layers |
|---|---|---|
| `tests/test-backend-ops.cpp` | 03,04,05,07,08,10,11 | F2 |
| `ggml/src/ggml-cuda/norm.cu` | 08,09,10,11 |  |
| `ggml/src/ggml-cuda/norm.cuh` | 08,09,10,11 |  |
| `ggml/src/ggml-cuda/fattn-common.cuh` | 00,05,10 |  |
| `ggml/src/ggml-cuda/fattn-mma-f16.cuh` | 04,05,10 |  |
| `ggml/src/ggml-cuda/fattn-tile.cuh` | 04,05,10 |  |
| `ggml/src/ggml-cuda/fattn.cu` | 04,05,10 |  |
| `ggml/src/ggml-cuda/template-instances/generate_cu_files.py` | 05,08,12 |  |
| `ggml/src/ggml-cuda/convert.cu` | 05,17 |  |
| `ggml/src/ggml-cuda/dsv4-hc.cu` | 10,11 |  |
| `ggml/src/ggml-cuda/fattn-tile.cu` | 04,05 |  |
| `ggml/src/ggml-cuda/fattn-vec.cuh` | 05,10 |  |
| `ggml/src/ggml-cuda/gated_delta_net.cu` | 03,10 |  |
| `ggml/src/ggml-cuda/getrows.cu` | 08,17 |  |
| `ggml/src/ggml-cuda/moe-weighted-reduction.cu` | 08,10 |  |
| `ggml/src/ggml-cuda/moe-weighted-reduction.cuh` | 08,10 |  |
| `ggml/src/ggml-cuda/rope.cu` | 04,10 |  |
| `ggml/src/ggml-cuda/set-rows.cu` | 08,10 |  |
| `ggml/src/ggml-cuda/top-k.cu` | 00,10 |  |
| `ggml/src/ggml-cuda/topk-moe.cu` | 08,10 |  |
| `ggml/src/ggml-cuda/unary.cu` | 08,10 |  |
| `ggml/src/ggml-cuda/unary.cuh` | 08,10 |  |

**Deleted (24)** — the delivery removes these; the symbol-set check must
treat them as intentional, not as a drop:

```
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_1-ncols2_8.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_1.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_2.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_16-ncols2_4.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_4.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_2-ncols2_8.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_1.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_32-ncols2_2.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_2.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_4.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_4-ncols2_8.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_64-ncols2_1.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_1.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_2.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_4.cu
ggml/src/ggml-cuda/template-instances/fattn-mma-f16-instance-ncols1_8-ncols2_8.cu
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq320-dv256.cu
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq40-dv40.cu
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq512-dv512.cu
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq576-dv512.cu
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq64-dv64.cu
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq72-dv72.cu
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq80-dv80.cu
ggml/src/ggml-cuda/template-instances/fattn-tile-instance-dkq96-dv96.cu
```

## F4 — the fusion extension  (3 files: 3 owned TUs, 0 upstream files with seams, 0 deleted; 43 symbols)
**Owned TUs (3).**

```
ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu   # the ordering TU (decision D-A: the arms live with their families, not here)
ggml/src/ggml-cuda/ggml-cuda-try-fuse.cuh
tests/test-fusion-gate-beta-multiseq.cpp   # the beta-chain fusion gate (F4's own)
```

## F5 — model / loader / graph / context  (55 files: 4 owned TUs, 51 upstream files with seams, 0 deleted; 187 symbols)
**Owned TUs (4).**

```
src/llama-lazy-reader.cpp   # the lazy loader (block 11)
src/llama-lazy-reader.h
tests/test-lazy-reader.cpp
tests/test-mtp-draft-vocab.cpp
```
**Upstream files with seams (51, by directory).**

| dir | files | seam layers |
|---|---:|---|
| `src/` | 38 | F0 F1 F3 F4 F6 |
| `src/models/` | 10 | F3 F4 F6 |
| `tests/` | 2 |  |
| `include/` | 1 | F0 F6 |

*Contended (more than one block touches it), file by file:*

| file | blocks | seam layers |
|---|---|---|
| `src/llama-context.cpp` | 00,02,03,0300,05,09,10,11,12,13,14 | F0,F1,F3,F6 |
| `src/llama-model.cpp` | 00,02,03,0300,09,10,11,12,13,14 | F1,F3,F6 |
| `include/llama.h` | 00,02,0300,05,09,12,13,14 | F0,F6 |
| `src/llama-context.h` | 02,05,09,10,12,13,14 | F0,F1,F3,F6 |
| `src/llama-model.h` | 02,09,10,11,12,13,14 | F1,F3,F6 |
| `src/llama-cparams.h` | 02,05,09,12,13,14 | F6 |
| `src/llama-graph.cpp` | 03,05,10,11,12,13 | F1,F3,F4,F6 |
| `src/llama-graph.h` | 00,03,05,10,12,13 | F1,F3,F4,F6 |
| `src/llama-model-loader.cpp` | 00,09,11,12,14,15 | F0,F6 |
| `src/llama-model-loader.h` | 00,09,11,12,14,15 | F0,F6 |
| `src/llama-ext.h` | 02,09,10,12,14 |  |
| `src/llama-kv-cache.cpp` | 05,09,11,12,14 | F1,F6 |
| `src/llama.cpp` | 00,0300,09,11,12 |  |
| `src/llama-kv-cache.h` | 05,11,12,14 | F1,F6 |
| `src/llama-memory-hybrid-idx.cpp` | 03,11,12,14 |  |
| `src/llama-memory-hybrid-idx.h` | 03,11,12,14 |  |
| `src/models/qwen4exp.cpp` | 11,12,13,14 | F3,F4,F6 |
| `src/llama-memory-hybrid.cpp` | 03,12,14 | F6 |
| `src/llama-memory-hybrid.h` | 03,12,14 | F6 |
| `src/llama-memory-recurrent.cpp` | 00,03,11 | F6 |
| `src/llama-mmap.cpp` | 00,09,14 | F6 |
| `src/llama-mmap.h` | 00,09,14 | F6 |
| `src/CMakeLists.txt` | 00,11 |  |
| `src/llama-batch.cpp` | 00,12 |  |
| `src/llama-kv-cells.h` | 05,12 |  |
| `src/llama-memory-hybrid-iswa.cpp` | 03,12 |  |
| `src/llama-memory-hybrid-iswa.h` | 03,12 |  |
| `src/llama-memory.h` | 12,14 | F6 |
| `src/llama-quant.cpp` | 00,09 |  |
| `src/llama-sampler.cpp` | 00,12 | F6 |
| `src/models/dflash.cpp` | 0300,12 | F3,F4,F6 |
| `src/models/dflash2.cpp` | 0300,12 | F3,F4,F6 |
| `src/models/models.h` | 11,12 | F3,F4,F6 |
| `tests/test-llama-archs.cpp` | 11,12 |  |

## F6 — runtime features  (26 files: 5 owned TUs, 21 upstream files with seams, 0 deleted; 95 symbols)
**Owned TUs (5).**

```
common/draft-reserve.cpp   # the draft-reserve split
common/draft-reserve.h
common/speculative-adaptive.h
tests/test-spec-type-exclusion.cpp
tests/test-speculative-adaptive.cpp
```
**Upstream files with seams (21, by directory).**

| dir | files | seam layers |
|---|---:|---|
| `common/` | 9 |  |
| `tools/server/` | 7 |  |
| `examples/speculative-simple/` | 1 |  |
| `tests/` | 1 |  |
| `tools/cli/` | 1 |  |
| `tools/llama-bench/` | 1 |  |
| `tools/server/tests/unit/` | 1 |  |

*Contended (more than one block touches it), file by file:*

| file | blocks | seam layers |
|---|---|---|
| `common/arg.cpp` | 00,02,0300,07,09,11,12,13,14,15,16 |  |
| `common/common.cpp` | 02,03,05,07,09,12,13,14 |  |
| `common/speculative.cpp` | 00,02,03,05,09,12,13,14 |  |
| `common/common.h` | 02,07,09,12,13,14,16 |  |
| `tools/llama-bench/llama-bench.cpp` | 00,09,12,14 |  |
| `tools/server/server-context.cpp` | 02,10,12,16 |  |
| `common/fit.cpp` | 0300,09,14 |  |
| `common/speculative.h` | 02,09,14 |  |
| `examples/speculative-simple/speculative-simple.cpp` | 02,09 |  |
| `tools/server/server-slot-sched.cpp` | 12,16 |  |
| `tools/server/server-slot-sched.h` | 12,16 |  |

## F7 — docs + catalogues + generated docs  (6 files: 0 owned TUs, 6 upstream files with seams, 0 deleted; 0 symbols)
**Upstream files with seams (6, by directory).**

| dir | files | seam layers |
|---|---:|---|
| `docs/` | 3 |  |
| `tools/cli/` | 1 | F6 |
| `tools/completion/` | 1 | F6 |
| `tools/server/` | 1 | F6 |

*Contended (more than one block touches it), file by file:*

| file | blocks | seam layers |
|---|---|---|
| `tools/cli/README.md` | 00,02,16 | F6 |
| `tools/completion/README.md` | 00,02,16 | F6 |
| `tools/server/README.md` | 00,02,16 | F6 |
