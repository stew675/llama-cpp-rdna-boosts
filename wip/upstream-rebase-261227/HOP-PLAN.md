# HOP-PLAN — the 39 upstream commits, split into 4 climbs
Computed 2026-12-27 from `git log --reverse 9c6a37dab..96585a55b` and per-commit overlap with the
delivery's 1 519 touched files. Commit numbers are ordinals in that ordered list;
[`HOP-PLAN.tsv`](HOP-PLAN.tsv) carries the shas and `tools/hop.sh` takes shas.
Carry ranges are written `prev_hop_last..this_hop_last` (git exclusive-left). HOP-1 left end is old base
`9c6a37dab`. Boundaries may move earlier if a session runs out of budget or hits a structural stop.
| hop | commits | carry range | risk / focus | re-cut |
|---|---:|---|---|---|
| **HOP-1** | 15 | `9c6a37dab..e7f360d90` | warm-up: CPU/OpenCL/SYCL/Vulkan additive commits, server videos, gemma4 split fix; one vulkan shader union | - |
| **HOP-2** | 14 | `e7f360d90..3c13a6e30` | SYCL/OpenCL/Vulkan, granite residual skip, `--moe-cache-fit` fix, Vulkan MMVQ, CUDA strided-batched GEMM (mm.cu + gemm test) | - |
| **HOP-3** | 4 | `3c13a6e30..fd36a77cf` | **spine**: CUDA skinny mul_mat; **BF16 activations `--act-type bf16` (20 shared)**; nvcc unroll workaround (5 FA/mmvf); sampling top-k from logits (3 shared) | likely structural stop at fa786e7e9 |
| **HOP-4** | 6 | `fd36a77cf..96585a55b` | SYCL/GDN/OpenCL cleanup to the snapshot tip | REQUIRED (final re-cut) |

## HOP-1 — ordinals #1–#15 (`9c6a37dab..e7f360d90`)

**Risk / focus:** warm-up: CPU/OpenCL/SYCL/Vulkan additive commits, server videos, gemma4 split fix; one vulkan shader union

| # | commit | ovl | subject |
|---:|---|---:|---|
| 1 | `307b5013a` | 0 | ggml-cpu(riscv): use explicit RMM rounding in quantize_row_q8_0 and quantize_row_q8_1 (#35399) |
| 2 | `0fd7adf8e` | 0 | ggml-cpu : use fused multiply-add in q4_K_q8_K NEON i8mm path to match SVE (#33543) |
| 3 | `b3c478156` | 1 | opencl : add F32 POOL_2D support (#35763) |
| 4 | `830f776cd` | 1 | opencl: support q8_0 get rows (#32204) |
| 5 | `6db905fd7` | 2 | server : read videos with vllm-d3 in /v1/systemone (#35240) |
| 6 | `237d04487` | 2 | sycl: F16-KV and re-tiled Q8_0 decode arms for fattn-dpas on Xe2 (#32486) |
| 7 | `4d2408eae` | 0 | sycl: fix local memory size in SOFT_MAX (#35708) |
| 8 | `5090ef288` | 0 | opencl : add CONV_3D GMEM bin kernel (#32269) |
| 9 | `54fa06524` | 0 | gemma4: keep per-layer input embeddings contiguous for multi-device splits (#31793) |
| 10 | `0376b39f9` | 0 | opencl : use subgroups for 128-wide max pooling (#35794) |
| 11 | `db5c03862` | 1 | vulkan: cast bfloat16_t to float in flash_attn_cm1.comp (#35710) |
| 12 | `26d4e0308` | 0 | opencl: optimization of Qwen4 prefill and narrow-batch matmuls on Adreno GPUs (#35464) |
| 13 | `4e9399330` | 1 | opencl : add F32 POOL_1D support (#35878) |
| 14 | `b65472f40` | 0 | sycl: pack short rows into one work-group for contiguous CONCAT along dimension 0 (#35253) |
| 15 | `e7f360d90` | 2 | sycl: XMX enablement 4/4 - Dense enablement for on-line dequant (#32750) |

## HOP-2 — ordinals #16–#29 (`e7f360d90..3c13a6e30`)

**Risk / focus:** SYCL/OpenCL/Vulkan, granite residual skip, `--moe-cache-fit` fix, Vulkan MMVQ, CUDA strided-batched GEMM (mm.cu + gemm test)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 16 | `5595b906d` | 2 | sycl: Add kv_rows support for GGML_OP_FLASH_ATTN_EXT on SYCL (#33487) |
| 17 | `525dba565` | 0 | sycl: wrap the sequence index in the FA mask scan for shared masks (#35355) |
| 18 | `c0d851d55` | 1 | sycl: remove the buffer reset hook (#35122) |
| 19 | `9835ebd03` | 0 | sycl: enable XMX ESIMD kernels on Panther Lake and Wildcat Lake (#35073) |
| 20 | `358311e5f` | 1 | models(granite): skip residual scale = 1.0f (#35790) |
| 21 | `a08d6ab72` | 0 | vulkan: use one subgroup reduction per token in GATED_DELTA_NET (#35618) |
| 22 | `69018f952` | 1 | sycl: use DPAS for F16 KV decode on Xe2 at head size 128 (#35447) |
| 23 | `3bc92c891` | 1 | common : fix --moe-cache-fit giving up early (#35961) |
| 24 | `5ddea817b` | 0 | opencl : avoid direct clCreateBufferWithProperties call in Conv3D_GMEM (#35899) |
| 25 | `cda1baf93` | 0 | sycl: decode IQ4_NL/IQ4_XS codes with bit logic instead of a table (#35201) |
| 26 | `3aac6b710` | 1 | SYCL: copy same-device tensors with a plain memcpy (#35865) |
| 27 | `a7309679f` | 1 | vulkan: implement mmvq for iq2_xxs, iq2_xs, iq2_s, iq3_xxs, iq3_s and iq4_nl (#34121) |
| 28 | `b9ecced53` | 1 | sycl: overlap K/V staging with compute in the DPAS decode FA kernel (#34832) |
| 29 | `3c13a6e30` | 2 | CUDA: use strided batched GEMM for MUL_MAT broadcast across dim 3 (#35989) |

## HOP-3 — ordinals #30–#33 (`3c13a6e30..fd36a77cf`)

**Risk / focus:** **spine**: CUDA skinny mul_mat; **BF16 activations `--act-type bf16` (20 shared)**; nvcc unroll workaround (5 FA/mmvf); sampling top-k from logits (3 shared)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 30 | `c75707e2f` | 2 | CUDA: add mul_mat kernels for skinny matrices at few columns (#36014) |
| 31 | `fa786e7e9` | 20 | llama : opt-in BF16 activations (`--act-type bf16`) (#33975) |
| 32 | `a83f1919f` | 5 | CUDA: workaround for unroll bug in nvcc <= 12.6 (#36042) |
| 33 | `fd36a77cf` | 3 | sampling: take top-k candidates straight from the logits when possible (#32458) |

## HOP-4 — ordinals #34–#39 (`fd36a77cf..96585a55b`)

**Risk / focus:** SYCL/GDN/OpenCL cleanup to the snapshot tip

| # | commit | ovl | subject |
|---:|---|---:|---|
| 34 | `4eb33e71b` | 1 | sycl: support non-contiguous inputs in ARGMAX, CROSS_ENTROPY_LOSS and unary ops (#35770) |
| 35 | `4c6c272c6` | 0 | sycl: fuse the conv window when the state is read from the cache (#35866) |
| 36 | `b8f8ff2d6` | 1 | sycl: zero tensors without GGML_TENSOR_FLAG_COMPUTE in comm_allreduce_tensor (#35716) |
| 37 | `6ef95e020` | 2 | sycl: gdn fused prefill optimization (#35005) |
| 38 | `27f9abaa5` | 1 | sycl: add GGML_SYCL_DNN_DETERMINISTIC to request oneDNN deterministic matmul (#35259) |
| 39 | `96585a55b` | 0 | opencl : fix build with GGML_OPENCL_USE_ADRENO_KERNELS=OFF (#36000) |

