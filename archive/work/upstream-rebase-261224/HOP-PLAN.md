# HOP-PLAN — the 143 upstream commits, split into 10 climbs

Computed 2026-12-24 from `git log --reverse 6a72ead81..9c6a37dab` and per-commit overlap with the
delivery's 1 519 touched files. Commit numbers are ordinals in that ordered list;
[`HOP-PLAN.tsv`](HOP-PLAN.tsv) carries the shas and `tools/hop.sh` takes shas.

Carry ranges are written `prev_hop_last..this_hop_last` (git exclusive-left). HOP-1's left end is
old base `6a72ead81`. Boundaries may move earlier if a session runs out of budget.

| hop | commits | ordinals | carry range | risk / focus | re-cut |
|---|---:|---|---|---|---|
| **HOP-1** | 15 | #1 … #15 | `6a72ead81..f9e6c2572` | warm-up: OpenCL/UI/vocab, MoE-cache warmup/fit, CUDA small-K (`mm-small-k.*`), runtime-version crash fix, server router eviction, meta graph_optimize forwarding | - |
| **HOP-2** | 15 | #16 … #30 | `f9e6c2572..8fc9d4a59` | **heavy**: `--kv-offload-dir` sparse-attention K/V mapped file (20 shared files: KV cache, hybrid memory, model, qwen4exp/nemochonk/dflash), DFlash2 cleanup, chat-dialect refactor, `~/.config/llama` path change, split host-weight copy naming, webgpu adapters | - |
| **HOP-3** | 15 | #31 … #45 | `8fc9d4a59..eab7ba7ff` | medium: `ssm_conv_state` token-tiling fusion, Vulkan Xe FA/multi-add, fused-op-probe ACCEL acceptance, minimax-01 validation, Vulkan get_rows | - |
| **HOP-4** | 15 | #46 … #60 | `eab7ba7ff..869eb9625` | **spine**: dp4a MMQ MMA data layout (11 shared), BF16 GDN decode fusions (7 shared), `--moe-cache-fit` DFlash draft contexts, meta compute-view rotation, IM2COL non-contiguous src0, Vulkan FA/get_rows | - |
| **HOP-5** | 14 | #61 … #74 | `869eb9625..e251ff1fd` | heavy: Vulkan FA fixes, hint injection for tools (8 shared: chat/server/common/arg), HIP staged small-row upload, MMVQ src1 grouping (7 shared: mmvq, ggml-cuda, tests) | - |
| **HOP-6** | 15 | #75 … #89 | `e251ff1fd..4ad6576f7` | heavy: Vulkan FP8 KV FA, inkling OUT_PROD depth mix (10 shared; delivery inkling fusions), software UE4M3/F8_E4M3 HIP decode, cuBLAS misaligned GEMM batched/OUT_PROD guards, server id_slot check | - |
| **HOP-7** | 15 | #90 … #104 | `4ad6576f7..50f577f42` | medium/heavy: CUMSUM segmenting, global-memory argsort (10 shared), NVFP4 MMVQ decode reuse, MoE shared-expert overlap with cache fills, **compute GLU in place** (`ggml-alloc`, `fusion.cu`, `gate-glu-inplace`), imatrix source guard, webgpu fixes | - |
| **HOP-8** | 15 | #105 … #119 | `50f577f42..8fc662071` | medium/heavy: webgpu tolerance/device-destroy, Vulkan FA shared-array alignment, OpenCL PAD_REFLECT_1D, **mtmd embeddings -> `llama_batch_ext`** (4 shared), HGGC backend add (11 shared) | - |
| **HOP-9** | 14 | #120 … #133 | `8fc662071..2227b5a97` | medium/heavy: trim unused FA ncols2 instances (4 shared FA/template/py), hex-gdn widening mul, DFlash target-feature gather, OpenCL warm cache, HGGC backend, **GLM-5.4 model family** (10 shared: arch/model/ext/quant/tests), plamo2 n_rot, Vulkan FA AMD driver | - |
| **HOP-10** | 10 | #134 … #143 | `2227b5a97..9c6a37dab` | final: **fuse soft_max sweeps** (3 shared + attention tests), Vulkan large-head cap/device-local, **skip startup mmap prefetch on host-resident MoE** (model/context), **server embeddings pool span API** (7 shared), mtmd pixtral/phonon, Haiku build; **FINAL re-cut + ladder** | REQUIRED (final) |

`REQUIRED` = structural stop / end-of-climb re-cut. The campaign carries until a required stop or the end.

---

## HOP-1 — ordinals #1–#15 (`336d4593b..f9e6c2572`)

**Risk / focus:** warm-up: OpenCL/UI/vocab, MoE-cache warmup/fit, CUDA small-K (`mm-small-k.*`), runtime-version crash fix, server router eviction, meta graph_optimize forwarding

| # | commit | ovl | subject |
|---:|---|---:|---|
| 1 | `336d4593b` | 0 | opencl : use output offset for Q5 noshuffle GEMM for Adreno (#35278) |
| 2 | `307e7ab8b` | 1 | opencl: add MUL_MAT_ID support for IQ experts, with an int8 dot prefill GEMM for iq4_xs (#34622) |
| 3 | `d0a75b311` | 0 | opencl: spread the decode GEMV workgroups over the resident slots (#35326) |
| 4 | `cf11ccf42` | 2 | Add MoE Cache Warmup (#35301) |
| 5 | `d106dbe71` | 1 | server : allocate VRAM for mmproj with --moe-cache-fit and --fit off (#35356) |
| 6 | `223a76a1f` | 4 | CUDA: add a mul_mat path for very small K (#35314) |
| 7 | `23bf97ce2` | 2 | CUDA : fix internal ops crash on older drivers, unify runtime and version handling (#35378) |
| 8 | `927f2a29a` | 0 | moe-cache : start documenting various environment variables (#35385) |
| 9 | `ca717f305` | 1 | ggml : forward graph_optimize through meta backend (#35367) |
| 10 | `00c5b836c` | 0 | cuda : fix nvcc build with GCC AMX intrinsics (#34991) |
| 11 | `7eac9b583` | 0 | convert : support both spellings of minicpm5moe arch (#35397) |
| 12 | `8aa63a888` | 3 | server : guard router requests against eviction and separate child cleanup from model status (#35268) |
| 13 | `38551e82b` | 1 | vocab : fix AFMOE, SUPERBPE, TINY_AYA and LAGUNA pre-tokenization (Laguna based on #30996 by @tkran2) (#35303) |
| 14 | `7a4bee930` | 0 | ui : share the search dialog chrome through Llama UI's SearchDialog (#35408) |
| 15 | `f9e6c2572` | 1 | vocab : split digits individually for DeepSeek LLM (#35304) |

## HOP-2 — ordinals #16–#30 (`7808291c8..8fc9d4a59`)

**Risk / focus:** **heavy**: `--kv-offload-dir` sparse-attention K/V mapped file (20 shared files: KV cache, hybrid memory, model, qwen4exp/nemochonk/dflash), DFlash2 cleanup, chat-dialect refactor, `~/.config/llama` path change, split host-weight copy naming, webgpu adapters

| # | commit | ovl | subject |
|---:|---|---:|---|
| 16 | `7808291c8` | 0 | ui : share one static code theme through Llama UI's code.css (#35413) |
| 17 | `20dfac565` | 20 | llama : keep the K/V of sparse attention layers in a mapped file (--kv-offload-dir) (#34174) |
| 18 | `f83b9eb48` | 0 | ci : add the OpenCL backend to the arm64 Vulkan Windows zip (#35327) |
| 19 | `58b4833a3` | 1 | llama : remove redundant DFlash2 copies and repeats (#35371) |
| 20 | `d6b5810cc` | 2 | vulkan: fix BF16 matmul CI regressions (#35244) |
| 21 | `5e6424ef9` | 1 | chat : token aware muse glimmer/spark parser (#35283) |
| 22 | `50283ac0e` | 3 | server : use the language of /v1/audio/transcriptions for Qwen3-ASR (#34309) |
| 23 | `91723fcb9` | 0 | convert : fix minicpm5moe leading_dense_block_count (#35450) |
| 24 | `3432cc9af` | 1 | moe-cache : avoid double-counting speculative pages on Apple (#34961) |
| 25 | `30b3543c9` | 2 | ggml: name split host weight copies <backend>#<weight>#s<split> (#34482) |
| 26 | `71cc0a444` | 0 | scripts : support standalone chat_template.jinja in get_chat_template.py (#35457) |
| 27 | `12e4ac331` | 2 | chat : refactor chat parsers into `common_chat_dialect` with reasoning effort caps (#35332) |
| 28 | `f685afc53` | 0 | docs : OpenCL quick start, devices, tested models and performance tips (#35445) |
| 29 | `a6e8ceb47` | 5 | common : keep user config in ~/.config/llama and llama's own files in ~/.llama (#35229) |
| 30 | `8fc9d4a59` | 1 | webgpu : expose all compatible adapters as separate devices (#34298) |

## HOP-3 — ordinals #31–#45 (`a803b44ea..eab7ba7ff`)

**Risk / focus:** medium: `ssm_conv_state` token-tiling fusion, Vulkan Xe FA/multi-add, fused-op-probe ACCEL acceptance, minimax-01 validation, Vulkan get_rows

| # | commit | ovl | subject |
|---:|---|---:|---|
| 31 | `a803b44ea` | 2 | opencl: support contiguous f32 leaky relu (#34465) |
| 32 | `7ccfbb8c0` | 0 | opencl : cache flash-attention programs on disk (#31484) |
| 33 | `35af7e78d` | 0 | opencl: preserve the global address space of Q4_K scales (#35252) |
| 34 | `3d945ca5d` | 0 | opencl: add MoE q4_1/q5_0/q5_1/q5_k dp4a bin kernels' host side changes (#33640) |
| 35 | `f7781eb6f` | 1 | opencl : follow view_src in Q4_0 and Q8_0 get_tensor (#35439) |
| 36 | `3f463db4e` | 1 | opencl : route Q4_0 and Q8_0 views through dequant-to-f16 in MUL_MAT (#35441) |
| 37 | `edd2b7084` | 0 | opencl: correct pointer casts after byte offsets in argsort (#35477) |
| 38 | `cbaade73f` | 2 | cuda : tile ssm_conv_state fusion along tokens for prompt batches (#34386) |
| 39 | `a1798caa4` | 0 | metal : remove MetalKit framework from ggml-metal (#34287) |
| 40 | `06a0bf671` | 1 | vulkan: enable the Xe flash attention prefill path on Alchemist dGPUs (#34423) |
| 41 | `62d758a5e` | 0 | convert : download sentencepiece and tiktoken files for --remote models (#35483) |
| 42 | `5f5071831` | 0 | gguf-py : fix Hugging Face dataset URL parsing and generation (#35499) |
| 43 | `f59b660b5` | 1 | llama : accept ACCEL devices for CPU layers in the fused op probe (#35519) |
| 44 | `a46f1ce76` | 0 | models: minimax-01: reject full_attention_interval=0 (divide-by-zero on GGUF load) (#35489) |
| 45 | `eab7ba7ff` | 1 | vulkan : enable multi_add fusion without RTE fp16 support (#34494) |

## HOP-4 — ordinals #46–#60 (`2cd6e67b0..869eb9625`)

**Risk / focus:** **spine**: dp4a MMQ MMA data layout (11 shared), BF16 GDN decode fusions (7 shared), `--moe-cache-fit` DFlash draft contexts, meta compute-view rotation, IM2COL non-contiguous src0, Vulkan FA/get_rows

| # | commit | ovl | subject |
|---:|---|---:|---|
| 46 | `2cd6e67b0` | 11 | CUDA: use mma data layout for dp4a MMQ (#35431) |
| 47 | `a5074439f` | 0 | ggml-cpu : Add SVE i8mm path for ggml_vec_dot_q8_0_q8_0 (#33545) |
| 48 | `127699c61` | 7 | cuda : BF16 for the gated delta net decode fusions (#34787) |
| 49 | `841b0c287` | 3 | fit : measure DFlash draft contexts, keep the draft ubatch in --moe-cache-fit (#35189) |
| 50 | `2335c5adf` | 0 | models: nemotron-h: reject ssm group_count=0 (divide-by-zero on GGUF load) (#35492) |
| 51 | `726e634cf` | 1 | ggml : rotate the meta compute views of buffers only used as sources (#35486) |
| 52 | `892a853fd` | 1 | CUDA: allow non contiguous src0 in IM2COL (#35469) |
| 53 | `152428f15` | 1 | opencl: one program per kernel where the compiler cannot hold several (Adreno A6x) (#30185) |
| 54 | `a17439940` | 0 | opencl: sparse flash attention for the n_kv_max hint (qwen4exp) (#35463) |
| 55 | `de66854b3` | 1 | opencl: look for the Adreno kernel library next to the backend first (#35471) |
| 56 | `e1061363c` | 0 | convert: fix GLM-4 eps and context length on HF-format checkpoints (#33780) |
| 57 | `a2f6dc2ca` | 1 | vulkan: add missing copy sync (#35202) |
| 58 | `7ce5c6d4c` | 0 | vulkan: keep views before their readers when placing an epilogue (#35448) |
| 59 | `f157f8687` | 1 | vulkan: skip spirv-opt on the NVIDIA driver (#35036) |
| 60 | `869eb9625` | 2 | vulkan: faster get_rows for short rows (#34419) |

## HOP-5 — ordinals #61–#74 (`477ff0439..e251ff1fd`)

**Risk / focus:** heavy: Vulkan FA fixes, hint injection for tools (8 shared: chat/server/common/arg), HIP staged small-row upload, MMVQ src1 grouping (7 shared: mmvq, ggml-cuda, tests)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 61 | `477ff0439` | 0 | vulkan: fix partial KV tiles in the coopmat1 flip flash attention (#35044) |
| 62 | `2d190d496` | 0 | convert : use one KV head for Falcon multi_query models (#35478) |
| 63 | `0da96df54` | 1 | docs: fix dead links in build, Android and ZenDNN docs (#35352) |
| 64 | `471dec17a` | 3 | vulkan: optimize FA for Linux Intel B70 (#35083) |
| 65 | `c755a7284` | 0 | gguf-py : handle trailing slashes in Hugging Face base model URLs (#35551) |
| 66 | `2bd161d32` | 8 | common : implement hint injection for tools (#33394) |
| 67 | `12dc2ba79` | 0 | common : honor JSON schema in the Kimi K2 chat parser (#35194) |
| 68 | `7106edaff` | 1 | HIP: batch small rows into staged upload chunks (#35322) |
| 69 | `1415ad311` | 1 | vulkan : use density gate for MUL_MAT_VEC_ID on non-coopmat2 devices (#27332) |
| 70 | `25dc00738` | 0 | vendor : update cpp-httplib-0.72.0 (#35133) |
| 71 | `feee865ca` | 1 | ui: keep Llama Chat's settings in ~/.config/llama/ui.json (#34711) |
| 72 | `1e7cca681` | 0 | gguf-py : honor general.license in metadata overrides (#35556) |
| 73 | `63cce872a` | 0 | gguf-py : reject identical input and output files in gguf-new-metadata (#35559) |
| 74 | `e251ff1fd` | 7 | CUDA: group MMVQ mat-vecs that share src1 (#34307) |

## HOP-6 — ordinals #75–#89 (`0c43cd025..4ad6576f7`)

**Risk / focus:** heavy: Vulkan FP8 KV FA, inkling OUT_PROD depth mix (10 shared; delivery inkling fusions), software UE4M3/F8_E4M3 HIP decode, cuBLAS misaligned GEMM batched/OUT_PROD guards, server id_slot check

| # | commit | ovl | subject |
|---:|---|---:|---|
| 75 | `0c43cd025` | 1 | llama-bench : avoid sign-extending UTF-8 bytes in escape_json (#35565) |
| 76 | `0267e56da` | 0 | gguf-hash : check for null gguf context on load failure (#35261) |
| 77 | `20ec61bb6` | 6 | vulkan: Add support for FP8 KV Flash Attention, including native fp8 matrix acceleration if supported (#35377) |
| 78 | `107750a25` | 2 | vulkan: add a mul_mat path for very small K (#35102) |
| 79 | `cbe12fcef` | 10 | inkling: use OUT_PROD for depth mix (#35255) |
| 80 | `5c9cd370b` | 0 | CUDA: optimize software UE4M3 and F8_E4M3 to fp32 decode on HIP (#33149) |
| 81 | `cde32d6b5` | 1 | opencl: support COL2IM_1D (#35542) |
| 82 | `e2bf721db` | 0 | opencl : make build_program_from_source_ex internal and cache remaining ops (#35535) |
| 83 | `b580dc116` | 1 | opencl: add CPY f32 -> q8_0/q4_0 for the KV cache shift, and 32-bit row index math in kernel_fwht (#35030) |
| 84 | `9fe57f753` | 1 | server : reject out-of-range id_slot in slot actions (#34510) (#34531) |
| 85 | `c3fb67248` | 1 | vulkan: submit more often on Qualcomm to stay under the GPU timeout (#35596) |
| 86 | `147ebbd51` | 1 | vulkan: one-warp mul_mat_id tiles for Adreno with cooperative matrix (#35601) |
| 87 | `15dd768f9` | 1 | openvino: CI fixes, multimodal, MoE and recurrent model updates. (#35655) |
| 88 | `00756dea4` | 2 | CUDA: avoid cublasGemmBatchedEx when batch pointers are not 16-byte aligned (#35567) |
| 89 | `4ad6576f7` | 1 | CUDA: avoid cublasSgemmBatched on misaligned OUT_PROD matrices (#35572) |

## HOP-7 — ordinals #90–#104 (`0dc183905..50f577f42`)

**Risk / focus:** medium/heavy: CUMSUM segmenting, global-memory argsort (10 shared), NVFP4 MMVQ decode reuse, MoE shared-expert overlap with cache fills, **compute GLU in place** (`ggml-alloc`, `fusion.cu`, `gate-glu-inplace`), imatrix source guard, webgpu fixes

| # | commit | ovl | subject |
|---:|---|---:|---|
| 90 | `0dc183905` | 0 | metal: fix misaligned matrix loads in mul_mm (#35659) |
| 91 | `a8c760a84` | 0 | convert : download tokenizer.jsonl for --remote models (#35645) |
| 92 | `6876fbd06` | 0 | ui: keep the quantizer badge visible during model downloads (#35665) |
| 93 | `d483d45c1` | 0 | convert : reject duplicate tensor names across shards (#35571) |
| 94 | `5fa6accd3` | 0 | skills : add test-backend-ops skill (#35251) |
| 95 | `b73db588e` | 1 | imatrix : guard collect_imatrix against ops without sources (#35666) |
| 96 | `d7d27617a` | 0 | jinja : implement str.isalnum() (#35654) |
| 97 | `0b144e87c` | 1 | webgpu: fix CI, destroy the device before the driver cleans up at exit (#35135) |
| 98 | `fb681a34c` | 0 | ui: refine reasoning and microphone controls (#35675) |
| 99 | `70138320c` | 0 | scripts : fix compare-llama-bench.py crash on JSON/JSONL/CSV input without --tool (#35669) |
| 100 | `9b63a3c5a` | 0 | scripts : accept fit_target and fit_min_ctx in compare-llama-bench.py --show (#35678) |
| 101 | `4aec11771` | 0 | metal : guard the bf16 tensor FA kernels with GGML_METAL_HAS_BF16 (#35077) |
| 102 | `636561b7e` | 0 | CUDA: split long CUMSUM rows into segments without CUB (#35545) |
| 103 | `532f04bf6` | 2 | HIP/CUDA: global memory argsort for rows wider than the shared memory (#35468) |
| 104 | `50f577f42` | 1 | vulkan: use larger mul_mat_vec workgroups for 8-bit and 16-bit weights on AMD RDNA3 (#35000) |

## HOP-8 — ordinals #105–#119 (`962e7fd9a..8fc662071`)

**Risk / focus:** medium/heavy: webgpu tolerance/device-destroy, Vulkan FA shared-array alignment, OpenCL PAD_REFLECT_1D, **mtmd embeddings -> `llama_batch_ext`** (4 shared), HGGC backend add (11 shared)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 105 | `962e7fd9a` | 3 | webgpu : fix ADD_ID binding aliasing, mul_mat vec4 alignment and nemochonk tolerance check (#35664) |
| 106 | `868803eb5` | 1 | ggml-cuda : use cuBLAS instead of MMQ based on ne11-analysis on sm_80 (#35247) |
| 107 | `24dd489d8` | 0 | HIP: reuse NVFP4 weight decoding across unrolled MMVQ columns (#35594) |
| 108 | `19941f014` | 1 | cuda : overlap MoE shared expert with in-graph cache fills in graph_optimize (#35512) |
| 109 | `fea8bb72b` | 3 | ggml: compute GLU in place (#34944) |
| 110 | `1e448e405` | 0 | ggml-et: propagate non-positive norm scale instead of early return (#34817) |
| 111 | `8e74468a1` | 0 | jinja : respect case_sensitive in sort, min, max, unique and dictsort (#35691) |
| 112 | `cc69a1f76` | 4 | server : move mtmd embeddings to llama_batch_ext directly (#35273) |
| 113 | `3d8048713` | 1 | webgpu: Fix CI, compute F32 MUL_MAT_ID and small K MUL_MAT in f32 instead of raising the tolerance (#35668) |
| 114 | `24cb04996` | 1 | webgpu: destroy every device at exit (#35703) |
| 115 | `77fe485d3` | 0 | docs : acknowledge more projects in README (#33732) |
| 116 | `122db2b14` | 0 | jinja : support count argument in string replace (#35652) |
| 117 | `d5a02350c` | 2 | vulkan: keep unused FA shared arrays 16-byte aligned (#35717) |
| 118 | `bbc3aab97` | 1 | opencl : fix startup with older Android drivers (#35515) |
| 119 | `8fc662071` | 2 | opencl: support PAD_REFLECT_1D (#35692) |

## HOP-9 — ordinals #120–#133 (`3829b077c..2227b5a97`)

**Risk / focus:** medium/heavy: trim unused FA ncols2 instances (4 shared FA/template/py), hex-gdn widening mul, DFlash target-feature gather, OpenCL warm cache, HGGC backend, **GLM-5.4 model family** (10 shared: arch/model/ext/quant/tests), plamo2 n_rot, Vulkan FA AMD driver

| # | commit | ovl | subject |
|---:|---|---:|---|
| 120 | `3829b077c` | 4 | CUDA: trim unused ncols2 FA instantiations (#35697) |
| 121 | `d3b8b1d7a` | 0 | hex-gdn: use widening multiply on qf16 add result in f16 output path (#34902) |
| 122 | `1d113fe07` | 2 | llama : gather DFlash target features on the target device (#35642) |
| 123 | `f8d1d48fd` | 0 | opencl : fix Adreno 830 invalid work-group size in q6_K tiled GEMM (#31485) |
| 124 | `d5805a310` | 1 | opencl : fix remaining warm program cache misses (#35699) |
| 125 | `fe3744d11` | 0 | ui: use the regular MCP sign-in for the Hugging Face MCP server (#35588) |
| 126 | `5f8595928` | 11 | ggml : add HGGC backend (#34899) |
| 127 | `b01ad2853` | 0 | ui: fix skip reasoning after a tool call (#35777) |
| 128 | `0e0a8c2e4` | 1 | vulkan: add Intel Xe2 int8 coopmat matmul support (#35560) |
| 129 | `29bf7a1b2` | 10 | models : add GLM-5.4 text support (#35707) |
| 130 | `3eb48dc7e` | 1 | model : set n_rot for plamo2 (#35789) |
| 131 | `7c3a2127f` | 1 | ggml-webgpu : support in-place split GLU (#35727) |
| 132 | `76bce6dbf` | 0 | chat : fix union-typed tool arguments in the Muse parser (#35590) |
| 133 | `2227b5a97` | 1 | vulkan: re-enable FA flip and q_in_regs on AMD proprietary driver 26.12.1+ (#35074) |

## HOP-10 — ordinals #134–#143 (`47bde17ba..9c6a37dab`)

**Risk / focus:** final: **fuse soft_max sweeps** (3 shared + attention tests), Vulkan large-head cap/device-local, **skip startup mmap prefetch on host-resident MoE** (model/context), **server embeddings pool span API** (7 shared), mtmd pixtral/phonon, Haiku build; **FINAL re-cut + ladder**

| # | commit | ovl | subject |
|---:|---|---:|---|
| 134 | `47bde17ba` | 1 | webgpu : implement cpy_tensor for device-to-device copy (#35549) |
| 135 | `e859fd9f5` | 1 | vocab : expand pre-tokenizer tests (#35714) |
| 136 | `e4b54f391` | 3 | ggml : fuse soft_max sweeps into fewer passes (#26468) |
| 137 | `6530e17ae` | 2 | vulkan : cap large-head scalar attention on the Qualcomm Android driver (#34727) |
| 138 | `2dea8bdc5` | 1 | Vulkan: Use device local memory on DGX and RTX Spark (#35049) |
| 139 | `38eff1303` | 1 | llama : skip startup mmap prefetch when MoE experts are host-resident (#35518) |
| 140 | `aa23e8815` | 7 | server: add embeddings pool span api (#34451) |
| 141 | `2f0d9de96` | 0 | mtmd : use contiguous strides for pixtral im2col dummy kernel (#35525) |
| 142 | `8d72c26b8` | 0 | mtmd: phonon - space Japanese text, split long text on CJK, Devanagari and Arabic sentence ends (#35380) |
| 143 | `9c6a37dab` | 1 | Build: add Haiku support (#33168) |

