# HOP-PLAN — the 139 upstream commits, split into 8 climbs
Computed 2027-01-01 from `git log --reverse 96585a55b..2836c22f3` and per-commit overlap with the
delivery's 1550 touched files. Commit numbers are ordinals in that ordered list;
[`HOP-PLAN.tsv`](HOP-PLAN.tsv) carries the shas and `tools/hop.sh` takes shas.
Carry ranges are written `prev_hop_last..this_hop_last` (git exclusive-left). HOP-1 left end is old base
`96585a55b`. Boundaries may move earlier if a session runs out of budget or hits a structural stop.

## HOP-1 — ordinals #1–#12 (12 commits)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 1 | `52fa5cbd2` | 0 | sycl: fix TIMESTEP_EMBEDDING padding for an odd dim (#35998) |
| 2 | `7635c1fd4` | 4 | CUDA: BF16 for the Inkling 2 SiTU and depth mix fusions (#35361) |
| 3 | `25c79c810` | 5 | server: save the outgoing conversation to the prompt cache (#35898) |
| 4 | `df52187bb` | 1 | llama : restore the scheduler reservation after decoding device embeddings (#36083) |
| 5 | `50589ebd2` | 0 | convert : register Terminus-1 BPE pre-tokenizer hash (spark2_5) (#35855) |
| 6 | `6a1e889f7` | 0 | jinja : parse float filter strings like jinja2 (#35831) |
| 7 | `b95d4dc4c` | 0 | models : fix M3.1 GGUF compatibility when indexer metadata is absent (#36061) |
| 8 | `92f5e5c9b` | 0 | jinja : fix capitalize and title across string parts (#36066) |
| 9 | `22cfa6a0b` | 0 | convert : merge LoRA halves of shared-input tensors for Qwen linear attention (#33869) |
| 10 | `126f6a93c` | 0 | jinja : support dotted attribute paths in filters (#36069) |
| 11 | `252282aaa` | 1 | convert, quantize : force plamo2 ssm_out to BF16/F32 (#36123) |
| 12 | `7bda1fc7d` | 1 | convert : use ReLU for DistilBERT classification (#35946) |

## HOP-2 — ordinals #13–#21 (9 commits)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 13 | `8899c4972` | 6 | CUDA: refactor MMVQ kernel configuration (#36068) |
| 14 | `2da0b0247` | 0 | model : scale the input of ssm_out in plamo2 (#35798) |
| 15 | `5f59ddd5a` | 0 | ui: clarify voice setup and dictate over selected text (#36114) |
| 16 | `01d62f132` | 0 | convert : merge shared-input weights in pre-quantized Qwen3.5/Qwen4 checkpoints (#36048) |
| 17 | `df263f8d2` | 15 | llama_moe_cache: add disk-backed host cache (#33248) |
| 18 | `fb64e154a` | 2 | app: run llama serve without a model as the service (#35585) |
| 19 | `5f7397193` | 5 | CUDA: pipeline quantized MoE MMQ (#34310) |
| 20 | `e87e6459b` | 6 | CUDA: few-row MMQ for F8_E4M3 MUL_MAT_ID (#35548) |
| 21 | `5b90097e9` | 3 | model: Support MiniCPM-o 5.5 (text and vision) (#35686) |

## HOP-3 — ordinals #22–#51 (30 commits)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 22 | `850262008` | 0 | vendor : update cpp-httplib-0.73.0 (#36021) |
| 23 | `ed888499d` | 1 | vulkan: more rows for q8_0 dequant mat-vec on GCN when n > 1 (#34721) |
| 24 | `34a4ddc9b` | 2 | vulkan: Replace hand fusions with epilogue for MUL_MAT (#35040) |
| 25 | `650531dc0` | 0 | vulkan : check shaderc support for extensions used by the shaders (#35264) |
| 26 | `1a364a11f` | 0 | vulkan: widen packed IQ fields before variable shifts (#35595) |
| 27 | `99d0274ab` | 1 | vulkan: fix a race on the matmul tile selectors (#35902) |
| 28 | `fcce4079c` | 2 | vulkan: allocate host buffers per device (#35935) |
| 29 | `c8805075f` | 2 | vulkan: add support for fp8 kv lightning indexer (#35945) |
| 30 | `09213d699` | 1 | vulkan: process multiple GATED_DELTA_NET columns per subgroup on Xe2 (#35987) |
| 31 | `dd7095401` | 2 | vulkan: split xe1 architecture enum and clean up xe path selection logic (#35529) |
| 32 | `9c19a8afd` | 2 | vulkan: run ARGMAX as TOP_K with k = 1 (#35992) |
| 33 | `b66ba0933` | 1 | hexagon: support permuted src0/dst in binary ops (#35758) |
| 34 | `e91a5f374` | 2 | webgpu : add TOP_K_MASK (#33988) |
| 35 | `c551b131c` | 1 | webgpu : fix Flash Attention workgroup memory usage calculation and tune KV_TILE (#34851) |
| 36 | `8fac5f182` | 2 | ggml-cpu : skip conversion of inactive MUL_MAT_ID rows (#35105) |
| 37 | `162c85fa6` | 0 | ggml-cpu : initialize all SpacemiT flash attention row maxima (#35658) |
| 38 | `5d390bc15` | 2 | ggml-cpu : fix SpacemiT REPEAT source index for single-row sources (#35203) |
| 39 | `e18f46e31` | 1 | ggml-cpu: Add powerpc MMA path for FP16 x FP32 mat_mul (#35522) |
| 40 | `06ee996e3` | 1 | ggml-zendnn : fix build with exported CFLAGS, update ZenDNN (#35676) |
| 41 | `abbbdd18b` | 1 | metal : rebuild and score the fa-vec table from archived sweep logs (#34978) |
| 42 | `43c91934a` | 2 | sycl: quantize a strided src1 in the layout MMVQ reads (#34070) |
| 43 | `876762ce4` | 1 | cann : add AscendC gated delta net kernels for 910B and 310P (#34803) |
| 44 | `6edf88726` | 0 | chat : add user message delimiter to the Ministral 3 parser (#35511) |
| 45 | `447c7e644` | 0 | chat : show the response_format schema to Muse Glimmer 1.5 (#35795) |
| 46 | `37df3efa1` | 0 | docs : fix preset examples after mmap removal (#35854) |
| 47 | `456798892` | 1 | cuda: skip the 16-column flash-attention kernel on Volta (#36106) |
| 48 | `d28954c3c` | 2 | llama : do not re-apply the RoPE magnitude factor on K-shift (#36012) |
| 49 | `8c3666c45` | 0 | rpc : do not offer rdma_cm on addresses without an RDMA device (#35928) |
| 50 | `fb89eb95f` | 3 | kv-cache : keep all SWA cells with --swa-full for slot save/restore (#34469) |
| 51 | `4ce0974e7` | 0 | opencl : fix flash attention on Intel GPUs with a context of 2048 or more (#36129) |

## HOP-4 — ordinals #52–#71 (20 commits)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 52 | `e7cf04479` | 2 | CUDA: 16-byte vector paths for the DSV4_HC_PRE and DSV4_HC_POST prompt kernels (#36036) |
| 53 | `ce5462300` | 0 | gguf-py : preserve custom alignment in every GGUF shard (#36147) |
| 54 | `b20d25c00` | 1 | model : bitnet : support Microsoft BitNet b1.58 2B4T (#36177) |
| 55 | `c21d3b2a9` | 0 | convert : handle the transformers 5 config of GPT-NeoX and Nemotron-H (#36192) |
| 56 | `52df7c2ec` | 0 | jinja : support items of any type in join (#36141) |
| 57 | `ded322833` | 0 | convert : remove duplicated code from the EXAONE converters (#36002) |
| 58 | `4855beff5` | 1 | model : support MTP for K-EXAONE (#36005) |
| 59 | `3234c400b` | 1 | ggml-cpu : free AMX buffer with ggml_aligned_free (#34909) |
| 60 | `2342220a6` | 0 | spark : add Spark2.6 chat template and 4B type label (#35863) |
| 61 | `cf8334daa` | 1 | cuda: avoid unnecessary loop overhead in small-K MMVQ (#36163) |
| 62 | `08a6a337a` | 0 | ui: keep the voice waveform visible on mobile (#36212) |
| 63 | `756c589e3` | 3 | ci, tests, backends : fix recurring CI failures (HRX, Metal, OpenVINO, test-backend-ops) (#36186) |
| 64 | `7bbd21307` | 0 | jinja : add loop.changed (#36206) |
| 65 | `333ab2e26` | 3 | HIP: improve the wmma mmq-few kernel and port it to CDNA mfma (#33411) |
| 66 | `fb37e36ad` | 1 | ggml-hrx : enable Windows CI on Strix Halo and Radeon R9700 (#35735) |
| 67 | `3e9bf4a13` | 3 | server : create the disk prompt cache files with mode 0600 (#35700) |
| 68 | `836b3d2dc` | 2 | server : use the /completion media marker in /apply-template prompts (#36133) |
| 69 | `2bbde6cd1` | 0 | mtmd : use direct depthwise conv in mobilenetv5 (#36115) |
| 70 | `533fce6b4` | 0 | opencl : fix f16 MUL_MAT with a single column on Intel GPUs (#36201) |
| 71 | `e5a20b0c0` | 1 | openvino: fixes, perf improvements, speculative decoding fixes, CPU offload, NPU vision input (#36281) |

## HOP-5 — ordinals #72–#99 (28 commits)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 72 | `f7415fd02` | 7 | dflash : slice output rows in draft graphs to fix reserve buffer bloat (#33537) |
| 73 | `6f307ed55` | 0 | requirements : require protobuf 7.36.1 for sentencepiece 0.2.3 (#36224) |
| 74 | `68ce80193` | 1 | vulkan : use 2 rows for multi-column K-quant MMVQ on Intel Xe2 Mesa (#35836) |
| 75 | `2fead039f` | 1 | HIP: classify gfx1011 as RDNA1 (#36072) |
| 76 | `02ee8be7c` | 0 | sycl: include block_q4_0 in fg_reorder_layout (#35569) |
| 77 | `f72d445ad` | 0 | metal : fix tensor metallib build with `GGML_METAL_MACOSX_VERSION_MIN` (#35427) (#35433) |
| 78 | `c3c7c8e76` | 1 | vulkan : fix quantize_q8_1 for subgroup sizes below 8 (#35980) |
| 79 | `1e03720e2` | 1 | quantize : advance layer counters for manual tensor-type overrides (#35196) |
| 80 | `2f90a7aab` | 0 | ci : build the OpenCL backend without the Adreno kernels (#36254) |
| 81 | `216573616` | 0 | convert : fix UnboundLocalError for --mistral-format with --mtp/--no-nextn (#36294) |
| 82 | `70139179e` | 1 | vocab : apply NFC for EXAONE 4.5 and K-EXAONE (#36256) |
| 83 | `f0eb2c123` | 1 | vocab : treat </s> as EOG only when it is a control token (#36296) |
| 84 | `0d80acad2` | 4 | vulkan: add missing ops for BF16 activations (#36041) |
| 85 | `157c08693` | 1 | quantize: apply --tensor-type overrides for non-quantized types (#36307) |
| 86 | `d560afd9d` | 0 | chat : add message delimiters to the LFM2/LFM2.5 parser (#36220) |
| 87 | `ec7af13de` | 2 | vulkan: add tile reuse flash attention shader for Intel Xe2 (#36067) |
| 88 | `3b6957c8b` | 0 | tests : retry the RPC server start in test-rpc-multi-server with another port (#36171) |
| 89 | `d7c18a85c` | 0 | metal : update fa-vec tunings for M6 and M5 Ultra (#36169) |
| 90 | `3066c1433` | 0 | ggml-hrx : add MUL_MAT for F32, F16 and BF16 weights (#34823) |
| 91 | `09bbb6aea` | 1 | common : fit a MoE cache on integrated GPUs when the model does not fit in RAM (#36149) |
| 92 | `2a9fb59e7` | 2 | [SYCL][Refactor] Merge fp32 & fp16 code path in one built package (#35351) |
| 93 | `879dd6d17` | 1 | cuda : replace expert scan with counting sort in ggml_cuda_mul_mat_id (#36189) |
| 94 | `85af127e9` | 1 | CUDA: vectorize DSV4_HC_POST with comb and affine DSV4_HC_PRE (#36190) |
| 95 | `0447d8f3f` | 5 | CUDA: add fusion debug API for test-fusion (#36126) |
| 96 | `46974534e` | 6 | CUDA: do not read misaligned MUL_MAT views in pairs (#36267) |
| 97 | `1a8720b6a` | 1 | server : do not share the prompt between questions on non-causal decision models (#35597) |
| 98 | `1c9554828` | 1 | tests : use the MUL_MAT error limit in test_mul_mat_vec_strided (#36324) |
| 99 | `4943bdb97` | 0 | jinja : handle negative width in indent filter (#36333) |

## HOP-6 — ordinals #100–#112 (13 commits)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 100 | `f9400339c` | 15 | speculative : add native DFly2 drafting for HY4 Flash (#35929) |
| 101 | `627e27c65` | 3 | server : wake the yield worker only when a task is queued (#36248) |
| 102 | `d2b107c85` | 2 | server : fix Anthropic /v1/messages streaming content block lifecycle (#35853) |
| 103 | `4a1463166` | 5 | mtmd: add core support for Granite Docling V2 (part 1) (#33607) |
| 104 | `c3aa3983e` | 0 | sycl: remove pragmas used to suppress compiler warnings (#35830) |
| 105 | `5c5040fe4` | 0 | sycl: rank each top_k_rows pick in its own sub-group (#35256) |
| 106 | `a5c78a0e6` | 0 | sycl: fix SSM_CONV for non-contiguous inputs (#36144) |
| 107 | `5f650e985` | 1 | sycl: replace deprecated barrier with group_barrier, & tidy warnings (#35472) |
| 108 | `43f93ee8f` | 1 | sycl: Fix alignment of bf16 in MAT_MUL m=1,k=1 oneDNN path (#36010) |
| 109 | `75a8b7209` | 2 | vulkan : use radix select for more TOP_K shapes (#36316) |
| 110 | `328e4c927` | 1 | vulkan: optimize matrix-vector multiplications for Intel Xe2 (#35859) |
| 111 | `9bee00577` | 0 | openvino: resolve view inputs in SSM_CONV (#36373) |
| 112 | `12994e6f6` | 4 | [FIX CI] CUDA: avoid F16 overflow of the flash attention accumulators (#36325) |

## HOP-7 — ordinals #113–#137 (25 commits)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 113 | `6333c16d0` | 0 | jinja : support multiple attributes in sort (#36349) |
| 114 | `269807115` | 0 | mtmd : use direct depthwise conv in yasa2 (#36261) |
| 115 | `d360e91ee` | 0 | metal : fix misaligned MUL_MAT views (#36384) |
| 116 | `456ae7db9` | 0 | metal : use F32 accumulator for BF16 flash attention (#36385) |
| 117 | `c5d32a136` | 0 | jinja : allow default() without a fallback value (#36400) |
| 118 | `f48be4fe7` | 3 | mtmd : do not batch images of different shapes (#35838) |
| 119 | `d175e9b78` | 0 | chat : detect reasoning in EXAONE 4.0 and EXAONE Deep templates (#35104) |
| 120 | `9fcab5467` | 0 | scripts : update ggml sync (#0) |
| 121 | `3c45c6895` | 1 | ggml : bump version to 1.4.0 (ggml/1741) |
| 122 | `13deddeab` | 0 | sync : ggml |
| 123 | `578c60df0` | 0 | llama.cpp : bump version to 1.3.0 (#36418) |
| 124 | `f1abd29bc` | 0 | jinja : fix negative step stop bound and none handling in slice (#36382) |
| 125 | `7d9b57b78` | 6 | speculative: allow DFly2 with a quantized KV cache and an mmproj (#36345) |
| 126 | `e805ea6e4` | 0 | convert : keep [IMG_BREAK] embedding in pixtral mmproj (#36381) |
| 127 | `23db1f55f` | 0 | jinja : ignore none attribute in array filters (#36424) |
| 128 | `08b5e678f` | 0 | jinja : accept integer indices in selectattr and rejectattr (#36426) |
| 129 | `621e704f5` | 3 | vulkan : add the lookup, fill and book ops of the MoE cache (#34984) |
| 130 | `10bca5f40` | 0 | mtmd : bound decoded image dimensions in helper (#35120) |
| 131 | `ffb7903aa` | 0 | gguf-py : load standalone chat templates without tokenizer_config.json (#36425) |
| 132 | `332e78492` | 0 | jinja : test for template errors on python as well (#36439) |
| 133 | `7b4e98e2c` | 0 | vulkan : fix Xe2 architecture constant in the int8 coopmat matmul shader (#36405) |
| 134 | `08bf0f465` | 0 | jinja : support the le test and comparison aliases in filters (#36435) |
| 135 | `6ea86e841` | 1 | sycl: stop the DPAS FA kernel at the end of each grouped K/V row list (#36074) |
| 136 | `2dfe4b4aa` | 1 | opencl : speed up flash attention decode for GQA 2 at head size 128 (#36408) |
| 137 | `87e4d57f6` | 0 | opencl : use UTF-8 when embedding kernels on non-UTF-8 hosts (#36367) |

## HOP-8 — ordinals #138–#139 (2 commits)

| # | commit | ovl | subject |
|---:|---|---:|---|
| 138 | `9965d267d` | 3 | llama : graph arenas per topology, with schedulers that share the compute buffers (#31156) |
| 139 | `2836c22f3` | 0 | opencl: bug fix for Adreno A6x, write the q4_0 noshuffle GEMM output through the parent buffer (#36357) |
