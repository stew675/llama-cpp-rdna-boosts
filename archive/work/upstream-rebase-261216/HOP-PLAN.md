# HOP-PLAN — the 348 commits, split into 12 climbs

Computed on 2026-12-16 from `git log --reverse 8e821c729..c4b6890f8` and the per-commit overlap with the
delivery's 1 443 touched files. **Commit numbers below are the ordinal in that ordered list**, not shas of
convenience — `HOP-PLAN.tsv` carries the shas, and `tools/hop.sh` takes shas.

**Carry ranges are written `prev_hop_last..this_hop_last`**, git's exclusive-left form: the first hop's left
end is the old base `8e821c729`; each later hop's left end is the previous hop's last commit. Boundaries may
move earlier if a session runs out of budget — always close a hop at a committed, built, guarded rung.

| hop | commits | ordinals | carry range (`hop.sh`) | ≈carry work | re-cut |
|---|---|---|---|---|---|
| **HOP-1** | 20 | #1 … #20 | `8e821c729..f45516e90` | medium — starts with the fusion.cu port | – |
| **HOP-2** | 25 | #21 … #45 | `f45516e90..8b8662c37` | medium (KV/vocab/moe-cache direct io, sparse FA) | – |
| **HOP-3** | 30 | #46 … #75 | `8b8662c37..f98f290aa` | **spine** (GDN conv-state fusion, Inkling loop-ctrl, fusion checks, moe cache direct io) | – |
| **HOP-4** | 30 | #76 … #105 | `f98f290aa..482857768` | **heavy** (qwen4exp fused QKV, hc pre/post fusion, Inkling rel-pos, loop_ctrl) | – |
| **HOP-5** | 35 | #106 … #140 | `482857768..757b728aa` | **structural** (BF16 dsv4 hc, qwen4exp PLE conv + QSA K/V row lists, model rename) | **check** |
| **HOP-6** | 35 | #141 … #175 | `757b728aa..e578dffa8` | **heavy** (server service mode, cohere-transcribe, scheduler grow in place) | – |
| **HOP-7** | 35 | #176 … #210 | `e578dffa8..e68935ee8` | medium (signed-Q8 HIP, qwen4exp hc norm device, server --no-chat-input-special) | – |
| **HOP-8** | 30 | #211 … #240 | `e68935ee8..f6b187654` | **spine** (BF16 MUL_MAT result, FA q4_0/q8_0 tile K/V, q8_1 RMS_NORM*w) | – |
| **HOP-9** | 25 | #241 … #265 | `f6b187654..f5b4584c7` | **structural** (PTQ1_0 ternary, reduce kernel instantiations / quantize-types.cuh) | **check** |
| **HOP-10** | 35 | #266 … #300 | `f5b4584c7..c873d177e` | **structural — common.cuh split (#280, 57 files), BF16 rope residual, Qwen4 Hadamard** | **REQUIRED** |
| **HOP-11** | 30 | #301 … #330 | `c873d177e..191ce2bbe` | **heavy** (draft compute-buffer sharing, moe cache scratch, BF16 residual/SSM/GDN) | – |
| **HOP-12** | 18 | #331 … #348 | `191ce2bbe..c4b6890f8` | **heavy** (server disk cache, MUL_MAT_ID MOE cache, qwen4 Dflash2, moe-cache per-device) | **REQUIRED (final)** |

`check` = a cheap insurance re-cut if needed; `REQUIRED` = a structural stop where the block set must be
re-cut at that point. The campaign's policy is carry-only until a required structural stop or the end.

---

## HOP-1 — first carries, and the fusion.cu port test (#1–#20)

**Why here:** the first commits are mostly other backends, parsers and small fixes — a warm-up that proves the
tooling before a spine file is touched. But **#1 is a `modify/delete` on `fusion.cu`**, so resolve that
mapping carefully first (T-80).

| # | commit | what to watch |
|---|---|---|
| #1 | `a8fd0643e` **cuda : fuse 3-op SIGMOID -> SCALE -> DSV4_HC_POST for qwen4exp** | touches `fusion.cu` (**deleted in delivery**), `dsv4-hc.cu`, `test-backend-ops.cpp` — port the matcher into `ggml-cuda-try-fuse.cu`; keep delivery's qwen4exp chain priority; op matrix |
| #2 | `a97b37999` CUDA: speed up im2col when IC*KH*KW small | touches `im2col.cu` (delivery may touch related); kernel op matrix |
| #7 | `90a6562cd` Pin host experts when MOE cache is enabled with -lm auto | upstream MoE cache engines must stay separate/dormant (D302/T-85) |
| #12 | `bfc7585f8` cuda F8_E4M3 lightning indexer | delivery block `0005`/`0012` owns indexer; union, F8_E4M3 story (`TODO` #403) |
| #18 | `b11253a1d` vulkan FA split_k/MLA | other backend; keep predicate consistency only |

Expected conflicts: `a8fd0643e` (`fusion.cu` modify/delete) + a few T-1. This hop should cost one build.

---

## HOP-2 — KV/vocab, MoE direct-I/O begins, sparse FA (#21–#45)

| # | commit | risk |
|---|---|---|
| #24 | `dd3417bdc` vocab detokenized-length int32 overflow | `llama-vocab.cpp` delivery owns; union |
| #33 | `9ffa84fc8` Don't fetch experts with direct I/O if already pinned | upstream MoE cache internals; keep separate |
| #39 | `4f4b5b261` ggml-backend in-place op scheduling | delivery has `ggml_op_can_inplace`/GLU inplace (`gate-glu-inplace.sh`) |
| #42 | `9b2d8001a` CUDA sparse FA decode q8_0 K/V | block `0004` owns FA dispatch; union with delivery sparse path |

Expected: ~3–6 conflicts, mostly union.

---

## HOP-3 — GDN/fusion spine opens (#46–#75)

| # | commit | risk |
|---|---|---|
| #53 | `4f9c6e7bf` **CUDA: fuse the GDN conv state and prologue chains** | touches `fusion.cu` (deleted), `gated_delta_net.cu/.cuh`, `ssm-conv.cu/.cuh`; delivery block `0005` owns GDN folds — port into `ggml-cuda-try-fuse.cu` and delivery conv-fold matchers; run `gate-gdn-epi.sh`, `gate-ple-conv.sh`, the GDN gates |
| #54 | `422534bd7` CUDA: read Inkling 2 loop-controller inputs in place | `fusion.cu` (deleted), `inkling2.cu`; block `0011`; `gate-inkling-decode.sh` |
| #63 | `7b9a6d7ec` CUDA: accept fully read sources in fusion overlap checks | `fusion.cu` (deleted); port; `gate-fusion-alias-copy.sh` |
| #74 | `e58e01624` llama: allow using moe cache with direct io | upstream MoE cache engine; keep separate, `--moe-cache-mib` default off |

Expected: several fusion.cu modify/delete ports; careful per-line checks.

---

## HOP-4 — qwen4exp/hc fusion and Inkling2 (#76–#105)

| # | commit | risk |
|---|---|---|
| #76 | `218c576c8` qwen4exp fused QKV fix | delivery qwen4exp.cpp rewritten; delivery wins; union fix |
| #87 | `afb813765` vulkan fuse qwen4exp SIGMOID->SCALE->hc_post | other backend; keep parity |
| #89 | `e4a2ac751` cuda fuse hyper-connection pre/post weights | `fusion.cu` (deleted), hc kernels; block `0010`; `gate-hc-fusions.sh` |
| #93 | `5feeada59` do not fuse rms_norm_mul_rope when reused | `fusion.cu`; port; `gate-norm-rows-alias.sh` |
| #94 | `79fb30779` fuse Inkling 2 relative-position bias | `fusion.cu` (deleted), `inkling2.*`; block `0011`; `gate-inkling-decode.sh` |
| #103 | `518c1ccd1` let loop_ctrl fusion write into cur | `fusion.cu` (deleted), inkling; block `0011` |

---

## HOP-5 — BF16 dsv4, deepseek41, qwen4exp PLE/QSA (#106–#140)

| # | commit | risk |
|---|---|---|
| #109 | `279ba5e94` BF16 for DSV4 hc_pre/hc_post + CUDA REPEAT | BF16 first-class (T-82); block `0010`/`0007` |
| #110 | `efa8709c5` deepseek41 prompt processing optimization | `llama-context.cpp`, graph, model; union |
| #111 | `ade310008` moe-cache look up/fill within the graph | upstream MoE cache internals (+`llama-graph`); keep separate/dormant (D302) |
| #117 | `d820375bd` **qwen4exp: use ggml_conv_2d_dw_direct for PLE conv** | collides with delivery's PLE conv fold (r441); **delivery wins**; if upstream's form is a genuine win, measure op-level; run `gate-ple-conv.sh` |
| #121 | `d521ac526` **qwen4exp: attend to QSA selection through K/V row lists** | `qwen4exp.cpp`, `llama-context.cpp`, `cparams`, graph; delivery QSA/derived indexer path priority; `gate-qsa-multiseq-purity.sh`, `gate-qwen4exp-quant-coherence.sh`; may be structural |
| #137 | `a9760f820` rename Kolibri to Bienenelfe | file renames + model tables; T-1 |

---

## HOP-6 — server service mode, new model, scheduler growth (#141–#175)

| # | commit | risk |
|---|---|---|
| #142 | `ab8c2a34c` server: service mode, control endpoint via .sock | `server-context.cpp`, slot-sched, models; block `0016` union; server gates |
| #154 | `7bc939427` mtmd, model: support cohere-transcribe-2.0 | 16 shared files, model/arch tables; T-1 |
| #167 | `2ce91a907` ggml: grow the scheduler in place | `ggml-backend.cpp`, alloc; block `0019` touches; two-lane/scheduler gates |

---

## HOP-7 — signed Q8, qwen4exp hc norm, server option (#176–#210)

| # | commit | risk |
|---|---|---|
| #187 | `5b6581740` preserve signed Q8 values on HIP with unsigned char | CUDA quant path; op matrix |
| #190 | `60322a5cc` qwen4exp hc norm on layer device | `qwen4exp.cpp`; delivery wins, union capability |
| #194 | `8ea3a8cca` server --no-chat-input-special | `common/arg.cpp` (block `0017`), server; union; gen-docs |
| #196 | `289c5f9fe` cap max decision span | `common/speculative.cpp` (block `0013` MTP); union |

---

## HOP-8 — BF16 result + FA tile K/V (#211–#240)

| # | commit | risk |
|---|---|---|
| #224 | `8d406b03c` CUDA: write q8_1 rows of RMS_NORM*w | `norm.cu`, `quantize.cu`, `mmvq.cu`, `mmvf.cu`; delivery norm fusions/fold matchers; census/op matrix |
| #232 | `fe1563f36` CUDA: use q4_0 and q8_0 K/V in tile kernel | 16 new FA instances + `generate_cu_files.py`; block `0004`; `gate-mixed-kv.sh` (T-88) |
| #237 | `77e37107f` **ggml: let MUL_MAT and MUL_MAT_ID write a BF16 result** | 33 shared files, `supports_op`/BF16 plumbing; T-82; broad union; model-load + op matrix |

---

## HOP-9 — ternary family + header/instantiation reduction (#241–#265)

| # | commit | risk |
|---|---|---|
| #244 | `dc93509ad` ggml: add PTQ1_0, ternary at group 128 | block `0009` TQ family; T-83; `gate-tq.sh` |
| #247 | `6b6061a68` **ggml-cuda: reduce kernel instantiations and header dependencies** | creates `quantize-types.cuh`, touches 24 shared files; structural; T-81 |
| #263 | `4b6414fa9` qwen35/qwen35moe crop inp_out_ids before wo | delivery block `0012` model; union |

---

## HOP-10 — common.cuh split (REQUIRED re-cut) (#266–#300)

| # | commit | risk |
|---|---|---|
| #267 | `e80a04cbb` cuda: compute hc_pre weights inside hc_pre kernel | qwen4exp/hc; block `0010` |
| #280 | `ca230f755` **CUDA: split up common.cuh header** | **57 shared files**, upstream moves ~1 384 lines into `common-*.cuh`, adds `mm.cu/.cuh`, `mmq-config.cuh`; delivery has +1 765 lines in `common.cuh`; T-81; structural re-cut here |
| #288 | `b046a8d2d` llama: enable Hadamard-folded weights for Qwen4-Exp | qwen4exp delivery wins; union capability; measure? |
| #297 | `a16e31ea3` cuda: fuse BF16 rope with F32 cast, BF16 rms_norm_mul_rope | `rope.*`, `norm.*`, `fusion.cu` (deleted); BF16 + delivery norm fusions |

---

## HOP-11 — draft buffer sharing, MoE scratch, BF16 SSM/GDN (#301–#330)

| # | commit | risk |
|---|---|---|
| #303 | `d316259b1` llama: share compute buffers of a draft context with its target | `llama-context`, `ggml-alloc`, `ggml-backend`; block `0013`/`0019`; T-87 |
| #318 | `f8b2ea0be` Use large scratch space used during prefill as MOE cache during decode | upstream MoE cache engine + `llama-graph`/`ext`; keep separate/dormant |
| #320 | `94f0743eb` ggml-cpu quantized/asymmetric KV tiled FA | CPU backend; keep `gate-mixed-kv` parity |
| #326 | `96ffc6887` cuda: fuse BF16 residual into MMVQ/MMVF | `fusion.cu` (deleted), mmvq/mmvf; BF16 T-82 |
| #327 | `3f4c934b9` **ggml: BF16 for SSM_CONV and q/k/v of GATED_DELTA_NET** | 13 shared files; delivery GDN/BF16; op matrix + gates |

---

## HOP-12 — server disk cache, qwen4 Dflash2, MoE cache (final re-cut) (#331–#348)

| # | commit | risk |
|---|---|---|
| #337 | `571cefad8` **server: implement disk cache** | +660 `server-slot-sched`, server context; block `0016` priority; T-86; server gates |
| #339 | `b3f8560b5` Optimize MUL_MAT_ID for MOE cache | `quantize.cu`, `mmid.cuh`, `mmq*`; T-85; inspect carefully |
| #341 | `859587afd` server typed answers/options d1-2B, d1-Omni-2B | server tables; T-1 |
| #344 | `d8f2a2a26` moe-cache compute CPU share within graph | upstream MoE cache; separate/dormant |
| #345 | `ad745b609` CUDA: keep Inkling 2 depth mix fusion independent of tensor layout | block `0011`, `inkling2.*`, fusion; `gate-inkling-decode.sh` |
| #346 | `cb892788b` load_tensors: disable mmap prefetch on oversized models | `llama-model-loader`; delivery loader placement; union |
| #347 | `6d44fea7e` **qwen4: Qwen4-35B-A3B fix Dflash2 support** | `qwen4exp.cpp`, `llama-context.*`, `cparams`, `ext`; delivery wins; union |
| #348 | `c4b6890f8` moe-cache bind cached experts of each device separately | upstream MoE cache engine; separate/dormant |

**Final re-cut** at `c4b6890f8` (or current `master`), full release ladder, fork refresh, artifacts.
