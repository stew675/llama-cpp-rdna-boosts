# HOP-PLAN — the 176 commits, split into 13 climbs

Computed on 2026-12-20 from `git log --reverse c4b6890f8..18e1bd7e5` and the per-commit overlap with the
delivery's 1 480 touched files. **Commit numbers below are the ordinal in that ordered list**, not shas of
convenience — [`HOP-PLAN.tsv`](HOP-PLAN.tsv) carries the shas, and `tools/hop.sh` takes shas.

**Carry ranges are written `prev_hop_last..this_hop_last`**, git's exclusive-left form: the first hop's left
end is the old base `c4b6890f8`; each later hop's left end is the previous hop's last commit. Boundaries may
move earlier if a session runs out of budget — always close a hop at a committed, built, guarded rung.

| hop | commits | ordinals | carry range (`hop.sh`) | ≈carry work | re-cut |
|---|---|---|---|---|---|
| **HOP-1** | 15 | #1 … #15 | `c4b6890f8..4e3b93a46` | light (warm-up: backends, one-column MUL_MAT_ID, decision-model realloc) | – |
| **HOP-2** | 15 | #16 … #30 | `4e3b93a46..b8d32bd4f` | medium (ggml-alloc zero-size blocks, Gate/Up/Swiglu moe-cache hunk, quantize auto-type) | – |
| **HOP-3** | 15 | #31 … #45 | `b8d32bd4f..be2804a4b` | heavy (RDNA3 MMQ J=32, DKQ=576 separate-V FA, unified-KV k-pool reserve, qwen35moe merge) | – |
| **HOP-4** | 15 | #46 … #60 | `be2804a4b..f6caa9ecb` | heavy (compiler warnings 14 shared, `--moe-cache-fit` 18 shared, FA indexed bias, Aion model) | – |
| **HOP-5** | 15 | #61 … #75 | `f6caa9ecb..611fd6b58` | **spine** (NemoChonk, server shared-prefix, app service mode, qwen4exp PLE validation, small-k MMVQ) | – |
| **HOP-6** | 8 | #76 … #83 | `611fd6b58..3fc1b0741` | **heavy** (NextN hidden width vs `n_embd_out`, arg.cpp compile-time split, HIP compression reverted next hop) | – |
| **HOP-7** | 7 | #84 … #90 | `3fc1b0741..e3f4539a8` | **STRUCTURAL** (`test-backend-ops` split to one file per op group; Meta compute-buffer sharing; upstream CUDA TQ1_0/TQ2_0) | **REQUIRED** |
| **HOP-8** | 15 | #91 … #105 | `e3f4539a8..58a8fd55d` | **heavy** (server unified-KV full preempt, sparse-tile FA mask RDNA tuning, `create_memory` into model classes, moe-cache in-graph lookup) | **check** (loader move) |
| **HOP-9** | 15 | #106 … #120 | `58a8fd55d..b1c080690` | medium (Glimmer 1.5, vocab regex engine, attention output gate strided view, MXFP4 few-row MMQ) | – |
| **HOP-10** | 15 | #121 … #135 | `b1c080690..67c5ad3dd` | medium (Glimmer sampling, NemoChonk rollback, KV re-create on FA disabled, server n_ctx) | – |
| **HOP-11** | 15 | #136 … #150 | `67c5ad3dd..1e74fb875` | **heavy** (MMQ q2_k re-quant, Q3_K upcast, indexed-bias Turing, Inkling SWA cont, Vulkan BF16) | – |
| **HOP-12** | 15 | #151 … #165 | `1e74fb875..18e1bd7e5` | **heavy + FINAL** (`mtmd` embeddings to `llama_batch_ext` 14 shared, DFlash draft-device check, iq2_xs MMQ re-quant, RMS norm launch bounds) | **REQUIRED (final)** |

`check` = a cheap insurance re-cut if needed; `REQUIRED` = a structural stop where the block set must be
re-cut at that point. The campaign's policy is carry-only until a required structural stop or the end.

---

## HOP-1 — warm-up and the first CUDA touches (#1–#15)

**Why here:** the first commits are mostly other backends, tests, docs and small fixes — a warm-up that proves
the tooling before a spine file is touched.

| # | commit | what to watch |
|---|---|---|
| #3 | `95c3a09e1` llama: no_realloc for all decision models | `src/llama-*` decision model batch path; delivery blocks `0012`/`0013`; union |
| #7 | `f83830fd0` vulkan: idle thread groups for small-K K-quant mat-vec | Vulkan parity only (`ggml-vulkan.cpp`, block `0000`) |
| #8 | `0b06dcc03` vulkan: IQ1/IQ2 through integer-dot matmul | Vulkan parity only |
| #9 | `83b768e2d` vulkan: Intel xe_fa prefill for quantized K/V | Vulkan parity; keep `supports_op` consistent |
| #10 | `e3ddd015d` vulkan: generated epilogue fusion | Vulkan parity; `ggml-vulkan.cpp` + shaders, block `0000` |
| #11 | `f3b8dfce8` tests: test-backend-tensor non-system-ggml-dependent | tests/CMake |
| #13/#14 | `1d6ca271c` / `31b1a6119` opencl FA + group_norm fixes | OpenCL parity only |
| #15 | `4e3b93a46` **CUDA: fix one-column MUL_MAT_ID mat-vec store past expert rows** | `mmid.cu`/`mmid.cuh`; delivery routed-expert/MMB paths; op matrix |

Expected: few conflicts, all mechanical. One build.

---

## HOP-2 — allocator, moe-cache fusion hunk, quantize auto-type (#16–#30)

| # | commit | risk |
|---|---|---|
| #18 | `e9be3d8f6` mtmd: fix remaining reallocs (kimi k2.5/k3.1, granite4 vision, deepseek-ocr) | `tools/mtmd` delivery block `0018`; union |
| #21 | `15f00d216` mtmd: fix reallocs on very thin images | same `mtmd` area; union |
| #27 | `afaa31378` ggml-cpu: ignore skipped nodes in ggml_graph_plan | `ggml-cpu.c`, `ggml-alloc`/scheduler; delivery scheduling sites (block `0019`); union |
| #28 | `f48d38cc2` **ggml-alloc: don't insert zero-size blocks into the free list** | `ggml-alloc.c`; delivery in-place/GLU/scheduler; run `gate-glu-inplace.sh` |
| #29 | `4fd791031` **Enable Gate/Up/Swiglu fusion** | only `src/llama-moe-cache.cpp` (+6 lines) — upstream MoE cache engine, **keep separate/dormant (D402)**, not the delivery fusion dispatcher |
| #32 (next hop) | — | (the quantize auto-type lands in HOP-3) |

Expected: ~2–4 conflicts, union. One build.

---

## HOP-3 — RDNA3 MMQ, FA DKQ=576, unified-KV k-pool (#31–#45)

| # | commit | risk |
|---|---|---|
| #32 | `77a37b367` **quantize: improve automatic type allocation with degrade-one delta-KL** | 6 shared files (`llama-quant.cpp`, `tools/quantize`, tests); tooling-level, union with delivery quantize dispatch |
| #34 | `da7482f88` **cuda: support noncontiguous inputs for argmax and cross entropy loss** | `argmax.cu`/`cross-entropy*.cu`/`ggml-cuda.cu`; delivery op tables; op matrix |
| #35 | `b06819177` **CUDA: avoid J=32 MMQ register spills on RDNA3** | `mmq.cuh`/`mmq.cu`/`quantize-types.cuh`; delivery MMQ bands (block `0003`/`0006`), `GREEDY-PURITY.md` §118 / r419; run width probe + `gate-prefill-logits` |
| #36 | `5e13c87f2` llama: reject lora adapters with a wrong expert count | `llama-adapter.cpp`; delivery LoRA fusion gate (`gate-lora-fusion.sh`); union |
| #42 | `2d69dd657` **CUDA: use tile kernel for DKQ=576 FA with a separate V** | block `0004` FA dispatch/instances; keep all delivery instances (`preserve.py`), FA op matrix |
| #44 | `0c4e8c850` **llama: size k-pool reserve of unified KV cache by stream count** | `llama-context.cpp`, `llama-memory-hybrid-idx.*` (blocks `0012`/`0014`); union, `gate-kv-residency.sh` |

Expected: ~5–8 conflicts, mostly union; MMQ/FA require op-level reads. One build + FA/MUL_MAT matrices.

---

## HOP-4 — 41 shared files: warnings, `--moe-cache-fit`, FA indexed bias (#46–#60)

| # | commit | risk |
|---|---|---|
| #49 | `34100709e` **cuda, ggml: fix compiler warnings** | **14 shared files**; mostly mechanical warning cleanups but auto-merges can invert guards; read every hunk (T-3) |
| #50 | `77aef257b` models: add Aion Instruct support | model tables/`llama-model.cpp`/`common`; T-1/T-6 append rows |
| #52 | `0c93da0d7` **common: add `--moe-cache-fit` to pick MoE cache arguments** | **18 shared files**: `common/common.*`, `common/fit.*`, `common/arg.cpp`, `llama-context.*`, `llama-ext.h`, `llama-model.*`, `llama-moe-cache.*`, `server-context.cpp`, generated docs. **D402**: upstream engine stays whole/separate/dormant; union CLI/fit plumbing; `check-gen-docs.sh` |
| #53 | `7b6f97fc5` **CUDA: indexed bias in FA MMA f16 kernel** | block `0004` FA MMA; union with delivery tile/mma/band paths; FA op matrix |
| #54 | `1c22f13f1` model: merge `qkv_gate` and `ssm_beta_alpha` for qwen35moe | qwen35moe graph + delivery block `0013`/GDN fusions; union, `gate-gdn-epi.sh` |
| #59 | `e1c548b6b` mtmd: BF16 accumulation in pixtral graph | `tools/mtmd`; delivery BF16 first-class + block `0018`; union |

Expected: several conflicts around `common/common.cpp`, `llama-context.*`, `llama-ext.h`, `arg.cpp`; the
compiler-warning commit is the T-3 risk. One build + FA matrix + generated-docs check.

---

## HOP-5 — server shared-prefix, NemoChonk, qwen4exp PLE validation (#61–#75)

| # | commit | risk |
|---|---|---|
| #61 | `80ca635e1` **model: Mistral NemoChonk Nano and Flash support** | 10 shared files (`models.h`, `llama-model.cpp`, `llama-arch.cpp`, `common/arg.cpp`, tokenizer); T-1/T-6 |
| #62 | `7de71dc21` **server: allow shared-prefix prompt across slots** | 9 shared files; lands on delivery block `0016` slot-sched/parking/reuse; union, all server gates |
| #63 | `bc90d5510` app: llama serve now uses service mode | app/server; union |
| #64 | `858a5fe92` **qwen4exp: reject PLE metadata with overlapping head ranges** | `qwen4exp.cpp` loader validation (D403: keep, additive) |
| #65 | `3ea58b123` model: built-in MTP for NemoChonk | `llama-model`/MTP; delivery block `0013`; union |
| #67 | `8142a9c76` **CUDA: split gate and up weight reads for small-k MMVQ** | `mmvq.cu`/`mmvq.cuh`; delivery MMVQ bands (r419 / §118); run width probe + op matrix |

Expected: server + model-table conflicts; one build + server gates.

---

## HOP-6 — NextN hidden width and arg.cpp compile split (#76–#83)

| # | commit | risk |
|---|---|---|
| #76 | `77ea610b2` **llama: separate NextN hidden state width from `n_embd_out`** | 9 shared files (`llama-context.*`, `llama-batch.*`, `llama-hparams.*`, `llama-model.cpp`, `speculative.cpp`, `qwen4exp.cpp`, `deepseek4/41`, `glm5-next`, `imatrix`); **D405**: keep delivery `n_embd_out_impl`/`gate-embeddings.sh`, widen not rename |
| #78 | `518320e0f` vocab: byte fallback path to ugm tokenizer | `llama-vocab.cpp` (blocks `0000`/`0012`); union |
| #79 | `9f7ebbcb9` vocab: default `clean_spaces` false for exaone-moe | vocab/model table; union |
| #81 | `28c8a81a9` **common: reduce compile time of arg.cpp** | `common/arg.cpp` (block `0017`); structural-ish refactor of the arg table; keep every delivery option and check `check-gen-docs.sh` |
| #82 | `42d85ab2d` ggml-hip: compress embedded device code by default | `ggml-hip/CMakeLists.txt` (block `0000`/`0001`); note #104 reverts it in HOP-8; keep the revert sequence intact |

Expected: NextN-width and `arg.cpp` conflicts; one build.

---

## HOP-7 — **STRUCTURAL STOP**: test split, compute buffers, upstream TQ (#84–#90)

**Required re-cut at the hop end.** This hop changes the shape of a delivery-owned test file and adds a
competing implementation of a delivery quant family.

| # | commit | risk |
|---|---|---|
| #84 | `ef5421c58` **tests: split `test-backend-ops.cpp` into one file per op group** | **modify/delete**; port every delivery test/hook from blocks `0000`/`0004`/`0006` into `tests/test-backend-ops/{common,fusion,attention,gemm,other}.cpp`; never resurrect the old file; T-75 |
| #86 | `c000059b9` **llama: do not share compute buffers with split mode tensor** | `src/llama-context.cpp`; union with delivery Meta sharing decline (r563); `gate-meta-slot.sh` |
| #87 | `775593b4b` **cuda: add TQ1_0 and TQ2_0 support** | 13 shared files (MMQ/MMVQ/dequantize/quantize-types/convert/getrows/instances); **D401** union with delivery block `0009` (PR #358 authorship); `gate-tq.sh`; op matrix |
| #89 | `630552ef9` tests: run `test_share_prompt` without op offload | server test; adapt to new test layout |

**Re-cut** at `e3f4539a8`: re-cut the 21 blocks from the carry tree, resolve the `test-backend-ops` mapping
block by block (the delivery tests live in `0000`/`0004`/`0006`), keep credit for block `0009`. `set` tree
must equal `carry` tree; `validate-set.sh`, `check-rung-file-sets.py`, `check-credit.sh`.

---

## HOP-8 — server unified-KV full preempt, create_memory move, FA mask RDNA (#91–#105)

| # | commit | risk |
|---|---|---|
| #94 | `000778bff` moe-cache: decide in-graph lookup after experts are pinned | upstream MoE cache — **D402** separate/dormant; inspect interactions with delivery `llama-graph`/scheduler |
| #99 | `a537382b2` **server: pause and recompute a request when unified KV cache is full** | **10 shared files**; block `0016` KV full-stop/admission/slot-sched (`gate-kv-admit.sh`); one union with delivery priority |
| #101 | `9eb67f8fe` **CUDA/HIP: optimize masking kernel for sparse tile fattn, tune RDNA3/4 and CDNA1** | block `0004` FA masked/sparse paths; union, keep RDNA tuning + delivery band predicates; FA matrix |
| #103 | `b8cf501a3` **llama: move `create_memory` into the model classes** | **31 files** (all `src/models/*.cpp`, `models.h`, `llama-model.*`); read every hunk so delivery hooks survive; model-load arm |
| #104 | `5079a9723` release: revert HIP compression | cancels #82; keep both commits carried |
| #105 | `58a8fd55d` tests: count overtaking requests in KV preemption test | server test, adapt |

**Check re-cut:** the `create_memory` move may require a re-cut if a block's loader hunk can no longer sit in
`llama-model.cpp`; assess at the end of the hop (cheap insurance).

---

## HOP-9 — Glimmer 1.5, vocab regex engine, attention output gate (#106–#120)

| # | commit | risk |
|---|---|---|
| #106 | `b4db4ebf8` model: Glimmer 1.5 vision and video (mtmd + converter) | `tools/mtmd/*`, model tables, `common/arg.cpp`; blocks `0018`; additive tables |
| #112 | `af0cdb0a1` **vocab: replace `std::regex` with dedicated pre-tokenizer regex engine** | `llama-vocab.cpp`, tokenizer tests (5 shared); block `0000`/`0012`; union |
| #116 | `79513e8fb` **models: apply attention output gate to strided view, drop `cont`** | qwen4exp + model families; **D403** delivery wins unless op-level measurement shows a win |
| #119 | `fc811bad2` CUDA: few-row MMQ for MXFP4 | `mmq.cu`/`mmq.cuh`/config; delivery MMQ bands; width probe + op matrix | |

Expected: vocab/model conflicts; one build + `test-chat`/`test-tokenizer` where touched.

---

## HOP-10 — NemoChonk rollback, KV re-create on FA disabled, server n_ctx (#121–#135)

| # | commit | risk |
|---|---|---|
| #132 | `3e3b48794` server: report allocated `n_ctx` as `context_length` in router `/v1/models` | server/models; union |
| #133 | `8f3abefc7` **llama: re-create KV cache when flash attention resolves to disabled** | `llama-context.*`; blocks `0012`/`0014`; union, `gate-kv-residency.sh` |
| #134 | `075e6c75d` server: drop `u8path()` | server/common; union |
| #135 | `67c5ad3dd` **models: enable NemoChonk recurrent rollback** | 7 shared files (`llama-context.*`, `llama-memory-*`, models); delivery recurrent-state/rollback bookkeeping (`check-offline-tests.sh`, `gate-ckpt-reuse.sh`); union |

Expected: ~4 conflicts; one build + checkpoint/recurrent gates.

---

## HOP-11 — MMQ load re-quants (q2_k/Q3_K), indexed bias Turing, Inkling SWA (#136–#150)

| # | commit | risk |
|---|---|---|
| #136 | `cf23f7b4b` model: avoid redundant SWA `ggml_cont` copies in inkling2 | `inkling2.cpp`; block `0011`; `gate-inkling-decode.sh` |
| #141 | `f863e4313` **CUDA: MMQ re-quant of q2_k to q8_0 on load** | 6 shared files (`mmq*`, `quantize*`, `ggml-cuda.cu`); delivery quantize dispatch/bands; op matrix + KLD |
| #143 | `d2413cefa` CUDA: group Q heads for indexed bias in MMA FA kernel (Turing+) | block `0004` FA; keep RDNA path; FA matrix |
| #146 | `ca6e2e460` cuda: upcast Q3_K to q8_0 on load for MMQ MMA | quantize dispatch/MMQ load; same as #141, union |
| #147 | `5ceda6dfc` metal: BF16 operator support | Metal only; keep shared `ggml.h` BF16 capability consistent |
| #148 | `517de4be6` vocab: fix Unicode case splitting GPT4O/TEKKEN | `llama-vocab.cpp`; union |
| #149/#150 | `a5377922f` / `1e74fb875` opencl GEMM + FA | OpenCL parity only |

Expected: quantize/MMQ conflicts; run width probe + prefill-logits + relevant op matrices.

---

## HOP-12 — mtmd batch embeddings, DFlash device check, iq2_xs re-quant (**FINAL**) (#151–#165)

**Final re-cut at `18e1bd7e5` (or the pinned snapshot if `master` moved — see T-42).**

| # | commit | risk |
|---|---|---|
| #152 | `7e9975545` **mtmd: transfer embeddings directly to `llama_batch_ext`** | **14 shared files** (`tools/mtmd/*`, `llama-batch.*`, `llama-context*`, server/mtmd callers); blocks `0012`/`0018`; union |
| #155 | `eb5ae1050` llama: check draft devices for DFlash feature buffer access | `llama-context`/draft; delivery DFlash/MTP (block `0013`); union |
| #159 | `8f504eec6` metal: TQ1_0 ternary matmul | Metal-only TQ support; keep consistent with delivery block `0009` and upstream CUDA TQ union |
| #164 | `f8de65784` CUDA: add `__launch_bounds__` to `rms_norm_f32` | `norm.cu` (block `0007`); perf-only, verify op matrix + coherence |
| #165 | `18e1bd7e5` **CUDA: MMQ re-quant iq2_xs to q8_0 on load** | `mmq*`, `quantize*`, `ggml-cuda.cu`; union with delivery quantize dispatch; op matrix + KLD |

**Final re-cut and full release ladder** at the final snapshot, then `validate-set.sh`,
`check-rung-file-sets.py`, `check-block-closure.py`, `check-credit.sh`, `check-gen-docs.sh`,
`preserve.py`, and the full `MANIFESTS.md` release gate ladder on the final tree across the validated arches
(gfx1201 local, gfx1100 via `ssh fingon`, gfx1151 via `ssh halo`). No tag / fork push / image publish without
the maintainer's explicit go-ahead.

---

## HOP-13 — 11 new upstream commits on the snapshot tip (`18e1bd7e5..6a72ead81`, #166–#176)

**Added in-session when `origin/master` moved to `6a72ead81` (11 commits on top of `18e1bd7e5`); the FINAL
re-cut was moved to this snapshot tip `6a72ead81`.**

| # | commit | risk |
|---|---|---|
| #166 `3b72f5d93` | model: default GPT-NeoX to GELU_ERF and save/load hidden activation metadata | `llama-model.cpp/.h` shared loader hooks; model-load / `test-llama-archs` |
| #167 `60623daf3` | ggml-cuda: simplify MMVQ kernel launches | delivery reworked MMVQ (fusions, flattened loop, ksq, bands r419/§118) — union, keep all delivery paths; width probe + MUL_MAT_FUSION |
| #168 `9a618ae3f` | CUDA: MMQ re-quant iq2_s to q8_0 on load | same class as HOP-12 iq2_xs: delivery 4-arg `mmq_util_funcs` + `mmq_get_q8_1_ds_layout(type_x, cc)`; `MUL_MAT type_a=iq2_s` + full matrix |
| #169/#170 | hexagon toolchain manifest; Relic-Y2K convert | parity only |
| #171–#175 | opencl residual-rms_norm fold, Adreno 850 E17, Q4_0 32-bit transpose, GDN chunked prefill/ssm_scan, head-512 int8 attention | OpenCL/parity; T-74 per-line check |
| #176 `6a72ead81` | model: add Quark (QuarkForCausalLM) | arch/tensor/model tables (`llama-arch.cpp/.h`, `llama-model.cpp/.h`, `llama-quant.cpp`, `models.h`, models/quark.cpp, `test-llama-archs.cpp`); T-1/T-6 append rows; `test-llama-archs -a quark` |

**Final re-cut after HOP-13 at snapshot `6a72ead81`** (the HOP-12 re-cut was superseded before cutting).
