# HOP-PLAN — the 169 commits, split into 11 climbs

Computed on 2026-12-06 from `git log --reverse 81a22ceb7..8e821c729` and the per-commit overlap with the
delivery's 2 171 touched files. **Commit numbers below are the ordinal in that ordered list**, not shas of
convenience — `HOP-PLAN.tsv` carries the shas, and `tools/hop.sh` takes shas.

**Carry ranges are written `prev_hop_last..this_hop_last`,** which is git's exclusive-left form: the first
hop's left end is the old base `81a22ceb7`, and each later hop's left end is the **previous hop's last
commit**. Every range below was verified with `git rev-list --count` and they sum to 169. The per-hop
sections list the ordinals and shas for reading; the table's range is what you pass to `tools/hop.sh`.

Boundaries were chosen so that **the hardest commit of a cluster lands at the start of a hop**, where the
session has budget, and the last commit before a boundary is low-risk (so a hop can be closed early
without stranding a half-resolved conflict).

| hop | commits | ordinals | carry range (`hop.sh`) | ≈carry work | re-cut |
|---|---|---|---|---|---|
| **HOP-1** | 21 | #1 … #21 | `81a22ceb7..e89795bf7` | low | – |
| **HOP-2** | 10 | #22 … #31 | `e89795bf7..8f24c2288` | **spine** (KV, kv_rows, SWA, qwen4exp PLE) | – |
| **HOP-3** | 13 | #32 … #44 | `8f24c2288..6d0716cff` | low-medium | – |
| **HOP-4** | 9 | #45 … #53 | `6d0716cff..92f76e5c5` | **spine** (MMA FA maskless RDNA) | **checkpoint** |
| **HOP-5** | 13 | #54 … #66 | `92f76e5c5..800ae7e23` | **heavy** (decision-model API, NVFP4 MMQ, arg rename) | – |
| **HOP-6** | 17 | #67 … #83 | `800ae7e23..ee4671584` | **heavy** (BF16 `supports_op`, ggml internal ops, vulkan kv_rows) | – |
| **HOP-7** | 19 | #84 … #102 | `ee4671584..45b896262` | medium (CUDA internal ops, view init, inkling float4) | **checkpoint** |
| **HOP-8** | 11 | #103 … #113 | `45b896262..c59af87cb` | **structural** — Qwen4 lands, **`0301` retires** | **REQUIRED** |
| **HOP-9** | 24 | #114 … #137 | `c59af87cb..230c2d5d6` | medium (server, mtmd, control vectors, openvino) | – |
| **HOP-10** | 20 | #138 … #157 | `230c2d5d6..7258196bf` | **spine** (qwen4exp MTP math, F8 MMQ, d2t MTP, Gemma4 `-sm tensor`) | – |
| **HOP-11** | 12 | #158 … #169 | `7258196bf..8e821c729` | **heavy** (MoE direct I/O, `MUL_MAT_ID` −1 slots, HIP dpp) | **REQUIRED (final)** |

`checkpoint` = not forced by a structural move, but a cheap insurance re-cut: if the carry chain has
drifted from the block set, this is where it is cheapest to find out (T-25).

---

## HOP-1 — backends, parsers, no spine (#1–#21)

**Why here:** the first 21 commits are almost entirely other-backend and parser work. They are the warm-up
that proves the tooling (carry, guard, build) works before a spine file is touched.

Watch:

| # | commit | what to watch |
|---|---|---|
| #2 | `3e23348af` vulkan CONV_2D/3D | touches the vulkan shader set the delivery already perturbs |
| #11 | `616c931e4` **ggml : add HRX backend** | `ggml-backend-reg.cpp` — the delivery owns the per-arch device-table filter there (`ARCH-VARIANTS`, r401). Add HRX's registration; do not reorder the delivery's filter. |
| #13 | `49f972e13` clef-flash arm loading crash | `llama-model-loader` reachable from many models; check it does not touch the delivery's loader placement |
| #15 | `779b413a6` vulkan fp8 + scaled matmul | a **third** backend growing fp8/scaled-mm. The delivery's fp8 story is `wip/fp8-support/`; keep them disjoint, no shared predicate |
| #21 | `e89795bf7` sycl GDN Replay | the delivery's GDN replay is block `0005`/`0011`. This is another backend's consumer of the same op — **union by construction**, but check the op's contract did not move (a signature change here reaches every backend) |

Expected conflicts: 0–2 trivial. This hop should cost one build.

---

## HOP-2 — the KV and attention spine opens (#22–#31)

**First spine hop.** Everything here touches a file a delivery block owns heavily.

| # | commit | delivery owner | risk |
|---|---|---|---|
| #22 | `713fee7fb` **budget graph nodes for KV cache rotation** | `0012` + `0014` | The delivery **has** a node budget (`graph_max_nodes()`, `scripts/gate-node-budget.sh`). Upstream adds its own accounting for a KV rotation the delivery **also** has (`0014` streamed KV). → Q2: keep the delivery's budget and **count upstream's rotation nodes inside it**. Run `gate-node-budget.sh` in this hop. |
| #23 | `5b1ba66b5` **read K/V through `kv_rows` in the vec FA kernel** | `0004` (`fattn-vec.cuh`, `fattn.cu`) | The delivery's `kv_rows` is **opt-in since r359** (`LLAMA_KV_ROWS_DISABLE=0`) because it measured a **loss on RDNA at every shape** (`INVARIANTS.md` r359, issue #365). Upstream improving the *vec* kernel's kv_rows path does not change that measurement, and does not make it the default. → add the capability, keep the default off, and note the owed re-measure. |
| #25 | `ce94c097b` **reuse SWA cells** shared by several sequences | `0014` (`llama-kv-cache.cpp`) | A residency/cell-reuse rule in the same file as the delivery's attention pool and window provider. → union; **run `gate-kv-residency.sh`** here. |
| #26 | `7dca4a8da` **qwen4exp : simplify the PLE conv graph** | `0012`/`0010` | The delivery folded the PLE conv itself at **r441** (`GGML_CUDA_PLE_CONV_FROM_CONCAT`, `gate-ple-conv.sh`). Upstream "simplifying the graph" may *remove the shape the delivery's fold matches*. → **the delivery's fold must still fire**; run `gate-ple-conv.sh`. This is a prime candidate for a D2xx row. |
| #27 | `103b19e9f` webgpu GDN replay split | – | other backend |
| #28 | `ba16f3f8c` vulkan ROLL shifts | – | other backend |
| #31 | `8f24c2288` vulkan split-K GQA | – | other backend |

Expected: 3–5 real conflicts, all in the union class except #26, which may need a decision.

---

## HOP-3 — models, server, kv_rows conversion (#32–#44)

| # | commit | what to watch |
|---|---|---|
| #32 | `a3f7cb2b9` model : Apertus v1.5 | 5 overlap files, mostly `models.h`/arch tables — the delivery's `0000`/`0012` add rows to the same tables (T-1 archetype) |
| #34 | `441d04598` server : unblock response readers | `server-context.cpp` is delivery-owned by `0016` |
| #36 | `386e41466` CUDA: f16 conversion with kv_rows | same `kv_rows` decision as #23 — keep it consistent |
| #37 | `c82b79886` server `repetition_penalty` alias | `common/arg.cpp` — the delivery's `0017` owns the CLI surface. Pure union. |
| #39 | `6fd26a7ea` unary_op dst strides | `unary.cu` — delivery `0007` adds unary fusions. Union. |

Expected: 3–6 conflicts, all T-1.

---

## HOP-4 — the FA dispatch spine (#45–#53) · **checkpoint re-cut**

| # | commit | risk |
|---|---|---|
| #45 | `30b900181` **CUDA/HIP: use the MMA FA kernel for maskless attention on RDNA** | **This changes the delivery's core FA dispatch.** Files: `fattn-mma-f16.cuh`, `fattn.cu`, `test-backend-ops.cpp`. It is 10 lines, and it moves *which kernel a maskless RDNA decode takes* — exactly the decision block `0004` owns. → Q2 carefully: take upstream's maskless-MMA capability **into the delivery's `switch_ncols2`/band/GQA dispatch**, never the other way round. A dispatch change is **not bit-identical even at constant `ncols`** (`ncols1` feeds `ntiles_x` → `blocks_per_wave` → `pick_parallel_blocks`), so run `gate-prefill-logits.sh --family-switch --device 0,1,2 --sm tensor` and `test-backend-ops -o FLASH_ATTN_EXT -p hsk=<head>`. |
| #52 | `509468d5a` mmvq nwarps for Pascal DP4A | T-1 archetype: upstream adds a row to its `mmvq_parameter_table_id`; the delivery replaced that table with `mmvq-rdna.cuh`. → **add upstream's row to the delivery's table**. |
| #48, #50 | opencl / vulkan soft_max | other backends |

This is the first hop where a green build means nothing — the maskless-MMA change is a *placement*
decision of exactly the class that cost 8× (`TRAPS.md` T-30). **Checkpoint re-cut here**: it bounds how
far a dispatch regression can travel.

---

## HOP-5 — model API refactor and the MMQ family (#54–#66) · heavy

The single densest cluster in the delta (47 overlap-files across 13 commits).

| # | commit | risk |
|---|---|---|
| #54 | `94be107ac` model: clef-omni | 11 overlap files; a whole new model in the arch tables |
| #55 | `08dc1cea9` **llama : refactor decision model api** | 12 overlap files. A *refactor of a shared API*. → This is the T-4 class: signature drift is where the silent bugs live. Read every hunk in every file, even auto-merged ones. |
| #56 | `94f17f659` CUDA: few-row MMQ for NVFP4 | `mmq-few.cu` — the delivery's few-row MMQ band is a **per-arch/per-type `ne11` cap**, and a cap *below* `MMVQ_MAX_BATCH_SIZE` splits the family inside the decode band, which no text gate sees (`GREEDY-PURITY` §118). → union the type row, **do not move the boundary**. `test-logits-width-probe RS=0`. |
| #62, #63 | PDL `__restrict__`, supports_op rejects | `supports_op` is delivery-owned surface (it gates many delivery paths). Union, but **check every delivery path still returns true** where it did |
| #65 | `cdaf1d9e8` rpc SUPPORTS_OP | 4 files incl. `ggml-rpc.h` + backend-reg; the delivery's arch-variants work lives there |
| #66 | `800ae7e23` **ggml : rename the mul_mat scale arguments** | A **global rename** (`src0`/`scale` → operand-named). It will touch the delivery's MMQ/MMVF/MMB/moe kernels everywhere. Mechanical but wide: do it as one dedicated pass, and afterwards re-read every place the delivery *positionally* passes these arguments (T-6). |

---

## HOP-6 — BF16, internal ops, vulkan kv_rows (#67–#83) · heavy

| # | commit | risk |
|---|---|---|
| #68 | `3fcb10c06` **ggml : reject BF16 inputs in `supports_op` for ops without a BF16 kernel (CPU, CUDA)** | **This is the BF16 gate.** The delivery ships BF16 K/V *and* BF16 arithmetic across the FA and hc families. A blanket upstream reject will **disable delivery paths** by making their op unsupported. → Q3 territory: the delivery's BF16 kernels **are** the "BF16 kernel" upstream's test is looking for. Resolution: keep upstream's reject as the *fallback* and **add the delivery's BF16 ops to the allow set**. Then `check-shlib-symbols.sh` and a BF16 K/V text arm. If any delivery BF16 path cannot be proved supported, that is a **stop-and-ask**. |
| #72 | `9b4a75c47` model: Amazon-FMR/Ergo | 8 overlap files, arch tables |
| #76 | `111f42974` CUDA: short conv fusion when `past` is the state cell | The delivery's GDN conv fold matcher (`gdn_conv_norm_match`). Widening the matcher is a **capability**, but a matcher change moves no hash → the arm is **vacuous without a census**. Run the `GGML_CUDA_FUSE_TRACE`/`GGML_CUDA_CONV_DEBUG` censuses (`test-logits-width-probe KV=q8_0 P=3584, ≥4096`). |
| #80 | `c17655bce` vulkan kv_rows FA | third backend; keep `LLAMA_KV_ROWS_DISABLE` semantics identical across backends |
| #84 (next hop) | — | boundary is deliberately before `ggml : add internal ops` |

---

## HOP-7 — internal ops and the ggml core (#84–#102) · checkpoint re-cut

> **The `checkpoint` re-cut is DECLINED** (the maintainer's ruling, 2026-12-06): the climb is carry-only
> through HOP-8's required cut, `WORKLOG.md` 261206.019.  Carry the range, run the per-hop ladder, record
> the evidence -- do not rebuild the block set here.

| # | commit | risk |
|---|---|---|
| #84 | `8c447d583` **ggml : add internal ops** | Structural: new op classes in `ggml.h`/`ggml.c`, with the delivery's `0000` (op/subtype enum) sitting right beside them. → T-1: append the delivery's values **after** upstream's new block, and re-read **every positional initialiser** (T-6). |
| #91 | `c1d374661` CUDA: add internal ops | the backend half of #84 — `ggml-cuda.cu` `supports_op`/dispatch |
| #87 | `994cc45e3` CUDA: vectorize Inkling 2 `depth_mix` with float4 | `inkling2.cu` is delivery-owned by `0011` (`depth_mix_pre_f32`, the loop controller's message view). A float4 vectorisation of the same kernel: **compare the delivery's version first** — the delivery may already vectorise. Run `gate-inkling-decode.sh`. |
| #88 | `ff37ac728` flat 1D CONCAT kernel | `concat.cu` — the delivery's conv fold reads a CONCAT (`PLE_CONV_FROM_CONCAT`, r441). A **new** concat kernel can change which node form the fold matches. → `gate-ple-conv.sh`. |
| #93 | `a89559540` view init after buft max_size split | `ggml.c` view/allocator semantics — `GGML_GLU_INPLACE` and the delivery's `ggml_op_can_inplace` live here. Run `gate-glu-inplace.sh`. |
| #95 | `d39c260e6`, #100, #106, #112 | vulkan/hexagon/opencl — other backends, but `opencl: split backend by operation` (#112) is 81 files; expect backend-reg churn |

---

## HOP-8 — Qwen4 lands; `0301` retires (#103–#113) · **REQUIRED re-cut**

**The structural stop of the whole campaign.**

| # | commit | risk |
|---|---|---|
| #103 | `74e7f4465` **model: qwen4 (#33626)** | The change `0301` back-ported. → **D201**: port `0301`'s two `qwen4exp.cpp` adaptations into block `0010`, then delete `0301`. Then confirm upstream's version of the other 8 files is what the delivery ships (`llama-vocab.cpp`'s only difference is the delivery's `_l` local renames — benign; `conversion/qwen4exp.py` was already identical at campaign start). |
| #105, #106, #109, #112 | rpc, vulkan, ggml version bump, opencl split | mechanical |
| #113 | `c59af87cb` cuda: batch contiguous concat slices | `concat.cu` again — same fold-match risk as #88 |
| #114 (next hop) | — | `metal : support bf16 K/V` opens the next hop |

After this hop: `n_default` drops **20 → 19**, `n_temporary` **2 → 1**, and `patches/FILE-SET-RETIREMENTS.tsv`
gains the `0301` retirement row scoped to the `81a22ceb7 → 8e821c729` transition.

---

## HOP-9 — server, mtmd, control vectors (#114–#137)

| # | commit | risk |
|---|---|---|
| #114 | `a4e5552db` metal: bf16 K/V + kv_rows partial chunks | keeps the BF16 K/V contract identical across backends — coordinate with #68 |
| #115 | `df636cd87` server async-signal-safe handlers | `server-context.cpp`, delivery-owned `0016` |
| #116 | `d293b7dad` return an error instead of aborting when a batch exceeds `n_batch`/`n_ubatch` | **Erode-check this one**: the delivery *depends* on batch sizing in the speculator/verify band (`gate-spec-width-band.sh`). Turning an abort into an error is safe, but check no delivery path relied on the abort as an invariant. `scripts/check-offline-tests.sh` asserts upstream test behaviour here. |
| #125, #126 | server mmproj event removal, openvino | mechanical |
| #128 | `c3e91d61a` vulkan FA flip shader for RDNA3/4 | third backend tuning — **informational only**; do not port it into the HIP path |
| #134 | `8b8de44c2` server/chat: mark media via jinja bitmask | `server-common.cpp`/`server-context.cpp`, 4 overlap files |

---

## HOP-10 — qwen4exp graph, F8 MMQ, d2t MTP, Gemma4 tensor split (#138–#157) · spine

**The hop that decides D203.** Four of its commits are qwen4exp/MTP/tensor-split — the delivery's deepest
rewrites.

| # | commit | risk |
|---|---|---|
| #138 | `a105b1924` **qwen4exp : MTP `eh_proj` as one matmul over all streams and tokens** | **D203 item 1.** The delivery feeds a 3-D `[2*n_embd, hc, n_tokens]` concat to `build_lora_mm` (`qwen4exp.cpp:1483` @ `97fade180`) = `n_tokens` matmuls of `hc` columns. Upstream reshapes to `[2*n_embd, hc*n_tokens]` = **one** matmul. Adopt-and-measure, or refute-and-record: this is a *shape* improvement, not a replacement, so the burden is on **keeping the old form**, and the measurement is a decode A/B on the delivery's Qwen4-35B-A3B shape. |
| #139 | `0a069810e` **qwen4exp : normalise MTP hidden input over full `hc*n_embd`** | **D203 item 2.** An alignment fix against vLLM/SGLang with a reported draft-acceptance gain. Lands on the **adaptive MTP** (`0013`). → adopt, then run the MTP four-axis protocol and confirm the acceptance counts move in the expected direction without moving the target's text. |
| #141 | `8f50b1db9` CUDA: few-row MMQ for F8_E4M3 | the F8 class: `Q8-PREFILL-FOLLOWUP` / the `f8_e4m3` instance question (`INVARIANTS.md` r442, `TODO` #403). Keep the delivery's reachability proof; do not reintroduce a never-reachable tile instance. |
| #143 | `04b24aa53` **qwen35: d2t draft-vocabulary trim for MTP speculative decoding** | A **new speculator capability** on `qwen35.cpp`/`qwen35moe.cpp` (both delivery-owned by `0012`). Pure addition → union, but it changes the draft vocabulary width, which reaches the verify-band and the draft-cache paths: run `gate-spec-width-band.sh` and `gate-spec-reuse-window.sh`. |
| #146 | `4066b9d40` **Gemma 4 assistant heads with the shared target KV for `-sm tensor`** | Placement under a **tensor** split, in `llama_model::layer_weights()` — the delivery's `gate-loop-layer-split.sh` (gate 55) owns exactly this. → union, then **run gate 55 on two devices**. Note the delivery's `0300` relaxed-tensor mode is a *different* split mode; make sure the new rule does not rewrite it. |
| #148 | `fda623ac3` HIP Vega20 MMVQ→MMQ crossover | T-1: upstream adds a per-arch band row. **Vega20 is not in the delivery's served set** (`GGML_CUDA_DEVICE_ARCHES`), so this row is inert here — add it for consistency, do not let it perturb the RDNA rows. |
| #149 | `db7654fe6` control vectors in qwen4exp | union |

---

## HOP-11 — the MoE direct-I/O collision and the last of it (#158–#169) · **REQUIRED final re-cut**

| # | commit | risk |
|---|---|---|
| #158 | `2ed8d0971` **moe-cache : pipelined direct I/O reads of the uploaded experts** | **D202.** +471 lines into upstream's host-side `src/llama-moe-cache.cpp`. Keep upstream's engine **whole**; re-apply the delivery's two small adaptations (`llm_split_mode_is_tensor_like`, the `GGML_OP_RESHAPE` `n_used` cross-check) on top. No coupling to the CUDA slab engine (`0008`), no shared residency policy. Run `gate-host-pool.sh` and `gate-prefill-logits.sh`. |
| #160 | `4f96610ea` vulkan strided F32 OUT_PROD | other backend |
| #164 | `a0292428f` metal native F8_E4M3 | other backend; keep the F8 K/V contract identical |
| #167 | `d27064223` **CUDA: skip slots with id −1 in `MUL_MAT_ID` and `ADD_ID`** | The delivery's MoE gather has its own used-expert **bitmap** (`gate-gather-mask.sh`, r407/issue #398) and a `MUL_MAT_ID` offload decision (`gate-host-pool.sh`). → union: take upstream's id −1 skip **into** the delivery's `mmid.cu` path, and prove the bitmap still reports the same used set. `gate-gather-mask.sh` + a ≤31-token `GGML_OP_OFFLOAD_MIN_BATCH` arm. |
| #169 | `8e821c729` HIP dpp path for `warp_prefix_inclusive_sum` | `vendors/hip.h` + a reduction used by the delivery's GDN/scan epilogues. → union, and **check the delivery's all-reduce and GDN folds still read bit-identical** (`gate-prefill-logits.sh`, and `--sm tensor` for the all-reduce arm). |

This hop ends at the snapshot tip. The final re-cut, the full gate ladder, the fork refresh and the
release tag all happen here — per `MANIFESTS.md` → *Release cycle*.
