# DECISIONS — inherited policy and the questions this climb may open

The previous registers are
[`archive/work/upstream-rebase-261220/DECISIONS.md`](../upstream-rebase-261220/DECISIONS.md) (D401–D407) and
[`archive/work/upstream-rebase-261216/DECISIONS.md`](../upstream-rebase-261216/DECISIONS.md) (D201–D303).
Their rulings carry forward unless this delta changes the facts.  A row marked **OPEN** is a stop-and-ask under
`AGENTS.md` rules 12/13/14.  Nothing in this delta has yet required a new maintainer ruling.

---

## Carried policy (binding without re-asking)

### D401 — TQ1_0/TQ2_0: delivery block `0009` stays the active path

No new upstream TQ commit in `6a72ead81..9c6a37dab`.  Keep the delivery TQ kernels, authorship and credit;
never renumber/replace/narrow delivery TQ types, predicates or instances.  Run `gate-tq.sh` if any shared TQ
file is touched.

### D402 — Upstream MoE cache stays separate and dormant

Upstream's `src/llama-moe-cache.{cpp,h}` engine and the delivery's CUDA slab/expert cache
(`ggml/src/ggml-cuda/moe-expert-cache.{cu,h}`, block `0008`) are **two engines**.  Keep upstream's engine whole
and separate; `--moe-cache-mib` stays default off; the delivery CUDA cache remains the primary default path.
Union this delta's upstream cache commits (`cf11ccf42` warmup, `3432cc9af` Apple speculative-page fix,
`d106dbe71` server mmproj VRAM with `--moe-cache-fit`, `841b0c287` DFlash draft contexts) into the CLI/fit/
server plumbing without changing delivery defaults or routing delivery expert access through upstream's engine.

### D403 — `qwen4exp`: the delivery graph is the default; measure genuine additions

`0301` stays retired.  The delivery `qwen4exp.cpp` graph (QSA derived visibility, PLE conv fold, hc fusions,
DFlash taps, MTP head) is the default.  `20dfac565` touches `qwen4exp.cpp` for `--kv-offload-dir`; union its
capability without replacing the delivery graph.  Adopt an upstream graph change only with an op-level /
four-axis A/B; keep both arms and record any owed measurement (never silently replace).

### D404 — Delivery tests in `tests/test-backend-ops/` are preserved

Upstream's split tree is already in place (`attention.cpp`, `fusion.cpp`, `gemm.cpp`, `common.{cpp,h}`,
`other.cpp`, ...).  Port every upstream test addition and keep every delivery test/hook (harness hooks, HC/MMB/
quant/TQ/FA cases).  Never drop a delivery case to resolve a conflict.

### D405 — NextN hidden width and `n_embd_out_impl`

Both capabilities stay: the delivery's `n_embd_out_impl` / graph-produced row width (`gate-embeddings.sh`, r486)
and upstream's separate NextN hidden width.  Widen, never rename or narrow.  This delta adds upstream's
`mtmd` -> `llama_batch_ext` move and server embeddings pool span; keep the delivery row-width contract.

### D406 — Server scheduling: delivery admission/full-stop/parking priority

Where upstream and the delivery both own a server scheduling site, make one union with the delivery's
admission/parking/full-stop approach as priority (`block 0016`, `gate-kv-admit`, `gate-park-idle-slots`,
`gate-cache-ram`, `gate-prefill-fairness/duty`, `gate-server-text-reuse`).  Upstream's new capabilities
(router eviction guard `8aa63a888`, id_slot range check `9fe57f753`, hint injection `2bd161d32`, A2A/embeddings
pool span `aa23e8815`) are added where they do not displace a delivery mechanism.

**HOP-5 outcome (tree `9fcf52809`, 2026-12-24).** `2bd161d32` hint injection unioned: `prompt_hints` field appended
after the delivery server chat params, `--prompt-hints` (`LLAMA_ARG_PROMPT_HINTS`) added to `common/arg.cpp`,
`common/chat.{cpp,h}`/`common/json.h`/`server-common.{cpp,h}`/`server-context.cpp`/`server-realtime.cpp` unioned;
delivery chat/CLI/server admission and tool-text protection kept, `check-gen-docs.sh` PASS, `test-chat`,
`test-arg-parser`, `test-server-component` PASS.  No server scheduling site was displaced.

**HOP-10 outcome (tree `f7b4958eb`, 2026-12-24).** `aa23e8815` server embeddings pool span API auto-merged across
`llama-ext.h`, `llama-graph.h`, `server-common.{cpp,h}`, `server-context.cpp` and `server-task.h`; the delivery's
admission/full-stop/parking sites were untouched (`gate-kv-admit.sh` PASS, `gate-park-idle-slots.sh` PASS), as was
the `n_embd_out_impl` row-width contract (`gate-embeddings.sh` 4/4 PASS, `test-server-component` 83/587/0).  No
scheduling site was displaced; the new `pool_groups`/`pool_unit` path itself is owed a targeted Python/unit arm
(`TODO` #500).

### D407 — Sparse-tile FA / RDNA tuning

The delivery keeps its sparse-tile FA gates and RDNA tuning (`TODO` #484).  This delta's FA commits
(`3829b077c` ncols2 trimming, `471dec17a`/`205...` Vulkan, `e4b54f391` soft-max sweep) are unioned with
delivery FA instances preserved; measure only where an upstream hunk would replace a delivery path.

**HOP-9 outcome (tree `b2f9ff421`, 2026-12-24).** `3829b077c` FA ncols2 trim unioned: upstream's
`ncols2_max`/head-80 gap and trimmed f16-f16 TUs adopted; delivery's 48 typed-pair TUs keep every shape (generator
trim gated to f16-f16; `preserve.py` FA instances 7742 unchanged), delivery's GQA16-WMMA/split-aware/RDNA4 rules
kept; `FLASH_ATTN_EXT` 8041/8041 x3 and KLD `0.000000 / 100.000 %`.

**HOP-10 outcome (tree `f7b4958eb`, 2026-12-24).** `e4b54f391` soft-max sweep fusion touched only the CPU
backend (`ggml-cpu/ggml-cpu.c`, `ggml-cpu/ops.cpp`, plus two T5 f16-mask perf cases in
`tests/test-backend-ops/attention.cpp`); no delivery CUDA FA/attention dispatch or instance was touched.
`6530e17ae` Vulkan large-head cap only added an Adreno test case, unioned with the delivery mixed-K/V FA loop.
`FLASH_ATTN_EXT` 8042/8042 x3, `SOFT_MAX` 241/241 x3, canonical prefill KLD `0.000000 / 100.000 %`, coherence
`1c5d32ac537d`.  No delivery arm removed; D407 remains a record of the union.

---

## Delta-specific rows (open only if a conflict reaches them)

### D501 — `--kv-offload-dir` vs delivery streaming/growable KV and hybrid memory (HOP-2)

**Context.** `20dfac565` adds a mapped-file K/V tier for sparse-attention layers and touches 20 shared files
(`llama-kv-cache.*`, `llama-memory-hybrid*.{cpp,h}`, `llama-memory.h`, `llama-context.cpp`, `llama-model.cpp`,
`qwen4exp.cpp`, `nemochonk.cpp`, `common/*`).  The delivery owns streaming/growable KV (block `0014`), residency/
attendance, hybrid-index memory and the qwen4exp/nemochonk graphs.

**Default rule (union).** Add the capability opt-in, keep the delivery's streaming/residency/window paths and
defaults, and preserve all delivery knobs (`preserve.py`).  **Question for the maintainer only if the two
compete for one allocation/residency decision or a delivery path must be narrowed:** which mechanism owns it?
Until asked, keep both where they can coexist.

**HOP-2 outcome (tree `158e16407`, 2026-12-24).** Upstream's `--kv-offload-dir` capability is unioned as an
opt-in across `common/arg.cpp`, `llama-kv-cache.*`, `llama-memory-hybrid*`, `llama-memory.*`, `llama-model.cpp`
and `llama-graph.cpp`, with the delivery's `kv_window_setup()`/streaming/residency setup kept alongside it and
all delivery params/knobs preserved (`preserve.py` PASS, `gate-kv-residency` PASS, prefill KLD 0.000000 / 100 %).
Upstream's 6-line `qwen4exp.cpp` `sel_rows`/`sel` hunk is inapplicable to the delivery's differently-shaped
`build_attn_qsa` (delivery keeps its own `top_k` mask path, D403) and was dropped; no delivery mechanism was
removed.  No maintainer ruling was needed; D501 remains a watch item only if a future change makes the two
features compete for one allocation/residency decision.

**Status:** CARRIED — capability unioned; delivery streaming/residency priority preserved.

**Also (HOP-4, 2026-12-24):** `841b0c287` (DFlash draft-context fit + draft ubatch in `--moe-cache-fit`) was
unioned into the CLI/fit plumbing (`common/fit.cpp` signature and `common/common.cpp` paired draft ctx_other/
draft ubatch) with the upstream MoE cache left separate/dormant; `2cd6e67b0` unified the dp4a MMQ data layout
across archs (delivery quantize routes/MMQ bands and the D2S6 enum/member kept, D4 for Q2_K on every arch).
No delivery arm was retired and no new maintainer ruling was required.

### D502 — Inkling 2 `OUT_PROD` depth mix (`cbe12fcef`, HOP-6)

**Context.** Upstream changes the inkling depth mix to `OUT_PROD`, touching `inkling2.cpp`,
`inkling2.{cu,cuh}`, `llama-graph.*`, `llama-cparams.h`, `arg.cpp`, tests.  Delivery block `0011` owns the
Inkling 2 decode fusions (`depth_mix_pre_f32`, loop controller, FILL/PAD) and `gate-inkling-decode.sh`.

**Carried rule (D403 analogue).** The delivery's Inkling decode path stays the default; adopt upstream's
`OUT_PROD` only with an op-level/four-axis A/B and keep both arms if measured.  Do not replace the delivery
`depth_mix_pre_f32` without that measurement.

**HOP-6 outcome (tree `bb419d95f`, 2026-12-24).** Upstream's `OUT_PROD` depth-mix form is unioned without
replacing the delivery kernel: `depth_mix_pre_f32` stays the default on RDNA3_0/3_5/4 (`GGML_CUDA_DEPTH_MIX_PRE`,
census 27 unique shapes in `gate-inkling-decode`), adapted to write upstream's `[n, Q, T]` destination layout
with the same arithmetic; the delivered `loop_ctrl` kernels keep the generalized `[n,T]`/`[1,n,T]` view strides
and the `GGML_CUDA_LOOP_CTRL_MSG_VIEW` knob/census is retained on upstream's new `[n,1,T]`-view matcher.  The
upstream matcher changes were ported into `ggml-cuda-try-fuse.cu` (`ggml_cuda_match_depth_mix` OUT_PROD form;
new view branch in `ggml_cuda_try_fuse_loop_ctrl`; old legacy `CONT(VIEW)` path kept).  Op-level oracle
`test-backend-ops -o DEPTH_MIX/LOOP_CTRL/PAD/FILL` green vs CPU; one greedy text across all switches; no delivery
arm removed.  No maintainer ruling needed; D502 remains a record of the union.

### D503 — HGGC backend / GLM-5.4 / new model families (HOP-8/9)

**Context.** `5f8595928` adds a new `ggml` backend (`HGGC`), `29bf7a1b2` adds GLM-5.4 text support, plus
plamo2 `n_rot`, minimax-01 loader validation, Haiku build.

**Rule.** Additive capabilities: append tables/rows/fields, never shift a delivery enum or break the delivery
backend target/arch-split wiring.  No feature retirement.  Run `test-llama-archs`, `test-backend-sched`,
`test-arg-parser`, `check-shlib-symbols.sh`, `validate-set.sh` at the final re-cut.

**Status:** CARRIED policy — no open question.

**HOP-9 outcome (tree `b2f9ff421`, 2026-12-24).** `5f8595928` HGGC backend: additive rows/iface/CMake/backend-reg
merged with delivery backend/arch-split wiring intact; the only conflict (`ggml-cuda/mm.cu`) was inapplicable
upstream guards on the delivery's rewritten void cuBLAS impl, so the delivery side was kept (net `mm.cu` diff zero);
`check-shlib-symbols.sh` 16/16.  `29bf7a1b2` GLM-5.4: model-arch rows/graph/quant/tests appended; delivery
`llama_model_n_layer_weights` kept alongside upstream `llama_model_n_layer_offload`, and `n_layer_weights()`
excludes `layer_reuse` trailing KV slots so GLM_LOOP places physical weight layers; `common/fit.cpp` uses it.
No delivery enum shifted or arm retired; `test-llama-archs` reaches only the known pre-existing gemma4 abort.

**HOP-8 outcome (tree `7b1187dce`, 2026-12-24).** `cc69a1f76` moved mtmd embeddings to `llama_batch_ext` across
`common/common.{cpp,h}`, `common/speculative.cpp` and `tools/server/server-context.cpp` (server_media/mbatch
`embd_source`, `add_media`/`transfer`/`mtmd_helper_decode_batch_chunk`); the delivery `n_embd_out_impl`/
graph-produced row-width contract (`gate-embeddings.sh` PASS 4/4) and server admission/parking were untouched
auto-merges.  `fea8bb72b` GLU in place was unioned with the delivery `GGML_GLU_INPLACE` rule as priority (T-209);
`gate-glu-inplace.sh` PASS (saving 149.60 MiB / 25.7 %, ON==OFF text).  No delivery arm removed and no maintainer
ruling was needed.

### D504 — Embeddings server pool span API and `llama_batch_ext` mtmd move (HOP-8/10)

**Context.** `cc69a1f76` moves mtmd embeddings to `llama_batch_ext`; `aa23e8815` adds an embeddings pool span API
across `llama-ext.h`, `llama-graph.*`, `server-common.*`, `server-context.cpp`, `server-task.h`.

**Rule.** Keep the delivery's `n_embd_out_impl` row-width contract and server admission/parking priority; union
upstream's APIs around them.  Run `gate-embeddings.sh`, server gates and `test-server-component`.

**Status:** CARRIED policy — no open question.

**HOP-8 outcome (tree `7b1187dce`, 2026-12-24).** `cc69a1f76` (mtmd embeddings -> `llama_batch_ext`) auto-merged
with the delivery `n_embd_out_impl` row width and server admission/parking intact; `gate-embeddings.sh` PASS 4/4
(Qwen4-35B-A3B Q8_0 width 2048 vs declared 8192, control 4B 2560), `test-server-component` 83/587/0.  No delivery
mechanism was displaced; `aa23e8815` (HOP-10) remains the next touch of this area.

**HOP-10 outcome (tree `f7b4958eb`, 2026-12-24).** `aa23e8815` (server embeddings pool span API) auto-merged;
`send_embedding` still sizes rows from `llama_get_embeddings_n_embd()` with the declared-width fallback and the
new `pool_groups` path reuses that `n_embd_out`, so the delivery row-width contract holds
(`gate-embeddings.sh` PASS 4/4).  `LLAMA_MAX_POOL_SPANS` moved to `llama-ext.h`, `server-task.h` gained
the `pool` span/groups fields, and delivery server admission/parking stayed intact (`gate-kv-admit.sh` PASS,
`gate-park-idle-slots.sh` PASS).  No delivery mechanism displaced; targeted `pool_groups` validation filed as
`TODO` #500.

### HOP-10 outcome — `38eff1303` host-resident MoE mmap prefetch skip and open follow-ups (tree `f7b4958eb`, 2026-12-24)

`38eff1303` (T-211) auto-merged in `src/llama-model.cpp`: the loader now scans `ml.ctx_map` for host-buffer
`exps.weight` tensors and disables the whole-file startup mmap prefetch when MoE routed experts are host-resident,
so cold experts are not faulted in before the cache initializes.  The delivery host-resident MoE / `-lme` /
`--host-experts` placement and the loader's mmap/validation path are unchanged; `gate-host-pool.sh` 60/60 PASS
and `gate-host-read-transport.sh` 30/30 PASS (`bcff534f778e`).  `gate-uma-experts.sh` is the APU GTT-store gate
and could not run on discrete local gfx1201; `halo` is gfx1151 APU and is recorded as `TODO` #499.  All other
HOP-10 commits auto-merged with delivery lines preserved (T-74 16 shared files, 0 new missing delivery lines;
`preserve.py` PASS LOST 0).  No new maintainer ruling was needed for the carry; the final re-cut / `main` merge /
release `r629` is an **OPEN approval gate** (`AGENTS.md` rules 12/13/14; tracked as `TODO` #497), not a D5xx
implementation decision.  Additional forwarded issues: pre-existing gemma4 prune null-buffer abort in
`test-llama-archs` (`TODO` #498, `LLAMA_KQ_MASK_DERIVED=0` passes 10/10; distinct from the known 3-GPU crash);
`pool_groups` unit test (`TODO` #500).
