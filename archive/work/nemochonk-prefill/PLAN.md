# NemoChonk prefill campaign — detailed plan

This plan is ordered by leverage and dependencies.  Each step names the files to inspect, the first
experiment, the implementation shape, the oracle and the exit criteria.  Start at STEP 0; do not write a
kernel before its step's baseline and oracle are recorded.  All work is on a **separate `~/llama.cpp` branch**
(for example `wip/nemochonk-prefill` in the fork checkout), never on the delivery branch.

**Added 2026-12-27:** `FP4-LEADS.md` extends the campaign's FP4 work into decode/verify and the host-expert
CPU path (`FP4-L1` MXFP4 in `MOE_CPU_MISS_POOL`, `FP4-L2` weight-stationary multi-token decode/verify,
`FP4-L3` decode-width grouped NemoChonk chain, `FP4-L4` opt-in FP8-WMMA prompt arm, `FP4-L5` NVFP4
planes/calibration, `FP4-L6` FP4 KV).  These are unmeasured leads; use that file for the work items, delivery
file pointers, measurement order and oracles.  The STEP list below remains the prefill/campaign plan.

Quick navigation: [STEP 0](#step-0--baseline-instruments-and-censuses) ·
[STEP 1](#step-1--true-sparse-top-k-attention) ·
[STEP 2](#step-2--filtered-indexer-and-ordered-top-k) ·
[STEP 3](#step-3--expert-batching-and-prompt-pass-amortisation) ·
[STEP 4](#step-4--rdna4-mxfp4-grouped-expert-kernel) ·
[STEP 5](#step-5--gdp--recurrent-prefill) ·
[STEP 6](#step-6--remaining-nemochonk-graph-overhead) ·
[STEP 7](#step-7--residency-long-context-tuning-and-closeout)

## STEP 0 — Baseline, instruments and censuses

**Priority:** P0 (blocks everything else).  **No production code.**

### 0.1 Long-context baseline

The existing numbers are 8K/32K only.  Record a controlled 131K and 297K baseline on this box:

- use one deterministic prompt generator and a fixed token-length prompt, e.g. a repo prompt repeated/sliced
  to 131072 and 299008 tokens; record the exact prompt file and token count;
- arms:
  - production default: no `ROCBLAS_USE_HIPBLASLT` pin (hipBLASLt allowed), `-ncmoe 40 -lme auto`,
    `-fa on -ctk q8_0 -ctv q8_0`, `-b 8192 -ub 2048` and `-ub 8192` (and a safe wider arm after STEP 1);
  - comparison pin: `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`;
- record wall time and `llama-bench` prompt eval tok/s; repeat where variance matters (long-context runs are
  minutes, so at least 2 repeats on the primary arm);
- run at least one `llama-cli` same-seed greedy arm at a short prompt to certify the build's text anchor.

Suggested first commands (replace `PROMPT` with the generated file or use `llama-bench -p 131072 -n 0` for the
first timing pass):

```bash
cd ~/llama.cpp
PID=$$
HIP_VISIBLE_DEVICES=0 timeout 600 ./build-rocm/bin/llama-bench \
  -m /llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf \
  -p 32768 -n 0 -ngl 99 -ncmoe 40 -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 2048 -r 1
```

Do not run two GPU jobs at once; every long run gets `timeout`; write raw logs under
`wip/nemochonk-prefill/results/` or `~/.cache/rdna-boosts/nemochonk-prefill/`.

### 0.2 Per-phase / per-op profile

Use `rocprofv3` (or the repo's existing kernel tracing recipe) on a short-to-mid prompt and one long prompt to
rank kernel time by phase:

- attention (`FLASH_ATTN_EXT` / `TOP_K_MASK` / `TOP_K`),
- indexer (`LIGHTNING_INDEXER` / top-k),
- GDP/recurrent (`GATED_DELTA_NET`, conv, norms),
- routed experts (`MUL_MAT_ID` / MMQ / MMB / dequant),
- dense/shared/wide residual/norm/rope/router,
- host-expert staging / H2D copies and any `MOE cache` staging kernels.

Censuses to collect before changing anything:

- `GGML_SCHED_DEBUG=2` (or `llama-cli -lv 4`) for split graph placement, host-expert copying, staging and
  fusion lines;
- existing MoE prefill census lines (`prefill MoE fusions`, `prefill_stage_used:` or the current equivalents)
  — identify exactly where host tables are copied and how many times per ubatch;
- `ggml_cuda_info()` / startup log for `MOE_EXPERT_CACHE_MIB`, arena, slots/table and residency;
- for the dense path, note whether a run prints the `ROCBLAS_USE_HIPBLASLT=0` exact-order warning (it does on
  this model: 393 BF16 tensors / 7.9 GiB).  Record the production-default vs pin delta at each depth.

### 0.3 Deliverable

`MEASUREMENTS.md` in this directory (or a dated section in `README.md`) with:

- exact commands, environment, build commit/tree, prompt token counts, model file hashes;
- a table of `pp` tok/s for each arm/depth (minimum: 8K, 32K, 131K, 297K for default; 8K/32K for the pin);
- a ranked phase table in ms/chunk and % share at 8K and 131K;
- the Stage A/B/C census output (mask bytes/shape, n_kv vs top_k, indexer score bytes, host copy counts/bytes,
  kernel time share).

Exit criterion: the team can answer "what consumes the 131K prompt time, and how much of it is sparse
attention/mask, indexer, host copy, expert GEMM, GDP, or dense?" from this one file.

---

## STEP 1 — True sparse top-k attention

**Priority:** P1.  **Expected leverage:** very large at 32K–300K.

### Current behaviour (inspect and confirm)

- `src/models/nemochonk.cpp` `build_mqa()` passes `top_k` to `build_attn()`.
- `src/llama-graph.cpp` `build_attn(llm_graph_input_attn_kv*, ...)` for inference builds a dense mask via
  `build_top_k_mask(mask, top_k, il)` (`ggml_fill(-inf)` + `ggml_set_rows` + `ggml_add`) and then calls
  `build_attn_mha(..., kv_rows = nullptr, ..., n_kv_pad = 0)` — so **flash attention still iterates every KV
  cell** and the dense mask is materialised per layer/per ubatch.
- The row-list (`kv_rows`) form is opt-in and excluded for `LLM_ARCH_NEMOCHONK`
  (`src/llama-context.cpp` `kv_rows_supported` condition); the `gather_host_kv` path only triggers under
  multi-backend file-backed KV.

### 1A — census and oracle first

- Instrument or infer the exact mask size `n_kv × n_tokens` per DSA layer at 131K and the time spent in
  `TOP_K_MASK`/`FLASH_ATTN_EXT`.
- Confirm the indexer is already skipped at `n_kv <= top_k` (`build_indexer_top_k` returns null), so STEP 1
  only matters above 2048 tokens.

### 1B — implementation options (try in order, measure each)

1. **Re-enable/repair the row-list form for NemoChonk**: allow `llama_kv_cache` row indices (`kv_rows`) for
   `LLM_ARCH_NEMOCHONK` under a WIP switch; `build_rows_in_cell_order` already sorts top-k indices in cell
   order for deterministic summation.  Check the FA kernels (`ggml/src/ggml-cuda/fattn.cu`,
   `fattn-*.cuh`) support the row path for the NemoChonk shapes (head dim 256, MQA 16:1, q8_0/bf16, causal) and
   that the dense mask is not built.  Check whether the existing `kv_rows` opt-in path has other restrictions
   (the `cparams.fused_kv_rows`/probe setup) that need a NemoChonk-safe gate.
2. **Dedicated sparse-MQA kernel** if row-list FA cannot serve the shape efficiently: take `q`, `k_cache`,
   `v_cache`, `top_k` indices and compute attention only over those `top_k` cells (read the K/V cache directly
   at the selected cell; optional quantized cache support q8_0/bf16; deterministic key order).  Fuse or
   parallelise the 16 query heads per query cell as appropriate for RDNA4 wave32 BF16 WMMA / gfx12.
3. Always keep the existing dense-mask path as the reference and as the `=0` kill-switch arm.

### Oracles / gates

- **Selection/attention equivalence**: compare the sparse arm against the dense-mask reference on logits or
  token probabilities at fixed prompt; target `gate-prefill-logits.sh` KLD ≤ the delivery limit and same-top-p,
  and if arithmetic summation order is genuinely identical, demand 0.000000 / 100.000 %.  If row order changes
  accumulation, record it as a family switch with a KLD point (maintainer decision).
- **Op-level**: add or extend a `test-backend-ops` case for sparse attention if the kernel is new (or validate
  with a fixed-tensor harness under `wip/`) comparing against a CPU/dense reference including MQA/head 256 and
  quantized KV.
- **Census (non-vacuity)**: a line printing `n_kv`, `top_k`, rows served, and mask bytes avoided/bypassed; a
  `=0` arm must show the dense mask path and a slower long-context rate.
- **Text**: same-seed greedy text on a fixed prompt, both production default and pin-comparison arms.
- **Performance**: long-context `pp` at 32K and 131K; also check decode/verify doesn't regress (top_k changes
  should not affect short decode, but verify `n_kv <= top_k` and MTP verify arms).

### Likely files

`src/models/nemochonk.cpp`, `src/llama-graph.cpp`, `src/llama-graph.h`, `src/llama-context.cpp`,
`src/llama-kv-cache*.{cpp,h}`, `ggml/src/ggml-cuda/fattn.cu`, `ggml/src/ggml-cuda/fattn-*.cuh`,
`ggml/src/ggml-cuda/ggml-cuda.cu`, possibly `ggml/src/ggml-cuda/top-k-mask.cu`.

### Exit criteria

Sparse attention no longer scans all `n_kv` cells and no longer materialises `[n_kv, T]` mask per layer;
non-vacuous census, fixed-text/KLD oracles green, long-context prefill materially faster, `=0` restores the
old path, and the change is documented as a WIP prototype with exact commands.  Do not promote to delivery
without the maintainer's go-ahead.

---

## STEP 2 — Filtered indexer and ordered top-k

**Priority:** P2.  **Expected leverage:** large at 32K–300K.

### Current behaviour

`src/models/nemochonk.cpp` `build_indexer_top_k()`:

- `ggml_lightning_indexer(q, keys, weights, mask)` computes scores for **every** key for every query token;
- `ggml_top_k(scores, indexer_top_k)` runs the generic top-k over the full `[n_kv, n_tokens]` rows;
- at 131K × 4096 tokens the float score matrix alone is ~2.1 GB per DSA layer (×8 layers).

### 2A — instrument and understand

- time `LIGHTNING_INDEXER` and `TOP_K` separately at 8K/32K/131K and record the score-matrix allocation size;
- verify the tile kernel currently used for `n_embd=128, n_head=4` (the 8-token tile kernel,
  `ggml/src/ggml-cuda/lightning-indexer.cu`) and whether the generic top-k uses radix/bitonic/argsort on HIP.

### 2B — implementation direction

Implement an **exact** two-stage selection path for NemoChonk's indexer (behind a WIP switch, default off until
gated):

1. **Sampled bound**: score every `S`-th key (start `S=16`), derive a per-row lower bound from the sampled
   rank at `ceil(top_k/S)` plus a conservative margin (document the statistical/safety argument; fall back
   to the full path whenever the bound is not safe or a candidate list overflows);
2. **Candidate filter**: score every key; keep only scores above the bound into a compact candidate list,
   with a deterministic order;
3. **Ordered top-k** over the candidate list only, producing the exact same top-k set and tie order as the
   dense path;
4. Keep the full-score path as the fallback and as the `=0` arm; never silently drop a survivor.

Alternative if the bound approach is too risky for exactness in a first pass: fuse `LIGHTNING_INDEXER` with
the first top-k reduction, or stream candidates in tiles to avoid the full score matrix; the key requirement
is **no full-row materialisation** and exact top-k.

### Oracles / gates

- **Unit/op oracle for top-k exactness**: synthetic score rows with ties, repeated values, negative scores,
  extreme dynamic range, all-equal rows, `n_kv` at boundary values (≤2048, just above, 32K, 131K, 300K) and
  overflow/fallback cases: the candidate path must return the same sorted/ordered index set as the dense
  reference (or the documented tie rule).  Add a dedicated WIP test harness under `wip/nemochonk-prefill/`
  and/or a `test-backend-ops` case if the path becomes a new op.
- **Model logits**: `gate-prefill-logits.sh` or fixed-logit comparison at 32K/131K; text hash unchanged.
- **Census**: lines for sample count, candidate count, fallback count, `max/candidate overflow` and
  `full score bytes avoided`; the fallback must be exercised by an adversarial/overflow test so it is not
  dead code.
- **Performance**: time breakdown at 32K/131K; indexer+top-k share before/after.

### Likely files

`src/models/nemochonk.cpp`, `ggml/src/ggml-cuda/lightning-indexer.cu`, `ggml/src/ggml-cuda/lightning-indexer.cuh`,
`ggml/src/ggml-cuda/top-k.cu`, `ggml/src/ggml-cuda/indexer-topk.cu` (existing QSA/indexer machinery may offer
reusable patterns, but keep the NemoChonk path independent and exact), `ggml/src/ggml-cuda/ggml-cuda.cu`,
`ggml/include/ggml.h` if a new op is required (new op needs the usual capability/backend checks and maintainer
review).

### Exit criteria

Full `[n_kv, T]` score matrix is no longer materialised in the default candidate path; exact top-k oracle
passes including ties/boundaries/overflow; fallback works and is censused; same text/logits (or an approved
family-switch KLD); measurable long-context speedup.

---

## STEP 3 — Expert batching and prompt-pass amortisation

**Priority:** P3.  **Expected leverage:** already ~40–45 % from larger ubatch alone; further if copies
serialise.

### Observations already measured

On this box, fixing everything else and changing only `-ub` (prompt 8K/32K, `-b 8192`, default dense path):

- `pp8192`: `-ub 2048` 1,919 → `-ub 8192` **2,789 tok/s** (+45 %);
- `pp32768`: `-ub 2048` 1,748 → `-ub 8192` **2,480 tok/s** (+42 %).

The mechanism: each NemoChonk prompt ubatch routes almost every expert in every MoE layer; host-resident
experts (`-ncmoe 40`) are staged/copied per MoE op per ubatch.  A larger ubatch amortises the copy and gives
each expert GEMM many more token rows (at 2048 tokens, ~40 tokens/expert; at 8192, ~160; at 12288, ~240).
The llama.cpp graph still traverses all layers per ubatch; the ideal is a layer-major multi-chunk pass like a
model-specific engine, but **first measure how far wider ubatch + fixing mask memory gets us**.

### 3A — quantify the current copy and compute budget

- Use existing censuses (`prefill_stage_used`, `prefill MoE fusions`, `MOE_EXPERT_CACHE_MIB` startup/slab
  lines, `GGML_SCHED_DEBUG=2`) and `rocprofv3` to split per-ubatch time into:
  - H2D staging/copy (bytes and ms),
  - routed expert GEMM,
  - mixer/attention/indexer/GDP.
- Run a ubatch sweep 2048/4096/8192/12288/16384 at 8K and 32K (after STEP 1 removes dense-mask memory; before
  STEP 1, note that mask memory grows with ubatch).  Check correctness (same-seed text / logits, MTP verify
  unaffected) and VRAM/arena interaction (the slab/arena may shrink at large ubatch — see the existing
  `wip/bimodal-slab/` notes; do not repeat that mistake).

### 3B — implementation path

1. **Low-risk first**: make large `-ub` safe and fast for NemoChonk:
   - eliminate or bound mask memory (STEP 1),
   - check GDP/recurrent chunked path handles large ubatch (current `GDN_CHUNKED` chunks prefix and runs a
     sequential tail; verify state/rollback equality across `-ub` widths),
   - ensure host-expert staging is issued once per MoE op and overlapped (no per-expert host sync; use copy
     stream/events; check existing `stage_input`/`moe_cache` staging pipeline).
2. **True layer-major prompt pass (if wider ubatch is insufficient or memory-limited)**: design a
   NemoChonk-specific (or general) prompt-pass runner that processes `K` consecutive chunks of `C` tokens
   through a layer before moving to the next layer:
   - mixer/router/state updates remain per-chunk in sequence (so recurrent/KV state is identical to chunked
     execution);
   - the `K` chunks' routed-expert tasks are bucketed and evaluated together (grouping tokens per expert in
     deterministic fixed-point or current accumulation order);
   - missing host experts are copied once per layer for all `K` chunks, with a small staging ring and
     early prefetch of the next layer's likely experts;
   - the last chunk/short tail falls back to the normal path.
   Start with a WIP prototype / separate branch; this touches `llama_context` execution, so keep it behind a
   WIP switch and never disturb the default graph until gated.
3. **Copy/compute overlap**: issue the next layer's host-expert copies on a copy stream while the current
   layer computes, where bandwidth allows; measure with/without overlap (avoid adding a sync that serialises
   the stream).  Keep the existing `stage_input`/prefetch infrastructure where it already does this.

### Oracles / gates

- **Exactness**: same-seed greedy text across `-ub` widths and across prompt-pass on/off; fixed logits/KLD
  where grouping changes summation order.  Deterministic grouping/order is required; if a fixed-point
  accumulation changes numerics, treat it as a family switch with maintainer sign-off and a KLD record.
- **Census**: number of host expert copies/bytes per ubatch or per prompt pass, rows/expert, staging
  ring/evictions, % overlap (if instrumented).  Verify that larger ubatch/pass actually reduces copies/bytes
  per token and increases rows/expert.
- **Performance**: `pp` tok/s at 8K/32K/131K; also check decode unaffected (no extra copies on decode arm).
- **Memory**: VRAM peak, host-pinned bytes, arena size/slabs; large ubatch must not starve the expert cache or
  abort.

### Likely files

`src/llama-context.cpp`, `src/llama-graph.cpp`, `src/models/nemochonk.cpp`, `ggml/src/ggml-backend.cpp`,
`ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/moe-expert-cache.cu`, scheduler/slab code as needed.
Any new option/env is catalogued in `ENVIRONMENT.md`/`DIAGNOSTIC.md` according to the delivery rules if it is
ever promoted.

### Exit criteria

Either (a) large `-ub` plus STEP 1/2 already reaches the target long-context throughput with exactness and no
memory regression, or (b) a working layer-major prompt-pass prototype demonstrates the extra gain with
censuses and exactness.  Record the chosen shape and why.

---

## STEP 4 — RDNA4 MXFP4 grouped expert kernel

**Priority:** P4.  **Expected leverage:** large expert compute win.

### Current state

- NemoChonk's routed experts are `GGML_TYPE_MXFP4` (up/down per expert; K=768/4096).
- On RDNA4 the generic dispatch sends these through MMQ configs (`ggml/src/ggml-cuda/mmq-config-rdna4.cuh`)
  / fallback paths.  The routed exact MMB MXFP4 path is RDNA3.5-only in the current tree (search for
  `GGML_TYPE_MXFP4` and `GGML_CUDA_CC_IS_RDNA3_5` in `ggml/src/ggml-cuda/mmb.cu`); RDNA4 has no dedicated
  tiled MXFP4 grouped expert kernel.
- Our short sweeps show `GGML_CUDA_DISABLE_MMQ_ROUTED=1` is nearly flat at 8K, so prove the expert kernel's
  share at the target shapes before rewriting it.

### 4A — op-level baseline

Build a small WIP microbench or use `test-backend-ops perf -o MUL_MAT_ID` (and `MUL_MAT`) at the real
NemoChonk expert shapes:

- 512 experts, K=768 → N=4096 (up), K=4096 → N=768 (down), rows per expert = 32, 64, 128, 240;
- `type_a = mxfp4`, activation F32/BF16 as the graph produces;
- record achieved TFLOP/s and memory traffic; compare current routed MMQ vs any MMB / dequant+BLAS arms.

### 4B — implementation

Design a clean RDNA4 grouped/tiled MXFP4 expert GEMM:

- keep MXFP4 packed in VRAM/host (no per-call dequant copy to VRAM);
- dequantise E2M1 + UE8M0 block scales to BF16 in registers (or use exact INT8/f16 WMMA if proven faster and
  numerically equivalent — measure both; E2M1 values are exact in BF16);
- use gfx12 wave32 BF16 WMMA (`wmma_f32_16x16x16_bf16_w32_gfx12` or compiler intrinsics available in this
  tree), 16×16 tiles, tiled activation layout so weight lines are reused across token tiles, no unnecessary
  shared memory/barriers;
- group tokens per expert (`MUL_MAT_ID` ids/bounds already computed by the routed dispatch); up to ~64 tokens
  per group/expert tile;
- fuse the `Clamped-ReLU²` activation into the up-projection output (or into the next GEMM's activation) if
  the graph can carry it; consider fusing gate/up only if the model graph is `W1+W2` (NemoChonk has up/down
  with ReLU², not SwiGLU — inspect tensor mapping carefully);
- accumulation order: match the current graph's order if possible; if fixed-point/deterministic summation
  changes logits, run the op-level oracle and prefill-logit KLD point and treat as a family switch needing
  the maintainer's decision.  Never ship a lossy variant as default without the recorded exception.

### Oracles / gates

- **Op-level correctness**: `test-backend-ops test -o MUL_MAT_ID` (and `MUL_MAT`) at MXFP4 shapes; maxdiff /
  NMSE against CPU/reference; add WIP harness for grouped shapes if existing cases don't cover 512 experts
  × NemoChonk dims.
- **Model**: `gate-prefill-logits.sh` (0.000000 / 100 % if arithmetic identical; otherwise KLD record),
  same-seed text on fixed prompt, MTP verify arm unchanged.
- **Census**: kernel launch count / groups / tokens per group / packed-vs-dequant path; non-vacuity so we
  know the tiled path ran.
- **Performance**: op-level TFLOP/s and model `pp` at 8K/32K/131K; both `-ub` 8192 and the chosen prompt-pass
  batch size.

### Likely files

`ggml/src/ggml-cuda/mmq.cu`, `mmq.cuh`, `mmq-config-rdna4.cuh`, `mmb.cu`/`mmb.cuh` (or a new WIP CUDA TU first
under a branch), `ggml/src/ggml-cuda/common.cuh`, `ggml/src/ggml-cuda/ggml-cuda.cu` dispatch.  Keep the
existing MMQ path as the fallback and `=0` arm.

### Exit criteria

A tiled RDNA4 MXFP4 grouped expert kernel beats the current generic path at the real shapes with a non-vacuous
census, op-level oracle and model-logit oracle; kill switch restores current path; no regression on dense or
Q4_K/Q8_0 models.

---

## STEP 5 — GDP / recurrent prefill

**Priority:** P5.  **Expected leverage:** moderate to large (32 GDP layers).

### Current behaviour and waste

- `src/models/nemochonk.cpp` `build_gdp()`:
  - pads the value head from `dv=64` to `d=128` (`value = ggml_pad(..., d - v, ...)`) so the generic
    delta-net kernel sees a square `128×128` state — this **doubles** state/recurrence work;
  - builds six separate projections (`wq`, `wk`, `wv`, `wg`, `ssm_alpha`, `ssm_beta`) instead of a fused
    stacked projection;
  - uses generic `ggml_ssm_conv` + `ggml_silu` and generic `ggml_gated_delta_net`;
  - the fork's chunked GDN prefill is active and worth ~5–10 % at 8K in our sweep, so the generic path is
    already partially optimised; find the remaining share at 32K/131K before rewriting.

### 5A — profile and isolate

- rocprof `GATED_DELTA_NET`, conv, siLU, l2norm, projections per 4K chunk at 8K/32K/131K;
- test existing switches (`GGML_CUDA_GDN_CHUNKED=0`, `GGML_CUDA_GDN_TAIL=0`, `GGML_CUDA_GDN_CHUNKED_BF16=0`)
  on the model to see what the generic chunked path is doing and what its share is;
- verify whether the padded square state and unfused projections are major at long context.

### 5B — implementation

1. **Rectangular state support** (`dk=128`, `dv=64`) in the GDN/delta-net kernel or a dedicated NemoChonk GDP
   kernel, removing the `dv→dk` padding and the 2× extra state/arithmetic.
2. **Fused stacked input projection**: one GEMM for `[q | k | v | z_gate | decay | beta]` (the fused weight
   can be built at load or via graph fusion), or at least reduce 6 launches to grouped/concatenated GEMMs
   where the loader can form the tensor; check numerics against separate GEMMs (must be exact or gated).
3. **Fused conv + SiLU** and segmented parallel conv for long prompts; avoid the generic `ggml_ssm_conv`
   bottlenecks.
4. **Householder-3 chunked recurrence**: a block/chunk prefill formulation (process e.g. 8 or 16 tokens at a
   time using matrix products plus a small forward substitution) if the existing generic chunked kernel is
   not fast enough at the target shapes; keep exact FP32/BF16 parity with the current chain and the existing
   sequential tail contract for rollback.
5. Verify state rollback / MTP replay compatibility; NemoChonk has hard `n_rs_seq` caps under tensor split and
   GDP state ring semantics — do not break them.

### Oracles / gates

- Op-level: `test-backend-ops -o GATED_DELTA_NET` (or current op names) at NemoChonk shapes; compare
  rectangular vs padded chain and fused projection vs reference with maxdiff/NMSE or exact equality;
- model: `gate-prefill-logits.sh` (exact if same arithmetic; KLD point if family switch), same-seed greedy
  text, MTP verify/rollback arms;
- performance: per-layer GDP/conv/projection time in rocprof and end-to-end `pp` at 32K/131K;
- census: kernel path/rows/state shape, fused projection flag, non-vacuous.

### Likely files

`src/models/nemochonk.cpp`, `ggml/src/ggml-cuda/gated_delta_net.cu`, `gated_delta_net_chunked.cuh`,
`ggml/src/ggml-cuda/ggml-cuda.cu`, `ggml/src/ggml-cuda/ggml-cuda-try-fuse.cu`, `src/llama-graph.cpp`,
possibly `ggml/src/ggml.c`/`ggml.h` for shapes if unavoidable (touch with maintainer review).

### Exit criteria

GDP share reduced at fixed logits/text; rectangular state no longer padded; fused projection and conv+SiLU
either landed in WIP with measured gain or explicitly refuted with numbers.

---

## STEP 6 — Remaining NemoChonk graph overhead

**Priority:** P6.  **Expected leverage:** moderate; do after P1–P5 so the profile shows what is left.

1. **Exact fast dense BF16 prefill**: our pinned comparison shows 393 BF16 tensors (7.9 GiB) taking the
   exact-order FP32-FMA path when `ROCBLAS_USE_HIPBLASLT=0` (1,412 vs 2,789 tok/s at 8K, before any
   NemoChonk-specific change).  Do not enable the lossy legacy WMMA path by default; instead investigate an
   exact-order faster dense kernel (or ensure production default uses hipBLASLt and the pin is only for
   comparison).  Record as a general dense-path item if it belongs outside this campaign; it is still a
   measured NemoChonk prefill lever.
2. **Shared expert / routed overlap**: `build_moe()` runs the shared dense FFN and routed experts; check graph
   ordering/stream overlap and whether the shared expert can be overlapped or its gate folded (there is
   existing router/top-k fusion machinery in the fork for other architectures — verify what already fires on
   NemoChonk via censuses; do not duplicate enabled work).
3. **Dense / wide-residual / HC fusions**: profile the remaining norm/read/write/HC ops in the `everything
   else` bucket; enumerate launch counts and kernel times.  Prefer bit-identical fusions already present in
   the fork if they can be hooked for this model; otherwise only add a fusion where its share is proven and
   its oracle is exact/equivalence.
4. **Router**: `build_moe` uses `ffn_gate_inp` over 512 experts and top-10; check existing `topk_moe`/router
   kernels fire at prefill widths (there are existing censuses).  If not, adapt existing generic machinery
   rather than adding model-specific code.
5. **Wide residual / latent projections**: check `ffn_latent_down`, `ffn_latent_up`, `shared_w1/w2` dense
   GEMMs; their share is likely small but measure before touching.

### Oracles / gates

Per item: same profile instrument, exact/family-switch oracle, same-seed text, `gate-prefill-logits.sh`,
kill switch and census.

### Exit criteria

`everything else` share at 32K/131K is decomposed and any remaining large item has either a measured fix or
is explicitly closed with a reason.

---

## STEP 7 — Residency, long-context tuning and closeout

**Priority:** P7.  **Expected leverage:** carries the gains into release-shaped arms and validates them.

1. **Memory/expert residency at large context**:
   - measure VRAM use (dense + KV + masks + expert cache/arena) at `-ctx 262144`, `-kv q8_0`, `-ub` 8192 /
     12288 / 16384;
   - verify the slab/expert arena stays sized for decode when prefill uses a large ubatch (existing
     `bimodal-slab` findings / `MOE_EXPERT_CACHE_STEADY_REARM`); check `--fit` / `--kv-window` /
     `MOE_EXPERT_CACHE_MIB` interactions;
   - ensure host-expert set is pinned/mirrored appropriately on this 93 GiB box (`-lme auto`/`mirror`) and
     measure copy bandwidth / overlap.
2. **Prefetch**: consider next-layer likely-expert prefetch from the heat prior/prompt routing share if host
   copies still serialize; measure with/without and keep simple if the copy is already overlapped by wide
   ubatch.
3. **Full long-context benchmark**: 131K/297K prompt reading, short chat decode, deep-context decode, MTP-3
   (if used) with the same fixed prompts and seeds; compare against the STEP 0 baseline.  Record both
   production-default and comparison-pin arms.
4. **Promotion preparation** (only after maintainer's go-ahead):
   - cut each validated item into the owning block(s) (likely block `0004`/`0005`/`0006`/`0007`/`0012`/`0016`,
     depending on lines; no new block without explicit approval);
   - add/update gates and records: `scripts/validate-set.sh`, `gate-prefill-logits.sh`, same-seed text,
     `check-gen-docs.sh` if options/help changed, `check-credit.sh` if credit rows change, `INVARIANTS.md`,
     `benchmarks/2026-12-25-...` or dated result, `WORKLOG.md`, `patches/README.md`;
   - cross-arch build checks (gfx1100/gfx1151 as available) and cross-backend consistency for shared files
     (CUDA/NVIDIA remains out of validation scope but must stay compile-consistent);
   - update `ENVIRONMENT.md` / `DIAGNOSTIC.md` for any new `FEATURE=0` kill switch and `numeric-defaults.tsv`
     if arithmetic moves.
5. **Closeout**: if the campaign is promoted/closed, move the directory to `archive/work/nemochonk-prefill/`
   with a resolution record, update `wip/CAMPAIGNS.md`, and leave no stub in `wip/`.

### Exit criteria

Long-context prefill on this model is materially faster than the STEP 0 baseline with all correctness gates
green; every adopted mechanism has a kill switch/census/oracle; records and benchmark commands are in the
campaign; promotion is a maintainer decision.
