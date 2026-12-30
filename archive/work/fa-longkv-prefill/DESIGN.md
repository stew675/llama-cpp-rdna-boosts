# FA long-KV prefill — design and root-cause analysis (2026-12-30)

This is the **design** record for the `archive/work/fa-longkv-prefill/` campaign.  It carries the current
baseline, the measured root causes, the option analysis and the chosen direction.  The ordered work
packages are in [`IMPLEMENTATION-PLAN.md`](IMPLEMENTATION-PLAN.md); the next-session prompt is
[`HANDOVER.md`](HANDOVER.md).

**Scope:** WIP only.  Nothing here is in delivery `patches/`, no block or `TODO` handle was created,
and no default, env var or policy decision has been changed.  Promotion of any result is a separate
maintainer decision under `AGENTS.md`.

**Target model:** `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf` (all Q4_0 weights except a
Q6_K `output.weight`; 30 layers: 25 SWA head 256 / GQA 2 with window 1024 + 5 global head 512 / GQA 8;
128 experts / 8 used with expert FF width 704, plus a per-layer dense/shared FF of width 2112).
Single R9700 / gfx1201 (`radix`), ROCm 10.2.  Vulkan reference: `~/vanilla/llama.cpp/build-vulkan`
(stock upstream `96585a55b`, RADV, single R9700 visible as `Vulkan0`).

## 1. Current baseline (r697 delivery vs upstream Vulkan)

Delivery tree = `release.json` `v20-96585a55b-r697` (tree `b8c71b8e…`, tip `1dce914f4`).  The fork
checkout `~/llama.cpp` is on `rdna-boosts` at that tip; `build-rocm` is current for it.  Vulkan is the
unmodified `96585a55b` build in `~/vanilla/llama.cpp/build-vulkan`.

Command (1 GPU; ROCm `HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0`; Vulkan
`GGML_VK_VISIBLE_DEVICES=1`):

```bash
llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  -d 0,16384,65536 -p 512,8192 -n 128 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 1
```

| point | ROCm r697 (t/s) | Vulkan `96585a55b` (t/s) | delta |
|---|---:|---:|---:|
| pp512 @ d0 | 5304.2 | 5733.3 | **-7.5 %** |
| pp8192 @ d0 | 5476.0 | 6142.4 | **-10.8 %** |
| tg128 @ d0 | 151.36 | 176.21 | **-14.1 %** |
| pp512 @ d16384 | 2886.9 | 3868.4 | **-25.4 %** |
| pp8192 @ d16384 | 3096.4 | 4423.0 | **-30.0 %** |
| tg128 @ d16384 | 137.49 | 153.84 | **-10.6 %** |
| pp512 @ d65536 | 1245.9 | 2385.8 | **-47.8 %** |
| pp8192 @ d65536 | 1318.7 | 2486.7 | **-47.0 %** |
| tg128 @ d65536 | 119.47 | 127.60 | **-6.4 %** |

So there are **three distinct gaps**, not one: a deep-context prefill collapse (25-48 %), a shallow/d0
prefill gap (7-11 %), and a decode gap (6-14 %).  The parked campaign's predecessor work had already
localised the deep term to the 5 global head-512 layers; this session re-measured and then separated
the shallow/decode terms.

## 2. What the measurements say

### 2.1 Deep prefill is dominated by the 5 global head-512 FA layers

`rocprofv3 --kernel-trace` (kernel-time shares) on the r697 build at `pp512 @ d16384` (context fill
+ one measured pass, 3612 ms of kernel time):

| kernel class | share |
|---|---:|
| `flash_attn_ext_f16<512,512,4,8,…>` (5 global layers) | **35.2 %** |
| `mul_mat_q` (Q4_0 dense/routed matmuls) | 35.4 % |
| `flash_attn_ext_f16<256,256,32,2,…>` (25 SWA layers) | 5.8 % |
| `mul_mat_scale_id` + `moe_weighted_reduction` (MoE down + sum) | 7.4 % |
| norms / quantize / fwht / set_rows / other | ~16 % |

The share grows with depth (O(n_kv) attention vs O(n_q) matmuls) and the predecessor op-level probe
put head-512 at ~67 % of the `pp8192 @ d65536` pass.  The 5 global layers are GQA 8 (16 Q heads,
2 KV heads), q8_0 KV, and at d65536 one layer's K+V working set is ~142 MiB q8_0 (or ~268 MiB after
the F16 prefill staging copy), i.e. well past L2.

Two distinct head-512 problems were already measured by the predecessor campaign and are confirmed
by the r697 tree:

1. **The exact baseline row is a spilling row.**  The delivered RDNA4 head-512 / ncols 32 row is
   `fattn_mma_config(128, 2, 32, 128, 128, 64, 1, true)` (`Q_in_reg=true`, 128 threads, `nbatch_fa=32`,
   `K2=128`, `V2=128`).  It spent 482 VGPR spills (f16) / 942 (q8_0) and scratch up to ~1.2 KiB/thread.
   r697 kept it because it is bit-exact; the exact `Q_in_reg=false` twin
   `(128, 2, 32, 128, 128, 64, 1, false)` was also exact but **slower** at depth (it made the
   predecessor's exact combo read `pp8192 @ d65536` 666.8 t/s vs 1061.9 baseline).  The
   non-exact prototype row `(256, 1, 64, 96, 64, 64, 1, false)` (Q in LDS, 256 threads, `nbatch_fa=64`,
   `K2=96`, `V2=64`) cut spills to 41/73, reached 41.6 TFLOPS at kv=16K (Vulkan ~43) and lifted
   `pp8192 @ d65536` to 1919 t/s — but it changes the K/V reduction order (family switch), and it
   still left a **-13 %** deep residual against Vulkan 2315 t/s.
2. **The remaining residual is long-KV latency / geometry, not arithmetic.**  At kv=16384 the
   prototype row reads ~44.5 TFLOPS (matches/beats Vulkan); at kv=65536 the same kernel falls to
   ~29.1 TFLOPS while Vulkan sustains ~42.5 TFLOPS.  The predecessor tried larger/smaller
   `K2`/`V2`, 128-thread occupancy 2, and the existing band register fetch-ahead; all regressed or
   were neutral.  The loader is synchronous (`nstages=0` on HIP), `VKQ_C` is 128 VGPR/thread (16
   tiles of `half2` × 8), and the row is at the 256-VGPR ceiling.

**New finding this session: the RDNA4 prefill staging policy is wrong for this shape.**  On RDNA4,
prefill (`Q->ne[1] > 8`) converts the q8_0 KV cache to a whole-prefix F16 staging arena and the FA
kernel reads F16 tiles; native in-kernel q8_0 reads are declared only for the ≤ 8-row band
(`prefill_stages = !RDNA3_5` in `launch_fattn`).  For Gemma4 the staged F16 copy doubles the deep-KV
working set (and adds a conversion pass).  Forcing the existing native path with
`GGML_CUDA_FA_STAGE_MAX_MB=1` (which makes the stage-cap check fail and falls back to native q8_0):

| point | default staged F16 | native q8_0 read (`STAGE_MAX_MB=1`) | gain | numeric |
|---|---:|---:|---:|---|
| pp512 @ d16384 | 2884.1 | 3110.0 | **+7.8 %** | bit-identical (KLD -0.000000 / 100.000 % same-top-p) |
| pp2048 @ d16384 | 3408.3 | 3679.4 | **+8.0 %** | bit-identical |
| pp512 @ d65536 | 1246.7 | 1398.3 | **+12.2 %** | bit-identical |
| pp2048 @ d65536 | 1372.0 | 1557.3 | **+13.5 %** | bit-identical |

That is a real, exact ~8-13.5 % deep prefill win already in the tree, currently only reachable by a
diagnostic env switch.  It does not close the 47 % r697 gap on its own (the spilling row is still
there), but it is the cheapest first win and it is arithmetic-neutral.

### 2.2 Shallow prefill (d0) is not a matmul gap

- Op-level Q4_0 prefill GEMM (`test-backend-ops perf`, `MUL_MAT` `m=4096 n=512 k=14336`):
  **ROCm 95.92 TFLOPS vs Vulkan 82.17 TFLOPS** — ROCm is faster.  Q4_0 prefill is not the gap.
- Both backends' prefill is strongly fusion-dependent, at nearly the same absolute gain:
  - Vulkan pp512/pp8192/tg128 d0: default 5733/6142/176.2; `GGML_VK_DISABLE_FUSION=1`
    4840/5303/147.6 (-15.6 %/-13.7 %/-16.2 %); `GGML_VK_DISABLE_CODEGEN=1` 5427/6014/166.8;
    `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` 5782/6154/164.0; `GGML_VK_DISABLE_STREAM_K=1`
    5784/6066/175.1; `GGML_VK_DISABLE_GRAPHS=1` 5905/6131/175.9.
  - ROCm r697: default 5304/5476/151.4; `GGML_CUDA_DISABLE_FUSION=1` 4496/4620/95.1
    (-15.2 %/-15.6 %/-37.2 %); `GGML_CUDA_DISABLE_GRAPHS=1` 5305/5461/145.0.
- Therefore at d0 prefill both backends gain ~14-16 % from fusions; the remaining 7-11 % gap is in
  the raw kernel/dispatch/norm/attention path, not in fusion coverage alone.
- Vulkan's `GGML_VK_DISABLE_GRAPHS=1` (command-buffer capture/reuse, recent upstream commit
  `0e2d1bcc0`) is **inert** on this model (175.9 vs 176.2), so the recent Vulkan command-buffer change
  is not the cause of the gap.  `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` costs ~7 % decode only (numerics
  identical when off), so node scheduling/reordering is worth a few percent on decode, not deep
  prefill.

### 2.3 What Vulkan fuses on Gemma4

`test-fusion --model … --device Vulkan0` (prefill 32 tokens / decode 16 tokens; the "dense" label is
because the file stem is not `*-moe`) shows the Vulkan fusion set:

| fusion | count / graph | mode |
|---|---:|---|
| `RMS_NORM+MUL` | 121 | any |
| `RMS_NORM+MUL+ADD` | 60 | any |
| `RMS_NORM+MUL+ADD+MUL` | 30 | any |
| `RMS_NORM+MUL+ROPE` | 30 | any |
| `RMS_NORM+MUL+ROPE+VIEW+SET_ROWS` | 30 | any |
| `RMS_NORM+SCALE+MUL` | 30 | any |
| `RMS_NORM+VIEW+SET_ROWS` | 30 | any |
| `TOPK_MOE_EARLY_SOFTMAX_NORM` | 30 | any |
| `ADD+ADD+…+ADD_7` (`MULTI_ADD`) | 30 | prefill |
| `MUL_MAT_ID+MUL` | 30 | prefill |
| `MOE_DOWN_SUM` | 30 | decode |
| `MUL_MAT+SCALE+TANH+SCALE` | 1 | decode (lm_head softcap) |
| `UNARY+SCALE` | 1 | prefill |

Vulkan's **generated epilogue fusion** (`ggml-vulkan-codegen.cpp`) is generic: it splices a chain of
elementwise nodes after any anchor (MUL_MAT, MUL_MAT_ID, RMS_NORM, UNARY, ROPE, ADD/SUB/MUL/DIV,
SSM_CONV) into one generated shader.  The hand-written fusions cover MoE decode (`MOE_DOWN_SUM`,
which fuses down MUL_MAT_ID + routing-weight MUL + the expert ADD chain) and `MULTI_ADD` for the
prefill expert sum.  Vulkan's per-node log on Gemma4 also shows `MUL_MAT_ID q4_0` gate_up/down for
prefill (with `MUL` + `MULTI_ADD`), `MUL_MAT q4_0` dense projections, `GLU` (not fused), and
`MUL_MAT+SCALE+TANH+SCALE` for the final softcapped lm_head.

Our HIP backend already has a large hand-written fusion set (the kernel trace shows fused
`rms_norm3`, `rms_norm_hub`, `rms_norm_mul_rope`, `rms_rows`, `topk_moe`, `moe_weighted_reduction`,
`mul_mat_scale_id`, `unary_gated_op`, etc.), but there is no fusion census comparable to Vulkan's
`ggml_backend_fusion_*` API, so the exact delta is not yet known.  The decode trace does show a
separate `softcap_f32` kernel per token (Vulkan folds scale/tanh/scale into lm_head) and several
separate norm/k_bin_bcast/set_rows dispatches that Vulkan's table folds.

### 2.4 Precision: Vulkan is not winning by being "loose"

Direct checks (same model, same q8_0 KV, `-fa 1`, `-ctk q8_0 -ctv q8_0`):

- **FA accumulator:** `llama-graph.cpp` sets `ggml_prec_set_acc(cur, GGML_PREC_F32)` for
  `FLASH_ATTN_EXT`; Vulkan therefore takes its `f32acc` shader, not the f16-accumulator one.  Both
  backends accumulate the QK^T score in F32 and the PV/O output in F16 (`O_TYPE=FLOAT_TYPE` in
  Vulkan cm1; `T_C_VKQ` is `half2` in the AMD WMMA HIP kernel).
- **Q4_0 prefill matmul:** Vulkan's `ggml_vk_can_use_mmq()` is true on RDNA4, so it chooses
  `Q8_1` activations and the q8_1/int8-dot MMQ path (same precision family as HIP MMQ), not the
  fp16-accumulation dequant+coopmat fallback (`prefer_f16_b` is only a fallback).
- **Accuracy vs CPU reference** (same in-domain prompt, 256-token chunk):

| arm | mean KLD vs CPU | same-top-p | PPL (1024-token chunk) |
|---|---:|---:|---:|
| ROCm r697 | 0.0241 | 95.28 % | **2.3481** |
| Vulkan default | **0.0197** | 94.49 % | 2.4269 |
| Vulkan `GGML_VK_DISABLE_FUSION=1` | 0.0245 | 93.70 % | 2.5089 |

  So accuracy is comparable (mixed direction; Vulkan slightly better KLD/top-p vs CPU, ROCm slightly
  better PPL).  On the 1024-token chunk Vulkan default vs ROCm base reads mean KLD 0.010847 /
  same-top-p 98.043 % — different reduction order/tiling, the same order of magnitude as the
  fused-vs-unfused and CPU-reference differences.
- **Caveat — Vulkan's fusions are not numerically neutral.**  Disabling Vulkan fusion changes its
  *own* logits by mean KLD 0.0127 / 97.07 % same-top-p; disabling only generated epilogues gives
  0.0135 / 97.85 %; `test-fusion` reports fused-vs-unfused NMSE 2.09e-2 decode / 4.55e-2 prefill
  (above its 1e-4 threshold).  Disabling graph_optimize is bit-identical (0.000001 / 100 %).  The
  fused path is *closer* to CPU than the unfused path (KLD 0.0197 vs 0.0245, PPL 2.427 vs 2.509),
  so this is not a "sloppy fusion" trade — but we must treat every Vulkan fusion we port as a
  numeric-order change (verify exactness or run the family-switch/KLD gate), never assume it is
  bit-neutral.

### 2.5 Decode profile (ROCm) and what remains

`rocprofv3 --kernel-trace` on `-p 0 -n 16` (102.9 ms kernel time = 6.43 ms/token; real `tg` 151.4
t/s = 6.60 ms/token, so the profile is representative of kernel time):

| kernel class | ms/token | share of 6.43 ms |
|---|---:|---:|
| MoE Q4_0 gate_up (`mul_mat_vec_q_moe_q4_0_lean<2,false>`) | 1.089 | 16.9 % |
| dense Q4_0 projections (`mul_mat_vec_q_ksplit<Q4_0>` variants) | ~2.05 | 31.9 % |
| Q6_K lm_head (`mul_mat_vec_q_ksplit<Q6_K>`, one call) | 0.968 | 15.0 % |
| MoE Q4_0 down + weighted sum (`lean<2,true>`) | 0.723 | 11.2 % |
| RMS norm chains (`rms_norm3`/`hub`/`mul_rope`/`rms_norm_f32`) | ~0.70 | 10.9 % |
| attention (tile<256> + combine + tile<512> + combine) | ~0.30 | 4.7 % |
| router (`topk_moe`, `mul_mat_scale_id`) | ~0.24 | 3.7 % |
| quantize / fwht / set_rows / copy / fill / GLU / softcap / other | ~0.36 | 5.6 % |

The MoE decode path is already at parity with Vulkan's node times in the predecessor's rocprof
comparison (`lean` gate_up 1.09 vs Vulkan `MUL_MAT_ID_VEC` ~1.11 ms/token; down 0.72 vs Vulkan
`MOE_DOWN_SUM` ~0.71 ms/token) and lm_head is near the memory-bandwidth floor (~600 MiB read per
token for the 262144×2816 Q6_K head).  The remaining decode gap (~0.9 ms/token) is therefore spread
across dense Q4_0 model-shape launches, norm/fusion coverage, attention decode (`tile` + separate
`combine` vs Vulkan's single FA dispatch), launch/dispatch overhead, and any fusion class Vulkan
covers that HIP does not.  It needs a differential fusion/launch census, not a guess.

## 3. Options and chosen direction

### A. Head-512 long-KV FA prefill (primary; closes most of the deep gap)

**A1 — Generalize the dedicated RDNA4 prefill kernel (`fattn-prefill-rdna4.cu`) to head 512 / GQA 8.**
The existing kernel is a successful, default-on, family-switch-validated design for head 256 /
GQA 6 (`PP_D=256`, `PP_GQA=6`, `PP_NW=12`; `numeric-defaults.tsv` row `r553-pp-attn`, family
switch, KLD 0.001643/98.915 %).  It already implements the latency hiding the generic WMMA kernel
lacks: S^T = K Q^T transposed score product, GQA-packed rows, Q in f16 fragments, f16 O accumulator,
quantized K/V loaded directly into registers for the *next* tile while the current tile's WMMAs run,
LDS-only barriers, KV-tile prefetch, and KV parts (`GGML_CUDA_PREFILL_CHUNK`, 6144 keys) with a
f32 log-sum-exp merge.  For head 512 it cannot keep `Q` and `O` both in registers (Q would be
32 half8 = 128 VGPR and O another 128, above the 240-VGPR budget).  Two sub-designs:
- **A1a (preferred first): Q in LDS.**  Keep the S^T/PV layout, GQA packing and next-tile quant
  prefetch; store Q fragments in shared memory and load them per WMMA (with a scheduling fence, as
  the RDNA3_0 head-256 row does for issue #381).  Frees 128 VGPR; O accumulator 128 VGPR + temps
  fits.  D=512, GQA=8: `PP_ROWS = PP_NW*16`, choose `PP_NW` divisible by GQA/16 relationships
  (`12*16 = 192 = 24 tokens × 8 heads`; check `PP_BQ = PP_ROWS/PP_GQA` and register/LDS sizing).
  The K/V tile is the same 32-key shape; the prefetch ring (`ppq_raw`) must be sized for D=512
  (K pieces per thread grow with `PP_D`), and the per-tile staging buffer `sK/sV` doubles.  This is
  the main implementation target of the campaign.
- **A1b (fallback if A1a cannot fit resources): D-split/warp-split.**  Split the O/PV dimension
  across warps or two passes while sharing the S/P tile through LDS (or duplicate QK if needed);
  costs extra FLOPs or LDS traffic, so only if Q-in-LDS is slower.

**A2 — Evolve the generic WMMA head-512 row instead of a new kernel.**  The generic kernel keeps the
exact baseline row and a new family-switch row + microarchitecture fixes:
- Config-matrix search over `(nthreads, occupancy, nbatch_fa, K2, V2, nbatch_combine, Q_in_reg)` at
  the actual kv=16384/65536 shapes; separate the rows that preserve the current reduction order
  (exact) from the family-switch rows.  Also test `occupancy`/`__launch_bounds__` and explicit
  scheduling barriers to eliminate spills without changing the math.
- Block/grid ordering and L2 reuse: swizzle block indices (e.g., group Q tiles of the same head /
  same KV range together) and evaluate cache modifiers on K/V loads.  These can be bit-identical
  (only block order changes) and directly test the "exceeds L2 at 64K" hypothesis.
- Explicit double-buffered LDS / prefetch of the next K/V tile in the generic loader, with a
  spill budget; keep `nstages` honest on HIP (no `cp_async` today).
- Split-KV partial blocks for very long KV (write partial O/m/l, combine kernel), if the block
  ordering experiments show a latency/parallelism deficit.
- **Native q8_0 prefill read policy** (section 2.1) is part of A2's cheap first step: the generic
  kernel's native loader already exists and is bit-identical; `launch_fattn`'s `prefill_stages`
  decision needs a shape-aware policy (and cross-model A/B; the existing RDNA4 comment says staged
  won on another shape at pp150k, so do not flip it globally without measuring the canonical
  models).

**A3 — SWA head-256 / GQA-2 prefill and pp512 short-query** (secondary; see C below):
25 of 30 layers are SWA head 256 / GQA 2.  At deep context they are only ~6 % of kernel time
because the derived mask skips out-of-window tiles; at d0/pp512 they are a larger share.  Generalize
the dedicated PP kernel to head 256 / GQA 2 or add a dedicated row only if A1/A2 measurements leave a
pp512 gap; do not start there.

### B. Fusion and scheduling parity (secondary, cross-cutting)

- **B1 — differential fusion census.**  Vulkan exposes `ggml_backend_fusion_get` /
  `ggml_backend_fusion_stats_*` and `test-fusion` prints per-label counts.  HIP does not.  Build a
  WIP-only census (the existing `GGML_CUDA_FUSE_TRACE` plus a small fusion-stats export or a
  trace-to-census script) on Gemma4, and diff matched/fired fusions and kernel launch counts per
  layer against the Vulkan table in §2.3.  This turns "we are 14 % behind on decode" into a named
  list of unprefixed/fused chains and dispatch counts.
- **B2 — implement missing exact fusions.**  Likely candidates visible already: fuse the final
  logit softcap `scale/tanh/scale` into the lm_head matmul epilogue (Vulkan's
  `MUL_MAT+SCALE+TANH+SCALE`; our trace has a separate `softcap_f32`); fuse Gemma4's norm chains
  that currently emit separate `rms_norm_f32`/`k_bin_bcast`/`set_rows` dispatches if the census
  confirms they are unfused; fuse the MoE prefill down-weight MUL and expert-sum chain where our
  existing `moe_weighted_reduction` is still a separate read/write pass (Vulkan uses
  `MUL_MAT_ID+MUL` + `MULTI_ADD`).  Each fusion must be **bit-identical or explicitly gated**:
  Vulkan's own fusions move logits (§2.4), so port only value-preserving patterns, or treat a
  pattern that changes order as a family-switch with its own KLD record.
- **B3 — scheduling / launch overhead.**  Vulkan's `graph_optimize` node ordering is worth ~7 %
  decode (numerics identical); the command-buffer capture/reuse is inert here.  Measure HIP graph
  node/launch count per decode pass, check whether our `graph_optimize` keeps the Gemma4 fusion
  chains together (see existing `GGML_CUDA_FUSE_TRACE`/`GGML_SCHED_DEBUG`), and only then consider a
  generic epilogue-fusion mechanism (the Vulkan codegen architecture) for HIP.  A generic HIP
  epilogue mechanism is a large refactor; keep it behind the census evidence and the A1/A2 wins.

### C. Residual decode / pp512 kernels (after A/B)

Add model-shape op perf cases and compare op-level ROCm vs Vulkan for:
- MoE Q4_0 gate_up (`m=1408, k=2816, n_expert=128, n_used=8, n=1/8/512`) and down (`m=2816, k=704`);
- dense Q4_0 model shapes (`2816×2816`, `8192×2816`, `2048/2112×2816`, `2816×2112`) at n=1 and n=512;
- Q6_K lm_head `m=262144, k=2816, n=1` (bandwidth floor — check it is not launch/layout-limited);
- SWA head-256 GQA-2 decode (`flash_attn_tile` + `combine_results` vs a single FA dispatch) and
  prefill (dedicated PP kernel or a band/WMMA row if it wins);
- `flash_attn_tile` + `combine_results` dispatch overhead and `SET_ROWS`/`quantize`/`fwht` small
  kernels in the decode graph.
Keep width purity (`test-logits-width-probe`) and the numeric-record rules for every change.

### Recommendation

1. **First (exact, low-risk):** land the native q8_0 prefill-read policy for head-512/deep-KV
   (with cross-model A/B and bit-identity proof) and test block-order/cache-modifier + exact
   config-matrix variants of the generic head-512 row.
2. **Primary kernel work:** implement A1a (generalized dedicated head-512/GQA-8 PP kernel with Q in
   LDS, next-tile quant prefetch and KV parts/merge).  Use A2's family-switch row and the
   predecessor's 41.6 TFLOPS prototype as the benchmark baseline to beat; run the calibrated
   family-switch KLD gate (`scripts/gate-prefill-logits.sh --family-switch`) on Gemma4 in-domain
   data and the op/hsk512 correctness matrix before proposing it as a numeric-defaults row.
3. **In parallel, measure before changing:** run the B1 fusion/launch census and the C op-shape
   matrix; implement only the wins the census names, exact-first.  Do not port Vulkan's non-neutral
   fusions without a gate; do not add a new delivery block/env/option/TODO without maintainer
   approval.

## 4. Numeric policy and constraints

- **Exact changes** (block order, cache modifiers that do not change values, occupancy/scheduling
  barriers, native q8_0 read if bit-identical, fused epilogues that reproduce the same F32 math):
  record `exact` evidence (op tests, width probe, calibrated KLD 0.000000/100.000 %, greedy text).
- **Family-switch changes** (head-512 config row with different `nbatch_fa`/`K2`/`V2`/nthreads; the
  dedicated PP kernel's S^T/f16-accumulator/parts path; any fusion that changes reduction order):
  require `scripts/gate-prefill-logits.sh --family-switch` on an in-domain calibrated point with a
  same-kernel ubatch control, width probe PASS, FA correctness, greedy text and the
  `scripts/numeric-defaults.tsv` row at promotion time.
- **Approximate/lossy** arms are opt-in default OFF and out of scope for this campaign unless
  specifically approved.
- Do not regress other models/arches: the delivery is RDNA-first (`INVARIANTS.md`, `GREEDY-PURITY.md`);
  check the canonical Qwen/Glimmer/head-256 points before making a shared default change.  Other
  backends (NVIDIA/CUDA, CPU, Vulkan) must stay compile-consistent; no backend-specific guard may
  break a non-AMD compile path.
- All code changes in this campaign stay on a WIP/experimental branch of `~/llama.cpp` or a WIP
  patch under `archive/work/fa-longkv-prefill/`; never fold into `patches/` and never push to upstream
  without the maintainer's approval.  No new `TODO`/block/env/option without asking first.
