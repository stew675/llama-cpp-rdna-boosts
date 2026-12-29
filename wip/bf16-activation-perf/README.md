# bf16-activation-perf — why `--act-type bf16` is ~40-50 % slower than the delivery's F32 default

**Status: OPEN, investigation only (seeded 2026-12-28).**  Nothing here is in `patches/`, nothing is applied by
`scripts/apply-all.sh`, no block is proposed, and no `TODO.md` handle is taken.  This is a multi-session campaign:
the fix is not another one-line fix like r679.

**One line:** upstream's opt-in BF16 graph activations (`--act-type bf16`, PR #33975) were unioned with the
delivery in r675, but on HIP every BF16-result `MUL_MAT`/`MUL_MAT_ID` is currently run through an **F32 temporary
plus a BF16 conversion kernel**, and almost every delivery fast path (MMB, MMVQ/MMVF/MMQ fusions, qwen4exp fused
HC mixer/combine, epilogue folds) is **F32-only**.  The result moves *more* bytes and launches ~3x as many kernels,
so BF16 is 13-49 % slower instead of faster.

Box for the numbers in this campaign unless stated otherwise: 1x R9700 (`gfx1201`, 32 GiB), Ryzen 7 9800X3D,
ROCm 10.2.0-gfx120X, delivery tree `4fbec3d1b25622abccd002c1efd741ed3096a3dc` (`v20-96585a55b-r679`, fork tip
`f58c12792`), build `13762`.  The user-observed regression is on the Qwen4-35B-A3B GSQ-RCO-IQ3_S `runme`.

---

## 1. Why this campaign exists

`--act-type bf16` is an upstream opt-in numeric path: the residual stream and matmul results are BF16, with the
QSA indexer/PLE/GDN gates and some projections kept F32.  Upstream PR #33975 reports big prefill wins on NVIDIA
hardware (+20 to +53 % pp on DGX Spark / RTX 5090 for several models) and **decode roughly flat** for Qwen4
(UD-Q4_K_M `tg128` 56.68 -> 56.48 t/s, -0.4 % on DGX Spark; 206.35 -> 204.91 t/s, -0.7 % on RTX 5090).  The r675
union validated correctness/KLD only (`r675-act-type-bf16` opt-in, 0.000783 mean KLD / 98.696 % same-top-p); it
did **not** measure performance.  r679 fixed the startup assertion (`ggml_lightning_indexer` needed its F32
compute-type scope in `build_qsa_top_k`) and the MTP gate `build_mul_act` so BF16 actually runs on Qwen4, but that
exposed the underlying performance architecture problem.

The maintainer's test on the Qwen4 `runme` shows BF16 is around 40 % slower, not faster.  This campaign exists to
find and fix the real cost, or to decide to decline/withdraw BF16 on paths whose delivery fast stack cannot run it.
Nothing in the default F32 path is known to be affected; default F32 graphs are unchanged.

---

## 2. Findings

### 2.1 Root cause: the r675 union routes every BF16 matmul result through an F32 temporary

`ggml/src/ggml-cuda/mm.cu` has two explicit BF16-result wrappers added by the r675/block-0012 union:

* `ggml_cuda_mul_mat()` at `mm.cu:1154-1163`:
  `if (dst->type == GGML_TYPE_BF16) ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, ...)`
* `ggml_cuda_mul_mat_id()` at `mm.cu:1357-1363`: the same wrapper.

`ggml_cuda_mul_mat_via_type()` (`mm.cu:559`) allocates a full-size F32 temporary, runs the whole matmul into it,
then launches a `convert_unary_cont_vec4<float, bf16>` conversion kernel into the BF16 destination.  The wrapper's
own comment says "on HIP this keeps every delivery kernel intact" — it is a compatibility shim, not a BF16 fast
path.  Every matmul result in the graph pays:

* an F32 temp allocation and F32 output store (2x destination bytes),
* a separate conversion kernel launch per matmul,
* the inner route sees a `dst_f32`, but `src1` is still BF16, so delivery route predicates that require
  `src1->type == F32 && dst->type == F32` still decline (fusions/MMB/MMVF/MMQ).

This alone contradicts the "less bytes moved" premise: the BF16 path writes the F32 temp and then reads it back to
write BF16.

### 2.2 Nearly every delivery matmul kernel is F32-result only

The delivery's rewritten CUDA kernels lost or never took upstream #33024's native BF16 result write-back support.
Concrete blockers found in the r679 tree:

| file / function | F32 restriction | effect under BF16 |
|---|---|---|
| `ggml/src/ggml-cuda/mmvq.cu` `ggml_cuda_mul_mat_vec_q` (`:2783`) | `GGML_ASSERT(dst->type == GGML_TYPE_F32)` | dense/shared/routed MMVQ cannot write BF16 directly |
| `mmvq.cu` `ggml_cuda_should_fuse_mul_mat_vec_q` (`:4804-4825`) | `src1->type == F32 && dst->type == F32` | **all** delivery fused MMVQ epilogues decline (gate/up GLU, MoE, shared-expert, MWR fold, etc.) |
| `mmvq.cu` x2_half path (`:3068`) | requires `dst->type == F32` | RDNA3_0 7/8-column repack path declines under BF16 |
| `mmvq-ksplit-body.inc:365/367/449/451`, `mmvq-moe.cu:79/275/293/474` | plain `float * dst` stores and F32 fusion destinations | ksplit/MoE kernels assume 4-byte result elements and F32 intermediate destinations |
| `mmq.cu:587` `ggml_cuda_mul_mat_q` | `GGML_ASSERT(dst->type == GGML_TYPE_F32)` | quantized prefill MMQ cannot write BF16 |
| `mmq.cuh:21-29,77,239-254` | write-back function pointers/helpers are `float *` only (upstream #33024's runtime `type_dst` switch is gone) | BF16 destination cannot be written by `mul_mat_q` / routed compact / stream-k |
| `mmvf.cu:1234,1390` | `GGML_ASSERT(dst->type == GGML_TYPE_F32)` | BF16/F32-weight vector kernels cannot store BF16 |
| `mmq-few.cu:1603,1647,1913` | asserts / predicates require F32 destination | few-row WMMA/MMQ verify-band path falls back |
| `mmid.cu` `mm_ids_helper` / `mm_ids_helper_512_10` (`mmid.cuh:28-38`, `mmid.cu:145`) | zero-fill and skipped-slot zeroing are typed `float *` | BF16 `MUL_MAT_ID` result cannot use the helper without a BF16-aware store/zero path |
| `moe-weighted-reduction.cu:288` | `GGML_ASSERT(dst->type == GGML_TYPE_F32)` on the fold path (BF16 kernel variants exist in the file — check whether they are actually wired) | MoE down weighted-reduction fold cannot serve BF16 |
| `mm.cu` cuBLAS path (`mm.cu:141-520,590-720`) | delivery cublas impl still has `pref_f32` / F32 output assumptions; `ggml_cuda_cublas_preferred_type` from upstream #33024 is not in the current path | BF16 cuBLAS results also go through the F32 wrapper |
| `ggml-cuda-try-fuse.cu:142-163` `ggml_cuda_should_fuse_mul_mat_vec_f` | requires `src1->type == F32` and fused MMVF arms are F32-only | MMVF epilogues decline under BF16 |

Upstream commit `77e37107f` ("let MUL_MAT and MUL_MAT_ID write a BF16 result") already has the design pattern to
port: templated write-backs by `type_dst` in `mmq.cuh`, cast-templated stores in `mmvq/mmvf/mmq-few/mmid`, BF16
skipped-slot zeroing, `ggml_cuda_cublas_preferred_type`, and `ggml_cuda_float_type_t`/`ggml_cuda_cast` helpers.
Those helpers still exist in the delivery (`ggml/src/ggml-cuda/convert.cuh`), but the delivery's forked kernels
were rewritten around F32 stores (the r675 patch explicitly replaced upstream's `dst->type == F32 || BF16`
acceptance with F32-only checks).

### 2.3 Delivery fusions stand down under BF16

Even with native BF16 result stores, the delivery's launch-count advantage is lost if the fused matchers/fusion
kernels only accept F32 streams:

* **MMVQ/MMVF fused epilogues** (`ggml_cuda_should_fuse_mul_mat_vec_q` at `mmvq.cu:4804`, `_vec_f` at
  `ggml-cuda-try-fuse.cu:142`): fused gate/up GLU, shared-expert pair, MoE down weighted fold, GDN gate/beta
  epilogues, row concat, Q8_1 producer publish, and verify-band Q8_1 prefilled paths all require F32 `dst`/`src1`.
* **MMQ fusions**: `ggml_cuda_should_fuse_mul_mat` (`mm.cu:701-735`) rejects any non-F32 `up`/`gate`/`glu`; the
  dense swiglu / pair fusion path in `mmq.cu` asserts `src1/dst` F32 (`mm.cu` pair impl and `mmq.cu:590+`); the
  routed gate+up kernel's output is F32.  On RDNA4, routed experts for the Qwen4 IQ3_S file use stock MMQ/MMVQ
  (routed MMB is RDNA3-only and IQ4_NL/IQ4_XS/MXFP4 types), so losing these fusions matters directly.
* **MMB**: `ggml_cuda_mmb_supported_mm` rejects `src1->type != F32 || dst->type != F32` at `mmb.cu:8336`
  (generic path), and `ggml_cuda_mmb_supported_mmid` at `mmb.cu:8456`; the special i8/fp8 predicate helpers also
  check F32 at `mmb.cu:2222-2427`, `5436`, `5508`, `9544`, `9576`.  MMB's own kernels already take a BF16 activation
  cache (`xhp`) and can store BF16 via `Dh`/`store_f32`, so direct BF16 input/output is a natural extension rather
  than a rewrite.
* **Q8_1 cache / producer fusions** in `ggml-cuda-try-fuse.cu` (e.g. `mul_q8_1` at `:262`, `RMS_NORM`/`ROPE`
  fusions, `FFN_ACT_F32` at `:2462`, `MMB_FFN_ACT_Q8_1`, `FFN_ACT_Q8_1`) expect F32 producers or F32 intermediate
  tensors; under BF16 the producer graph has extra `cast`/elementwise ops instead of folded launches.
* **Graph-level fusion predicates** in `ggml-cuda-try-fuse.cu` are full of `type != GGML_TYPE_F32` checks for
  `CONT`, `MUL`, `ADD`, `RMS_NORM`, GDN gate/beta, etc.  Some are intentionally F32-only (e.g. HF/WHT), others are
  simply waiting for a BF16 path.

### 2.4 qwen4exp's fused HC mixer/combine is F32-stream only

`src/models/qwen4exp.cpp:1162`:

```cpp
const bool fused_ok = x->type == GGML_TYPE_F32 && (fused_bf16 || (...Q8_0...));
```

Under `--act-type bf16` the residual streams are BF16, so the fused `ggml_hc_mix` / `ggml_hc_combine` path is
disabled and the graph takes the long unfused chain (RMSNorm, mul, generic matmuls, sigmoid/silu/scale/elementwise
ops).  The BF16-weight variant `ggml_cuda_op_hc_mix_bf16` (`hc-mix.cu:2179`) is already specialized for BF16 weights
but still asserts `x->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32` (`hc-mix.cu:2190`), and
`ggml_cuda_op_hc_mix_q8` / combine kernels assert F32 destinations (`hc-mix.cu:2364,2953,3098`).  Supporting BF16
streams here (or measuring the unfused-chain cost separately) is likely the single largest non-matmul qwen4exp
item.

**Campaign-branch progress (2026-12-28, second unit, `~/llama.cpp` `5a354f4a3`).**  Implemented BF16-stream
variants of both fused HC weight paths: `ggml_hc_mix` / `ggml_hc_combine` constructors accept BF16 x/dst and return
BF16; the BF16-weight kernels (`hc_mix_bf16_*`, `hc_mix_combine_rms_gamma`) and the Q8_0/Q6_K exact paths
(`hc_mix_down_dots_exact`, `hc_mix_quant_v_exact`, `hc_mix_up_collapse_q8_exact`,
`hc_mix_combine_rms_gamma_q8`, plus a dedicated `ggml_cuda_op_hc_mix_q8_bf16` for the exact shapes) replay the
unfused BF16 chain's per-op BF16 roundings.  A capability probe keeps shapes/back-ends without the BF16-stream
kernels (CPU, non-RDNA3/4) on the unfused chain.  Also added a mixed-precision `sigmoid_mul_add_bf16` for the
qwen4exp shared-expert gate (F32 gate/sigmoid, BF16 shared output/MUL/ADD), reproducing the chain's two BF16
roundings.  On Qwen4-35B-A3B Q4_K_M `llama-bench` BF16 tg32 moved 60.75 -> 77.59 t/s (F32 96.88; F32
`LLAMA_FUSED_HC_MIX=0` price control 73.04, so HC fusion alone is worth ~25 % decode on F32).  Remaining BF16
overhead is mostly the F32-only GDN norm-gate / narrow-norm / Q8_1-producer fusions and exact dense MMB paths;
numbers and commands are in §7 of [`MEASUREMENTS.md`](MEASUREMENTS.md).  Campaign-branch backup patches are in
[`patches/`](patches/) and the fresh-session continuation prompt is
[`NEXT-SESSION-PROMPT.md`](NEXT-SESSION-PROMPT.md).

### 2.4.1 Campaign-branch progress (2026-12-28, third unit, `~/llama.cpp` `337738db3`)

Extended the three remaining F32-only GDN decode fusions to BF16 activation streams (`mmvf.cu`, `mmvq.cu`,
`norm.cu`, `unary.cu`, `ggml-cuda-try-fuse.cu`): the q/k l2-norm RMS_NORM+SCALE pair (`rms_norm_scale_pair_typed` /
`rms_norm_scale_typed`, with the BF16 norm-output rounding before the scale, matching the two-kernel chain), the merged
`ssm_beta_alpha` gate/beta projection (`ggml_cuda_gate_beta_merged_try_fuse` now takes a BF16 activation `y` for BF16
weights through the existing `mul_mat_vec_f` gate_beta kernel, using `T_y = BF16`), and the GDN output norm-gate
(`ggml_cuda_gdn_norm_gate_bf16_try_fuse` handles the BF16 gate-first node order produced by `llm_graph_bf16_first`,
skipping the UNARY/norm/MUL and launching `unary_gated_q8_1_norm_bf16_kernel`, which reproduces the BF16 rounding of
the sigmoid and the gated product before Q8_1).  All three reproduce their unfused BF16 chains bit-for-bit; BF16 greedy
text is unchanged.  On Qwen4-35B-A3B Q4_K_M `llama-bench` BF16 tg32 moved 77.59 -> 90.87 t/s (F32 96.61; ~6 % behind
F32), pp512 essentially unchanged (3105.7 vs 3097.6 t/s), and the short-prompt kernel profile fell 18,324 -> 15,774
launches.  Numbers and checks are in §8 of [`MEASUREMENTS.md`](MEASUREMENTS.md); backup patch is
`patches/0003-*.patch`.

### 2.4.2 Campaign-branch progress (2026-12-28, fourth unit, `~/llama.cpp` `1144b89ab`)

Added the BF16 mixed attention-output gate MUL -> Q8_1 producer fusion (`ggml_cuda_attn_gate_bf16_try_fuse` in
`ggml-cuda-try-fuse.cu`, `unary_mul_bf16_f32_q8_1_kernel` in `unary.cu`): the gate UNARY result (BF16) times the F32
attention output rounded to BF16 and quantized for the `attn_output` MMVQ matmul, skipping the MUL and its RESHAPE.
The gate UNARY node still runs itself: in the BF16 graph the gate view is a view of `Qcur_full`, whose buffer the
allocator reuses for the attention output before the MUL, so the fusion must read the already-computed BF16 unary
tensor rather than recomputing sigmoid from the gate view at the MUL node (the first attempt that skipped the UNARY
read aliased memory and was discarded).  Bit-identical to the unfused BF16 chain (A/B with
`GGML_CUDA_FUSE_CONT_GATE_Q8_1=0` identical), BF16 tg32 90.87 -> 91.30 t/s (~5.6 % below F32).  Numbers in §9 of
[`MEASUREMENTS.md`](MEASUREMENTS.md); backup patch `patches/0004-*.patch`.

### 2.4.3 Campaign-branch progress (2026-12-28, fifth unit, `~/llama.cpp` `0ae8d9dbd`)

Closed the remaining decode-band gaps and one large Q8 HC host gap (`hc-mix.cu`, `mmvf.cu`/`mmvf.cuh`, `mmvq.cu`,
`topk-moe*`, `ggml-moe-weighted-reduction.h`, `moe-weighted-reduction.cu`, `src/llama-graph.cpp`):
* dense F32 weights on CUDA/HIP now read a BF16 activation directly through MMVF (with a non-CUDA/host fallback cast),
  removing the ~600 `cpy_scalar_contiguous<bf16,float>` casts; the BF16 router+topk fusion is extended to BF16 `y`
  for both F32 and BF16 router weights;
* the BF16 MoE weighted reduction is fused with a chain-exact kernel (BF16 product rounding, then the graph's
  `fused_add` F32 sum + one BF16 store, or per-add rounding under `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`); the old BF16
  MUL-only down fold was not bit-identical to the unfused chain and is now declined when that chain follows;
* the shared-expert gate chain (`MUL_MAT -> sigmoid -> MUL -> ADD`) folds into the BF16 HC combine+mix (`hc_shg_sig`
  reads BF16 `y`; combine kernels replay the BF16 chain roundings); and the BF16 Q8 HC path now launches the same L2
  prefetch blocks as the F32 path, which was the real cause of the `hc_mix_up_collapse_q8_exact` slowdown (260 vs 804
  blocks; 3.17 -> 1.40 ms, matching F32).  BF16 greedy text moves to the chain-exact baseline
  (`sha=09983a97bde5` long, `21760620d4ab` short; `8410e4da2a58` with `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`).
On Qwen4-35B-A3B Q4_K_M `llama-bench -p 512 -n 32 -r 2 -at f32,bf16`: BF16 pp512 3222.63 / tg32 **95.34 t/s** (F32
3956.24 / 96.56; decode ~1.3 % behind F32, prefill ~81.5 %), from 3092.24 / 91.30 at unit 4.  Details, switch
matrix and profile in §10 of [`MEASUREMENTS.md`](MEASUREMENTS.md); backup patch `patches/0005-*.patch`.

### 2.4.4 Campaign-branch progress (2026-12-28, units 6-8, `~/llama.cpp` `e65bb29e9`)

* **Unit 6 (`c1668145c`) — chain-exact BF16 MoE down+reduction fold.**  The F32-only `red_dst` fold
  (`ggml_cuda_mwr_fold_mark` + `mul_mat_vec_q_moe_red_dst_step`) now serves a BF16 activation stream too:
  `red_dst_step` replays the chain's BF16 roundings (down result was rounded by the BF16 MUL_MAT_ID store,
  each expert product is rounded to BF16, the ADD chain sums in F32 with one final BF16 store or rounds each
  add under `GGML_CUDA_DISABLE_FUSED_ADDMUL=1`).  The MUL-fold epilogue (used when the single-token fold is
  not armed and for prompt bands that still route through MMVQ) rounds the down result to BF16 before the
  router weight.  This removes the standalone `moe_weighted_reduction_bf16_chain_v4` launch from single-token
  decode (`GGML_CUDA_MWR_BF16_DECLINE=1` restores it for A/B); decode tg32 ~+1.4 t/s.
* **Unit 7 (`a9dae9c3d`) — BF16-qkv chunked GDN prefill on RDNA4.**  The chunked GDN BF16 dispatch no longer
  falls back to the sequential kernel for a BF16-qkv graph: the RDNA4 BF16 chunked op widens exact BF16 q/k/v
  rows into its F32 scratch (the internal BF16 staging is then a no-op) and runs the existing chunked
  KKT/scan path.  `GGML_CUDA_GDN_CHUNKED_BF16=0` restores the sequential BF16 arm.  Qwen4 prefill
  `gated_delta_net_cuda<bf16>` 25.22 ms / 60 -> chunked KKT+scan 4.58 ms + conversion 3.54 ms (prefill
  +4-5 % on `llama-bench -p 512`); BF16 greedy text unchanged on the 30-token long prompt.
* **Unit 8 (`e65bb29e9`) — BF16-stream HC combine+norm prefill fusion.**  The repeat-anchored
  `hc_combine_norm` matcher and a new `hc_combine_norm_bf16` kernel now serve the unfused prefill chain when
  the HC streams are natively BF16 (inject/residual/block_out/out_res/out_xn BF16, gamma F32), replaying the
  chain's BF16 roundings (sigmoid BF16, scale BF16, block_out*w BF16, residual+product BF16, and the
  one-rounding `rms_norm_fused` gamma multiply).  It replaces the separate repeat/mul/add/rms/mul launches
  (`k_bin_bcast` repeat+mul+add, `rms_norm_f32<bf16>`) and is bit-identical to the unfused BF16 chain (30-token
  greedy hash identical with `GGML_CUDA_DISABLE_HC_FUSION=1`); prefill +~6 % on the same build A/B.

Qwen4-35B-A3B Q4_K_M `llama-bench -p 512 -n 32 -r 2 -at f32,bf16` after units 6-8: F32 pp512 4028.89 / tg32
97.21 t/s; BF16 pp512 **3625.60** / tg32 **96.48** t/s (~90 % prefill, ~99 % decode of F32; from 3222.63 / 95.34
at unit 5).  BF16 greedy hashes remain `09983a97bde5` long / `21760620d4ab` short (and `8410e4da2a58` under
`GGML_CUDA_DISABLE_FUSED_ADDMUL=1`); F32 default coherence Qwen3.5-4B Q8_0 `7e6229b260f6` unchanged on 1 GPU and
3-GPU tensor.  Backup patches `patches/0006-*.patch` .. `patches/0008-*.patch`; details in §11-§13 of
[`MEASUREMENTS.md`](MEASUREMENTS.md).

### 2.4.5 Campaign-branch progress (2026-12-28, ninth unit, `~/llama.cpp` `79f6f5e49`)

Routed k-quant MoE prefill on a BF16 stream now runs the RDNA4 exact INT8-WMMA path instead of stock MMQ.
`mmq-moe-kq-f16.cu`: the `mkqk_*` quantizer templates on `src_t` with exact BF16->F32 widening (same Q8_1
values as stock `quantize_mmq_q8_1`), the kernels take a runtime destination type, `mkqk_kernel` stores BF16
directly, and `mkqk_glu_kernel` replays the unfused BF16 chain's roundings (gate and up rounded to BF16 before
SwiGLU, output rounded once).  `mmq.cuh`'s stock `has_gate` BF16 epilogue is fixed the same way so both paths
match the unfused chain; the IQ/Q5_0/Q8_0 exact kernels and the opt-in f16 arms stay F32-only and fall back to
stock MMQ under BF16.  `mmq.cu` routes BF16 down and the BF16 gate+up+GLU fusion into the exact path (census:
`f16=78 f16_glu=39` per 30-token prompt).  Same-build prefill A/B on Qwen4 Q4_K_M BF16 (`-p 512 -n 0 -r 1 -at
bf16`, two interleaved rounds): 3957 vs 3630 t/s with `GGML_CUDA_DISABLE_MOE_KQ_GEMM=1` (**+9.0 %**); prefill
profile total kernel time 249.05 -> **228.95 ms** (F32 224.44 ms).  Combined `-p 512 -n 32 -r 2 -at f32,bf16`:
BF16 pp512 **3887.46 ± 191.98** / tg32 **96.29 ± 1.50** t/s (F32 4069.50 / 96.16; standalone `-p 512 -n 0 -r 2`
read 3972.20 ± 15.78 t/s, ~98 % of F32 prefill, decode parity).  BF16 greedy hashes: short 88 chars
`21760620d4ab` unchanged; long 64 chars `8410e4da2a58` and 30-token 105 chars `e0029f8efdf1`, identical across
the exact/stock/fusion/addmul switches (multi-token prefill hashes are now chain-exact; the 5-token decode-band
hash is unchanged).  F32 coherence `7e6229b260f6` unchanged on 1 GPU and 3-GPU tensor.  Backup patch
`patches/0009-*.patch`; details in §14 of [`MEASUREMENTS.md`](MEASUREMENTS.md).

### 2.4.6 Campaign-branch progress (2026-12-28, tenth unit, `~/llama.cpp` `17febca51`)

The F32-weight MMB paths (`mmb_f32split` for the MoE router M=256, `mmb_tiny_m_f32` for the shared-expert gate
M=1) now read a BF16 activation directly instead of falling back to cuBLAS: `mmb_supported_mm` admits
`src0 F32 / src1 BF16 / dst F32` on those shapes, the split tile widens BF16 B-tile loads exactly to float, and
the tiny-M kernel reuses its `XBF16` path.  Prefill profile kernel time 228.95 -> **223.19 ms** (F32 224.44 ms);
`mmb_f32split` 5.63 ms replaces cuBLAS `MT64x64x16` 11.31 ms and `mmb_tiny_m_f32<4,1,true,false>` 0.86 ms
replaces the F32 path's 1.93 ms.  Same-build BF16 prefill A/B +1.4 % avg (`MMB_F32SPLIT=0 MMB_TINY_M=0` control);
combined `-p 512 -n 32 -r 2 -at f32,bf16`: F32 pp512 4128.06 / tg32 96.64 t/s, BF16 pp512 4081.75 / tg32
96.44 t/s (`-p 512 -n 0 -r 2`: F32 4130.97, BF16 4043.16 t/s).  BF16 hashes unchanged (`21760620d4ab` short,
`8410e4da2a58` long, `e0029f8efdf1` 30-token); F32 coherence `7e6229b260f6` unchanged on 1 GPU and 3-GPU
tensor.  Backup patch `patches/0010-*.patch`; details in §15 of [`MEASUREMENTS.md`](MEASUREMENTS.md).

### 2.4.7 Campaign-branch progress (2026-12-28, eleventh unit, `~/llama.cpp` `5738cc49a`)

The RDNA4 chunked GDN KKT/scan kernels now read BF16 q/k/v directly instead of converting through
`gdn_cvt_bf16_f32_kernel` and an F32 scratch.  KKT stage/non-stage use the native bf16 fragment loaders, the
scan prefetch loads `uint4` directly, and strides come from the BF16 tensor; a 16-byte alignment/stride check
keeps the old cvt path as fallback and `GGML_CUDA_GDN_CHUNKED_BF16_CVT=1` forces it for A/B.  Direct and cvt
paths are hash-identical (30-token `e0029f8efdf1`, ~100-token multi-chunk `cd26420a68b2`).  Prefill profile
total kernel time 223.19 -> **216.42 ms** (F32 224.44 ms; `gdn_cvt_bf16_f32_kernel` gone); same-build BF16 A/B
avg **+1.3%**.  BF16 hashes unchanged (`21760620d4ab` short / `8410e4da2a58` long); F32 coherence
`7e6229b260f6` unchanged.  Backup patch `patches/0011-*.patch`; details in §16 of
[`MEASUREMENTS.md`](MEASUREMENTS.md).

### 2.4.8 Campaign-branch progress (2026-12-28, twelfth unit, `~/llama.cpp` `150312776`)

The qwen4exp HC gate MUL_MAT -> DSV4_HC_PRE fusion now serves the BF16 activation stream on the exact
IQ4_NL/Q8_0 INT8-WMMA path (RDNA3/4): `hyperconn.cu` admits a BF16 `pre` in path (b), `mmb.cu` adds a
BF16-source exact per-32 Q8_1 quantizer (`mmb_q80_quant_act_bf16_kernel`, exact widening matching
`quantize_mmq_q8_1`), and `hc_gate_mix_i8_kernel<4,WTYPE,XN_BF16>` rounds the gate accumulator to BF16 before
sigmoid, reads BF16 `xn` directly and replays `dsv4_hc_pre<bf16>`'s non-FMA mul/add/scale chain before the BF16
store.  `LLAMA_HC_GATEMIX_BF16=0` restores the unfused BF16 chain for A/B; F32 behavior is unchanged and BF16
hc-gate weights (`wtype 2`) still decline.  Census shows `bf16_stream=40` Q8_0 gates per pass; the profile
removes the 80 Q8_0 gate MMQ launches, 80 `quantize_mmq_q8_1` launches and 80 of the 158 `dsv4_hc_pre<bf16>`
launches (net **-1.88 ms** over the two-pass profile, ~0.94 ms per pp512 pass), and same-build interleaved
`llama-bench -p 512 -n 0 -r 2 -at bf16` A/B over three rounds reads **+0.85 %** (4162.15 vs 4127.16 t/s avg).
BF16 greedy text is bit-identical to the unfused chain (short `21760620d4ab`, long `09983a97bde5`, 600-token
multi-chunk `54c4744ca136`); F32 coherence `7e6229b260f6` unchanged on 1 GPU and 3-GPU tensor; GPU faults clean.
Backup patch `patches/0012-*.patch`; details in §17 of [`MEASUREMENTS.md`](MEASUREMENTS.md).

### 2.4.9 Campaign-branch progress (2026-12-28, unit 13 + Phase 2 gates, `~/llama.cpp` `2bd12ba70`)

Phase 2 op-matrix gating caught one BF16-result `MUL_MAT_ID` bug: `ggml_cuda_mul_mat_id_needs_sync` did not gate
its few-row-MMQ and MMF branches on `dst->type == GGML_TYPE_F32` as the dispatch does, so an F16/F32 expert table
with a BF16 result tripped the sort/scatter assert.  Fixed in `mm.cu` (commit `2bd12ba70`, backup patch
`patches/0013-*.patch`); `test-backend-ops -o MUL_MAT_ID` is **1805/1805** and `-o MUL_MAT` **4126/4126**.
Promotion gates on gfx1201: default F32 canonical prefill-logit **0.000000 / 100.000 %**; BF16 candidate
**0.000866 / 98.833 %** (limits 0.005 / 98.0); F32 coherence `7e6229b260f6` unchanged; BF16 greedy hashes
`21760620d4ab` / `09983a97bde5` / `54c4744ca136` identical across the unfused switches; MTP four-axis on
Qwen4 Q4_K_M BF16 `none == draft-mtp` byte-identical on all four axes (generation >= none), prose acceptance
0.55495, target+draft `act_type = bf16` 0 declines; server shape target+draft bf16, 0 declines, output parity
with F32 (finding: BF16 server MTP decode 149.16 vs F32 168.39 t/s on the short arm, prefill 4125 vs 4279 t/s;
plain `llama-bench` Qwen4 BF16 is pp512 4196.89 / tg32 97.86 vs F32 4155.87 / 96.46).  Cross-arch
(gfx1100/gfx1151) builds apply cleanly but the remote rebuild/test remains owed.  Details in §18 of
[`MEASUREMENTS.md`](MEASUREMENTS.md).

### 2.5 Profile evidence (Qwen4-35B-A3B GSQ-RCO-IQ3_S)

Server on the `runme` recipe (Q8_0 KV, 262144 context, `--spec-type draft-mtp --spec-draft-n-max 2`,
`--spec-draft-mtp-vocab 65535`, `--ple Qwen4-35B-A3B-ngram-Q8_0.gguf`), one request per arm:

| arm | prompt eval (3999 tok) | decode (128 tok) |
|---|---:|---:|
| default F32 | 3410.9 t/s | 186.9 t/s |
| `--act-type bf16` | 2675.3 t/s (**-21.6 %**) | 95.1 t/s (**-49.1 %**) |

`llama-bench` Qwen3.5-4B Q8_0 on the same build (`-ngl 99 -p 512 -n 64 -r 2 -at f32,bf16`):

| arm | pp512 | tg64 |
|---|---:|---:|
| F32 | 9955 t/s | 106.9 t/s |
| BF16 | 7893 t/s (**-20.7 %**) | 92.6 t/s (**-13.4 %**) |

`rocprofv3 --kernel-trace` on `llama-cli` Qwen4 GSQ-RCO-IQ3_S (prompt 5 tokens, n=8; both arms, same flags) shows
the shape of the cost:

| metric | F32 | BF16 |
|---|---:|---:|
| total kernel launches | 12,731 | **38,123** |
| total kernel time | 148.5 ms | **196.3 ms** |
| `mul_mat_vec_q_moe` (routed MoE) | 49.7 ms / 956 | 49.7 ms / 1,424 |
| `mul_mat_vec_q_ksplit` (dense/ksplit) | 37.4 ms / 1,768 | **60.3 ms / 3,738** |
| `mul_mat_vec_f` | 6.7 ms / 700 | 8.2 ms / 1,290 |
| `mul_mat_q` | 5.5 ms / 424 | 5.3 ms / 424 |
| `convert_unary_cont_vec4<float,bf16>` | 0 | **8.3 ms / 6,024** |
| `k_bin_bcast` | 1.3 ms / 459 | **13.0 ms / 5,544** |
| `rms_norm_f32` | 1.2 ms / 254 | **6.8 ms / 2,064** |
| `scale_f32` | 0.3 ms / 170 | **4.0 ms / 2,616** |
| `unary_op_kernel` + strided | ~0.7 ms | **~5.0 ms** |
| fused HC `hc_mix_down_dots_exact` / `hc_mix_up_collapse_q8_exact` / `hc_mix_combine_rms_gamma_q8` | 17.5 ms total | absent (replaced by unfused chain kernels) |
| `dsv4_hc_pre` | 0.6 ms | 2.4 ms / 948 |

Full profile buckets and exact commands are in [`MEASUREMENTS.md`](MEASUREMENTS.md).

Interpretation: BF16 on this delivery is not just missing MMB.  `GGML_CUDA_MMB=0` on the F32 arm costs only ~6 %
prefill (3201 vs 3411 t/s), so MMB is a modest part of the prefill gap.  The biggest observed penalties are the
per-matmul F32 temp/convert path, loss of the MMVQ/MMVF fused pair/epilogue launches (the ksplit count roughly
doubles and its time +61 %), and the qwen4exp unfused elementwise/HC chain (5.5k `k_bin_bcast` launches, 2k norms,
2.6k scales, extra unary ops).  Decode is almost 2x slower on the Qwen4 runme; prefill is ~22 % slower.

### 2.6 What is *not* the cause / ruled out

* **r679's `qwen4exp_compute_type(F32)` scope in `build_qsa_top_k`** is upstream's intended behavior (QSA indexer
  selection/logits are F32); it fixes a crash and does not explain a 40 % slowdown.
* **r679's `build_mul_act` in `graph_mtp` / no-memory attention** only makes the MTP draft context resolve BF16 rather
  than fall back to F32; it is not an extra cost.  Before r679 the draft context declined BF16 and target crashed.
* **MMB alone** is bounded: F32 with `GGML_CUDA_MMB=0` only loses ~6 % prefill and ~0 % decode on this shape.
* **"BF16 should always be faster" for decode** is not what upstream PR #33975 shows: its Qwen4 decode is flat
  (-0.4 % / -0.7 %).  The expected win is primarily prefill (activation bandwidth + fewer casts), and decode
  should be near parity with F32, not +40 %.  The delivery's 49 % decode loss is delivery-specific.
* **The default F32 graph** is untouched and remains the supported performance path; `--act-type bf16` is opt-in and
  documented in `scripts/numeric-defaults.tsv` row `r675-act-type-bf16`.

---

## 3. Potential suspects / hypotheses to check first

Ordered by expected payoff and effort:

1. **S1 — `ggml_cuda_mul_mat_via_type` wrapper + missing native BF16 result stores** (highest confidence, widest
   impact).  Every BF16 matmul writes F32 temp + casts.  Check: remove wrapper for one route at a time while adding
   native BF16 stores; measure kernel counts and decode/prefill.
2. **S2 — MMVQ/MMVF/MMQ fusion predicates and epilogue fusions are F32-only** (high decode impact).  `mul_mat_vec_q`
   ksplit launches 2x under BF16; fused pair/GLU/shared-expert/MoE/MWR/GDN epilogues decline.  Check each fusion's
   `dst` store and `src1` handling; the MMA/MV kernels already quantize BF16 `src1` to Q8_1 in some paths.
3. **S3 — qwen4exp fused HC mixer/combine requires F32 streams** (high qwen4exp impact).  `fused_ok` is false for
   BF16 x; `hc_mix_bf16` asserts F32 x/dst; unfused chain emits thousands of `k_bin_bcast`, `rms_norm_f32`,
   `scale_f32`, `unary_op`.  Measure with `LLAMA_FUSED_HC_MIX=0` on F32 to price the fused path's value; then
   decide whether to add BF16 stream instances to `hc-mix.cu` or accept the chain cost.
4. **S4 — MMB generic path rejects BF16 `src1`/`dst`** (`mmb.cu:8336`, `:8456`, and i8/fp8 predicate helpers).
   MMB already converts F32 activations to BF16 internally (`mmb_bf16_activation`) and has `Dh`/`store_f32` output;
   direct BF16 input/output should avoid conversion and F32 temp.  Also check MMB dense GLU (`mmb.cu:9228`) and
   `ggml_cuda_mmb_supported_mmid` routed path (RDNA3 only for IQ4*, RDNA4 currently stock MMQ).
5. **S5 — other F32-result kernels and folds**: `mmq.cu` / `mmq.cuh` write-back + stream-k + routed-compact,
   `mmq-few.cu` WMMA/verify paths, `mmid.cu` skipped-slot zeroing, `moe-weighted-reduction.cu` fold (BF16 kernel
   variants exist at lines 96-180; check wiring), `ggml_cuda_mul_mat_cublas` BF16 output/preferred-type path.
6. **S6 — graph-level F32-only fusions and casts**: `ggml-cuda-try-fuse.cu` Q8_1 producer fusions (`mul_q8_1`,
   `norm_pp`, `FFN_ACT_Q8_1`, `MUL_MAT` pair, `HC_COMBINE_MIX`, GDN gate/epi), `ggml_cuda_should_fuse_mul_mat`
   (`mm.cu:701`), `ggml_cuda_mul_mat_q_pair_impl` F32 asserts, `mf.cu`/`mmq-few` F32 routes.  Some may be cheap to
   add BF16 store support; others should be explicitly declined with measured cost.
7. **S7 — BF16 activation graph semantics on qwen4exp**: `build_attn_qsa` q cast, QSA indexer F32 scope, PLE/GDN
   F32 scopes (`qwen4exp_compute_type`), `llm_graph_f32_act` host-weight paths, MTP graph `build_mul_act`.
   Verify upstream's F32-kept list is respected and that no unnecessary casts remain in the BF16 graph (e.g.
   `qwen4exp_to_type` round-trips, `dsv4_hc_pre`/HC combine paths).
8. **S8 — test/measurement traps**: `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/B; pin `HIP_VISIBLE_DEVICES=0`;
   server `runme` uses MTP draft contexts (target + draft both resolve BF16; verify both line counts); `--load-mode
   dio` and 38 GB model load is ~10 s; old servers holding GPU memory can OOM the next arm (kill by PID); ports
   8033-8039 are used by slot proxy, use high ports (18038/18039) for tests.

---

## 4. Implementation plan (suggested sessions)

Do not start with a big-bang port.  Work in small measured steps on a campaign branch / `~/llama.cpp` scratch tree,
keeping the delivery patch set untouched until a measured win and maintainer approval.  Every step: build, run a
targeted op/kernel test, measure F32 vs BF16 on the same model/shape with interleaved repeats, and record kernel
launches/casts.

### STEP 0 — establish the baseline and the acceptance criterion

* Save the r679 baseline numbers on this box (already in `MEASUREMENTS.md`): Qwen4 GSQ-RCO-IQ3_S runme F32 vs BF16
  prefill 3999-token + decode 128/300 tokens (with/without `--spec-type draft-mtp`), Qwen3.5-4B `llama-bench`
  pp512/tg64, and a `rocprofv3` kernel bucket table per arm.
* Decide the target explicitly with the maintainer.  Proposed default: **default F32 path unchanged and
  bit-identical**; **BF16 must beat or match F32 on prefill (target >= F32, ideally the upstream ~+20-35 % on
  Qwen4) and be at or near F32 parity on decode (do not ship a >5 % decode regression)**.  If after native stores
  BF16 still loses decode on RDNA4 because the delivery's F32 fusions are stronger than any BF16 win, the campaign
  closes with a documented decision: either keep BF16 opt-in with a clear warning/decline policy or withdraw BF16
  from the delivery rather than ship a slower opt-in path.
* Keep the exact test commands and model paths in `MEASUREMENTS.md`; use the runme model
  `/llm/models/Qwen4/35B-A3B/GSQ-RCO-IQ3_S/` and Qwen3.5-4B Q8_0 as quick controls.  Record whether both target
  and MTP draft `resolve_act_type` lines say `act_type = bf16` (0 declines).

### STEP 1 — restore native BF16 result write-back in core matmul kernels

Goal: delete the `dst->type == BF16 -> via_type(F32)` wrappers for routes that can write BF16 directly, without
changing the F32 arithmetic.

Candidates/files:

* `ggml/src/ggml-cuda/mm.cu`: `ggml_cuda_mul_mat()` / `ggml_cuda_mul_mat_id()` wrapper; dispatch predicates
  `dst->type != F32`; cublas preferred-type/output path (`ggml_cuda_mul_mat_cublas_impl`,
  `ggml_cuda_cublas_preferred_type` from upstream #33024 is the reference).
* `mmq.cuh` / `mmq.cu`: restore runtime `type_dst` in write-back (upstream's `ggml_cuda_mmq_write_back<...,
  type_dst>`/`mul_mat_q_process_tile` runtime switch is the template); handle `tmp_fixup` stream-k partial sums,
  routed compact write-back, stride units in `ts_dst` elements, and `mul_mat_q_pair_impl`/fused gate/up outputs.
* `mmvq.cu` + `mmvq-ksplit-body.inc` + `mmvq-moe.cu`: add a runtime destination-type/`void*` element store (or a
  templated `dst_t` if compile cost is acceptable) to `mul_mat_vec_q`, `mul_mat_vec_q_ksplit`, `mmvq_moe`, ksplit
  cat/router kernels; ensure BF16 pointer index units are elements, not `float *` units, and skipped negative-id
  slots are zeroed as BF16 (`mmvq-moe.cu:275/293`).
* `mmvf.cu`: `mul_mat_vec_f` / `mul_mat_vec_f_vb` destination type handling; note current `T_y` already supports
  BF16 `src1` for BF16/FP8 weights (`mmvf.cu:1230`), only destination is F32.
* `mmq-few.cu`: `mul_mat_q_few` / `_wmma` / `_wmma_wide` / `_multi` destination writes and `mmq_few` predicate.
* `mmid.cu` / `mmid.cuh`: typed `mm_ids_helper` destination zeroing for BF16 skipped slots (or skip zeroing when
  the next route does not need it — verify the contract).
* `moe-weighted-reduction.cu`: wire the existing BF16-out kernels (`moe_weighted_reduction_bf16_v4_out`,
  `f32in_bf16out_v4`) through `ggml_cuda_mwr_fold_serve_ok` / the fold path instead of the F32 assert.
* `quantize.cu` already has `type_dst` templates for `quantize_mmq_few_id_q8_1`; verify every route that accepts
  `src1 BF16` quantizes BF16 correctly (`quantize_mmq_q8_1_cuda`, `quantize_mmq_few_*`, `quantize_q8_1`) and that
  Q8_1 cache keys include type/layout.

Do not simply remove the wrapper: every route reached by the Qwen4/4B BF16 graphs must either write BF16 natively
or explicitly fall back to `via_type(F32)` and be counted as debt.  Start with the routes the Qwen4 graph actually
uses (IQ3_S routed/decode + MMB/MMQ prefill + BF16/F32-weight MMVF), then close the remaining routes.

Oracle: `test-backend-ops -o MUL_MAT` / `MUL_MAT_ID` with the BF16-result cases upstream #33024 added (and
additional graph-shaped cases), plus `test-backend-ops` on the unmodified F32 matrix; no asserts; compare F32/BF16
text not required to be identical (BF16 is a numeric change) but BF16 results must match the reference within the
existing BF16 KLD budget.

### STEP 2 — MMB direct BF16 activation input/output

* Extend `ggml_cuda_mmb_supported_mm` (`mmb.cu:8325`) to accept BF16 `src1`/`dst` for the generic quantized path
  (and check the i8/fp8 special predicates at `:2222-2427`, dense GLU at `:5436/:5508`, routed `mmid` at `:8440`).
  Keep F32-only routes declined with a documented reason.
* In `ggml_cuda_mul_mat_mmb`: when `src1->type == BF16`, use its data directly as `xhp` (`uint16_t *`, same
  contiguous layout as `mmb_bf16_activation`'s cache output) instead of converting; when `dst->type == BF16`, set
  `Dh = (uint16_t *) dst->data`, `store_f32 = false`, `D` unused.  Handle the tall-M branch (`mmb.cu:8573`),
  `mmb_bf16_exact`/`is_bf16_only` slot logic, and dense/routed GLU launch outputs.
* Verify MMB reduction order/rounding is unchanged relative to F32 (the activation is already rounded to BF16 in
  the F32 path's `xhp` cache; direct BF16 input must match that rounding).  Check `test-backend-ops` MUL_MAT
  type_a=IQ3_S/Q8_0/IQ4_NL shapes + prefill-logit A/B on Qwen4 and Glimmer.

Oracle: BF16 matmul vs F32 base KLD within budget; `GGML_CUDA_MMB=0` A/B on BF16; kernel census proving MMB ran
on BF16 (no `MMB_CVT` conversion kernel for BF16 src1); prefill 3999-token timing.

### STEP 3 — restore BF16 support in delivery fusions / epilogues (or price the stand-down)

Start with fusions that dominate the profile:

* `mmvq.cu`: `ggml_cuda_should_fuse_mul_mat_vec_q` / `ggml_cuda_mul_mat_vec_q` fused epilogues (GLU, gate/up pair,
  shared-expert, MoE down weighted fold, GDN gate/beta, row concat, Q8_1 publish, verify-band prefilled Q8_1).
  The kernels already quantize `src1` to Q8_1; main work is BF16 destination stores, BF16 `shared_dst`/auxiliary
  outputs unless they are explicitly F32, and correct element-size strides.  `x2_half` path: check whether BF16
  src1/dst can use it on RDNA3_0 or should stay F32-only.
* `ggml-cuda-try-fuse.cu` MMVF fusion predicate + `mul_mat_vec_f` fusion epilogues (shared-expert gate, GDN gate/beta,
  sigmoid_mul_add, etc.), plus `mul_q8_1`/norm/rope producer fusions that currently reject BF16 intermediates; add
  only where the source arithmetic can be kept exact or gate with a numeric record.
* `mmq.cu`/`mm.cu` MMQ pair/swiglu/fused gate matchers and `ggml_cuda_should_fuse_mul_mat` (`mm.cu:701`), MLP
  pair/fused gate-up consumers; update destination type/strides and `ggml_cuda_mul_mat_q_switch_type`.
* `mmb.cu` dense GLU / MMB fusion predicates if the dense pair is not covered by STEP 2.
* Keep an explicit census/trace of fusions that still stand down under BF16 (`GGML_CUDA_FUSE_TRACE=1`, `_LOG`
  switches) so the remaining gap is attributable, not guessed.

Oracle per fusion: F32 path bit-identical to current default; BF16 fused output equals BF16 unfused chain within
the BF16 numeric budget (KLD/text where applicable); kernel launch count non-vacuous; A/B with the fusion's
kill-switch shows the expected launch/time delta.

### STEP 4 — qwen4exp fused HC + remaining qwen4exp BF16 paths

* `src/models/qwen4exp.cpp:1162` `fused_ok` requires F32 `x`; `hc-mix.cu:2179-2345` `ggml_cuda_op_hc_mix_bf16`
  asserts F32 x/dst; `ggml_cuda_op_hc_mix_q8` and `ggml_hc_combine` kernels assert F32; HC_COMBINE->MIX fusion
  requires `comb->type == F32` (`hc-mix.cu:2953`).
* Options: (a) add BF16 stream variants for `hc_mix_bf16` (weights BF16; streams BF16; preserve the unfused
   chain's BF16 arithmetic and rounding), `hc_combine`, and the combine+mix fusion; or (b) if porting is too
  invasive, measure the unfused-chain cost and document it; the rest of the BF16 work may still leave qwen4exp
  decode behind because the HC chain is per-layer.
* Check `build_qsa_top_k`/`build_qsa_sel_no_mem` F32 scope stays F32 (correctness requirement, not a regression),
  `build_ple` F32 scope, QSA q cast, GDN gates/state F32 (upstream's kept-F32 list), and MTP graph BF16 paths.
* Check `llm_graph_f32_act`/host-weight decisions and `llama_context::resolve_act_type` behavior; any delivery
  fast-path that cannot serve BF16 should be an explicit, logged decline or be ported.

Oracle: Qwen4 runme F32 vs BF16 prefill/decode within target; kernel census shows `hc_mix_*` BF16 path or explains
the residual; BF16 greedy output parity across `--spec-type none`/`draft-mtp`, n=1/various verify widths (MTP
four-axis protocol as applicable); KLD point on Qwen4 BF16 vs F32 within `r675` limits.

### STEP 5 — validation, records, decision

* Run full regression checks for the changed tree:
  - default F32: coherence Qwen3.5-4B `7e6229b260f6` (1 GPU + multi-GPU tensor), `gate-prefill-logits.sh`
    0.000000 / 100.000 % against the recorded base (no change to default path), `validate-set.sh` if patch
    artifact changed.
  - BF16: canonical KLD point `scripts/gate-prefill-logits.sh` with `--candidate-env "LLAMA_ARG_ACT_TYPE=bf16"`
    (record updated value; must stay under 0.005 / 98.0 % or carry the existing opt-in row), BF16
    `test-backend-ops` MUL_MAT/MUL_MAT_ID, coherence with forced BF16, MTP four-axis/acceptance on Qwen4, server
    `runme` text (short + long prompt + decode; target and draft `act_type = bf16`, 0 declines).
  - performance matrix: Qwen4 GSQ-RCO-IQ3_S runme (prefill 3999, decode 128/300, MTP on/off), Qwen3.5-4B
    llama-bench pp512/tg64, plus a dense 27B/qwen35moe spot check if changed routes touch them; gfx1201/gfx1100/
    gfx1151 where hardware available; `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/B.
  - cross-backend consistency: keep non-AMD paths compiling and F32 fallback behavior unchanged; update any
    `supports_op`/predicate pairs together (AGENTS scope policy).
* If the campaign yields a win: fold into the owning block(s) (likely `0000`/`0003`/`0006`/`0007`/`0010`/`0012` —
  ask the maintainer before creating/moving anything; no new block without approval), update
  `patches/README.md`, `WORKLOG.md`, `INVARIANTS.md`, `GREEDY-PURITY.md` if numeric/reaching changes, `ENVIRONMENT.md`/
  `DIAGNOSTIC.md` if any switch is added, and recut/release under the normal policy.
* If BF16 cannot beat the delivery F32 stack on RDNA4 even after native stores: record the measurement and decide
  with the maintainer whether to (i) leave BF16 opt-in with explicit documentation of the regression, (ii) decline
  BF16 cleanly in `resolve_act_type()` on the affected arch/model/paths, or (iii) keep a reduced BF16 support set
  where it wins (e.g. prefill-only/arch-scoped) — do not silently ship a 40 % slower path as if it were the intended
  BF16 optimization.

### Interim option (only if requested)

If maintainers want to stop exposing the slow mode before this campaign lands, a small interim patch could make
`resolve_act_type()` decline BF16 where the delivery F32-only fast path would stand down (or gate it behind a
diagnostic), restoring F32 performance with a clear `WARN` line.  That is a trade of "BF16 exists" for "no 40 % trap";
it is not part of this campaign's default plan unless the maintainer asks for it.

---

## 5. Reproduction and instruments

All commands are in [`MEASUREMENTS.md`](MEASUREMENTS.md).  Key points:

* Use high ports (18038/18039) for standalone `llama-server`; ports 8033-8039 are held by the local slot proxy.
* Kill any prior `llama-server` by PID before the next arm; the 38 GB model on a single 32 GiB card OOMs the
  second arm if a previous process still holds the device.
* `--act-type bf16` on `runme` needs both target and MTP draft contexts to log `resolve_act_type: act_type = bf16`
  (two lines on this model); a single line / `is not used` means a decline, not a measurement of BF16.
* Profiling uses `rocprofv3 --kernel-trace -o <dir> --stats -- <llama-cli ...>`; the resulting SQLite DB has a
  `kernels` view (`name`, `duration`, `grid_x`, ...) queryable with `sqlite3`.
* For quick perf controls use `llama-bench -m MODEL -ngl 99 -p 512 -n 64 -r 2 -at f32,bf16` (qwen35 4B is a
  small non-qwen4 control; Qwen4 GSQ is the target runme).

---

## 6. Definition of done

* Root cause documented with before/after kernel census and perf numbers on gfx1201 and at least one other
  validated arch where practical.
* Default F32 tree/path bit-identical: coherence hash unchanged, canonical prefill-logit KLD 0.000000 / 100.000 %,
  no new default-on behavior or regression.
* BF16 either:
  - has native BF16 result paths and measurable performance at/above F32 (at least prefill win; decode not >5 %
    slower, unless the maintainer accepts the deltas with a record), with correctness/purity evidence (KLD, text,
    MTP acceptance, `test-backend-ops`), or
  - is explicitly and cleanly declined/documented where the delivery cannot support it, with the reason exposed in
    the `resolve_act_type` log and docs.
* Campaign record moved/closed per `AGENTS.md` WIP rules when finished; no stub left behind.

---

## 7. Files and ownership notes

This campaign is exploratory only.  The code it will touch belongs to existing blocks by line ownership:
`0000` (foundational iface/scheduler), `0003` (quantize/dispatch: mmq/mmvq/mmvf/mmq-few signatures and the BF16
src1 cache), `0004` (FA), `0006` (MoE/MMB), `0007` (norm/elementwise/small kernels), `0010` (qwen4exp HC/QSA),
`0012` (model/context graph seams and the matmul dispatch wrapper), `0013`/`0014` (MTP/KV) — ask the maintainer
before any block amendment or new block.
Do not apply anything from this `wip/` directory to `~/llama.cpp` or `patches/` without explicit approval; keep
experiments on a campaign branch/scratch tree and record all measurements here.
