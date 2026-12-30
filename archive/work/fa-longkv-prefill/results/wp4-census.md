# WP4 — fusion and launch census (Gemma4 26B-A4B Q4_0, 2026-12-30)

Scope: WIP only.  No delivery `patches/`, `release.json`, block or `TODO.md` change.
Box `radix`, 1x R9700 / gfx1201, ROCm 10.2, idle box, sequential runs.  Pins:
`HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0` (Vulkan: `GGML_VK_VISIBLE_DEVICES=1`).
Model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`.
Build: fork `~/llama.cpp` branch `fa-longkv-exp` at WP2 `381bdf0b3` (profiles below are
the WP2 baseline; WP5 changes are in `wp5-decode-wins.md`).

## Commands / raw data

Kernel traces and debug logs live under `~/.cache/fa-longkv/wp4/`; the logs cited here are
copied under `results/raw/wp4-*`.

Prefill 512 (no warmup):

```bash
rocprofv3 --kernel-trace --output-format=csv -o wp4-prefill512 -d ~/.cache/fa-longkv/wp4 -- \
  ./build-rocm/bin/llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  -d 0 -p 512 -n 0 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 1 --no-warmup
```

Decode 128 (no warmup):

```bash
rocprofv3 --kernel-trace --output-format=csv -o wp4-decode128 -d ~/.cache/fa-longkv/wp4 -- \
  ./build-rocm/bin/llama-bench -fa 1 -m /llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf \
  -d 0 -p 0 -n 128 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 1 --no-warmup
```

Fusion/graph census:

```bash
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 GGML_SCHED_DEBUG=2 GGML_CUDA_FUSE_TRACE=1 \
  GGML_CUDA_GRAPH_TRACE=1 ./build-rocm/bin/llama-cli -m <Gemma4> -fa 1 -ctk q8_0 -ctv q8_0 \
  -c 4096 -b 4096 -ub 2048 -f ~/.cache/fa-longkv/wp4/prompt512.txt -n 1 -lv 5 \
  --single-turn --no-display-prompt
# decode: -p "Hello, the capital of France is" -n 128 -lv 5
```

Vulkan reference `test-fusion` was rerun for the §2.3 table (`results/raw/wp4-vk-test-fusion.log`);
HIP `test-fusion` refuses to run (`does not export ggml_backend_fusion_*`), so the HIP side is
the traced kernel/launch census below.  `GGML_CUDA_FUSE_TRACE=1` emitted only the existing
presence lines (`topk-moe FIRE`, MoE allow/block); it has no full fusion-stats table.

## Prefill-512 kernel census (107.37 ms kernel sum, WP2 baseline)

| kernel | launches | ms | share |
|---|---:|---:|---:|
| `mul_mat_q` Q4_0 MMQ (all variants) | 260 | 72.50 | 67.5 % |
| `mul_mat_scale_id` | 30 | 6.24 | 5.8 % |
| `flash_attn_ext_f16<256,256,32,2>` (25 SWA) | 25 | 4.64 | 4.3 % |
| Q6_K lm_head `ksplit` | 1 | 4.25 | 4.0 % |
| `quantize_mmq_q8_1` | 202 | 3.18 | 3.0 % |
| norms / rope (`rms_norm_f32`, `rms_rows`, `rms_norm_mul_rope`, `rms_norm3`) | 199 | ~9.0 | ~8.4 % |
| `mmb_f32split_kernel` | 29 | 2.39 | 2.2 % |
| `copies` | 392 | 1.92 | 1.8 % |
| `unary_gated_op` GEGLU | 59 | 1.89 | 1.8 % |
| `moe_weighted_reduction_f32_vec4` | 29 | 1.22 | 1.1 % |
| `pp_attn_q512` (5 global head-512, WP2) | 5 | 0.85 | 0.8 % |
| `flash_attn_stream_k_fixup_general` | 25 | 1.02 | 0.9 % |
| other | — | ~4.4 | ~4.1 % |

This confirms DESIGN §2.1/§2.2: shallow prefill is not a matmul problem (ROCm Q4_0 MMQ is
ahead of Vulkan) and the WP2 head-512 kernel now leaves `pp_attn_q512` at 0.8 % of the pass.
WP4/WP5 therefore focused on decode.

## Decode-128 kernel census (WP2 baseline: 5,739.94 us/token kernel sum)

Per-token launches: ~582 kernels/token (1838 non-view graph nodes in the decode graph,
1250 view/no-op nodes, 232 graph nodes after GPU fusions).  The profiled kernel sum is
5.74 ms/token against a 6.57 ms/token wall (tg128 152.19 t/s), so ~0.8 ms/token sits outside
kernel execution (GPU dispatch/launch gaps across a large graph, plus sampling).

| kernel class (launches/token) | us/token | share | effective weight BW / notes |
|---|---:|---:|---|
| Q6_K lm_head `ksplit<Q6_K>` (1) | 961.7 | 16.8 % | ~577 MiB read, 629 GB/s — at the bandwidth floor |
| MoE Q4_0 gate_up `lean<2,false>` (30) | 958.6 | 16.7 % | 17.8 MB/layer, 557 GB/s |
| dense Q4_0 attention q/k/v row concat `<rpb=8,row_cat>` (30) | 741.8 | 12.9 % | 25 SWA (8192 rows) + 5 global (9216 rows) |
| MoE Q4_0 down `lean<2,true>` (30) | 656.0 | 11.4 % | 8.9 MB/layer, 407 GB/s; atomic/fence red_dst step |
| dense Q4_0 attn_output `<rpb=2,long_k>` (30) | 465.5 | 8.1 % | K=4096/8192; 488 GB/s |
| dense Q4_0 shared FFN gate+up+GEGLU `<rpb=2,fusion>` (30) | 443.7 | 7.7 % | 6.69 MB/layer, 452 GB/s |
| dense Q4_0 shared FFN down `<rpb=2>` (30) | 228.1 | 4.0 % | K=2112, 440 GB/s |
| `rms_norm3_f32<1024>` (30) | 177.2 | 3.1 % | 1 block of 1024 threads, ~5.9 us latency each |
| `topk_moe` router folded MUL_MAT+topk (30) | 163.3 | 2.8 % | 128 blocks × 256 threads, 1.44 MB router weights/layer |
| `rms_norm_hub_f32<1024>` (29) | 156.6 | 2.7 % | 5 norms in one launch, 1 block |
| attention `flash_attn_tile<256>` + `<512>` (30) | 204.5 | 3.6 % | 25 SWA + 5 global |
| `rms_norm_mul_rope_f32` (60) | 224.9 | 3.9 % | Q and K norm+rope, 25 SWA + 5 global; Q/K pair blocked by Gemma4's extra rotations |
| attention `combine_results<256>` + `<512>` (30) | 64.3 | 1.1 % | separate combine launch per layer |
| `quantize_q8_1` (60) | 69.0 | 1.2 % | 2/layer: MoE GEGLU→down and shared GEGLU→down |
| `unary_gated_op` GEGLU (30) | 42.3 | 0.7 % | MoE GEGLU (shared GEGLU is in the gate+up kernel) |
| `mul_mat_scale_id` (30) | 45.8 | 0.8 % | down per-expert scale pass; **dead once the MWR fold applies the scale** |
| `rms_norm_f32<256>` (30) | 48.3 | 0.8 % | V norm |
| `rms_norm_mul_rope_f32<256,true>` (10) | 27.4 | 0.5 % | global head-512 Q/K |
| `k_set_rows_q8_0_group` (10), `fwht` (15), `rms_norm_q8_1` (3), `copyBuffer` (3), `k_bin_bcast` (3), softcap (1), others | ~90 | 1.6 % | launch/small-kernel bound |

Notes on fusion parity against the Vulkan `test-fusion` table (DESIGN §2.3):

* **Already covered by HIP** (and often more aggressively than Vulkan's generic epilogue):
  attention/FFN norm chains (`rms_norm3_f32` covers 3 chained RMS norms per layer;
  `rms_norm_hub_f32` covers the 5-norm gemma4 attention tail including the router norm and
  both Q8_1 consumers), `RMS_NORM+MUL+ROPE` (+SET_ROWS on the K path),
  `TOPK_MOE_EARLY_SOFTMAX_NORM` (folded router MUL_MAT+topk, 30/token),
  `MOE_DOWN_SUM` + the 7-ADD expert sum (folded into the down launch), MoE dense gate+up+GEGLU
  (`mul_mat_vec_q_ksplit<...,has_fusion=true>`), background MUL_MAT row concat (attention
  q/k/v), `ADD` chains and norm-scale `k_bin_bcast`.
* **Missing / separate on HIP in WP2 baseline**:
  * `MUL_MAT+SCALE+TANH+SCALE` — HIP runs a separate `softcap_f32` (1/token, 3.5 us, 0.06 %).
    Not worth a new matmul epilogue alone.
  * GLU → Q8_1 for the **dense shared FFN** (`ffn_geglu` → `MUL_MAT` down): 30 `quantize_q8_1`
    launches/token, 35.7 us.  The GLU node is elided by `ggml_cuda_gate_up_pair_try_fuse`, so
    the existing `ggml_cuda_glu_q8_1_mark` never sees it.
  * GLU → Q8_1 for the **MoE down** (`ffn_moe_geglu` → `MUL_MAT_ID`): the existing
    `ggml_cuda_glu_q8_1_mark` matched only dense `MUL_MAT`, and `ggml_cuda_cache_blocks_fusion`
    returned before the mark for a GLU followed by a routed down in the cache band.  37 us of
    `quantize_q8_1` on the GEGLU output.
  * The down per-expert weight scale also ran as a separate `mul_mat_scale_id` (45.8 us) even
    though the MWR fold already applied the same scale in-register.
  * `rms_norm_mul_rope` Q/K pair (`ggml_cuda_qk_pair_k_at`) is blocked on Gemma4 because the Q
    output is consumed by the extra `cache_k_rot`/`cache_v_rot` MUL_MATs before the K chain.
  * Separate attention `combine_results` per layer (64 us total) — needs the tile kernel to
    write the final row when it is not split, or a fused combine.

## Op baseline at the model shapes (WP0 harness, current build)

`test-backend-ops perf -o MUL_MAT -p 'type_a=q4_0,type_b=f32,m=(2816|8192|2048|2112),n=1,k=(2816|2112),'`
(`results/raw/wp4-rocm-op-dense-n1.log`; Vulkan from WP0 baseline):

| shape | ROCm WP2 | ROCm after WP5 (VDR4 dense) | Vulkan |
|---|---:|---:|---:|
| 2816x2816 n=1 | 12.93 us | 13.08 us | 10.36 us |
| 8192x2816 n=1 | 33.20 us | 33.21 us | 25.96 us |
| 2048x2816 n=1 | 10.50 us | 10.41 us | 7.73 us |
| 2112x2816 n=1 | 10.72 us | 10.64 us | 8.34 us |
| 2816x2112 n=1 | 10.83 us | 10.84 us | 7.44 us |

The harness includes CPU/launch overhead around a ~7-15 us kernel, so the model-level kernel
durations in the decode census are the better bandwidth measure; the harness still agrees on
the relative ordering (dense Q4_0 n=1 is the largest local loss, lm_head Q6_K is parity).

## Findings carried into WP5

1. Decode is dominated by streaming the 13.4 GiB weight set once per token (lm_head + MoE
   gate/up/down + dense Q4_0 are ~80 % of the kernel sum).  The biggest structural waste was
   not a missing generic fusion but **launch/atomic overhead and dead passes around the MoE
   chain**, plus the dense Q4_0 VDR/thread mapping.
2. The GPU-side dispatch gap (~0.8 ms/token in WP2) and the 582 kernels/token are real, but
   the highest-value exact changes were in the MoE down fold (atomic/fence pass + dead scale
   pass + dead GEGLU quantize), the MoE lean schedule, and dense Q4_0 vector-dot width.
3. Vulkan's generic epilogue fusion is deliberately not copied (DESIGN §2.4); the patterns
   implemented in WP5 are value-preserving (`exact`) or a recorded family switch (VDR4).

Next: `results/wp5-decode-wins.md`.
