# WP0 — kernel census and VGPR/scratch baseline (d0 / d16384 / decode, 2026-12-30)

Profiles from the r697 design baseline on `radix`, model
`/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`, `HIP_VISIBLE_DEVICES=0
ROCBLAS_USE_HIPBLASLT=0`, `-fa 1 -ctk q8_0 -ctv q8_0 -ub 2048`.
Raw CSVs/logs live under `~/.cache/fa-longkv/` (not copied into the repo):
- `prof-pp512_kernel_trace.csv`, `prof-pp512.log`:
  `rocprofv3 --kernel-trace --output-format csv ./build-rocm/bin/llama-bench -fa 1 -m <model> -d 0 -p 512 -n 0 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 1 --no-warmup`
- `prof-pp512-d16k_kernel_trace.csv`, `prof-pp512-d16k.log`: same with `-d 16384`.
- `prof-decode_kernel_trace.csv`, `prof-decode.log`:
  `... -d 0 -p 0 -n 16 -b 4096 -ub 2048 -ctk q8_0 -ctv q8_0 -r 1 --no-warmup`.

Profile inflation on the tiny d0 pass is known (profiled pp512 959 t/s vs real 5304 t/s; kernel sum
120.6 ms vs real ~96.5 ms), so use **counts and relative shares** for d0 and absolute times for
d16384/decode.

## FA kernel resources (r697 pre-WP1.1, staged prefill)

| kernel (template: DKQ,DV,ncols1,ncols2, KV type) | VGPR | Scratch B/thread | LDS B | role |
|---|---:|---:|---:|---|
| `flash_attn_ext_f16<512,512,4,8,...,(q8_0,q8_0)>` | 256 | **1312** | 0 | global layers prefill (5 layers) |
| `flash_attn_ext_f16<256,256,32,2,...,(q8_0,q8_0)>` | 256 | **448** | 0 | SWA layers prefill (25 layers) |
| `flash_attn_tile<256,256,1,2,...,(q8_0,q8_0)>` | 168 | 0 | 6144 | SWA decode |
| `flash_attn_tile<512,512,1,8,...,(q8_0,q8_0)>` | 136 | 0 | 18432 | global decode |
| `flash_attn_combine_results<256,true>` | 64 | 0 | 1024 | SWA decode combine |
| `flash_attn_combine_results<512,true>` | 64 | 0 | 2048 | global decode combine |
| `flash_attn_kq_derived_blocks` | 16 | 0 | 2048 | derived mask block bitmap |

The head-512 prefill row is at the 256-VGPR ceiling and spills 1312 B/thread; the head-256 row
also hits 256 VGPR with 448 B scratch.  This is the r697 baseline before WP1.1 (which changes the
head-512 prefill to native q8_0 reads; scratch/resource numbers are unchanged — same kernel).

## d0 pp512 kernel shares (`prof-pp512_kernel_trace.csv`, 120.6 ms kernel sum)

| kernel class | ms | share | notes |
|---|---:|---:|---|
| `mul_mat_q` Q4_0 MMQ (all variants) | 69.39 | 57.5 % | dense + routed prefill GEMMs |
| `flash_attn_ext_f16<256,...>` (SWA, 25 layers) | 4.99 | 4.1 % | n=25 (one per layer), 3072 grid |
| `flash_attn_ext_f16<512,...>` (global, 5 layers) | 3.71 | 3.1 % | n=5, grid 8192 |
| `flash_attn_stream_k_fixup_general<256,32,2>` | 1.11 | 0.9 % | SWA stream-k fixup |
| `mul_mat_scale_id` | 6.75 | 5.6 % | MoE routing weights |
| `quantize_mmq_q8_1` | 3.46 | 2.9 % | activation quantize |
| `rms_norm_f32` / `rms_rows` / `rms_norm_mul_rope` / `rms_norm3` | ~11.4 | ~9.5 % | norm chains |
| `unary_gated_op` (GELU) | 2.05 | 1.7 % | |
| `mmb_f32split_kernel` | 2.65 | 2.2 % | |
| `mm_ids_helper<8>` | 1.48 | 1.2 % | MoE ids |
| `moe_weighted_reduction` | 1.24 | 1.0 % | |
| `__amd_rocclr_copyBuffer` / copies | 1.95 | 1.6 % | |

## d16384 pp512 kernel shares (`prof-pp512-d16k_kernel_trace.csv`, 3612.0 ms kernel sum)

| kernel class | ms | share |
|---|---:|---:|
| `flash_attn_ext_f16<512,...>` (5 global layers, q8_0 staged) | **1270.02** | **35.2 %** |
| `mul_mat_q` Q4_0 MMQ (all variants) | 1242.5 | 34.4 % |
| `flash_attn_ext_f16<256,...>` (25 SWA layers) | 208.64 | 5.8 % |
| `mul_mat_scale_id` | 198.44 | 5.5 % |
| `quantize_mmq_q8_1` | 79.58 | 2.2 % |
| `moe_weighted_reduction_f32_vec4` | 69.58 | 1.9 % |
| `unary_gated_op` (GELU) | 62.25 | 1.7 % |
| `rms_norm_f32` + `rms_rows` + `rms_norm_mul_rope` + `rms_norm3` | ~249 | ~6.9 % |
| `mmb_f32split_kernel` | 25.04 | 0.7 % |
| other (nd helpers, fwht, copies, fill) | ~214 | ~5.9 % |

Head-512 attention alone is 35.2 % of kernel time at d16384 and grows with depth (O(n_kv) vs
O(n_q)); at d65536 the predecessor measured ~67 % of the pass.

## decode kernel shares (`prof-decode_kernel_trace.csv`, 102.85 ms / 16 tokens = 6.43 ms/token)

| kernel class | ms | share | ms/token |
|---|---:|---:|---:|
| `mul_mat_vec_q_moe_q4_0_lean<2,false>` (gate_up) | 17.42 | 16.9 % | 1.089 |
| dense Q4_0 `mul_mat_vec_q_ksplit` variants | 32.87 | 32.0 % | 2.054 |
| Q6_K lm_head (`ksplit<GGML_TYPE_Q6_K>`) | 15.49 | 15.1 % | 0.968 |
| `mul_mat_vec_q_moe_q4_0_lean<2,true>` (down) | 11.57 | 11.2 % | 0.723 |
| `rms_norm3`/`hub`/`mul_rope`/`f32` | 11.15 | 10.8 % | 0.697 |
| `flash_attn_tile<256...>` + `<512...>` + combines | 4.86 | 4.7 % | 0.304 |
| `topk_moe` (router) | 2.92 | 2.8 % | 0.183 |
| quantize/fwht/copy/GLU/other | 6.58 | 6.4 % | 0.411 |

(The aggregate dense Q4_0 bucket includes the `ksplit<Q4_0>` launch shapes; DESIGN §2.5 had split
out ~2.05 ms/token for dense Q4_0 projections and 0.97 ms lm_head.  The MoE up/down are at parity
with Vulkan node times; the remaining decode gap is spread across dense short-K shapes,
norm/fusion/dispatch and attention combine overhead — WP4/WP5.)
