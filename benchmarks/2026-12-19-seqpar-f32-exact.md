# Sequence parallelism with the exact F32 gather wire — A5 resolution (r569)

**What this records.**  The r569 resolution of correctness-audit item A5 (`LLAMA_SEQPAR`, block `0012`): the
shipped gather wire for the per-layer `hc_mixed` all-gathers is the **exact F32 wire**, bit-identical to
`LLAMA_SEQPAR=0`, and the old lossy BF16 wire is the opt-in A/B arm (`LLAMA_SEQPAR_GATHER_BF16=1`, rounded
exactly as its `GGML_SEQPAR_GATHER_ROUND=1` control).  Full resolution record:
`archive/work/correctness-audit-2026-12-15/RESOLUTION-A5.md`.

**Box / pins.**  2 x R9700 gfx1201 (3-device arms add GPU 2), ROCm 10.2.0,
`MOE_EXPERT_HEATMAP=load`, `ROCBLAS_USE_HIPBLASLT=0`; model
`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf`,
`-sm tensor -ncmoe 47 -ot per_layer_token_embd.*=CPU`; Qwen4-35B-A3B models without the extra args.  Gates:
`scripts/gate-seqpar.sh`, `scripts/gate-prefill-logits.sh` (OFF bases recorded from the pre-change r568
`LLAMA_SEQPAR=0` arm).

## 1. Exactness

Default (F32 wire) vs the recorded `LLAMA_SEQPAR=0` base: **0.000000 / 99.990-100.000 %** at every matrix point:
Flash-Next GSQ-IQ3_XXS gate point (ub512 ctx512 ch40) -0.000000 / 100.000 %; ub1024, ub2048, ub4096 (ctx512
ch10) -0.000000 / 100.000 % each; ub2048 ctx2048 ch10 0.000000 / 99.990 % (base top-tie); 3 devices -sm tensor
-0.000000 / 100.000 %; `LLAMA_SEQPAR_RS=0` -0.000000 / 100.000 %; `-sm relaxed-tensor` -0.000000 / 100.000 %;
`GGML_CUDA_ALLREDUCE=ce` -0.000000 / 100.000 %; GSQ-RCO-IQ3_S, IQ4_NL PROJFIX, STEW675-IQ4_NL all 100.000 %
(STEW base top-tie 99.961 %); Qwen4-35B-A3B UD-Q4_K_XL ub512/1024/2048 and UD-IQ4_XS 0.000000 / 100.000 %;
Qwen4-35B-A3B Q8_0 3 devices -0.000001 / 100.000 %.  Greedy text (prose, n=64, ub1024, seed 42): Flash-Next
OFF = F32 default `91ef8940d66e`, BF16 opt-in `80e0fa129344`; Qwen4 UD-Q4_K_XL OFF = F32 default `f6dca7b22ebd`.

**Qwen4 divergence found and fixed.**  Before the full-token dispatch hint, Qwen4 UD-Q4_K_XL/UD-IQ4_XS/Q8_0 read
0.020393 / 94.608 %, 0.023367 / 94.902 % and 0.021819 / 93.971 % at ub512.  Isolated to the F32 shared-expert
gate (`ffn_gate_inp_shexp`, F32 weight): the MMB tiny-M path is admitted on `T >= mmb_min_t` (512), so the
seqpar local slice (T/n) fell below the floor to a different kernel than OFF at full T.  `GGML_CUDA_MMB_MIN_T=256`
restored 0.000000 / 100.000 % on 2 devices; `GGML_CUDA_MMB_TINY_M=0` on the OFF arm reproduced 0.020393 vs the
default tiny-M path, and `GGML_CUDA_MMB_Q80_I8=0` read -0.000000 (the exact Q8_0 path is bit-identical to stock).
Fix: `ggml_mul_mat_set_full_tokens` (block `0000`) sets the full token count in `op_params[2]`, and
`ggml_cuda_mmb_supported_mm` (block `0006`) reads it for its token-count floors while shape/grid use the local
slice; `build_layer_ffn` marks the shared gate (block `0012`).

## 2. Per-site BF16 wire exploration (declined)

Gate point, BF16 wire on one gather site at a time vs OFF: attention-site only **0.012924** KLD, FFN-site only
**0.012326**, both **0.012732 / 96.461 %** (round-only control identical).  Both sites diverge because every
gathered `hc_mixed` also feeds quantized-weight GEMMs whose src1 quantization is not bf16-equivalent; no shipped
qwen4exp quant model has an all-BF16 consumer set, so the exact F32 wire stays the only default.

## 3. Throughput (interleaved, never parallel; `llama-bench -n 0 -b 4096 -ub 4096 -r 2`)

| arm | p8192 2dev auto | p31500 2dev auto | p31500 2dev ce | p8192 3dev auto | p31500 3dev auto |
|---|---:|---:|---:|---:|---:|
| OFF (`LLAMA_SEQPAR=0`) | 2585.63 / 2592.45 | 2416.09 / 2426.84 | 2431.33 / 2424.47 | 2670.44 / 2643.60 | 2585.60 / 2585.87 |
| **F32 (default)** | **2812.36 / 2822.11** | **2635.32 / 2644.92** | **2634.17 / 2641.12** | **2778.37 / 2762.23** | **2727.73 / 2721.50** |
| BF16 opt-in | 2958.35 / 2961.57 | 2757.49 / 2750.41 | 2758.68 / 2752.79 | 2989.77 / 2989.58 | 2936.91 / 2929.74 |

F32 default: +8.8-9.0 % over OFF on 2 devices (auto/ce), +4.3-5.4 % on 3; 4.1-4.8 % (2 dev) / 7.1-7.3 % (3 dev)
below the lossy BF16 arm.  `llama-batched-bench` (`-c 8192 -b 2048 -ub 2048 -npp 512 -ntg 64 -npl 1,4,8`, 2 dev):
prefill t/s OFF 589.0 / 2439.4 / 2478.4, F32 621.0 / 2708.9 / 2761.2, BF16 627.9 / 2835.5 / 2893.0; decode t/s
flat (F32 53.85 / 173.64 / 260.62 vs OFF 54.37 / 174.38 / 260.41).

## 4. Why the ~4 % gap remains (link cost; open campaign)

96 `all_gather` nodes/ubatch x `[2560, T]` F32 with a T/n slice per rank = ~2.0 GiB/rank/ubatch at ub4096
(1.0 GiB for BF16).  At p8192 the F32->BF16 time delta (~130 ms) over ~2.0 GiB/rank implies ~16 GB/s; raw
`hipMemcpyPeerAsync` microbenchmark on this box reads 14.03 GB/s one-way and 27.34 GB/s aggregate bidirectional,
so the gather runs at the SDMA peer-copy ceiling.  F32 gather is ~8 % of prefill (BF16 ~4 %).  `GGML_CUDA_AR_CE_PEER=1`
was sampled at +1.9 % (non-interleaved) but is not taken (r165 records the decode host-path cost; the campaign's
exact route is compute/DMA overlap, `archive/work/seqpar-gather-overlap/`).

## 5. Gates

`gate-seqpar.sh` PASS (re-cut: default exact F32 arm vs OFF base -0.000000 / 100.000 %; opt-in BF16 0.012732 /
96.461 % == round-only control; ON text == OFF text; census non-vacuous; inertness/floor/relaxed arms PASS;
GPU faults clean).  `gate-prefill-logits.sh` canonical 0.000017 / 99.922 % PASS; all matrix points above.  Whole-set
`all` build rc 0; `validate-set.sh` PASS (tree `416d7fddd6d26a52b2faab1138f8a5f9c68ac614`, derived tip `617e05cec`);
rung 0 unexplained; closure 0; syntax 66 == ratchet; shlib 16/16; gen-docs OK; GPU journal clean.
