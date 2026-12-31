# R4a — routed `IQ1_M` reach on gfx11 — CLOSED 2026-12-30 (not ported)

Release tree `1174918da9fd52e1664c9b64548d4e37985e3d44` (`v20-96585a55b-r707`), build `41c967993`.
Pins: `HIP_VISIBLE_DEVICES=0`, `ROCBLAS_USE_HIPBLASLT=0`, `MOE_EXPERT_HEATMAP=load`.

## Reach (measured, not assumed)

GGUF header scan of every local pack (all shards, tensor table only) for `IQ1_M` tensors:

* **Qwen4-35B-A3B GSQ-RCO-IQ3_S** (`fingon` scratch shard, same file on `halo`): 2 `IQ1_M` tensors —
  `blk.1.ffn_gate_exps.weight` and `blk.1.ffn_up_exps.weight` (`(2048, 512, 256)`); the pack's
  `blk.40` three routed tensors are `Q4_K` but `blk.40` is **not part of the executed model**
  (`load_tensors: model has unused tensor blk.40.* -- ignoring`, 30 tensors; `nextn_predict_layers 1`),
  which is the "Q4_K header type, census 0" note from the parent campaign.
* **Qwen4-35B-A3B GSQ-RCO-IQ3_XXS** and the **Swift-…-GSQ-RCO-IQ3_XXS** variant (`fingon`): same 2
  `blk.1` `IQ1_M` tensors.
* **0 `IQ1_M` tensors** in every other pack on soar/fingon/halo: Qwen4 (BF16, GSQ-RCO-Q4_K_S, IQ4_XS,
  MXFP4, Q4_K_M, Q4_K_XL, Q8_0, Q8_K_XL), NemoChonk-Nano MXFP4/GSQ, Flash-Next GSQ-IQ3_XXS /
  GSQ-RCO-IQ3_S / UD-Q4_K_XL / STEW675-IQ4_NL, Glimmer UD-Q4_K_XL / INT4-Q4_K / Q8_0.

Of the **40 executed MoE layers** (`0..39`; 120 routed tensors = 40 gate/up pairs + 40 downs), `IQ1_M` is
**one gate/up pair in layer 1 (2 of 120 tensors = 1.67 %, 1 of 40 GLU pairs)**; the other 39 gate/up pairs
and all 40 downs are IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS.

## Runtime census (both boxes, same result)

`llama-cli -f` a ~760-token prompt (`-c 1024 -b 1024 -ub 1024`, `-lv 4`,
`GGML_CUDA_MMB_LOG=1 -ngl 99 -fa on`, Qwen4 GSQ-RCO-IQ3_S scratch shard):

```
MMB_ROUTED_EXACT_CENSUS dev=0 exact_per32=1 launches=154
  iq3s=(gemm_big=36,gemm_small=36,glu_big=26,glu_small=26)
  iq3xxs=(gemm_big=2,gemm_small=2,glu_big=7,glu_small=7)
  iq2s=(gemm_big=1,gemm_small=1,glu_big=2,glu_small=2)
  iq2xs=(gemm_big=0,gemm_small=0,glu_big=1,glu_small=1)
  iq2xxs=(gemm_big=0,gemm_small=0,glu_big=2,glu_small=2)
  q20/q4k/q5k/q6k/(iq4nl/iq4xs/mxfp4)=0
```
(identical on `fingon` gfx1100 and `halo` gfx1151; the parent r692 census on the same pack shows the same
per-pass counts: 39 downs + 38 GLU pairs — the harness has no `iq1_m` counter and the two `IQ1_M` tensors
are the pair the count omits, together with one layer the routed census does not count on this pack).
`MMB_CFG` on both: `routed=1 routed_thresh=64 min_t=512`; the routed MMB path's `mmb_min_t()` is 512, so
a < 512-token prefill never reaches it (the earlier 278-token probe read no census line for that reason,
not because the type was absent).  `glu_pairs=39` in `MMB_Q80_CENSUS` is the dense shared-expert GLU
count, unrelated.

`test-backend-ops test -o MUL_MAT_ID -p type_a=iq1_m` on soar (gfx1201), fingon (gfx1100) and halo
(gfx1151): **8/8 tests passed** on every box — the stock MMQ/MMVQ routed path serves `IQ1_M`; there is no
`IQ1_M` arm in `mmb_routed_exact_*` and none in the RDNA4 `mkqi_*` set either (`grep IQ1_M
ggml/src/ggml-cuda/`: only `convert.cu`, `getrows.cu`, `mmvq*.cu`, `quantize-types.cuh`, `moe-expert-cache.cu`
and the `ggml-cuda.cu` type cases — no WMMA/exact routed kernel).

## Decision: not ported (closed with the census + price)

* **Value ceiling:** the whole gfx11 exact routed path (all covered types ≈ 115 of the 120 executed routed
  tensors) measured **+3.3..+4.8 % pp512 / +2.7..+4.3 % pp4096** on Qwen4 GSQ gfx1100 (r692 record).  An
  `IQ1_M` kernel would cover 1/40 of the GLU pairs (≈ 2/120 of routed tensors) → **≤ ~0.1 % end-to-end**
  even if it were as fast as the existing exact GLU kernel.
* **Cost/risk:** an exact `IQ1_M` INT8-WMMA kernel needs its own integer `iq1_m` dot/grid path matching
  stock MMQ's arithmetic bit-for-bit, with **no RDNA4 counterpart** to share it with (an arch-divergent
  kernel family for one layer of one quant family), plus op-matrix/KLD/text/batched-bench gates on both
  boxes.  The oracle is only reachable with the Qwen4 GSQ-RCO-IQ3_S/XXS packs (`IQ1_M` absent everywhere
  else).
* **No code change**; the type stays on the stock MMQ/MMVQ routed path on both arches.  No env, block,
  option or `TODO` taken.
