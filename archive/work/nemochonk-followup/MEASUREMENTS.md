# NemoChonk STEP 6 leftovers + STEP 7 — measurements (2026-12-28)

Campaign `wip/nemochonk-followup/` (opened 2026-12-27).  The archived predecessor's evidence is
`archive/work/nemochonk-prefill/MEASUREMENTS.md` §§1-§33.  This file records the **current-tree**
re-baseline after the delivery moved from r670 to r684, the STEP 7 measurements and the STEP 6
decomposition/closure on that tree.

**Delivery / build for every arm below:** `v20-96585a55b-r684`, base `96585a55b`, tree
`f4c5770791f208be505f9009efb1f0f67ad87397`, derived tip `dc4e2bfc4` (`~/llama.cpp` branch
`rdna-boosts`, `build-rocm`, ROCm 10.2, gfx1201 `radix`, one Radeon AI PRO R9700).  Raw logs and
traces: `~/.cache/rdna-boosts/nemochonk-followup/{logs,profiles}/`.  One GPU job at a time,
`HIP_VISIBLE_DEVICES=0`, `timeout` on every run; GPU journal clean (`check-gpu-faults.sh --since
"1 hour ago"`).

**What changed in the delivery since the campaign opened.**  `v20-9c6a37dab-r670` -> r684 includes
PR #671 (block `0012` unified-KV scattered compaction), PR #678/#679/#680/#681 and PR #682 (r684,
blocks `0000`/`0001`/`0004`/`0007`/`0012`/`0016`: long-row top-k filter, derived-mask indexer + token
slices, bitmap sparse lists, Q8_0 prefill WMMA indexer, 8-head sparse-tile threshold).  PR #682
removed the prefill mask/score materialisation and the long-row radix cost that dominated the old
campaign's 32K/131K profiles, so all old profile numbers were re-measured here.

## 1. Anchors verified on r684

Same commands as `HANDOVER.md` / `scripts/gate-nemochonk-decode.sh`; logs `logs/anchor-*`.

| arm | command shape | expected | r684 |
|---|---|---|---|
| Q8_K_XL 8K pinned | `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, `-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b/-ub 8192 -c 12288 -f prompt-8192.txt -n 20 --seed 42 --temp 0` | `117 chars sha=77e8cc853f26` | `117 chars sha=77e8cc853f26` |
| Q4_K_XL 8K pinned | `-lme mirror --load-mode dio`, same prompt/decoding | `110 chars sha=c9756d944848` | `110 chars sha=c9756d944848` |
| Q4_K_XL short pinned | `"Write three short sentences about the ocean." -n 128` | `593 chars sha=6ef84c3c8334` | `593 chars sha=6ef84c3c8334` |
| Q8_K_XL 8K production default | no `ROCBLAS_USE_HIPBLASLT` pin, `-lme auto` | `110 chars sha=c9756d944848` | `110 chars sha=c9756d944848` |

The Q4_K_XL short prompt and 8K anchors are unchanged from r667; the pinned-vs-production 8K text
difference (`77e8cc853f26` vs `c9756d944848`) is the pre-existing dense BF16 rounding family switch.

## 2. Shipping-default kernel profiles at 32K and 131K on r684

`rocprofv3 --kernel-trace --output-format csv`, Q8_K_XL (`-lme auto`, production default — hipBLASLt
allowed), `-ngl 99 -ncmoe 40 -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c <ctx+1024> -f
prompt-{32768,131072}.txt -n 0 --no-display-prompt --single-turn`.  Traces
`profiles/32k-prod-r684/` (kernel total **6637.9 ms**, footer `Prompt: 4373.3 t/s`) and
`profiles/131k-prod-r684/` (kernel total **28108.2 ms**, footer `Prompt: 4339.3 t/s`).

The old r655-era 32K profile was 7164.4 ms (`32k-prod-step22-convfront-s8191-r655`); r684 is ~7.4 %
lower in this pass (the PR #682 changes also make 131K ~depth-flat on this single-GPU production
shape: footer 4339 vs 4373 t/s).

| bucket | 32K ms | 32K % | 131K ms | 131K % |
|---|---:|---:|---:|---:|
| dense hipBLASLt GEMMs (`Cijk_*`) | 1661.1 | 25.0 | 6645.6 | 23.6 |
| routed MXFP4 grouped GEMM (`mmb_routed_exact*`) | 1539.5 | 23.2 | 6184.7 | 22.0 |
| GDN (conv/front/scan/kkt/tail) | 850.9 | 12.8 | 3314.7 | 11.8 |
| attention FA/mask (`flash_attn_ext_f16*`) | 548.6 | 8.3 | 3191.4 | 11.4 |
| HC prefill read/norm (`nmx_hc_read_norm_prefill_f32*`) | 541.7 | 8.2 | 2181.6 | 7.8 |
| routed act + Q8_1 producer (`mmb_ffn_act_q8_1_kernel`) | 388.9 | 5.9 | 1597.9 | 5.7 |
| indexer/top-k select (`top_k_filter_*`, top_k) | 156.7 | 2.4 | 1309.9 | 4.7 |
| indexer score (`qsa_indexer_gfx12_batch`) | 109.4 | 1.6 | 1017.7 | 3.6 |
| `fillBufferUnAligned` | 112.2 | 1.7 | 87.1 | 0.3 |
| `mmb_f32split` dense | 110.0 | 1.7 | 442.7 | 1.6 |
| MoE other (tail mmvq, reduction, quant) | 90.5 | 1.4 | 274.0 | 1.0 |
| dense/shared `ffn_act_f32_kernel` | 86.6 | 1.3 | 345.9 | 1.2 |
| `concat_cont` | 84.2 | 1.3 | 427.1 | 1.5 |
| `mmvf` | 79.2 | 1.2 | 83.3 | 0.3 |
| `k_bin_bcast` (residual adds) | 67.8 | 1.0 | 269.8 | 1.0 |
| host-expert staging kernels | 43.4 | 0.7 | 80.3 | 0.3 |
| `convert_unary`, `mmb` other, `rms_norm`, `norm_f32`, `router topk_moe`, `hc_write`, other | ~390 | ~5.9 | ~860 | ~3.1 |

Largest single kernels at 131K: `mmb_routed_exact_gemm_kernel<128,128,...>` 4583.8 ms (896 launches,
16.3 %), `flash_attn_ext_f16<256,256,8,8,...q8_0,q8_0>` 3111.4 ms (136 launches, 11.1 %),
`Cijk_*` variants 2513.2 / 1548.6 / 888.8 / 864.3 / 348.0 / 319.8 ms (dense, 23.6 % total),
`nmx_hc_read_norm_prefill_f32<true>` 1816.3 ms (7.8 %), `mmb_ffn_act_q8_1_kernel<false>` 1597.9 ms
(5.7 %), `gdn_bf16_scan_cuda<32>` 1040.0 ms (3.7 %), `qsa_indexer_gfx12_batch` 1017.4 ms (3.6 %),
`nc_gdn_conv_front_qk_kernel` 967.7 ms (3.4 %), `gdn_bf16_kkt_cuda<1,true>` 703.1 ms,
`top_k_filter_gather` 576.3 ms + `top_k_filter_sample` 533.6 ms (indexer top-k 4.7 % total).

## 3. Long-context prefill vs the STEP 0 baseline (Q8_K_XL, production shape)

Same template as `archive/work/nemochonk-prefill/MEASUREMENTS.md` §2:
`llama-bench -m Q8_K_XL -p P -n 0 -ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0
-b 8192 -ub 8192 -r <R> -o md`, one fresh process per point.  Production default = no pin; comparison
pin = `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`.  Logs `logs/lc-{prod,pin}-pp*-r684.log`.
STEP 0 numbers are the archived `results/baseline-default-pp*.log` / `baseline-pin-pp*.log`.

**Production default (hipBLASLt allowed):**

| prompt | STEP 0 tok/s | r684 tok/s | delta | r684 repeat / note |
|---|---:|---:|---:|---|
| pp32768 | 2936.17 | **4795.94** | **+63.3 %** | `-r 1` (STEP 0 `-r 1`) |
| pp131072 | 1867.92 ± 3.85 | **4353.41 ± 0.99** | **+133.1 %** | `-r 2` (STEP 0 `-r 2`) |
| pp299008 | 1069.56 ± 2.38 | **3824.59 ± 54.60** | **+257.6 %** | `-r 2`; no 4194.8 MiB arena-floor warning on r684 |

**Comparison pin (exact-order FP32-FMA dense BF16):**

| prompt | STEP 0 tok/s | r684 tok/s | delta | repeat |
|---|---:|---:|---:|---|
| pp32768 | 1438.69 | **1755.98** | **+22.1 %** | `-r 1` |
| pp131072 | 1130.19 | **1695.99** | **+50.1 %** | `-r 1` (STEP 0 was `-r 1` for this point: 1130.19) |
| pp299008 | 777.25 | **1620.79** | **+108.5 %** | `-r 1` |

**Production default at the server's `-ub 2048` shape** (`-b 8192 -ub 2048 -r 1`, logs
`logs/lc-prod-ub2048-pp*-r684.log`; STEP 0 from `results/baseline-default-pp*-ub2048.log`):

| prompt | STEP 0 tok/s | r684 tok/s | delta |
|---|---:|---:|---:|
| pp32768 | 1950.17 | **2159.74** | **+10.7 %** |
| pp131072 | 1410.16 | **2668.83** | **+89.3 %** |
| pp299008 | 984.54 | **2005.47** | **+103.7 %** |

So the STEP 7 exit-criterion statement ("long-context prefill materially faster than the STEP 0
baseline") holds on the ub8192 production arm, the ub2048 server shape and the comparison pin, with
the gain growing with depth (the r684 derived-mask + top-k filter removed the old depth-dependent
mask/score/indexer cost).

## 4. r667 deep-context MTP follow-up on r684

Q4_K_XL two-shard main + Q8_0 MTP draft, production mirror shape, `MOE_EXPERT_HEATMAP=load` (no
hipBLASLt pin), `-ngl 99 -ncmoe 40 -lme mirror --load-mode dio -fa on -ctk q8_0 -ctv q8_0 -b 8192
-ub 8192 -c 262144 --seed 42 --temp 0 --single-turn --no-display-prompt -n 512`, one fresh process
per arm.  MTP arms: `-md mtp-...-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3
--spec-draft-p-min 0.05` (fixed) or `--spec-type draft-mtp-adaptive --spec-draft-n-min-adaptive 1`
(adaptive).  Plain arms omit `-md` and `--spec-type` (the `-md` auto-enable gotcha).  Logs
`logs/mtp-r684-*.log`; every arm at a given prompt produced one greedy text hash.

| depth | arm | Prompt t/s | Generation t/s | vs plain | text |
|---|---|---:|---:|---:|---|
| short (`-p`, c 262144) | plain | 102.5 | 63.2 | — | `593 chars sha=6ef84c3c8334` |
| | fixed MTP-3 | 66.5 | **75.2** | **+19.0 %** | same |
| | adaptive | 67.4 | 71.8 | +13.6 % | same |
| 131K (`prompt-131072.txt`) | plain | 4032.2 | 60.6 | — | `2300 chars sha=e5fc36247ad8` |
| | fixed MTP-3 | 3631.9 | **74.0** | **+22.1 %** | same |
| | adaptive | 3509.2 | **74.7** | **+23.3 %** | same |
| 261K (`prompt-261000.txt`) | plain | 3776.5 | 58.9 | — | `2300 chars sha=a7203bbb804a` |
| | fixed MTP-3 | 3386.8 | 66.8 | **+13.4 %** | same |
| | adaptive | 3385.3 | **68.6** | **+16.5 %** | same |

The pre-r667 depth regression (fixed MTP-3 lost 8.4 % vs plain at 262K and needed adaptive) is
**gone on r684**: fixed MTP-3 now beats plain at both 131K and 261K and adaptive is only +1.0 % /
+2.7 % ahead of it at depth, while losing 4.5 % at the short prompt.  Both pay ~10-13 % prompt
prefill for the draft ingest.  **Decision:** keep the server `runme` recommendation **fixed
`draft-mtp --spec-draft-n-max 3`** — it is the robust default across short and deep workloads;
`draft-mtp-adaptive --spec-draft-n-min-adaptive 1` is a defensible deep-context-only option, not a
default replacement on this tree (the old §31 recommendation is superseded by r667/r680/r684).

## 5. Residency at 262144 on r684 (Q8_K_XL, `-ub 8192/12288/16384`)

Q8_K_XL, `-ngl 99 -ncmoe 40 -lme mirror --fit off -fa on -ctk q8_0 -ctv q8_0 -b/-ub U -c 262144 -p
"hi" -n 1 -lv 4`.  Logs `logs/resid-262k-ub*.log`; the production `runme` shape
(`--kv-window 65536 -b 4096 -ub 2048`, `GGML_CUDA_SLAB_HEADROOM_MIB=512`) is `logs/resid-262k-runme.log`.

| arm | KV buffers (MiB) | compute buffer | ROCm_Host compute | slab work / arena | settled arena (residency) | transport buffers | print_timing arena |
|---|---:|---:|---:|---|---|---|---:|
| no kv-window, ub 8192 | 1088.01 + 272.00 | 4420.63 MiB | 490.94 MiB | 4.38 / 16.44 GiB | 16689.8 MiB (36.5 %) | 3->2 (1632 MiB) | 17110.5 MiB |
| no kv-window, ub 12288 | 1088.01 + 272.00 | 5494.36 MiB | 735.90 MiB | 5.38 / 15.44 GiB | 15618.8 MiB (34.2 %) | 3->2 (1632 MiB) | 17572.7 MiB |
| no kv-window, ub 16384 | 1088.01 + 272.00 | 7324.90 MiB | 980.86 MiB | 7.19 / 13.62 GiB | 13833.8 MiB (30.3 %) | 3->2 (1632 MiB) | 17748.0 MiB |
| runme: kv-window 65536, ub 2048 | 1088.06 + 272.03 | 1815.62 MiB | 123.50 MiB | 1.81 / 20.31 GiB | 20616.8 MiB (45.1 %) | 3->2 (1632 MiB) | 20237.4 MiB |

Observations on the current tree:

- The **compute buffer is depth-flat** at `-ub 8192` (4420.63 MiB at 262144 matches the archived 299K
  pinned `4420.72 MiB`): the r684 derived mask / sliced indexer removed the old context-proportional
  mask + score materialisation.  It scales with the ubatch (4.4 -> 5.5 -> 7.3 GiB from ub 8192 to
  16384), and the slab hands the freed work region back to the arena after the prefill->decode drop
  (print_timing arena > settled arena).
- Host placement is the full 45696.0 MiB pinned per-expert mirror (`56/56` pool sources registered;
  `-lme mirror`; on this 93 GiB box `-lme auto` also resolves the whole set as a mirror, r666).
- KV VRAM is 1360 MiB (main 1088 + indexer 272) at 262144 cells regardless of the ubatch;
  `--kv-window 65536` keeps the same VRAM buffer and sizes the pinned host spill (up to 816 MiB KV +
  204 MiB indexer at full context, per the `kv_window_setup` lines) while giving the arena 45.1 %
  residency at the production `-ub 2048`.
- `MOE_EXPERT_CACHE_STEADY_REARM` / bimodal slab: the arena still grows into the work band after
  the drop; no stale prefill-sized work band is left behind on these arms.  The `MOE_EXPERT_CACHE_MIB`
  explicit-size and `--fit` on/off interaction sweep was not repeated this session (the `--fit off`
  production shape ran; the `--fit` refusal path is covered by `gate-moe-cache-cli.sh`).

## 6. STEP 6 decomposition and closures on r684

The exit criterion ("`everything else` share at 32K/131K is decomposed on the current tree, and any
remaining large item has either a measured fix or is explicitly closed with a reason") is met by the
profile table in §2 plus the item decisions below.  No new delivery block or TODO item was created.

| item (PLAN 6A-6E) | measured on r684 (32K / 131K) | decision |
|---|---|---|
| 6A indexer side kernels (`cap_cols`, radix over `-INF`, decode select) | indexer/top-k 2.4 % / 4.7 % + indexer score 1.6 % / 3.6 %; `top_k_filter_sample+gather` is 1110 ms at 131K (PR #682 patch 0001) | **PR #682 addressed the prefill side** (top-k filter over long rows, derived mask, Q8_0 WMMA indexer): indexer dropped from ~11 % (r655 profile) to ~4-8 %.  Remaining decode-width headroom (§32.5: combined candidate struct, multi-block decode select) is an opt-in WIP lead carried below, not a measured win; no further prefill fix proposed. |
| 6B `ffn_act_f32` BF16-only path | dense/shared `ffn_act_f32_kernel` 1.3 % / 1.2 % (86.6 / 345.9 ms); WIP fix measured — see §6.1 | **implemented WIP** on local branch `wip/nemochonk-followup-r684`, patch `patches/0001-ffn-act-f32-elide-on-bf16-producer.patch`; exact; not in delivery pending maintainer decision. |
| 6C MoE output add `k_bin_bcast` (67 ms) | `k_bin_bcast` 67.8 / 269.8 ms (1.0 %); the 360 launches at 32K are the block residual adds (attn + FFN per layer per chunk), not a single MoE-add shape | **closed without a delivery change**: folding it into the latent-up epilogue would touch the general residual-add/GEMM epilogue for ~1 % and is not a local NemoChonk fusion; no measured win to gate. |
| 6D routed MXFP4 / down dense geometry and tails | routed MXFP4 grouped GEMM 23.2 % / 22.0 % (1539.5 / 6184.7 ms) + routed act+Q8_1 5.9 % / 5.7 % (388.9 / 1597.9 ms); tail variants BN 32/64/96 are ~0.9 ms/launch total ~400 ms at 32K | **closed**: already the exact RDNA4 grouped path with tail-aware tiling (r656 STEP 4/4b); the activation+Q8_1 kernel is bandwidth-bound (read up output + write Q8_1) and the archived campaign refuted `up-epilogue fusion in split A`; no new measured fix. |
| 6D attention FA | 8.3 % / 11.4 %; `flash_attn_ext_f16<256,256,8,8,...>` 531 ms / 3111 ms | **closed**: sparse top-k direct path + r684 8-head sparse tile threshold are in; no further local fix measured. |
| 6D HC norm | `nmx_hc_read_norm_prefill_f32` 8.2 % / 7.8 % (541.7 / 2181.6 ms) | **closed**: already the promoted prefill HC read/write + RMS_NORM + BF16-src1 fusion (r656 bit 3); traffic is the hyper-connection read/write plus F32/BF16 outputs (bandwidth-bound); no further local fusion identified. |
| 6D/6E dense hipBLASLt and exact fast dense BF16 | dense hipBLASLt 25.0 % / 23.6 % (1661 / 6646 ms); pinned exact-order FP32-FMA path is the comparison arm, not the production default | **closed**: production default already uses hipBLASLt tensor cores (25 % of kernel time for all dense/shared/latent/GDP projections).  The exact-order FP32-FMA path is the oracle pin; the legacy WMMA BF16 path remains the lossy diagnostic (`GGML_CUDA_MMB_BF16_LEGACY=1`, not default).  The stacked GDP six-projection GEMM was refuted in §13.2. |
| 6E shared expert / routed overlap | both run sequentially in one stream; shared dense is inside the hipBLASLt 25 %, routed is inside the 23 % | **closed without a change**: both kernels are compute-bound on the same GPU at prefill widths, so stream overlap does not remove FLOPs; no measured serialization/copy bottleneck to hide (host staging is 0.7 % / 0.3 %). |
| 6E dense / wide-residual / HC fusions | remaining HC/norm/RMS/convert concats are 0.2-1.3 % each; no un-fused large op in the profile | **closed**: the large fusions are already promoted (r656 bits 0-12); the leftovers are small and already measured above. |
| 6E router `topk_moe` at prefill widths | `router topk_moe` 9.4 / 35.3 ms (0.1 %) with 224 / 560 launches | **closed: already fires at prefill widths** (one launch per MoE layer per chunk shape); negligible share. |
| 6E wide residual / latent projections (`ffn_latent_down`, `ffn_latent_up`, `shared_w1/w2`) | served inside the dense hipBLASLt bucket (25 % / 23.6 %); the profile carries no separate kernel | **closed**: they are already on the production tensor-core GEMM path; no distinct local kernel to fuse. |
| carried open: +580.8 MiB 299K compute-buffer growth | §5 shows compute buffer depth-flat (4420.63 MiB at 262144 ub8192; no 16.7 GiB growth) | **moot on r684**: the derived mask/sliced indexer removed the context-proportional buffer growth; the old `299K -> 16772.94 MiB` was the pre-derived-mask layout. |
| carried open: unreachable STEP 4 compact/fixed-tiling dead code in `mmb.cu`/`mmb.cuh` | documented unreachable; no profile presence | **closed as recorded unreachable** (documentation only; no delivery change this session). |

### 6.1 WIP 6B: `ffn_act_f32` F32-store elision when the BF16 producer serves the only reader

Branch `~/llama.cpp` `wip/nemochonk-followup-r684` (commit `e0f521f1f`, on top of r684 `dc4e2bfc4`),
backup patch `patches/0001-ffn-act-f32-elide-on-bf16-producer.patch` (5 files: `unary.cu`,
`unary.cuh`, `mm.cu`, `mm.cuh`, `ggml-cuda-try-fuse.cu`; delivery `patches/` untouched).

- `ggml_cuda_ffn_act_f32()` / `ffn_act_f32_kernel` take `bool write_dst`; `ggml_cuda_ffn_act_f32_try_fuse()`
  skips the F32 store only when the BF16 copy is written and the SQ output has no other consumer
  (`!need_dst`, not a graph output).
- A new `ggml_cuda_mul_mat_uses_bf16_src1_cache()` mirrors `ggml_cuda_mul_mat()` / the cuBLAS BF16 arm:
  BF16 src0, F32 src1/dst, BF16 compute not overridden, `>= 64` rows, contiguous src1, and the route
  really reaches `ggml_cuda_mul_mat_cublas` (declines MMB/MMVF/MMF/tiny-K/small-K).  This matters:
  the pre-existing producer block wrote `dst16` for any BF16 MUL_MAT, including the pinned MMB route
  and small-row MMVF route, which never read `bf16_src1_cache` (harmless before, fatal if the F32
  store were elided there — found while validating the first cut).
- Kill switch: the existing `GGML_CUDA_FFN_ACT_BF16_PRODUCER=0` (`step6 & 2048`), which restores the
  old write-F32-plus-BF16 path.  Census: `NEMOCHONK_STEP6 ffn_act_bf16_elide_f32 k=<n>` under
  `LLAMA_NEMOCHONK_STEP6_CENSUS=1` (default production arm fires at 8K; the pinned MMB arm does not).

**Oracles (all green on the WIP build, `build-rocm` rebuilt at the branch and then restored to
`rdna-boosts`):**

- Q8_K_XL 8K pinned `117 chars sha=77e8cc853f26`; Q4_K_XL 8K pinned `110 chars sha=c9756d944848`;
  Q4_K_XL short `593 chars sha=6ef84c3c8334`.
- Q8_K_XL 8K production default `110 chars sha=c9756d944848`, and with
  `GGML_CUDA_FFN_ACT_BF16_PRODUCER=0` the same `110 chars sha=c9756d944848` (elision is exact).
- Op-level 32K production profile (`profiles/32k-prod-r684-f32elide/`): the `ffn_act_f32_kernel`
  launch time falls **86.6 -> 66.9 ms (-19.7 ms, -23 %)** over the same 256 launches; the run's total
  kernel time read 6441 vs 6638 ms but unrelated kernels also moved 3 % the other way, so the
  end-to-end profile delta is within run variance — the isolated op-level number is the claim
  (~0.3 % of 32K kernel time as PLAN 6E estimated ~29 ms).  Pinned/oracle text is unaffected.

**Owes before any delivery fold (maintainer approval first):** `gate-prefill-logits.sh` A/B vs
`GGML_CUDA_FFN_ACT_BF16_PRODUCER=0` (expect 0.000000), `gate-host-pool.sh`, `gate-nemochonk-decode.sh`,
cross-arch builds/coherence (`fingon` gfx1100, `halo` gfx1151), `validate-set.sh` on the owning
blocks (`0006`/`0007`/`0016`), `INVARIANTS.md`/`WORKLOG.md`/numeric row if promoted.

## 7. FP4 / decode leads status

- `FP4-L1` (MXFP4 in `MOE_CPU_MISS_POOL`) remains **refuted** for this shape; not retried.
- Decode/verify kernel profile measured on r684 (Q4_K_XL mirror, production default, short prompt
  `"Write three short sentences about the ocean."`, `-c 8192 -b/-ub 8192 --load-mode dio -n 128`,
  `rocprofv3 --kernel-trace`; traces `profiles/decode-plain-r684/` total 1531.1 ms and
  `profiles/decode-mtp3-r684/` total 1231.2 ms; profiling slows the footer rates, use the relative
  shares):

  | bucket | plain | MTP-3 |
  |---|---:|---:|
  | dense Q8_0 MMVQ (`mul_mat_vec_q_ksplit`) | 58.0 % | 47.3 % |
  | routed MXFP4 decode (`mul_mat_vec_q_moe<MXFP4,...>`) | 15.8 % | **26.3 %** |
  | host-expert staging (`moe_cache_gather_kernel`) | 5.3 % | 5.8 % |
  | `fillBufferUnAligned` | 4.9 % | 6.0 % |
  | norm | 3.3 % | 2.1 % |
  | `mmvf` | 3.0 % | 2.0 % |
  | GDN decode | 2.2 % | 2.9 % |
  | `mmq` | 1.9 % | 2.7 % |
  | router `topk_moe` | 1.5 % | 0.9 % |
  | attention FA | 0.4 % | 0.4 % |

  On MTP-3 the single largest routed kernel is
  `mul_mat_vec_q_moe<(ggml_type)39, 2, false>` at 319.3 ms = 25.9 % of decode kernel time; plain
  decode splits routed work over `<...,2,false>` (8.7 %) and `<...,4,true>` (7.1 %).  This reproduces
  the archived §27.3 shape (dense ~56 %, routed ~27 % on MTP-3) on the r684 tree.
- `FP4-L2` (weight-stationary multi-token MXFP4 decode/verify) and `FP4-L3` (decode-width grouped
  up->relu2->Q8_1->down) remain **unmeasured leads**: the profile above says the routed MXFP4 share of
  MTP-3 decode is ~26 % (up from ~16 % plain), so a weight-stationary/grouped change is the only
  remaining decode-side lever of that size; it would need an op-level MXFP4xQ8_1 oracle at NemoChonk
  shapes (`768->4096`, `4096->768`, `ncols_dst` 1/2/4/8), the pinned 8K/short anchors and the MTP
  four-axis protocol.  Not implemented this session.
- `FP4-L4` (opt-in FP8-WMMA W4A8 prefill; stay opt-in), `FP4-L5` (NVFP4 — not in this model),
  `FP4-L6` (FP4 KV — later) remain unmeasured leads, no delivery change.

## 8. Records / next steps

- Updated in this session: this file, `HANDOVER.md`, `README.md`, `PLAN.md`, `wip/CAMPAIGNS.md` row,
  `WORKLOG.md` 261228.024.  Delivery `patches/`, `release.json`, block structure and `TODO.md`
  untouched.
- Open for the maintainer: (a) whether to promote the 6B WIP (`patches/0001-...`, owning blocks);
  (b) whether to open an implementation pass for FP4-L2/L3 (the r684 decode profile in §7 shows the
  ~26 % MTP-3 routed MXFP4 share), any indexer decode-select WIP, or close the campaign; (c) the r667
  MTP recommendation (fixed MTP-3 retained; adaptive documented as a depth-only option).
- Anchors and commands in `HANDOVER.md` remain valid on r684; `llama-cli` text arms no `-lv`,
  census arms `-lv 4`, pin `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0` for text/logits/MTP
  comparisons, production perf arms have no `ROCBLAS_USE_HIPBLASLT`.


## 9. WIP W2 — 2026-12-28 later session: post-r684 prefill micro-optimisations

**Status: WIP only.**  Nothing here is in delivery `patches/`, `release.json`, the block structure or
`TODO.md`; no delivery-affecting commit was made and no `TODO.md` item was created.  Work is on
`~/llama.cpp` branch `wip/nemochonk-followup-r684` (commits stacked on r684 `dc4e2bfc4` + the 6B WIP
`e0f521f1f`), backed up in `patches/0002`-`0007` (each diff applies sequentially on top of 0001).
`~/llama.cpp` was restored to `rdna-boosts` at `dc4e2bfc4` and `build-rocm` rebuilt (`llama-cli`,
`llama-bench`) at the end.  Logs/profiles: `~/.cache/rdna-boosts/nemochonk-followup/{logs,profiles}/w2-*`.

**Profile findings / corrections (checked before coding).**

- **Decode-only profile correction.**  The decode profiles in §7 counted the whole process trace, which
  includes model load, prompt prefill and KV/buffer init.  Splitting the traces at the first decode token
  (dispatch index >= 6496; decode-only totals plain 1281.7 ms, MTP-3 981.1 ms) removes `fillBufferUnAligned`
  (4.9/6.0 % was KV/buffer init) and `moe_cache_gather_kernel` (5.3/5.8 % was prompt/prefill staging) from
  the decode shares.  The real decode-only shares are: **plain** dense Q8_0 MMVQ ~67 % (862 ms), routed
  MXFP4 `mul_mat_vec_q_moe` 17.5 % (225 ms), BF16/F32 dense `mul_mat_vec_f` 3.4 %, HC norm 2.1 %, GDN 3.1 %,
  router `topk_moe` 1.7 %; **MTP-3** routed MXFP4 31.3 % (306 ms: `<MXFP4,2,false>` 302 ms + `<4,true>`
  4.4 ms), dense Q8_0 MMVQ 55.3 % (543 ms), BF16/F32 matvec 2.0 %, GDN 3.2 %.  Both routed and dense decode
  read at ~550-600 GB/s by the weight-bytes math (dense 4.55 GB model weights x passes per token/step;
  routed 40 expert-vectors x 28 layers x 3.34 MB per step; the 135 draft lm_head launches at ncols=1 read
  855 MB each), i.e. **at the HBM roofline** -- there is no large decode-side lever without reducing bytes
  (routed duplicate experts are ~3 % of the 40 slots; FP4-L2/L3 cannot recover a big factor because MTP
  tokens route to different experts).
- **Run-to-run profile variance.**  Large kernels vary 5-8 % between profiles on this box (clock/thermal
  state, and every run rewrites the model-dir `.moe-heatmap` file, which can change expert placement and
  even the number of GDN qkv direct-fusion launches: 96 vs 12 big `concat_cont` dim0 launches in two r684
  runs).  Claims below therefore use **targeted kernel deltas** (same kernel, same launch count) plus paired
  `llama-bench` A/B; single-run total kernel-time deltas are not used as evidence.
- The remaining prefill profile was unchanged in shape: routed MXFP4 23 % + dense hipBLASLt 24 %
  (already ~86 % of BF16 peak / 25 % of INT8-WMMA peak), FA 8-11 %, GDN 12 %, HC read+norm 8 %, routed act
  5.7 % (~480 GB/s), indexer 7-8 %; the indexer side kernels and exact store-elision paths were the local
  headroom.  6B (`ffn_act_f32` F32-store elision) was already WIP; measured again here.

**Candidates implemented (all default ON in the WIP, exact, `FEATURE=0` restores the old path):**

| patch (branch commit) | what / switch / census | oracle & measured |
|---|---|---|
| `0002-topk-filter-sample-coalesced.patch` (`1b11776d7`, base 0001) | `top_k_filter_sample` loaded 2048 strided 2-float pairs (16x cache-line traffic).  Loads whole warp-wide contiguous blocks spread over the row; sample-rank margin widened for the lower region count (`corr=4x` vs 2x); switch `GGML_CUDA_TOP_K_FILTER_COALESCED=0`; census under `GGML_CUDA_TOP_K_FILTER_CENSUS=1` | exact selected set (select still exact; 32K stats fallback 0, 131K fallback 602/983152 = 0.06 %).  `top_k_filter_sample`: 48.05 -> 30.9 ms @32K; **533.58 -> 161.20 ms @131K (-70 %)**.  `top_k_filter_select` 25.98 -> 27.47 ms @32K / 160.68 -> 225.13 ms @131K (more candidates from the wider margin) |
| `0003-concat-cont-vectorized.patch` (`a216a012d`, base 0002) | 16-byte `uint4` fast paths for contiguous 4-byte `concat_cont` dim0/dim1 (alignment/shape guards, scalar fallback); switch `GGML_CUDA_CONCAT_CONT_VEC=0`; census `GGML_CUDA_CONCAT_CONT_CENSUS=1` | exact bit copies.  Isolated @32K: dim0 21.25 -> 19.83 ms, dim1 61.20 -> 52.64 ms (-10 ms total, 0.16 %); the copy is already near memory bandwidth after the tree; the larger indexer win is the tree |
| `0004-indexer-concat-tree.patch` (`2b1a81005`, base 0003) | dense-parts indexer chained 16 `ggml_concat` left-to-right (8.4x final list volume).  Balanced concat tree (4x at 16 parts); same lists/order; switch `LLAMA_NEMOCHONK_INDEXER_CONCAT_TREE=0`; census `LLAMA_NC_TP_CENSUS=1` prints `NemoChonk indexer concat: tree=1 parts=16` | exact.  With 0003, `concat_cont<u32,1>` 62.44 -> 22.69 ms @32K (-64 %), 255.2 -> ~87 ms @131K (-66 %, ~-168 ms) |
| `0005-hc-norm-bf16-elide-f32.patch` (`7f94c50b0`, base 0004) | `nmx_hc_read_norm_prefill_f32` skipped the F32 MUL output store when every consumer is a `MUL_MAT` served by `ggml_cuda_mul_mat_uses_bf16_src1_cache()` (the BF16 copy is still written; any other reader keeps F32); switch `GGML_CUDA_HC_NORM_BF16_ELIDE_F32=0`; census `NEMOCHONK_STEP6_PREFILL_NORM ... elide_f32=` under `LLAMA_NEMOCHONK_STEP6_CENSUS=1` (`elide_f32=256` of 400 launches elided: 284 `write_read_norm` + 116 `read_norm`; non-elided are DSA/top-k layers with an extra RMS_NORM reader and MoE layers with the F32 router `ffn_gate_inp` MUL_MAT) | exact.  `nmx_hc_read_norm_prefill_f32`: 541.66 -> 498.10 ms @32K (-8.0 %); 2181.60 -> 1981.12 ms @131K (-9.2 %, ~-200 ms) |
| `0006-topk-filter-gather-blocks.patch` (`22928558d`, base 0005) | `top_k_filter_gather` grid 64 -> 8 blocks per row (same bytes/candidate set, fewer/longer blocks); switch `GGML_CUDA_TOP_K_FILTER_BLOCKS=64` restores 64; census prints `blocks=` | exact set.  @32K gather 38.61 ms (from 43.87 at 64 blocks baseline) -> 35.24 after 0007; @131K 576.33 -> 527.13 with both |
| `0007-topk-filter-gather-vec4.patch` (`86a152b43`, base 0006) | aligned float4 gather path in `top_k_filter_gather` (4 keys/lane, one atomicAdd per 128 keys, same candidate set/order only within buffer); switch `GGML_CUDA_TOP_K_FILTER_GATHER_VEC=0`; census prints `gather_vec=` | exact set.  @32K gather 38.61 -> 35.24 ms (-8.7 %); @131K gather 557.30 -> 527.13 ms (-5.4 %).  Top-k filter trio net: 117.90 -> 95.17 ms @32K (-19 %), 1270.6 -> 913.4 ms @131K (-28 %, **-357 ms**) |
| 6B existing (`0001`, `e0f521f1f`) | `ffn_act_f32` F32-store elision | re-measured in the final profiles: `ffn_act_f32_kernel` 86.61 -> 61.98 ms @32K (-28 %; isolated op-level in §6.1 was 86.6 -> 66.9 ms), 345.91 -> 240.66 ms @131K (-30 %, single profile) |

**End-to-end paired `llama-bench` A/B (production shape; `MOE_EXPERT_HEATMAP=load` pinned for stable
residency, NO `ROCBLAS_USE_HIPBLASLT` pin; on = all of 0001-0007, off = every switch above plus
`GGML_CUDA_FFN_ACT_BF16_PRODUCER=0`):**

- pp32768, two alternating pairs: on/off 4724.17 / 4580.43 (+3.14 %) and 4870.66 / 4739.16 (+2.77 %) ->
  **~+3.0 %** prefill tok/s (`logs/w2-bench-32768-*.log`).
- pp131072, one pair: on/off 4469.99 / 4333.01 = **+3.16 %** (`logs/w2-bench-131072-*.log`).
- Kernel-time sum of the targeted exact deltas at 131K: ~-742 ms of the new changes (top-k -357,
  concat dim1 ~-168, HC norm ~-200) + ~-98 ms from 6B = ~-840 ms = **~3.0 % of the 28.1 s r684 kernel
  total**, consistent with the paired bench.  (Do not use the single-run profile totals: they also contain
  the 5-8 % variance and the GDN fusion/heatmap drift above.)

**Oracle checks on the final WIP build (before restoring `rdna-boosts`):**

- 8K pinned Q8_K_XL `117 chars sha=77e8cc853f26`; 8K pinned Q4_K_XL `110 chars sha=c9756d944848`; short
  Q4_K_XL `593 chars sha=6ef84c3c8334`.
- 32K Q8_K_XL pinned n=20 (full prompt, `-c 33792`): default == all-off `126 chars sha=a72574d9fb01`
  (the earlier 8dbd45929d2f in the session was the c=12288 truncated-prompt arm and is not the 32K anchor).
- 131K Q8_K_XL pinned n=20: default == all-off `131 chars sha=8b1fde871b3a`.
- 131K Q4_K_XL mirror pinned n=64: `329 chars sha=271c568b23d5` (gate 91 anchor).
- Censuses (`-lv 4`): `top_k_filter sample: coalesced=1 samples=4096 cap=8192 blocks=8 gather_vec=1`;
  `NEMOCHONK_STEP6_PREFILL_NORM dev=0 write_read_norm=284 read_norm=116 bf16_writes=400 elide_f32=256`;
  `NemoChonk indexer concat: tree=1 parts=16`; `ffn_act_bf16_elide_f32 k=...`.
- Patches 0001-0007 re-applied cleanly onto r684 `dc4e2bfc4` in a temp worktree; resulting tree equals
  branch tip `86a152b43`.  `scripts/check-gpu-faults.sh --since "2 hours ago"`: clean.

**Owed before any promotion (maintainer approval first):** `scripts/validate-set.sh` on the owning blocks
(`0000`/`0007`/`0010`/`0012`/`0016` depending on fold; `top-k.cu`/`concat.cu`/`nemochonk.cpp`/`norm.cu`),
`scripts/gate-nemochonk-prefill.sh` (gate 93: the top-k filter exact KLD row must still read 0.000000
against `GGML_CUDA_TOP_K_FILTER=0`; the coalesced sample and balanced concat tree are exact-set changes),
`gate-prefill-logits.sh` (including a decode-width `--ub 1` point), `gate-nemochonk-decode.sh` (gate 91),
`gate-host-pool.sh`, `gate-moe-residency-repro.sh`, `check-shlib-symbols.sh`, cross-arch builds/coherence
(`fingon` gfx1100, `halo` gfx1151), new rows in `scripts/numeric-defaults.tsv` and
`ENVIRONMENT.md`/`DIAGNOSTIC.md` for the new switches/censuses, `INVARIANTS.md`/`WORKLOG.md`/`patches/README.md`
when folded.  The coalesced-sample margin (`corr=4x`) is a tuning constant: if the gate's KLD run shows a
worse fallback/candidate trade-off at another shape, tune it there, never the exactness rule.

**Open questions for the maintainer:** (a) promote any/all of 0001-0007 now (each is exact and has its own
switch), or keep collecting?  (b) the remaining large prefill buckets are at roofline or need structural
changes (FA sparse union/summation at 11 %, GDN scan staging at 3.7 %, routed MXFP4 at 25 % peak / tail
1.6 %, router F32 split at 60 % FP32 peak 1.6 %); (c) decode analysis above says the only remaining
decode bytes lever is duplicate-expert grouping (~3 % of the routed 31 % share) -- not worth a block by
itself; (d) FP4-L2/L3/L4 remain unmeasured/unpromoted leads.
