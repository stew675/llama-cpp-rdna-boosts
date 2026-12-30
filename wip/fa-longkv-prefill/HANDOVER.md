# Next-session prompt — FA long-KV prefill (design phase done, start implementation)

Status: **ACTIVE, design/plan phase complete (2026-12-30).**  The campaign README,
[`DESIGN.md`](DESIGN.md) and [`IMPLEMENTATION-PLAN.md`](IMPLEMENTATION-PLAN.md) are the handover;
read all three before changing anything.

Repo: `/home/stew675/llama-cpp-rdna-boosts` (branch `fa-longkv-prefill`).  Fork checkout:
`/home/stew675/llama.cpp` (`rdna-boosts` at r697 tip `1dce914f4`, clean; `build-rocm` built from it).
Vulkan reference: `~/vanilla/llama.cpp/build-vulkan` (stock `96585a55b`, RADV).
Box: `radix`, one R9700 / gfx1201, ROCm 10.2, local work only (no `ssh`).
Target model: `/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B_q4_0-it.gguf`.

## Baseline to beat (r697 vs Vulkan, exact command in DESIGN §1)

| point | ROCm r697 | Vulkan | delta |
|---|---:|---:|---:|
| pp512/d0 | 5304.2 | 5733.3 | -7.5 % |
| pp8192/d0 | 5476.0 | 6142.4 | -10.8 % |
| tg128/d0 | 151.36 | 176.21 | -14.1 % |
| pp512/d16384 | 2886.9 | 3868.4 | -25.4 % |
| pp8192/d16384 | 3096.4 | 4423.0 | -30.0 % |
| pp512/d65536 | 1245.9 | 2385.8 | -47.8 % |
| pp8192/d65536 | 1318.7 | 2486.7 | -47.0 % |
| tg128/d65536 | 119.47 | 127.60 | -6.4 % |

Key facts already established (do not re-derive; details/numbers in `DESIGN.md`):

- Deep prefill is dominated by the 5 global head-512/GQA-8 layers; r697's exact head-512 WMMA row
  `(128,2,32,128,128,64,1,true)` spills heavily, and the exact `Q_in_reg=false` twin is slower.
  The predecessor's non-exact prototype row `(256,1,64,96,64,64,1,false)` closes half the gap but
  still trails Vulkan by ~13 % at d65536; the remaining residual is long-KV latency/L2/geometry.
- **New exact win already found:** on RDNA4, prefill (`Q->ne[1] > 8`) stages q8_0 KV into a
  whole-prefix F16 arena instead of reading q8_0 natively (`prefill_stages` in `launch_fattn`,
  `ggml-cuda/fattn-common.cuh`).  `GGML_CUDA_FA_STAGE_MAX_MB=1` forces the native in-kernel q8_0
  read, is bit-identical (KLD -0.000000 / 100.000 % same-top-p), and gives **+7.8 % @ d16384** and
  **+12.2-13.5 % @ d65536**.  Turning this into a shape-aware policy (without regressing other
  models) is WP1.1.
- Vulkan is **not** faster by being numerically loose: FA uses F32 score accumulation (`GGML_PREC_F32`),
  both use q8_0 KV and f16 PV/O, Vulkan Q4_0 prefill uses q8_1/int8-dot MMQ (not f16 accum), and
  accuracy vs CPU is comparable/mixed.  However Vulkan's generated-epilogue/hand fusions are **not**
  numerically neutral (fused-vs-unfused KLD 0.0127 / 97.07 % same-top-p; its own fused path is
  *closer* to CPU than unfused).  Port only bit-identical fusions or gate changing ones.
- At d0 Vulkan's advantage includes fusion coverage (~14-16 % of its prefill, ~16 % decode), but
  both backends gain similar prefill fusion; unfused Vulkan is still ~6-13 % faster prefill and much
  faster decode unfused.  `GGML_VK_DISABLE_GRAPHS=1` (command-buffer reuse) is inert here;
  `GGML_VK_DISABLE_GRAPH_OPTIMIZE=1` costs ~7 % decode only.
- Q4_0 prefill GEMM is already faster on ROCm (95.9 vs 82.2 TFLOPS at `m=4096 n=512 k=14336`); do not
  chase matmul for the prefill gap.
- Decode ROCm kernel time is ~6.43 ms/token: MoE gate_up 1.09 ms, dense Q4_0 ~2.05 ms, Q6_K lm_head
  0.97 ms (bandwidth floor), MoE down 0.72 ms, norms ~0.70 ms, attention ~0.30 ms, router ~0.24 ms,
  other ~0.36 ms.  MoE gate_up/down are already at parity with Vulkan node times; the remaining gap
  needs the WP4 fusion/launch census before changing anything.

## First actions next session

1. Read `AGENTS.md`, `DESIGN.md`, `IMPLEMENTATION-PLAN.md`, `INVARIANTS.md` / `GREEDY-PURITY.md`
   relevant FA/numeric sections.  Do **not** modify delivery `patches/`, `release.json`, blocks or
   `TODO.md`; do not create a new block; nothing here is promoted.
2. Create a WIP branch in `~/llama.cpp` off `rdna-boosts` `1dce914f4` (e.g. `fa-longkv-exp`).
3. Start **WP0** (measurement harness + baselines) and **WP1.1** (native q8_0 prefill read policy:
   shape-aware change in `launch_fattn`, cross-model A/B, bit-identity proof).  Then **WP1.2/1.3**
   exact config/block-order experiments; then **WP2** (generalize `fattn-prefill-rdna4.cu` to head
   512 / GQA 8 with Q in LDS, S^T layout, f16 O, next-tile quant prefetch, KV parts/merge).
4. In parallel/after measurement, run the **WP4** fusion/launch census (no blind porting of Vulkan
   generated epilogues; only exact or family-switch-gated wins).
5. Record every result under `wip/fa-longkv-prefill/results/` with model, command, kernel/row and
   raw numbers; report findings to the maintainer before any delivery-affecting change, and ask
   before any new env var / option / block / TODO / default policy change.
