# FA long-KV prefill — RDNA4 structural kernel/latency work (ARCHIVED, promoted at r701)

**Status: ARCHIVED / PROMOTED at r701 (2026-12-30) — folded by last-touch into existing blocks
`0003`/`0004`/`0006`/`0007`/`0012`/`0014`/`0016` (no new block; tree
`7ed5b6cbe27d723fe8076ea728c25735cc11c617`, derived tip `4331694f2`, release
`v20-96585a55b-r701`).**  WP0, WP1.1, WP1.2, WP2, WP4, WP5, WP6 and WP7 are complete; the maintainer
approved the promotion with VDR4 at the calibrated P1 family-switch point and the
`GGML_CUDA_Q4_0_VDR4` kill switch, the WP0 test cases and the unconditional exact WP1.1 predicate.
The campaign record is preserved whole here (no stub under `wip/`).  Original WIP status text follows:

**WIP status at WP7 (2026-12-30):** WP0, WP1.1, WP1.2, WP2, WP4, WP5, WP6 and WP7 done; campaign
rebased onto delivery r700; VDR4 promotion blocker resolved by a passing calibrated family-switch
point (P1); awaiting maintainer decisions (kill switch, WP0 tests, WP1.1 policy, promotion).
Opened 2026-12-29, parked, and re-activated 2026-12-30 with a fresh baseline on the r697 delivery
(`v20-96585a55b-r697`) and vanilla Vulkan `96585a55b`.  Current WIP branch: `~/llama.cpp:fa-longkv-exp`
tip `715220af5` = four campaign commits (`6a993fe22` WP0/WP1.1, `26674a972` WP2, `cb2ba07f9` WP4/WP5,
`715220af5` WP6) on the **r700** delivery tip `d3d092784` (`v20-96585a55b-r700`, delivery tree
`f2f159bce…`); the old r697 tip `9010d8251` is preserved on `fa-longkv-exp-wp6-r697`.  Gemma4 decode
now ~160 t/s at d0, deep prefill ahead of Vulkan.  WP5's archived VDR4 ub4 record was not
reproducible; WP7 swept in-domain points and found a passing calibrated point P1 (`--ctx 4096
--chunks 1 --ub 4 --kv q8_0`: base PPL 1.5824, control 0.000000 / 100.000 %, candidate
**0.001863 / 98.730 %**), and the r700 rebase fixes the r697 Qwen3.8-27B `3333…` degenerate output
(PR #689/r698 few-row Q8_1 cache key) — see
`results/wp7-vdr4-calibration-and-r700-rebase.md` and [`PROMOTION-PROPOSAL.md`](PROMOTION-PROPOSAL.md).
Start with:

- [`DESIGN.md`](DESIGN.md) — baseline measurements, root-cause analysis, option matrix and chosen
  direction (including the exact native q8_0 prefill-read win and the "Vulkan is not winning by
  being loose" evidence).
- [`IMPLEMENTATION-PLAN.md`](IMPLEMENTATION-PLAN.md) — ordered work packages WP0-WP6, files,
  experiments, validation matrix and stop/ask conditions.
- [`results/2026-12-30-wp0-wp1.1-session.md`](results/2026-12-30-wp0-wp1.1-session.md) — session
  record: WP0 op baselines/census/KLD base + WP1.1 native q8_0 read policy.
- [`results/2026-12-30-wp1.2-wp2-session.md`](results/2026-12-30-wp1.2-wp2-session.md) — session
  record: WP1.2 generic-row config experiments (`wp1.2-head512-config-rows.md`) + WP2 dedicated
  head-512/GQA-8 PP kernel (`wp2-pp-attn-head512.md`: Gemma4 deep prefill now ahead of Vulkan,
  pp8192 @ d65536 +16.8 %; family-switch KLD 0.007057/98.110 % vs control 0.012379/97.198 %).
- [`results/wp4-census.md`](results/wp4-census.md) — fusion/launch census on prefill-512 and
  decode-128 (WP2 baseline: 5,739.9 us/token kernel sum; Vulkan fusion-table diff; the dead
  MoE scale pass / GEGLU quantize / down atomic fold and dense Q4_0 VDR targets).
- [`results/wp5-decode-wins.md`](results/wp5-decode-wins.md) — WP4/WP5 decode changes: exact
  flattened MoE lean schedule, single-warp weighted down fold, dead `mul_mat_scale_id` skip,
  GLU→Q8_1 for MoE down, and dense Q4_0 VDR4 family switch; Gemma4 decode 152.19/137.82/119.72
  → 159.20/143.45/124.13 t/s (greedy identical; width probe PASS).  Its ub4 VDR4 KLD record was
  superseded: see WP7 for the passing P1 point (0.001863 / 98.730 %) and the archived-point fail
  (0.003554 / 97.801 %, true control 0.000000 / 100.000 %).
- [`results/wp6-dense-glu-and-vdr4-kld.md`](results/wp6-dense-glu-and-vdr4-kld.md) — WP6 exact dense
  FFN GEGLU→down Q8_1 publish (net ≈ −11.4 us/token, KLD −0.000000/100.000 % at ub1) and the VDR4
  KLD re-check finding (0.003554 / 97.801 % vs a proper 0.000000 / 100 % control).
- [`results/wp7-vdr4-calibration-and-r700-rebase.md`](results/wp7-vdr4-calibration-and-r700-rebase.md)
  — WP7: clean two-tree/proper-control setup and compare-mode control trap, in-domain VDR4 point
  sweep with the passing P1 point (`--ctx 4096 --chunks 1 --ub 4 --kv q8_0`: 0.001863 / 98.730 %,
  base/control PPL 1.5824, VDR2-off 0.000000/100.000 %), Option B exact-VDR4 analysis (not
  achievable with one-lane-per-block), rebase onto delivery r700 and the Qwen3.8-27B r697
  few-row Q8_1 cache-key fix (coherent r700 greedy `139 chars sha=ad1333a99867`), plus profile/bench
  and r700 validation.
- [`PROMOTION-PROPOSAL.md`](PROMOTION-PROPOSAL.md) — concrete fold map (existing blocks, no new
  block), numeric-defaults rows, docs updates, gate ladder and approval requests (NOT applied).
- [`HANDOVER.md`](HANDOVER.md) — next-session prompt.

This campaign is a separate, engine-level follow-up to the archived
[`../../archive/work/gemma4-26b-perf/`](../../archive/work/gemma4-26b-perf/README.md) campaign.  It owns
the structural attention-prefill work that the Gemma4 26B-A4B QAT parity campaign deliberately stopped
short of: replacing large parts of the WMMA prefill attention loader/geometry so long-context prefill
keeps its short-context throughput on RDNA4, and potentially improving llama.cpp's attention prefill
path for everyone rather than just Gemma4.

Nothing here is in delivery `patches/`; no block, TODO handle, default change or policy decision has
been created.  Work in this campaign is WIP only and must not be applied to the delivery/fork tree
without a separate maintainer-approved promotion.

## Where this came from (do not re-derive)

The predecessor campaign ran a structural investigation on Gemma4 26B-A4B QAT
(`/llm/models/Gemma4/26B-A4B-QAT/gemma-4-26B-A4B-it-qat-UD-Q4_K_XL.gguf`, all Q4_0, 30 layers:
25 SWA head-256/GQA-2 + 5 global head-512/GQA-8, 128 experts / 8 used, 1× R9700 gfx1201, ROCm 10.2;
Vulkan reference `~/vanilla/llama.cpp/build-vulkan` at `96585a55b`).  Since r697 the fresh-work baseline
uses the same directory's `gemma-4-26B_q4_0-it.gguf` (`/llm/models/Gemma4/26B-A4B-QAT/`); see
`DESIGN.md` for the current numbers and the exact benchmark command.

Experimental branch state at park time:
- `~/llama.cpp` branch **`gemma4-perf-exp`**, commit **`914251a19`** (on top of delivery `rdna-boosts`
  `c1bc3f069`); snapshot
  `../gemma4-26b-perf/gemma4-26b-perf.patch` (sha256
  `5951ad75f960a9722aaff9d774b661d6cd544d1a323602ab433cb15e1992a5cd`).
- Delivery repo branch `gemma4-26b-perf-investigation`, campaign record in
  [`../gemma4-26b-perf/README.md`](../gemma4-26b-perf/README.md) §*Session 3 continuation* and
  [`../gemma4-26b-perf/HANDOVER.md`](../gemma4-26b-perf/HANDOVER.md).

### The measured deep-prefill residual

Full user command (`llama-bench -fa 1 -ctk q8_0 -ctv q8_0 -ub 2048`, 1× R9700) at park time:
pp8192 is at/ahead of Vulkan at d0/d4096/d16384 (+3.1 % / +1.2 % / -0.8 %), but falls behind at deep
context: pp8192 @ d65536 **1988.7** vs Vulkan **2290.3 t/s (-13.2 %)**; pp512 @ d65536 **1918.1**
vs **2143.4 (-10.5 %)**; pp512 is also 4.8–7.5 % behind at shallow/mid depth.  Decode is ~10–11 %
behind at d0–d16384 (but only ~5 % behind at d65536, where it is closing as depth rises).

The deep gap was isolated to the **head-512 global-layer attention kernel**, not the mask path:
- per-kernel trace at pp8192 @ d65536: `flash_attn_ext_f16<512,512,4,8,q8_0,q8_0>` (RDNA4 WMMA,
  `ncols1=4, ncols2=8, nthreads=256, nbatch_fa=64, nbatch_K2=nbatch_V2=64, Q_in_reg=false`) is
  ~67 % of the measured pass (~2.7 s of ~4 s per 8192-token pass), and the rest of the model is
  close to Vulkan.
- op-level fullmask probe (head 512, GQA 8, **2 KV heads / 16 Q heads**, nb=2048, q8_0, model layout
  `permute={0,2,1,3}`, packed all-zero mask; temporary `test-backend-ops` cases since removed):

  | shape | ROCm WMMA | Vulkan |
  |---|---:|---:|
  | kv=16384, fullmask q8_0 | **44.5 TFLOPS** | (Vulkan model log ~45 TFLOPS) |
  | kv=65536, fullmask q8_0 | **29.1 TFLOPS** | **42.5 TFLOPS** |

  ROCm loses ~35 % throughput once the K/V working set exceeds L2 (head-512 q8_0 K+V for 2 heads is
  ~36 MB at 16K keys and ~142 MB at 64K keys), while Vulkan sustains ~45 TFLOPS at k=73728.  The
  loader is synchronous on HIP (`cp_async_available` is false → `nstages=0`), so each K/V batch load
  exposes DRAM latency; the row already uses the 256-VGPR ceiling and spills ~68 registers
  (scratch 272 B/thread).  This is a **load-latency / geometry / occupancy** problem, not a mask-add
  or arithmetic-floor problem (derived-mask all-visible skip is already implemented and bit-identical;
  at kv=16384 the same kernel reaches 44.5 TFLOPS).

### Already tried and rejected in the predecessor campaign (do not repeat blindly)

With the RDNA4 head-512 row (`256 threads, occupancy 1, ncols 32, Q_in_reg=false, nbatch_fa 64`):
- config `K2=96,V2=64` (the Session 2 row): 28.05 TFLOPS fullmask, scratch 336 B;
  `K2=64,V2=64`: **29.13 TFLOPS**, scratch 272 B (kept — note this is a K-reduction-order change
  and owes the prefill-logit/greedy gate if promoted);
- `K2=32,V2=64`: 28.4 TF; `K2=64,V2=32`: 26.1 TF; `K2=V2=32`: 25.7 TF;
- `128 threads, occupancy=2`: 12.7 TFLOPS (launch bounds force massive spills and/or LDS caps
  occupancy at 1);
- extending the existing band q8_0 register fetch-ahead (`flash_attn_ext_f16_band_fetch`) to
  head-512 prefill with K2=V2=64 (4 chunks/thread, depth 1): 25.7 TFLOPS (worse, +VGPR spills);
  with K2=V2=32 (2 chunks/thread, depth 1): 24.3 TF (worse).  Both new template TU + dispatch
  changes were reverted;
- forcing the tile kernel (`GGML_CUDA_FA_WMMA_256=0`): 799.8 t/s vs 1989 at pp8192 @ d65536 (far
  worse).

### 2026-12-30 re-activation (r697 baseline — see DESIGN.md for the full data)

- Baseline on `radix` (1× R9700): pp512/pp8192/tg128 = 5304/5476/151.4 at d0, 2887/3096/137.5 at
d16384, 1246/1319/119.5 at d65536; Vulkan = 5733/6142/176.2, 3868/4423/153.8, 2386/2487/127.6
(-7.5/-10.8/-14.1 %, -25.4/-30.0/-10.6 %, -47.8/-47.0/-6.4 %).  Deep prefill is dominated by the
5 global head-512 layers (35.2 % of kernel time at d16384 and growing with depth).
- **Exact win found:** RDNA4 prefill currently stages q8_0 KV to a whole-prefix F16 arena
(`prefill_stages` in `launch_fattn`); forcing native q8_0 reads (`GGML_CUDA_FA_STAGE_MAX_MB=1`) is
bit-identical (KLD -0.000000 / 100.000 % same-top-p) and gives +7.8 % @ d16384 and +12.2-13.5 % @
d65536.  Turning this into a shape-aware policy is WP1.1.
- Vulkan's speed is not loose numerics: FA is F32-accumulated scores + f16 O in both; Q4_0 prefill uses
q8_1/int8-dot MMQ; accuracy vs CPU is comparable.  But Vulkan's fusions are not numerically neutral
(fused-vs-unfused KLD 0.0127 / 97.07 %), so only value-preserving fusions are safe to port.
- Q4_0 prefill GEMM is already faster on ROCm (95.9 vs 82.2 TFLOPS); the shallow/decode gap is raw
kernel/dispatch/fusion coverage and needs the WP4 fusion/launch census.
- **Full plan:** `DESIGN.md` §3 options + `IMPLEMENTATION-PLAN.md` WP0-WP6.

Relevant source anchors in `~/llama.cpp`:
- `ggml/src/ggml-cuda/fattn-mma-f16.cuh`: RDNA4 head-512 row
  `ggml_cuda_fattn_mma_get_config_rdna()` (`DKQ==512 && DV==512 && ncols==32`), the shared-memory
  layout/shared-size calculation in `ggml_cuda_flash_attn_ext_mma_f16_case_impl`, and the synchronous
  native q8_0 K/V loader `flash_attn_ext_f16_load_tile_native` / `flash_attn_ext_f16_iter`;
- the K/V accumulator `VKQ_C` in `flash_attn_ext_f16_iter` is
  `DVp/(2*T_C_VKQ::J) = 16` tiles × 8 `half2` = **128 VGPR/thread** for `DV=512`, which is the main
  reason occupancy stays at 1 and spills appear;
- the dedicated RDNA4 prefill kernel `ggml/src/ggml-cuda/fattn-prefill-rdna4.cu` is currently
  hardcoded `PP_D=256, PP_GQA=6` (Q in registers, output accumulator in f16, 12 waves/block, next-tile
  load prefetch in `ppq_load` during math); it shows the direction for latency hiding but cannot hold
  Q+O for D=512 without a split/D-chunk design.

## Scope / goal

Primary goal: make RDNA4 long-context q8_0 prefill attention sustain its short-context throughput
(target: close the head-512 d65536 prefill gap to within 2 % of Vulkan, and keep the head-256 SWA path
at least as fast), with a design general enough to benefit other llama.cpp long-KV prefill shapes
(large head sizes / GQA, quantized KV, AMD WMMA).

Candidate directions to evaluate (not a prescribed design; measure at op level first):
1. **Larger query blocking / K/V reuse** without exceeding the 64 KiB LDS Q budget (e.g., different
   row/column packing, Q stored more compactly or split across passes, or a head-512 variant of the
   dedicated prefill kernel with D-chunking / split accumulator).
2. **Occupancy or independent-block latency hiding** by reducing the 128-VGPR `VKQ_C` accumulator
   footprint (per-warp output-dim split, chunked VKQ spill-to-LDS/shared combine, or a different
   WMMA output tiling), while keeping width purity and exact arithmetic order documented.
3. **Asynchronous / prefetched q8_0 K/V staging on HIP** without the register-spill regression seen in
   the band fetch-ahead experiment (e.g., shared-memory double buffering with reduced batch stride,
   or a raw-byte staging scheme that does not inflate per-thread live registers).
4. **Grid/block ordering and L2 reuse** at long KV (waves that share the same K/V rows, persistent
   or swizzled tile scheduling), measured with an op-level fullmask harness (fullmask is the right
   oracle: random/causal test masks hide the gap).
5. **Short-query (`pp512`) launch/config overhead** on the same paths if it falls out of the redesign.

Any kernel/loader change that touches numeric order (e.g., K/V reduction order, accumulator type or
split) owes: op-level `test-backend-ops` correctness at the model shapes, `test-logits-width-probe`,
greedy-text identity, and `gate-prefill-logits.sh` (family-switch/record as applicable); do not fold
into delivery without maintainer approval and the normal promotion gates.

## Related residuals carried from `gemma4-26b-perf` (context only)

The predecessor campaign's prototype is complete and queued for promotion (see its README/HANDOVER);
these residuals are recorded here so they are not lost:
- head-512 deep prefill latency/geometry gap (this campaign's main target);
- pp512 short-query prefill gap (~5–7.5 % at shallow/mid depth, ~10 % at d65536);
- decode ~10–11 % behind Vulkan at d0–d16384 (down-MoE K=704 lane utilisation / 64-wide layout,
  dense short-K shaping, and the ~0.7 ms/token dispatch gap; Q4_0 decode changes from Session 2 are
  already in the predecessor prototype).

## Rules of engagement

Read `AGENTS.md` (workspace policy), `INVARIANTS.md` / `GREEDY-PURITY.md` (width purity, derived mask,
FA config rows, numeric-order gates), and the predecessor record before changing anything.  Everything
under `wip/` is experimental: never apply it to the delivery/fork tree or fold into `patches/` without
explicit maintainer sign-off.  Report findings before delivery-affecting commits; never push to
upstream `ggml-org/llama.cpp`; only personal fork/delivery repo pushes are permitted.
