# archive/work/glimmer-30b-rdna4-opt — optimise Muse-Glimmer 1.5 30B + DFlash2 on RDNA4

**Status:** ARCHIVED 2026-12-29 (r690) — seeded 2026-12-21 after r584; sessions on r686 contributed the two safe `mmq-few` candidates (promoted into block `0007` in r690) while the Q4KW numeric arm stayed WIP in [`../../wip/q4kw-rdna4-general/`](../../wip/q4kw-rdna4-general/README.md).  Records preserved here; see [`RESOLUTION.md`](RESOLUTION.md).  Nothing in `patches/`; this is a follow-up optimisation campaign,
not a correctness campaign.  Predecessor (closed): [`archive/work/issue-592/`](../issue-592/README.md).  The Q4KW follow-up breadth work
now has its own live campaign: [`../q4kw-rdna4-general/`](../../wip/q4kw-rdna4-general/README.md).
WIP patch snapshots and their status: [`patches/README.md`](patches/README.md).

## Goal

Make the delivery **faster than upstream base** on the reporter's exact model/drafter on gfx1201 (RDNA4), rather
than merely recovering the r583 regression to parity.  Target: close the remaining target-only gap (~1-2 %) and
push the reporter's decode/draft arm above the base snapshot.

Model/drafter (reporter's files, local copies):

- `/llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`
  (dense `muse-glimmer`, 52 layers, n_embd 6656, n_ff 19968, n_head 32, n_head_kv 2 (GQA 16), head_dim 128,
  SWA 2048, q4_K weights; **no MoE, no GDN/SSM, no QSA/indexer, no MTP head**).
- `/llm/models/Glimmer-1.5/30B/Q4_K_XL/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
  (DFlash2 draft, 5 layers, n_embd 6656, n_ff 19968, n_head 32, n_head_kv 8 (GQA 4), head_dim 128, SWA 2048,
  block_size 16, causal=false).

Why this model is hard for the delivery: most delivery wins target MoE/host-expert, GDN/recurrent, qwen4exp/QSA,
MTP and other architectures.  This is a plain dense Q4_K model with short-window iSWA attention at W=1 decode and
W=16 draft/verify.  Upstream already has the few-row WMMA kernel that r584 restored, so that buys back parity, not
an advantage over base.

## Current baseline state (2026-12-21, after r584)

- Delivery repo `~/llama-cpp-rdna-boosts/`: `main` at r584 release + release-actions records
  (`117280f1`), tag `v20-6a72ead81-r584`, release tree `c66b4121efffc0724ba2bbae68e40d321e570e42`.
- Working fork `~/llama.cpp`: branch `rdna-boosts` @ `e02fdd77c` (applied r584 tree); the earlier working branch
  `fix-592` remains at `b6f74208e` on the same tree.  `~/llama.cpp/build-rocm` is built from r584 (all targets).
- Comparison snapshot: `~/llama.cpp/build-base` is the upstream base `6a72ead81` (no delivery patches) build
  (`libllama`, `llama-cli`, `llama-bench`, `test-backend-ops`); rebuild requires checking out `6a72ead81` in a
  separate tree.  Base snapshot was configured with
  `GGML_CUDA_FA_QUANTS='q4_0-q4_0;q8_0-q8_0;bf16-bf16;f16-f16'` (not the full delivery pair set).
- Previous campaign artifacts (handover diff, scripts, logs): `archive/work/issue-592/`.

### Baseline measurements (gfx1201, ROCm 10.2, 1 GPU, q8_0 K/V, FA on, idle box)

| arm | upstream base `6a72ead81` | r583 (pre-fix) | r584 |
|---|---:|---:|---:|
| target `llama-bench -p 16 -n 0 -r 20` | 368.0-368.4 t/s | 342.8-343.1 | 360.7-363.2 |
| target `llama-bench -p 16 -n 0 -d 4096 -r 10` | 342.8-346.6 | — | 334.2-337.8 |
| reporter quick decode n=128 (1 GPU, c8192, prose) | 68.67-68.77 t/s | 41-52 | 67.79-68.21 |
| reporter quick draft timer (ms/call) | ~8.5 | — | ~10.0 (timer overlaps queued work; total eval is the reliable arm) |

r584 correctness/verification already done: width probe W=1..8 PASS maxdiff 0, `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl
484/484, same-seed greedy text identical to base plain + `draft-dflash2 n_max 15` (`14b7cfe8...`), canonical
prefill-logit 0.000000 / 100.000 %.  Details: `archive/work/issue-592/README.md`,
`benchmarks/2026-12-21-issue-592-glimmer-dflash2.md`.

## First leads / hypotheses (ranked, not yet proven)

1. **Dense `output.weight` (202048 x 6656 Q4_K) at W=1 uses delivery ksplit MMVQ and is slower than base's plain
   MMVQ.**  In the pp16 rocprof trace, base `mul_mat_vec_q<12,1,...>` on 6465536 grid read ~1.52 ms/pass vs r584
   `mul_mat_vec_q_ksplit<12,...>` ~2.14 ms/pass (3 passes), about 0.6 ms/pass (~1.4 % of pp16).  Inspect
   `ggml/src/ggml-cuda/mmvq.cu` and `mmvq-rdna-params.cuh` for large-row/long-K Q4_K dense decode; check
   row-scoped `nwarps`, `rows_per_block`, grid stall pad and whether a dedicated output-weight config or avoiding
   ksplit for this shape beats upstream.  Op-level: `test-backend-ops perf -o MUL_MAT -p 'type_a=q4_K'` at
   m=202048,k=6656,n=1 and m=6656,k=202048.
2. **W=16 target verify and draft attention shape differences vs base.**  Target verify uses
   `flash_attn_ext_f16<128,128,4,16,... q8_0>` with a derived mask; draft call uses
   `flash_attn_ext_f16<128,128,16,4,... q8_0>` maskless GQA4 at n_kv ~2304.  Capture uses native q8_0 when the
   staging arena is unavailable; `GGML_CUDA_FA_KV_NATIVE=0` moved the draft timer while total eval stayed within
   noise (1831 vs 1839 ms), so separate graph-replay kernel timing from CPU timer overlap.  Compare per-kernel time
   r584 vs base on both shapes (rocprofv3 on a short run or `test-backend-ops perf -o FLASH_ATTN_EXT` at the model
   shapes), and check the new r583 GQA16 prefill WMMA / band h128 / native policy on the 52-layer iSWA target and
   5-layer draft.
3. **Per-layer dense ops and fusions (norm / mul / rope / GLU / residual).**  The model has no MoE or GDN path, so
   dense norm/rope/activation and graph fusion overhead dominate relative share.  Diff the kernel census between
   base and r584 at pp16 and in the reporter quick arm (rocprofv3); handover toggles already ruled out on pp16:
   `GGML_HIP_FA_GQA16_WMMA=0`, `LLAMA_KQ_MASK_DERIVED=0`, `GGML_HIP_FA_BAND_WMMA=0`, `GGML_CUDA_FA_KV_NATIVE=0`,
   `GGML_CUDA_DISABLE_MMVQ_DENSE_BAND=1`, `GGML_CUDA_GRAPH_MAX_TOKENS=8`, `GGML_CUDA_DISABLE_FUSION=1`,
   `GGML_CUDA_MMB=0`, `GGML_CUDA_MMVF=0`, `GGML_CUDA_MMQ=0`, `GGML_CUDA_GRID_STALL_PAD=0`,
   `LLAMA_ATTN_ROT_DISABLE=1`, norm/rope/fwht fusions off, `GGML_CUDA_DISABLE_VERIFY_GRAPHS=1`.  Also measured
   after r584: `GGML_PAIR_DENSE_OFF=1` no longer bypasses few-row; `GGML_CUDA_FA_KV_NATIVE=0` total eval parity.
4. **Dense pair fusion itself.**  r584 makes `ggml_cuda_mul_mat_q_pair_try_fuse()` stand down for few-row shapes
   (required for correctness of the restored WMMA path).  A follow-up could evaluate whether a fused few-row pair
   launch or better quantize reuse beats two separate few-row WMMA launches at W=16, without breaking the width
   purity contract (W=1..8 one family).
5. **Check whether any delivery-specific dispatch hurts dense iSWA.**  `GGML_CUDA_QK_ROTATE`/`SQ_...` are 1-token
   only; W=16 verify uses pair/graph paths that differ from base.  Re-run rocprof after r584 to list the top
   kernel-time deltas base vs r584 on both pp16 and quick n=128 instead of relying on the pre-fix trace.

## Session 2026-12-29 (r686) — measurements, patches and next leads

### Baseline on r686 (`~/llama.cpp` `rdna-boosts` @ `8ae973615`, 1x R9700, gfx1201, idle box)

Reporter quick arm (`scripts/quick.sh`, 4867-token prose prompt, n=128, `-n-max 15`, q8_0 K/V):

| arm | eval ms | gen t/s | draft dur ms (30 calls) | prefill t/s | mean accepted len |
|---|---:|---:|---:|---:|---:|
| r686 baseline (q8_0 KV, temp 1.0) | 1443 | 87.8-88.0 | 262-263 | 1408 | 4.20 (96/192) |
| r686 + **f16 K/V** (same flags) | 1300 | **97.6-97.8** | 206-208 | ~1520 | 4.23 (97/175) |
| r686 + f16 K/V + 3..8 few-WMMA experiment | 1277 | 99.5-99.7 | 203 | ~1390 | 4.10 (96/198) |
| **final safe patch + f16 K/V** | **1287** | **98.66** | 205 | 1405 | 4.23 (97/175) |
| final safe patch + q8_0 K/V | 1435 | 88.48 | 262 | 1405 | 4.20 (96/192) |

Other r686 baselines: `llama-bench pp512` **1451-1453 t/s** (f16 or q8_0 KV, 80 TFLOPS class MMQ),
`pp16` 454-469 t/s, plain `tg128` **36.8-37.2 t/s** (DRAM-bound: ~520 GB/s on 14.9 GB/forward).
`llama-bench pp512` J-cap sweep (`GGML_CUDA_MMQ_J_MAX` 64/96/112/128) = 1378/1268/1302/**1453**, default
128 is the best; `GGML_CUDA_MMB_DENSE_TYPES=Q4_K` is inert (1453).

**f16 KV is +11 % decode on this model** and is the cheapest immediate win: the q8_0 run emits
`fattn_stage_try_get: ... a staged FA op is running inside a graph capture ... reads the K/V cache natively`
and its FA path is slower; f16 has no staging warning and fits easily (128K f16 KV ≈1.74 GiB vs 0.93 GiB q8_0).
Both `quick.sh` arms are reproducible with `CTK=q8_0|f16 CTV=... TEMP=...`.

### Where the current step time goes (gfx1201, f16 KV, prose prompt)

Kernel trace of the reporter config (n=64, 15 draft steps, ~630 ms of generation kernels):

- **Target verify GEMMs ≈ 73 % of gen kernel time.** All 418 linear weights are Q4_K (`muse-glimmer` has no
  MoE/GDN/QSA/MTP). Target verify reads ~14.9 GB once per verify step at ≈450-460 GB/s effective (vs
  ~604 GB/s measured read peak). Widths 3..8 currently take the ksplit MMVQ path; widths 9..16 take
  `mul_mat_q_few_wmma_wide`. Both land at ~440-460 GB/s in the cold model; the warm 33 MB op-bench numbers
  (67 µs vs 81 µs at n=8) overstate the cold-VRAM gain.
- **Draft (5-layer DFlash2) ≈ 15-20 %**: 36 Q4_K weights (2.33 B params) + 10 BF16 conv projections; the
  draft graph always runs a 16-token block (n_max=15) even when `LLAMA_DFLASH2_P_CUM=0.3` truncates the
  draft/verify width afterwards.  The default `p_cum=0.3` cuts average verify width to ~6-7 and is the best
  of `p_cum`/`n_max` settings tried (`p_cum=0` 94.3 t/s, `n_max 7` 85.8, `n_max 3` 81.6 vs default 97.6).
- **FA + norms/residual/rope/sampling ≈ 10-12 %**; ~2-3 ms/step host/sync overhead remains in the gap
  between kernel sums and wall time. `-bs` (backend sampling) is still *slower* on this spec arm even after
  the pure-greedy fast path and `set_logits` move (1295 ms vs 1274 ms for n=128 greedy), so that experiment
  was reverted.
- **Prefill is 68 % of the 4867-token prompt**: `mul_mat_q<Q4_K,128>` int8 MMQ = 87 % of pp kernels,
  ~80 TFLOPS. This beats upstream stock HIP (ruuts measured 1203 t/s pp512 at 210 W; their coop FP16 WMMA
  prefill reaches 1588 t/s @210 W / 1798 @300 W), so a custom FP16-WMMA prefill is the route to >2000 t/s.

### Changes kept this session (bit-identical, in `patches/0001-...`)

- `mul_mat_q_few_wmma_vec_dot_q45_K`: RDNA4 `2xint2` Q4_K loader (each half-warp reads only the 4 of 8
  ints it uses per 32-byte qs chunk). Op n=16 50.2→46.5 µs, n=9 57.4→45.7 µs.
- `ggml_cuda_mul_mat_q_few_wmma`: route the few-row `src1_q` through the context's existing `q8_1_cache`
  (layout tag 2), so Q/K/V/gate and gate/up sharing `src1` quantise once. Shifted the reporter quick arm
  from 97.63 to 98.55 t/s (f16 KV) with identical same-seed output and acceptance.

### Experiments measured and rejected / parked (details in `patches/README.md`)

- **few-row WMMA NWARPS=8/16** (ruuts' hip-04 ingredient): op n=16 went 46.5→55.5 µs and quick fell
  98.5→92.1 t/s; our kernel's 4-warp + `amdgpu_waves_per_eu(1,9)` wide copy is the better point here, and
  8 warps also changes the K reduction order. Not kept.
- **few-row WMMA at W=3..8** (min clamp 9→3, half-widths routed through the wide kernel): changes text and
  breaks W=1..2 width purity; end-to-end only ~+0.3-0.5 % over the safe patch (cold throughput similar to
  ksplit). Parked as experimental.
- **RDNA4 Q4_K dense VDR-4 by default** (existing `-DGGML_HIP_RDNA4_Q4K_DENSE_VDR4` path): op n=8
  81.5→71.1 µs, end-to-end 98.55→99.21 t/s (+0.7 %), but changes greedy text; stays off (matches
  `ENVIRONMENT.md`'s recorded decision).
- **`-bs` pure greedy / set_logits move**: no win on Glimmer spec (see above).

### Next session leads (ranked)

1. **Port/adapt ruuts' RDNA4 Q4_K kernel suite** (`github.com/ruuts/muse-glimmer-1.5-r9700`,
   MIT, `patches/0001-rdna4-gfx1201-muse-glimmer-opt.patch`, `q4kw-rdna4.cuh`): in-place Q4KW repack +
   pure-INT32 WMMA decode (`T=1..32`, fused SwiGLU, fused Q+K+V+gate) + 128x128 MALL-swizzled FP16 WMMA
   prefill.  Their target GEMMs sustain ~520-567 GB/s (vs our ~450-460) and their coop FP16 prefill is
   ~1588-1798 t/s pp512.  It changes weight layout/arithmetic (their cos_sim 0.9999932), so it must be a
   WIP/opt-in numeric arm with KLD/greedy gates first, and needs a maintainer decision before any default.
2. **Extend the delivery's `GGML_CUDA_MMQ_FEW_MULTI` to RDNA4 and 4 matrices** (Q+K+V+attn_gate share the
   same post-norm `cur` in `muse-glimmer.cpp`; ffn gate+up share `cur`) and **fuse gate+up+SwiGLU** in the
   few-row WMMA path.  Also check whether `GGML_CUDA_MMQ_FEW_FUSION` style fusions can be made bit-identical
   for the W=9..16 draft/verify steps.
3. **q8_0 FA path parity with f16 KV**: q8_0 hits the staging-arena-in-capture guard (`fattn_stage_try_get`)
   and falls back to native q8 reads; pre-growing/charging the staging arena before verify graph capture (or
   a faster native q8_0 rdna4 tile) could recover the 11 % without the f16 VRAM cost.
4. **Custom RDNA4 FP16-WMMA prefill for dense Q4_K** (their `r2-coop-fp16-pf`): currently pp512 1452 t/s,
   floor ~1800+ t/s; also helps the 128K prefill goal (>2000 t/s with FP8/NVFP4 quants is not comparable on
   Q4_K bytes, but ~1800 on UD-Q4_K_XL is reachable).
5. **Host/sync overhead**: ~2-3 ms/step gap between kernel sum and eval in the reporter arm; ruuts' pure
   greedy D2H skip saved ~3.5 ms/step on CPU-sampled greedy; our backend sampler path needs profiling to
   see why it is still slower here (maybe per-sample `llama_synchronize` x2).

## Session 2026-12-29 (r686), part 2 — RDNA4 `MMQ_FEW_MULTI` candidate + f16/q8 KV diagnosis

### Change kept (bit-identical candidate)

`patches/0002-mmq-few-multi-rdna4.patch`: enables the delivery's existing `GGML_CUDA_MMQ_FEW_MULTI` fusion
(neighbouring dense MUL_MATs sharing `src1` at 9..16 columns -> one wide-kernel launch) on RDNA4 as well as
RDNA3_0.  The census (`GGML_CUDA_RDNA_FEW_WAVES_LOG=1`) confirms Glimmer's Q/K/V (`n=3`) and FFN gate/up (`n=2`)
are fused at ncols 16 (draft) and 13/10 (wide target verify).  A fourth matrix is not reached here: `wqkv_gate`
shares `cur` with Q/K/V but sits after attention in the graph, so it is not a consecutive neighbour.

Reporter quick arm (1x R9700, gfx1201, idle box, temp 1.0, seed 42), `GGML_CUDA_MMQ_FEW_MULTI=0` vs default on
the same build with `0001` + `0002`:

| arm | multi off | multi on |
|---|---:|---:|
| f16 KV, default `p_cum=0.3` (30 draft calls, 175 gen tokens, 97 acc) | 1294.45 ms / 98.11 t/s | **1281.63 ms / 99.09 t/s** (repeat 1279.75 / **99.24**) |
| f16 KV, `LLAMA_DFLASH2_P_CUM=0` fixed width 15 (31 calls, 456 tokens, 96 acc) | 1313.48 / 1315.94 ms (96.69 / 96.51) | **1288.52 / 1289.81 ms (98.56 / 98.46)** |
| q8_0 KV, default `p_cum=0.3` | 1442.94 ms / 88.01 t/s | 1438.12 ms / 88.31 t/s |
| q8_0 KV, `p_cum=0` fixed width | 1418.02 ms / 89.56 t/s | **1404.41 ms / 90.43 t/s** |

`llama-bench` top-line parity: pp9 284.28 -> 288.25, pp16 484.60 -> 490.58, pp512 1451.49 -> 1452.56 t/s
(multi off -> on).  The old gfx1201 multi trial quoted in `INVARIANTS.md` was not reproduced with the current
wide kernel (`max_waves=9`); the `max_waves=12` variant was slower (fixed-width f16 1293.7/1296.1 vs
1288.5/1289.8 ms) and was reverted.  Same-seed greedy f16 text is identical on/off (`452 chars
sha=02b981f1f8ed`); `test-logits-width-probe` PASS (worst maxdiff 0, covers W1..8; multi is exact by
construction and covered by the text hash + census).

### Lead 1 closure: fused gate+up+SwiGLU is low-value

In the n=64 generation window the SwiGLU GLU kernel itself is ~1.6 ms (+ ~1.6 ms of its q8_1-fused form) out of
585 ms of generation kernels (~0.5 %), so fusing the epilogue into the few-row WMMA kernel is not worth the
kernel complexity.  The multi launch already removes the duplicate `src1` quantise/launch for gate/up.

### Lead 2 correction: q8_0 is already staging; pre-growing the arena is not the lever

`fattn_stage_try_get` logs the "a staged FA op is running inside a graph capture ... reads the K/V cache
natively" warning on the **first capturing call regardless of whether the arena already fits**.  On this model
the arena grows to 16 MiB during prefill (`FA_STAGE ... alloc=16.0 MiB`) while the per-layer request is ~9 MiB
(full `n_ctx` K+V), so the W16 verify/draft requests are served from it.  The q8_0 profile shows
`dequantize_block_q8_0_f16` running 2x per FA op (1606 calls for 803 FA ops) — staging conversion is active,
not bypassed.  `GGML_CUDA_GRAPH_MAX_TOKENS=8` (no capture at width 16) did not improve q8 (default 88.68 vs
88.64 t/s; fixed-width 89.21 vs 89.56).  The real q8 cost is the per-step conversion over the full `n_ctx`
extent plus q8 KV writes (FWHT) and native q8 FA kernels.

Related baseline caveat: f16 KV is a genuine config win, but the temp-1.0 quick arm's +11 % is partly workload
divergence from greedy drafting (`LLAMA_DFLASH2_P_CUM=0.3` produced 175 vs 192 draft tokens).  At fixed
width (`p_cum=0`) f16 still wins 1317 vs 1419 ms (~7.8 %); plain `llama-bench` tg128 is only +1.5 %
(37.28 vs 36.74 t/s; d4096 36.65 vs 36.12).  Note: exporting `TEMP=0` into the child breaks ROCm
(`hipStreamCreateWithFlags` OOM); `scripts/quick.sh` now passes `env -u TEMP` to the child.

### Lead 3 / 4 notes (not implemented)

- Kernel-gap trace: one-time first-capture gap (~4 ms f16), a recurring ~1.1 ms/step gap between draft/batch
  prep and `ggml_cuda_ain_batch_kernel` (the draft-lattice D2H/sync boundary), and ~0.3 ms/step around
  `softcap -> ain_batch`; the many ~4 us inter-kernel gaps are profiler/dispatch overhead.  Still ~2 ms/step
  of host/sync headroom, but the path is the draft/target round-trip rather than a single sampler knob.
- Ported nothing from ruuts' MIT `github.com/ruuts/muse-glimmer-1.5-r9700` yet (their `0001` contains the same
  `2xint2` hunk as our `0001`, plus the larger Q4KW in-place repack + coalesced INT32-WMMA decode/prefill,
  custom FA, norm Q8_G256 producer and top-k).  That remains the route to the 520-567 GB/s GEMM target and the
  next multi-session task; it must stay a WIP numeric arm until KLD/greedy gates and a maintainer decision.

### Revised next leads

1. Port ruuts' Q4KW in-place repack + coalesced decode kernel as a WIP opt-in numeric arm, starting with
   repack + decode (T=1..32) on the Glimmer shapes and its KLD/greedy/width gates.
2. Narrow the q8_0 FA staging conversion to the rows actually attended (SWA 2048 / current `n_kv` instead of
   full `n_ctx`) to close the remaining q8-vs-f16 gap without extra VRAM.
3. Draft-lattice D2H/sync (~1.1 ms/step) and host round-trip profiling on the spec path.
4. Their FP16-WMMA prefill (pp512 1452 -> ~1800 target) after the decode repack lands.

## Session 2026-12-29 (r686), part 3 — Q4KW prefill port (opt-in numeric arm)

Port of the MIT `q4kw-rdna4.cuh` kernels from `ruuts/muse-glimmer-1.5-r9700` (their `0001` also contains the
same `2xint2` hunk as our `0001`): lazy in-place Q4_K 16-row repack before graph capture, pure-INT32 Q8_G256
WMMA decode (`T<=32`), 128x128 FP16-WMMA cooperative prefill (`T>32`), and fused gate+up+SwiGLU prefill/decode.
The whole snapshot is `patches/2026-12-29-q4kw-prefill-optin.patch` (cumulative on r686: `0001` + `0002` +
Q4KW WIP).  It is **opt-in and default OFF**: `GGML_CUDA_Q4KW=1` enables it; `GGML_CUDA_Q4KW_GLU=0` and
`GGML_CUDA_Q4KW_CACHE=0` are A/B kills.  Only RDNA4 + Q4_K weights with `ne0 % 256 == 0`, `ne1 % 16 == 0`, F32
src1/dst and contiguous operands are repacked; `token_embd`/non-MUL_MAT weights are blocked.  Guards were added
so the delivery's stock fusions never read a repacked layout: dense pair (`mul_mat_q_pair`), few-row multi,
row-concat, dual-output, `GLU -> MMQ down` and the `unary(sigmoid) -> MUL -> matmul` Q8_1 path (that one skipped
writing the F32 activation the Q4KW matmul reads).  The activation cache is reset per graph and kept only across
consecutive repacked MUL_MATs (Q/K/V and gate/up), invalidated after any other node/fused group; cache on/off
width-probe hashes are identical (`4c05a2d148849102`), confirming no stale reuse.

### Measurements (idle 1x R9700, current r686 + `0001` + `0002`, f16 KV)

| arm | baseline | `GGML_CUDA_Q4KW=1` |
|---|---:|---:|
| `llama-bench pp512` (clean interleaved r5) | 1438.4 / 1453.3 ±1.3 t/s | **1752.8 / 1753.2 ±1.2 t/s** (+20.6 % .. +21.9 %) |
| `llama-bench pp2048` (earlier clean r3) | 1409.6 ±11.0 t/s | **1702.8 ±15.7 t/s** (+20.8 %) |
| `llama-bench pp16` | 478.5 ±48.8 t/s | 495.9 ±33.0 t/s (+3.6 %) |
| quick 4867-token prompt | 3480-3510 ms / 1387-1398 t/s | **2950-2997 ms / 1624-1650 t/s** (-15.2 % prompt time) |
| quick default temp 1.0 eval (128 tok) | 1278-1286 ms / 98.75-99.33 t/s (mean acc 4.23) | **1254-1274 ms / 99.70-101.25 t/s** (mean acc 4.06) |
| quick default total prompt+eval | ~4790 ms | **~4212 ms (-11.5 %)** |
| `llama-bench tg128` (plain T=1) | 37.31 ±0.00 t/s | 36.13 ±0.01 t/s (**-3.2 %**; before cache 34.96 / -6.3 %) |

Baseline pp512 varied 1372-1453 t/s across the session with the box's power state (Q4KW read 1641 earlier, 1753
at 237 W); the last interleaved pair is the table above.  Quick default acceptance differs because the temp-1.0
draft diverges after the q4kw numeric change (gen tokens 208 vs 175), so the decode eval comparison is partly
workload; fixed `p_cum=0` also read Q4KW ~3 % faster before the cache change (1250 vs 1292 ms).

### Numeric / purity

- Prefill-logit KLD gate (family-switch mode, Glimmer Q4_K_XL, `--ctx 2048 --chunks 3 --ub 2048`,
  `--ab "GGML_CUDA_Q4KW=0"` vs `--candidate-env "GGML_CUDA_Q4KW=1"`): **mean KLD 0.000044, same-top-p 99.609 %**
  (control same-kernel `-ub 256` 0.000340 / 99.251 %; base PPL 7.8166, control PPL 7.8221) — **PASS** within
  rounding tolerance.  This exercises the FP16-WMMA prefill path; the Q8_G256 decode path still owes a
  decode-width numeric gate before any default.
- Same-seed greedy f16 text is identical to baseline (`452 chars sha=02b981f1f8ed`); `test-logits-width-probe`
  PASS (worst maxdiff 0, all W1..8 on the Q4KW family).
- Not promoted: default OFF, no delivery block, no TODO handle.  The T=1 decode regression means it is a
  prefill/opt-in arm, not a default candidate yet.

### Next leads (prefill + remaining decode)

1. Tune the Q4KW decode path for T=1..8 (or fuse QKV+gate multi-projection as ruuts does) to remove the
   remaining ~3 % plain-tg regression; the activation cache already recovered ~2.6 points.
2. Run a decode-width KLD gate (`--ub` small / a scored decode-width point) on the Q8_G256 arithmetic before
   any default decision; a maintainer promotion decision is also required for a numeric family switch.
3. Re-test the `q8_0` FA staging row-extent idea (copy only attended rows, not full `n_ctx`) and draft-lattice
   D2H/sync from part 2 after the prefill work.

## Reproduction / tools

All commands pin `HIP_VISIBLE_DEVICES=0`, never run benchmarks in parallel, and `llama-cli` always gets
`--single-turn` (scripted output also `--no-display-prompt`).  `llama-bench`/`llama-cli` model paths above.

```bash
# target-only pp16 and pp16 at depth 4096 (alternate base vs r584 two or three times)
HIP_VISIBLE_DEVICES=0 ~/llama.cpp/build-base/bin/llama-bench   -m /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf   -p 16 -n 0 -r 20 -fa on -ctk q8_0 -ctv q8_0
HIP_VISIBLE_DEVICES=0 ~/llama.cpp/build-base/bin/llama-bench   -m /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf   -p 16 -n 0 -d 4096 -r 10 -fa on -ctk q8_0 -ctv q8_0

# reporter quick arm (base via BIN=~/llama.cpp/build-base/bin/llama-cli)
BIN=/home/stew675/llama.cpp/build-rocm/bin/llama-cli   ./scripts/quick.sh r584-new

# width purity / op correctness
HIP_VISIBLE_DEVICES=0 ~/llama.cpp/build-rocm/bin/test-logits-width-probe   /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf   /home/stew675/llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt 256 512
HIP_VISIBLE_DEVICES=0 ~/llama.cpp/build-rocm/bin/test-backend-ops test -o MUL_MAT   -p 'type_a=(q4_K|q5_K|q6_K|iq4_nl)'
```

Kernel profile (bounded run; write output under /tmp, not a huge repo artifact):

```bash
mkdir -p /tmp/prof-r584 && cd /tmp/prof-r584
HIP_VISIBLE_DEVICES=0 rocprofv3 --kernel-trace --output-format csv -o r584 --   /home/stew675/llama.cpp/build-rocm/bin/llama-bench   -m /llm/models/Glimmer-1.5/30B/Q4_K_XL/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf   -p 16 -n 0 -r 2 -fa on -ctk q8_0 -ctv q8_0
```

Useful existing helper scripts: `scripts/quick.sh` (copy of the predecessor's quick592n),
`archive/work/issue-592/scripts/bench592.sh` and `bench592v.sh` for the 512-token / reporter arm.

## Rules / handoff

- This is **experimental work only**: never apply anything from `wip/` to the fork or delivery, and do not file a
  TODO item without the maintainer's explicit approval (AGENTS.md).  A validated fix is promoted into an existing
  block (or a new block only with maintainer approval) with the relevant gates (`scripts/validate-set.sh`,
  width probe, `MUL_MAT`, same-seed greedy text, prefill-logit/KLD, and gfx1100/gfx1151 checks as applicable).
- Keep every hypothesis measurement first: same-seed greedy text / acceptance and op-level or kernel-level timing
  before any end-to-end claim; a green text gate alone cannot see a per-op regression or a decode/verify family
  change.
- No new TODO handle taken; the forward-looking record is this directory.  Close out by moving the campaign to
  `archive/work/` and recording in `WORKLOG.md`/`INVARIANTS.md`/`patches/README.md` when a fix ships.
