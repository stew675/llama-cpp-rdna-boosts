# Correctness-audit campaign handover (next session)

**State after r568 (2026-12-19; released tag `v20-c4b6890f8-r568`, final tree
`22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`; previous release `v20-c4b6890f8-r567` on
commit `d0230968`, tree `0808beb8a4b77cdc90955a557d5dc67ead85b4df`, derived tip `a4a57ac91`):**
A1 (r564), A2 (r567: Q8_0-up fused hc mixer bit-identical to the chain, default ON; `RESOLUTION-A2.md` /
`benchmarks/2026-12-19-hc-mix-q8-exact.md`), A3 (r566: DSV4_HC_PRE/_POST and post+rms kernel bit-identical to
the chain; `RESOLUTION-A3.md` / `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`), A4 (r565 exact path; r555
opt-in revert was a holding action), A7 (r558/r559) and A8 (r556, Option B exact gfx11 dense at r557) are
resolved.  A6 is **RESOLVED at r568** (exact-order GSU1+GSU3 BF16 dense MMB in block `0006` plus the
block-`0000` load-time stderr hint for the `GGML_CUDA_MMB_BF16_LEGACY=1` trade-off; see `RESOLUTION-A6.md`,
`benchmarks/2026-12-19-mmb-bf16-exact-order.md`, `A6-CHECKPOINT.md`); **A5 (`LLAMA_SEQPAR`) remains open**
under `TODO.md` #474.  `README.md` carries the per-item status table; `AUDIT.md` and `AUDIT-r542.md` are dated
snapshots (do not rewrite them).

**r567 container verification (recorded):** `./scripts/build-containers.sh --verify-only` at 2026-12-19 03:52
returned **FAILED — 3/6 present**: `full-rocm-10.2-v20-c4b6890f8-r567` and `rocm-10.2-v20-c4b6890f8-r567` are
MISSING (manifest unknown) and module coverage has no image to grade; moving tags still point at pre-r567 sha256
`8b5885bcffeb`.  The watcher picked up r567 at 03:20; worker-side inspection/retry is needed.  Issue #558 stays
open while A5/A6 remain open.

## Resolution approach — high-fidelity replacement, not disable-by-default

**The preferred resolution for a divergent item is a performant, high-fidelity exact replacement of the
divergent mechanism, made default ON when it is bit-identical (or within rounding with a recorded reason) and
beneficial.**  A revert to opt-in/default-off is a holding action only, not the goal.  Templates: A1 (r564 exact
fused Q6_K hc mixer default ON), A4 (r565 exact INT8-WMMA k-quant routed-expert path default ON, 0.000000 /
100.000 % vs the chain, +5.3 % / +4.9 % pp512/pp2048 over r564 and within ~3.5 % of the old divergent f16
arm), A7 (r558/r559 exact gfx11 routed MMB), A8 Option B (r557 exact gfx11 dense paths default ON).  Reuse the
delivery's existing exact arithmetic/quantizers/WMMA/fragment shims/censuses; keep the old divergent arm behind
its documented opt-in switch if useful, keep an exact fallback switch, and report exactness delta and cost
honestly.  A default over the 0.005 / 98.0 % limits is never acceptable; if exact replacement is infeasible on the
available hardware, stop and ask the maintainer before choosing a fallback.

## A6 redirected — fix BF16 dense MMB, do not fall back

Baseline reproduced at r567 on gfx1201 / ROCm 10.2, Flash-Next GSQ-RCO-IQ3_S pinned point (`--device 0,2
--sm tensor --ctx 8192 --chunks 3 --ub 4096 --extra "-ncmoe 47 -lme 47 --load-mode dio" --pin
"ROCBLAS_USE_HIPBLASLT=0"`): default vs pinned stock (`GGML_CUDA_MMB_BF16_DENSE=0`) = **0.011824 / 96.638 %**
FAIL; `TINY_BF16_XH=0` = 0.012474 / 96.760 %; `TINY_M_BF16=0` = 0.012710 / 96.817 %; `PRODUCER_BF16=0` =
0.011824 (bit-identical to default); census 0/80/0; greedy text identical `638 chars sha=9bd5ee1fc23e`.  Base
file `~/a6-probe/bases/r336-pinned-stock.kld` (PPL 2.7322, sha256 `9c06af09…`).  Any subset left on MMB still
reads ~0.012 KLD, so every BF16 dense GEMM must match the pinned chain.

**What the pinned chain computes (measured):** rocBLAS/TensileLite under `ROCBLAS_USE_HIPBLASLT=0` runs
`Cijk_Alik_Bljk_BSS_BH_MT64x32x8_SE_AMAS2_..._GSU1` for the large-M shapes (`M=512,K=2560` router;
`M=320,K=10240` / `M=10240,K=320` hc mixer; PLE; indexer): `depthU=8, staggerU=32, staggerStrideShift=4,
workGroupMapping=8, GSU1`, **FP32 FMA** (`v_fmac_f32`) on widened BF16 operands with a deterministic StaggerU
order: `nb=K/8` blocks, `P=largest power of two <= nb`, offset_blocks = `(tile & (P/16-1))*16` for M tile
`tile=m/64`, blocks visited cyclically `(kb+offset_blocks)%nb`, and within each 8-K block sequential FMA
`j=0..7`.  Verified bit-identical to rocBLAS on all tested outputs/tiles for `M=512/10240 K=2560`,
`M=320/512 K=10240`, `M=10240 K=320/640/1280`.  Small-M shapes (`M=1,4,24`) use
`MT128x32x16_SE_AMAS0...GSU3` + `Cijk_S_PostGSU3`; `M=128` at N=128 matched GSU1 — confirm the selection boundary
at real T before coding admission.  Activation conversion already matches bit-for-bit (`mmb_f2bf` ==
`__float2bfloat16` RNE on gfx1201).

**Implementation target (block `0006`, own `mmb.cu`; block `0003` owns `mm.cu`):** tiled exact-order FP32-FMA
kernel (one workgroup per 64-row M tile with BN token block, LDS panels, cyclic K-block order per tile,
sequential `fmaf` `j=0..7` per output, F32 output) replacing the BF16 WMMA/tiny default under the pin; decline
small-M GSU3 shapes to stock rocBLAS first (or emulate GSU3 later if the tiny-M win is worth it).  Admission must
only take shapes proven bit-identical; keep `GGML_CUDA_MMB_BF16_DENSE=0` as stock fallback, hipBLASLt-on default
untouched, and existing A/B switches documented/honest (old WMMA/tiny arm only behind explicit opt-in if kept).
Dual goal: **bit-identical (or very close, recorded reason) AND sustain as much of the r336 +30 % pinned prefill
win as possible.**  Measure exact-order FMA tile vs old WMMA and stock rocBLAS with `--lazy-mode off`, interleaved,
never parallel.  If the FMA tile cannot sustain meaningful performance, report the cost and consider emulating
GSU3 rather than silently falling back; any fallback needs maintainer sign-off.

## Files to read first

`AGENTS.md`, `TODO.md` #474, this campaign's `README.md`, `A6-CHECKPOINT.md`, `AUDIT-r542.md`, the resolution
records (`RESOLUTION-A1.md`, `RESOLUTION-A2.md`, `RESOLUTION-A3.md`, `RESOLUTION-A4.md` + `RESOLUTION-A4-EXACT.md`,
`RESOLUTION-A7.md`, `RESOLUTION-A8.md`), and the benchmark records
(`benchmarks/2026-12-18-hc-mix-q6k-exact.md`, `benchmarks/2026-12-18-dsv4-hc-pre-post-exact.md`,
`benchmarks/2026-12-18-moe-kq-f16-exact-default.md`, `benchmarks/2026-12-18-rdna3-mmb-exact-routed.md`,
`benchmarks/2026-12-18-rdna3-mmb-exact-dense.md`, `benchmarks/2026-12-19-hc-mix-q8-exact.md`,
`benchmarks/2026-11-21-mmb-bf16-pinned.md`).

**Environment:** this repo (`~/llama-cpp-rdna-boosts`) holds `patches/` and the records; `~/llama.cpp`
(`rdna-boosts` branch at r567 tip `a4a57ac91`, build with `~/bin/build-llama-rocm`, ROCm 10.2) is where blocks are
amended and rebuilt.  Local models: `/llm/models/Qwen3.8/Flash-Next/GSQ-RCO-IQ3_S/`, `…/GSQ-IQ3_XXS/`,
`…/STEW675-IQ4_NL/`, `/llm/models/Qwen4/35B-A3B/...`.  Remotes: `fingon` (gfx1100), `halo` (gfx1151), each with
`~/llama-scratch` (`build-rocm`) and `~/gate529`; sync source with `rsync -a --no-times` (or touch changed
sources), never overwrite remote build dirs.  Always pin `HIP_VISIBLE_DEVICES` / `ROCBLAS_USE_HIPBLASLT=0`, use
`--lazy-mode off` for performance arms; never run benchmarks in parallel; never push from `~/llama.cpp` or to
upstream.  The gate does not compare ub in `check_base_compat`: always pass `--ub` explicitly and record bases per
point.  A6 base is recorded at `~/a6-probe/bases/r336-pinned-stock.kld`.

## Continuation prompt (fresh session)

```
Continue the correctness-divergence campaign in ~/llama-cpp-rdna-boosts/archive/work/correctness-audit-2026-12-15/
at the r567 checkpoint (release v20-c4b6890f8-r567, tag on d0230968, tree 0808beb8, derived tip a4a57ac91,
delivery main a58c2334). A1/A2/A3/A4/A7/A8 are resolved; A5 is open; A6 is OPEN and REDIRECTED: fix the RDNA4
pinned-mode BF16 dense MMB path (GGML_CUDA_MMB_BF16_DENSE / TINY_BF16_XH / TINY_M_BF16 / SMALL_TILE /
PRODUCER_BF16) with an exact-order FP32-FMA kernel, not a fallback to default-off. Also note r567 container
verify at 03:52 FAILED 3/6 (r567 tags MISSING; worker inspection/retry needed).

Read first: AGENTS.md, TODO.md #474, archive/work/correctness-audit-2026-12-15/README.md, A6-CHECKPOINT.md, HANDOVER.md,
AUDIT-r542.md, RESOLUTION-A1.md, RESOLUTION-A2.md, RESOLUTION-A3.md, RESOLUTION-A4-EXACT.md, RESOLUTION-A7.md,
RESOLUTION-A8.md, benchmarks/2026-11-21-mmb-bf16-pinned.md and benchmarks/2026-12-19-hc-mix-q8-exact.md.

A6 baseline (already reproduced/recorded, base ~/a6-probe/bases/r336-pinned-stock.kld, PPL 2.7322, sha256
9c06af09...): gfx1201/ROCm 10.2, Flash-Next GSQ-RCO-IQ3_S, --device 0,2 --sm tensor --ctx 8192 --chunks 3 --ub
4096 --extra "-ncmoe 47 -lme 47 --load-mode dio" --pin "ROCBLAS_USE_HIPBLASLT=0":
default vs pinned stock (BF16_DENSE=0) 0.011824 / 96.638% FAIL; TINY_BF16_XH=0 0.012474 / 96.760%;
TINY_M_BF16=0 0.012710 / 96.817%; PRODUCER_BF16=0 bit-identical to default; census 0 hipBLASLt-on / >0 pinned /
0 pinned+BF16_DENSE=0; greedy text identical 638 chars sha=9bd5ee1fc23e.

Pinned-chain arithmetic identified: rocBLAS/TensileLite with ROCBLAS_USE_HIPBLASLT=0 uses for large-M shapes
(router M=512,K=2560; hc M=320,K=10240 and M=10240,K=320; PLE; indexer)
Cijk_..._MT64x32x8_SE_AMAS2_..._GSU1 (depthU=8, staggerU=32, staggerStrideShift=4, WGM=8, GSU1), FP32 FMA on
widened BF16 operands, deterministic order per M tile m/64: nb=K/8, P=largest power of two <= nb,
offset_blocks=(tile & (P/16-1))*16, blocks visited cyclic (kb+offset_blocks)%nb, within each 8-K block
sequential FMA j=0..7. Verified bit-identical on many tiles/shapes (M=512/10240 K=2560, M=320/512 K=10240,
M=10240 K=320/640/1280). Small-M shapes (M=1,4,24) use MT128x32x16_SE_AMAS0...GSU3 + Cijk_S_PostGSU3; M=128 at
N=128 matched GSU1; confirm the selection boundary at real T before coding admission.

Goal: implement in block 0006 (own ggml/src/ggml-cuda/mmb.cu; amend block 0003 mm.cu dispatch only if needed) an
exact-order tiled FP32-FMA BF16 dense kernel reproducing that pinned-chain arithmetic (one workgroup per 64-row M
tile, BN token block, LDS panels, cyclic K-block order per tile, sequential fmaf j=0..7 per output, F32 output),
replacing the WMMA/tiny default under the pin. First decline small-M GSU3 shapes to stock rocBLAS (normal
dispatch = exact chain) and only emulate GSU3 later if needed for tiny-M perf. Keep GGML_CUDA_MMB_BF16_DENSE=0 as
stock fallback, hipBLASLt-on default untouched and bit-identical, existing A/B switches documented; old divergent
WMMA/tiny arm only behind an explicit opt-in if kept. Dual goal: bit-identical (or very close/rounding-level with
recorded reason) AND sustain as much of the r336 pinned prefill gain as possible; measure exact-order FMA vs old
WMMA vs stock rocBLAS interleaved with --lazy-mode off, never parallel; report costs honestly, and if FMA cannot
sustain meaningful speed report it before choosing any fallback.

Gates: pinned default vs pinned stock base <=0.005 / >=98.0% (expect 0.000000 / 100.000% for bit-identical);
hipBLASLt-on default vs its old base -0.000000 / 100.000%; census non-vacuity (0 hipBLASLt-on, >0 pinned exact,
0 pinned+BF16_DENSE=0) and honest switch arms; greedy text on reaching shapes; test-backend-ops -o MUL_MAT
(pinned) and any op oracle; test-logits-width-probe pinned P>=4096 on BF16-dense model PASS maxdiff 0; canonical
gate-prefill-logits.sh; update MANIFESTS.md r336 gate row; gfx1100/gfx1151 sync/rebuild check A8 exact defaults
unchanged + greedy text; whole-set all build, validate-set.sh, check-rung-file-sets.py --old v20-c4b6890f8-r567,
check-block-closure.py, check-block-syntax.py, check-shlib-symbols.sh, check-gen-docs.sh, check-gpu-faults.sh.

Records: RESOLUTION-A6.md, A6-CHECKPOINT.md update, benchmark record with exactness table by class/point/arm,
dated WORKLOG entry, INVARIANTS.md new r, GREEDY-PURITY.md relevant sections, DIAGNOSTIC.md/ENVIRONMENT.md
§10.2, MANIFESTS.md, patches/README.md, TODO.md #474, wip/CAMPAIGNS.md, campaign README/HANDOVER. Do not rewrite
dated AUDIT.md/AUDIT-r542.md. Regenerate patches/ and release.json only after source changes, rerun
validate-set.sh, then STOP and ask the maintainer for sign-off before delivery commit/tag/push, fork refresh,
new container worker verification and issue #558 comment (keep #558 open while A5/A6 remain open). Also record
the r567 container verify result (still 3/6 MISSING at 03:52) and keep the A5 item intact.
```

---

## Handoff 2026-12-19 (A6 exact-order progress / performance investigation; 60% context checkpoint)

**State:** delivery repo r567 tree is still clean/unchanged (`patches/`, `release.json` untouched).  A6 source
work is in `~/llama.cpp/ggml/src/ggml-cuda/mmb.cu` (uncommitted); full diff saved as
`archive/work/correctness-audit-2026-12-15/A6-exact-opt-wip.patch`.  See `A6-CHECKPOINT.md` -> "Progress checkpoint
2026-12-19" for full results, exact GSU3 order, gate table and next actions.

**Key results:**
* exact-order GSU1 FP32-FMA kernel (BM64, BN64, BK32; BK64 for K>=8192) is bit-identical to pinned stock:
  KLD 0.000000 / 99.992 % PASS (99.992 % is a base uint16 quantization top-tie artifact; stock-vs-stock reads
  the same; candidate `.kld` byte-identical to base).  Greedy `638 chars sha=9bd5ee1fc23e` all arms.
* exact GSU3 small-M kernel (`M<=64, K>=768, T>64`): reverse-engineered pinned `MT128x32x16_SE_AMAS0_GSU3` +
  `PostGSU3` order (interleaved 16-K blocks `block%3`, each partial sequential fmaf, final `(p0+p1)+p2`),
  bit-identical, 4–10x faster than rocBLAS GSU3; fixes the ~13.7 % small-M fallback cost.
* tiny-M branch bug fixed: old tiny-M branch now only for `!mmb_bf16_dense() || mmb_bf16_legacy()`.
* performance (pinned, prose 5246, `--lazy-mode off`, interleaved 2 rounds): stock 2139 t/s, old WMMA/legacy
  3109 t/s, new exact **2467 t/s (+15.3 % vs stock, -20.7 % vs old WMMA)**.
* near-exact BF16 options tested and all FAIL KLD: rotated WMMA 0.013540 / 96.565 %, `v_dot2_f32_bf16` pair
  dot 0.012987 / 96.597 % (old default 0.011824 / 96.638 %).  Any non-bit-identical summation order is over
  the 0.005 / 98.0 % limits on this model; exact is required.  Both arms are env-gated in the working tree
  (`GGML_CUDA_MMB_BF16_WMMA`, `GGML_CUDA_MMB_BF16_DOT2`) for next-session decision (keep documented A/B or
  drop); `GGML_CUDA_MMB_BF16_LEGACY=1` retains the old divergent arm.

**Pre-GSU3 exact gates already run and recorded in `A6-CHECKPOINT.md` (rerun after final tree):**
hipBLASLt-on default vs old r567 base `r567-hipblaslt-on.kld` 0.000000 / 100.000 % PASS; greedy; width probe
P=4096 PASS maxdiff 0 + hashes identical to stock; `test-backend-ops -o MUL_MAT` 3070/3071 (known f16 case);
census 0/80/0 and legacy arm.  Post-GSU3 exact KLD is 0.000000 / 99.992 %.

**Next:** decide experimental arms, tune/accept exact performance, rerun full A6 gates (including gfx1100/
gfx1151 A8 defaults + greedy), amend block 0006, regenerate patches/release.json, rerun `validate-set.sh`, then
STOP for maintainer sign-off.  Keep A5 open, keep r567 container verify still 3/6 MISSING at 03:52 recorded.

---

## Handoff 2026-12-19 — A6 resolved (historical checkpoint; superseded by the final handoff below)

**State:** A6 source final in `~/llama.cpp/ggml/src/ggml-cuda/mmb.cu` folded into block `0006` (working chain tip
`47d560b6e`); delivery `patches/` and `release.json` regenerated locally (`v20-c4b6890f8-r568`, tree
`799eb649e0413948021df022f75650e5aa17e15d`, derived tip `a8b632f9f`), `validate-set.sh` PASS.  **No delivery commit,
tag or push, fork refresh, container worker verification or issue #558 comment was made** — maintainer sign-off is
the next gate (AGENTS.md authorization stop).

**What landed.**  Exact-order FP32-FMA BF16 dense MMB: `mmb_bf16_exact_kernel` (GSU1 order, 64x128 8x8 128-thread
203-VGPR tile for large grids, 64x64 4x4 below `3*nsm`) and `mmb_bf16_exact_gsu3_kernel` (GSU3 + PostGSU3);
measured admission (`T<=64` declined; `M>64`, `M==64&&T<128`, `K<768` -> GSU1; `M<=64&&K>=768` -> GSU3);
`GGML_CUDA_MMB_BF16_LEGACY=1` keeps the old divergent arm A/B-only; `BF16_WMMA`/`BF16_DOT2` removed.
Pinned KLD 0.000000 / 99.992 % PASS (candidate `.kld` byte-identical to base sha256 `9c06af09...`; stock-vs-stock
identical; 99.992 % base uint16 top-tie artifact); hipBLASLt-on 0.000000 / 100.000 %; legacy arms reproduce
0.011824/96.638 %, `TINY_M_BF16=0` 0.012710, `TINY_BF16_XH=0` 0.012474; census 0/160/0; greedy all arms `638 chars
sha=9bd5ee1fc23e`; width probe PASS maxdiff 0 with stock hashes; `MUL_MAT` 3070/3071; canonical 0.000017 /
99.922 %; remotes gfx1100/gfx1151 A8 -0.000005 / 100.000 % and greedy `922 29c25dbc361b` / `1026 4166b4906a48`
unchanged; whole-set build/validate-set/rung/closure/syntax/shlib/gen-docs PASS.  Performance: stock 2145.1,
exact **2537.4 t/s (+18.3 %; +2.8 % over previous exact 2467.1)**, old WMMA legacy 3109.6 t/s (-18.4 %).

**Track 1 (fast lossy WMMA) closed with ceiling:** every non-bit-identical order reads ~0.013 KLD; exact WMMA
emulation needs 1 of 16 K lanes (16x waste), ~13x slower than scalar FMA since old WMMA is only 1.23x faster
end-to-end.  **Track 2:** exact 8x8 tile reaches 63-70 % of the measured 12.9 TMAC/s FP32 peak (1:4 ALU/FMA ratio
caps ~80 %); 28-shape standalone `diff=0`, 1.27-1.75x pinned rocBLAS.

**Still pending / open:** (1) maintainer sign-off on the local r568 tree before delivery commit/tag/push, fork
refresh, worker verification, issue #558 comment; (2) **A5 (`LLAMA_SEQPAR`) remains open and untouched**, issue
#558 stays open; (3) r567 container verify at 2026-12-19 03:52 still **FAILED 3/6 present** (r567 versioned tags
MISSING; worker inspection/retry needed); (4) the §6 default-on numeric policy / instrumentation recommendations.
**Raw logs:** `~/a6-probe/logs/`, `~/a6-probe/shape-bench.txt`, bases under `~/a6-probe/bases/` (candidate
`new-exact-final.kld` sha256 equals base `9c06af09...`).

---

## Handoff 2026-12-19 — maintainer decision + legacy warning hint design (NEW SESSION NEEDED for release)

**Maintainer decision (2026-12-19, recorded):** keep the **exact-order GSU1+GSU3 path as the default**
(~2537 t/s pinned Flash-Next; bit-identical to pinned stock).  `GGML_CUDA_MMB_BF16_LEGACY=1` is the documented
way to restore the old faster WMMA/tiny-M path (~3109 t/s, +45 % vs pinned stock / +23 % over exact, but
0.011824 / 96.638 % KLD vs pinned stock, over the 0.005 / 98.0 % limits).  The maintainer also asked for a
**load-time WARN hint** when the legacy path would be beneficial speed-wise, telling users how to enable it,
the measured performance benefit and the fidelity trade-off so the choice is deliberate.

**Hint status:** designed, **not yet implemented**.  Proposed implementation (next session):
* Add a load-time check at the end of `llama_model_base::load_tensors` (`src/llama-model.cpp`, block `0000`)
  after placement/load, skipped when `ml.no_alloc` is set (and naturally silenced in fit probes).
* Scan `pimpl->ctxs_bufs` tensors for eligible BF16 dense MMB weights: `type == GGML_TYPE_BF16`,
  `view_src == nullptr`, `ne[2] == 1 && ne[3] == 1`, `ne[0] % 64 == 0`, `ne[1] >= 8` (filters 1-D norms),
  skip `token_embd` names; require e.g. total `>= 8 MiB` so tiny/no-impact models stay quiet.
* Fire only when: `GGML_CUDA_MMB_BF16_LEGACY` is **unset** (suppress if user already chose either arm),
  `GGML_CUDA_MMB` not `0`, `GGML_CUDA_MMB_BF16W` not `0`, `GGML_CUDA_MMB_BF16_DENSE` not `0`,
  `ROCBLAS_USE_HIPBLASLT=0`, and at least one used model device is RDNA4 (unwrapping Meta devices with
  `ggml_backend_dev_is_meta` / `ggml_backend_meta_dev_n_devs/simple_dev`, and parsing `(gfxNNNN)` from
  `ggml_backend_dev_description` >= `gfx1200` — or add a small CUDA backend proc-address hook if preferred).
* Emit one `LLAMA_LOG_WARN` with: number of eligible BF16 dense tensors / MiB, the exact default statement,
  `GGML_CUDA_MMB_BF16_LEGACY=1`, measured pinned Flash-Next benefit (~3110 vs ~2537 t/s; +23 % vs exact,
  +45 % vs pinned stock) and fidelity cost (mean KLD ~0.0118 / same-top-p ~96.6 % vs pinned stock, over
  0.005 / 98.0 % limits).
* Negative tests: no warning with hipBLASLt on, with `BF16_DENSE=0`, with `BF16_LEGACY=0/1`, on a non-BF16-dense
  model, on gfx11; warning present by default on the Flash-Next pinned point.  Note `llama-cli` default
  `params.verbosity = LOG_LEVEL_ERROR` (1) filters library WARN (2) unless `-lv 2`; decide in the new session
  whether to document `-lv 2` or emit via the common/stderr channel so it is visible without `-lv` (task said
  "warning level message"; check visibility explicitly on `llama-cli`, `llama-perplexity`, `llama-server`).
* Amend the owning block(s) (llama-model.cpp is currently block `0000`; if a backend proc hook is added it is
  block `0006`), regenerate `patches/` + `release.json` (r568), rerun `validate-set.sh` and the hint tests, update
  `DIAGNOSTIC.md`/`ENVIRONMENT.md` §10.2, `patches/README.md`, `INVARIANTS.md` r568, `MANIFESTS.md`,
  `GREEDY-PURITY.md`, `TODO.md` #474, `WORKLOG.md`, `README.md`, campaign docs.
* Then **STOP for maintainer sign-off** before any delivery commit/tag/push, fork refresh, container worker
  verification or issue #558 comment.  **A new session is recommended** to finish the hint, re-gate and run the
  release sequence cleanly (this session is at the 75 % context checkpoint).

**Current local state at this checkpoint:** `~/llama.cpp` (`rdna-boosts`) tip `47d560b6e`, block `0006` amended
with the exact-default source, clean working tree; delivery `patches/`/`release.json` regenerated locally as
`v20-c4b6890f8-r568` (tree `799eb649e0413948021df022f75650e5aa17e15d`, derived tip `a8b632f9f`) and committed as a
WIP checkpoint; **no tag/push/fork refresh/container worker action/#558 comment**.  r567 container verify at 03:52
still 3/6 present (r567 versioned tags MISSING, worker inspection/retry needed).  **A5 remains open and untouched.**


---

## Handoff 2026-12-19 — A6 hint implemented, r568 cut (release-ready)

**State:** exact-order GSU1+GSU3 BF16 dense MMB remains the default (block `0006`); the maintainer-requested
load-time hint is implemented in `src/llama-model.cpp` (block `0000`) and folded into the same r568 release.
Final delivery tree `22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`, `release.json`
`v20-c4b6890f8-r568` (20 official + 1 temporary = 21 default, 0 optional).  Block `0006`'s commit message also
carries the r568 exact-order note.

**Hint.**  `llama_model_base::load_tensors` (after a real load; `no_alloc` fit probes return before it) scans
for eligible BF16 dense MMB weights (`GGML_TYPE_BF16`, `view_src == nullptr`, 2-D, `K % 64 == 0`, `M >= 8`,
`token_embd` skipped, non-host buffer whose device unwraps to RDNA4 via the `(gfxNNNN)` description token) and,
when `ROCBLAS_USE_HIPBLASLT=0`, `GGML_CUDA_MMB`/`BF16W`/`BF16_DENSE` are not disabled and
`GGML_CUDA_MMB_BF16_LEGACY` is unset, totals >= 8 MiB -> one `warn:` line on **stderr** naming the count/MiB
(full 2-device Flash-Next pinned load: 340 tensors / 1449.4 MiB), the exact default,
`GGML_CUDA_MMB_BF16_LEGACY=1`, the measured ~3110 vs ~2537 t/s benefit (+23 % vs exact, +45 % vs pinned stock)
and the ~0.0118 KLD / ~96.6 % same-top-p cost (over 0.005 / 98.0 %).  Stderr is deliberate: `llama-cli` default
verbosity (`LOG_LEVEL_ERROR`) filters `LLAMA_LOG_WARN`; `common/arg.cpp` uses this channel for notices that must
be visible without `-lv`.  Tested visible in `llama-cli`/`llama-perplexity`/`llama-server` and on a 2-device
`-sm tensor` Meta setup; silent on hipBLASLt unset/`=1`, `BF16_DENSE=0`, `BF16_LEGACY=0|1`, `GGML_CUDA_MMB=0`,
`GGML_CUDA_MMB_BF16W=0`, `-ngl 0`, Qwen3.5-4B Q8_0 and both gfx11 remotes.

**Verified on final tree.**  Pinned KLD 0.000000 / 99.992 % PASS; canonical 0.000017 / 99.922 % PASS; greedy
pinned local `638 chars sha=9bd5ee1fc23e` (extraction clean with hint present); remotes `fingon`/`halo` synced +
rebuilt: A8 Q5_0 -0.000005 / 100.000 % PASS both and greedy `922 29c25dbc361b` / `1026 4166b4906a48` unchanged,
hint absent on both; whole-set `all` build rc 0; `validate-set.sh` PASS; rung 0 unexplained / 4 new env reads;
closure 0; syntax 66; shlib 16/16; gen-docs OK; GPU journal clean for our windows.  **A5 (`LLAMA_SEQPAR`) remains
open and untouched; issue #558 stays open.**  r567 container verify at 03:52 was 3/6 MISSING; r568 containers are
built by the `radiance` watcher after the tag and need `scripts/build-containers.sh --verify-only`.


---

## Handoff 2026-12-19 — A5 (`LLAMA_SEQPAR`) preparation (fresh session)

**State:** delivery is at `v20-c4b6890f8-r568` (tag on `925a8145`, release-actions on `d919d324`, tree
`22c63e23e9cc4595624eac1f8581c36ef3354720`, derived tip `2601c33a0`, fork refreshed).  **A1, A2, A3, A4, A6, A7,
A8 are resolved and released; A5 is the sole remaining Tier A item.**  No A5 source change has been made.  The
r568 baseline and first experiment are recorded in `A5-CHECKPOINT.md` (raw gate log
`A5-baseline-261219.log`).

**Baseline result that changes the plan.**  On the r568 exact-default chain, the old A5 numbers are superseded:
at the gate point (Flash-Next GSQ-IQ3_XXS, 2 devices `-sm tensor -ncmoe 47 -ot per_layer_token_embd.*=CPU`,
`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`, ub512 ctx512 ch40) the **F32 gather wire**
(`LLAMA_SEQPAR_GATHER_BF16=0`) is **bit-identical to `LLAMA_SEQPAR=0`** (-0.000000 / 100.000 %), while the
shipped **BF16 wire** is **0.012732 / 96.461 %** (over 0.005 / 98.0 %) and the same-kernel `-ub 256` control is
0.010572 / 96.863 %.  At `ub=2048`/ctx2048/ch10 F32 wire reads **0.000000 / 99.990 %**.  So the likely resolution
is to make the exact F32 wire the default (keep the BF16 wire as the opt-in A/B lossy arm), verify across the
matrix, and recover/measure the ~4 % wire cost.  Current throughput (r568, p31500 ub4096, 2 runs):
OFF 2238.2/2313.8, F32 2441.6/2477.5, BF16 2550.8/2554.9 t/s — F32 is **+8.1 % over OFF**, ~3.8 % below BF16.
Recorded r568 bases/sha256 and full numbers are in `A5-CHECKPOINT.md` §2.

## Continuation prompt (fresh session — A5)

```
Continue the correctness-divergence campaign in ~/llama-cpp-rdna-boosts/archive/work/correctness-audit-2026-12-15/
at the r568 checkpoint (release v20-c4b6890f8-r568, tag on 925a8145, tree 22c63e23e9cc4595624eac1f8581c36ef3354720,
derived tip 2601c33a0, delivery release-actions commit d919d324, fork rdna-boosts refreshed to 2601c33a0).
A1/A2/A3/A4/A6/A7/A8 are resolved; A5 (LLAMA_SEQPAR, sequence-parallel prefill) is the sole remaining Tier A item
and is OPEN. Resolve it in the campaign's preferred shape: a performant, at-or-near-exact (ideally bit-identical)
default-ON path that does not give up the sequence-parallel speed-up — not a default-off holding action.

Read first: AGENTS.md, TODO.md #474, archive/work/correctness-audit-2026-12-15/README.md, A5-CHECKPOINT.md (r568 baseline
and the F32-wire finding), HANDOVER.md, AUDIT.md §A5, AUDIT-r542.md (A5 row), benchmarks/2026-11-15-seqpar.md,
benchmarks/2026-12-19-mmb-bf16-exact-order.md, the resolution records RESOLUTION-A1.md, RESOLUTION-A2.md,
RESOLUTION-A3.md, RESOLUTION-A4-EXACT.md, RESOLUTION-A6.md, RESOLUTION-A7.md, RESOLUTION-A8.md, scripts/gate-seqpar.sh,
scripts/gate-prefill-logits.sh, src/models/qwen4exp.cpp (qwen4exp_seqpar_enabled, build graph sp_wire/sp_gather/
sp_scatter), ggml/src/ggml-backend-meta.cpp (all_gather_token_axis/reduce_scatter/token scatter), ggml/src/ggml-cuda/
ggml-cuda.cu (seqpar CE/declines), ggml/src/ggml-cuda/allreduce-hip.cu (ar_ce_all_gather_raw), ENVIRONMENT.md §21,
DIAGNOSTIC.md §21, INVARIANTS.md r291/r485/r482/r296/r470, GREEDY-PURITY.md §46/§92, MANIFESTS.md gate 12.

r568 baseline (already measured 2026-12-19; raw log A5-baseline-261219.log; bases recorded in
~/.cache/rdna-boosts/gates/ — do NOT re-record them on a candidate tree):
- gate command: ./scripts/gate-seqpar.sh --record -> PASS rc 0 on r568.
- Model /llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf,
  HIP_VISIBLE_DEVICES=0,1, -sm tensor -ncmoe 47 -ot per_layer_token_embd.*=CPU, MOE_EXPERT_HEATMAP=load,
  ROCBLAS_USE_HIPBLASLT=0 (exported by the gate).
- OFF text 91ef8940d66e; ON default BF16 text 80e0fa129344; relaxed-tensor == ON; inertness layer 3205db133b1d,
  belowmin 91ef8940d66e.
- vs OFF base at ub512 ctx512 ch40: same-kernel -ub256 control 0.010572 / 96.863 %; F32 wire
  (LLAMA_SEQPAR_GATHER_BF16=0) -0.000000 / 100.000 % (bit-identical); BF16 wire default 0.012732 / 96.461 %;
  round-only control (GGML_SEQPAR_GATHER_ROUND=1) same 0.012732 / 96.461 %.  ub2048/ctx2048/ch10 F32 wire:
  0.000000 / 99.990 %.  F32-wire ablations (FUSED_HC_MIX=0, FUSED_DSV4_HC_PRE=0, POST=0, GGML_CUDA_MMB=0,
  DISABLE_FUSION=1, SHEXP_FIRST=0) all keep the same bit-identical result.
- Throughput (r568, llama-bench -n 0 -b 4096 -ub 4096, interleaved, never parallel): p31500 OFF 2238.2/2313.8,
  F32 2441.6/2477.5, BF16 2550.8/2554.9 t/s; p8192 OFF 2424.4/2460.2, F32 2639.9/2666.8, BF16 2763.9/2774.6 t/s.
  F32 is +8.1 % over OFF and ~3.8 % below the lossy BF16 arm.
- Recorded bases in ~/.cache/rdna-boosts/gates/ (filenames in A5-CHECKPOINT.md §2): OFF gate base sha c8464a0f,
  control-ub256 sha e4d70140, ub2048-ch10 sha 826b56e7.

Goal / plan:
1) Establish that the F32 gather wire is exact across the matrix (not just the gate point): 2 devices
   ub512/1024/2048/4096, ctx/chunks variations, 3 devices -sm tensor (reduce-scatter declines at 3 ranks; gathers
   over N peers), LLAMA_SEQPAR_RS=0 vs 3, -sm relaxed-tensor, GGML_CUDA_ALLREDUCE=auto and ce; qwen4exp models
   (Flash-Next GSQ-IQ3_XXS, GSQ-RCO-IQ3_S, IQ4_NL/STEW675-IQ4_NL, Qwen4-35B-A3B UD-Q4_K_XL/IQ4_XS/Q8_0).
   LLAMA_SEQPAR=0 must remain bit-identical to r568.  If any point still diverges with F32 wire, isolate the
   T-dependent op (fused HC/DSV4, MMB exact paths, shared-expert/norm dispatch) and make it width-independent or
   gather before it.
2) Flip the default so the exact F32 wire ships: src/models/qwen4exp.cpp sp_wire (the LLAMA_SEQPAR_GATHER_BF16
   line is currently in block 0012; confirm ownership with grep in patches/ and keep block closure; comm/meta
   gather lines live in block 0016 — amend the owning block(s), never add/renumber a block without maintainer
   approval).  Keep LLAMA_SEQPAR_GATHER_BF16=1 as the opt-in lossy A/B wire with GGML_SEQPAR_GATHER_ROUND=1 as
   its control; keep LLAMA_SEQPAR platform default and the floor of 17 untouched; do not change decode/verify.
3) Measure and, if worthwhile, recover the ~4 % BF16-wire gap without restoring rounding (copy-engine gather
   chunking/overlap/vectorisation; GGML_SEQPAR_CE_GATHER / GGML_SEQPAR_GATHER_CHUNK).  Re-measure OFF/F32/BF16
   interleaved at p8192 and p31500, ub4096, 2 and 3 devices, auto and ce, plus llama-batched-bench -npl 1,4,8
   (and MTP if reachable).  Report honestly; never trade exactness back for the wire speed.
4) Re-cut the gate: scripts/gate-seqpar.sh currently treats BF16 as the shipped default (arms 3a/3b) and expects
   the family-switch calibration; after the flip make the default arm compare against OFF (absolute limits, expect
   0.000000/99.990-100.000 %) and keep the BF16 wire its own opt-in round-only control.  Update MANIFESTS gate 12,
   ENVIRONMENT.md/DIAGNOSTIC.md §21, GREEDY-PURITY.md §92 + new entry, INVARIANTS.md new r569, patches/README.md,
   TODO.md #474, README.md, WORKLOG.md, campaign RESOLUTION-A5.md/A5-CHECKPOINT.md/HANDOVER.md/README.md,
   wip/CAMPAIGNS.md; benchmarks record; issue #558 comment (keep #558 open until A5 is resolved and released).
5) Gates on the final tree: gate-seqpar.sh, gate-prefill-logits.sh on the A5 points + canonical, whole-set all
   build, validate-set.sh, check-rung-file-sets.py --old v20-c4b6890f8-r568, check-block-closure.py,
   check-block-syntax.py, check-shlib-symbols.sh, check-gen-docs.sh, check-gpu-faults.sh; if touching the comm/meta
   gather path also its gates (gate-q8ce-single.sh/module checks as applicable).  Regenerate patches/ and
   release.json only after source is final (next revision r569), then STOP for maintainer sign-off before
   delivery commit/tag/push, fork refresh, container verification and issue #558 comment.

Record keeping: campaign records are wip-only, never applied; amend the owning delivery block(s) in ~/llama.cpp,
regenerate via scripts/make-patches.sh + scripts/make-release.sh from the canonical chain, and keep A6's
load-time hint and all other resolved items untouched.  ALWAYS ask before creating/renumbering a delivery block;
maintainer sign-off is required before any release commit/tag/push/fork refresh/container publish/issue comment.
```

---

## Handoff 2026-12-19 — A5 resolved, r569 local tree ready for maintainer sign-off (NEW SESSION for release actions only)

**State.** All Tier A audit items A1-A8 are now resolved (A5 at r569).  Local delivery tree is
`v20-c4b6890f8-r569` (`release.json`: base `c4b6890f8`, derived tip `617e05cec`, tree
`416d7fddd6d26a52b2faab1138f8a5f9c68ac614`; local working chain tip in `~/llama.cpp` is `08065618b`, same tree;
blocks `0000` + `0006` + `0012` amended; `patches/` regenerated; `validate-set.sh` PASS).  **No delivery commit,
tag, push, fork refresh, container publish or issue #558 comment has been made** — maintainer sign-off is the
next gate (AGENTS.md authorization stop).

**What landed.** Exact F32 seqpar gather wire default ON in block `0012` (`LLAMA_SEQPAR_GATHER_BF16=1` stays the
opt-in lossy A/B arm with `GGML_SEQPAR_GATHER_ROUND=1` its control); block `0000` `ggml_mul_mat_set_full_tokens`
(full batch token count in op_params[2]); block `0006` `ggml_cuda_mmb_supported_mm` reads it for its token-count
floors; block `0012` marks the shared-expert gate under seqpar.  `LLAMA_SEQPAR` platform default and floor 17
untouched; decode/verify unchanged.  Exactness matrix: 0.000000 / 99.990-100.000 % on every point (Flash-Next
IQ3_XXS ub512/1024/2048/4096, ctx2048 ch10, 3 devices, RS=0, relaxed-tensor, ce, IQ3_S/IQ4_NL/STEW675; Qwen4
UD-Q4_K_XL ub512/1024/2048, UD-IQ4_XS, Q8_0 3 dev), greedy text OFF = default F32 (`91ef8940d66e` Flash-Next,
`f6dca7b22ebd` Qwen4), BF16 opt-in `80e0fa129344`.  Per-site BF16 explored and declined (attention 0.012924, FFN
0.012326, both 0.012732 KLD).  Performance: F32 default +8.8-9.0 % over OFF on 2 devices (auto/ce) and +4.3-5.4 %
on 3, 4.1-4.8 % (2 dev) / 7.1-7.3 % (3 dev) below BF16; batched `-npl 1,4,8` prefill +5.4/11.0/11.4 %, decode
flat.  The remaining ~4 % link gap is the new wip-only campaign `archive/work/seqpar-gather-overlap/` (overlap; structural
byte ideas included; PEER trade declined per r165; no xGMI/NVLink).

**Gates run on the final tree.** `scripts/gate-seqpar.sh` re-cut PASS (`A5-final-261219.log`),
`gate-prefill-logits.sh` canonical 0.000017 / 99.922 % PASS + A5 matrix points (`A5-matrix-261219.txt`), whole-set
`all` build rc 0, `validate-set.sh` PASS, `check-rung-file-sets.py --old v20-c4b6890f8-r568` 0 unexplained,
`check-block-closure.py` 0, `check-block-syntax.py` 66, `check-shlib-symbols.sh` 16/16, `check-gen-docs.sh` OK,
`check-gpu-faults.sh` clean.  Comm/meta gather code untouched, so q8ce/module gates not owed.

**Next (after maintainer sign-off).** Commit the delivery repo changes (source record docs + regenerated
`patches/`/`release.json` + `scripts/gate-seqpar.sh` + new campaign), tag `v20-c4b6890f8-r569`, push delivery main,
run `scripts/fork-refresh.sh --build --gates --push` (personal fork only, never upstream), let the `radiance`
container watcher build the tag then run `scripts/build-containers.sh --verify-only` (r567/r568 container history
noted in WORKLOG), post the issue #558 A5 summary (keep #558 open until A5 is released), and verify the release
tag/fork tip `617e05cec`/tree `416d7fdd…`.  Then the remaining `TODO` #474 items are the policy/record work only.

