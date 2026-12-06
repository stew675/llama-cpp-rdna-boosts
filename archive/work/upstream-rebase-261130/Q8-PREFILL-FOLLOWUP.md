# `TODO` #403 — the typed-instance port's `q8_0` prefill loss: measured, localised, **CLOSED** (2026-12-06)

**Status: CLOSED (2026-12-06, records-only -- no delivery patch changed, so this cut no release).**  The loss the D104 landing recorded is **real and unchanged** (1.08-1.10x on
two shapes), it is now **localised to the generated machine code** rather than left as "unexplained", and the
instance-set removal the row also owned is **decided NOT to be done** (build-time only, risk > gain — §4).  Read this
with [`D104-PORT.md`](D104-PORT.md) ("the S9 read"), [`DECISIONS.md`](DECISIONS.md) D104 and `LEDGER.md` `A159`.

**Why the row existed.**  D104 re-expressed the delivery's FA code inside upstream 94a1e4b72's typed-instance
mechanism, and `AGENTS.md` rule 13 forbids re-expressing delivery code without a measured A/B.  That A/B was **not
neutral** (134-shape matrix: 6 shapes >2 % slower) and it had **no same-day control build**, so the honest state at
the landing was "unexplained".  The row's first step was therefore to record exactly that control.

## 1. The same-day control (step 1 of the row)

Both trees rebuilt on 2026-12-06 in the **one warm source path** (`~/llama-scratch`, the `scripts/scratch-tree.sh`
configure: ROCm `/opt/rocm-10.2.0-gfx120X`, `GPU_TARGETS=gfx1201`, Release, ccache; `test-backend-ops` target only),
one device (`HIP_VISIBLE_DEVICES=0`, R9700 / gfx1201), runs **alternated A/B x3** so a clock/thermal drift cannot load
onto one arm:

| arm | tree | what it is |
|---|---|---|
| **A** | `2ab780e9b` | the campaign's own pre-port control — the r383 FA structure (`DECL_FATTN_TILE_CASE_TYPE`, runtime-typed mma instance).  Rebuilt today. |
| **B** | `e2abacd0e` | the current release tree (r441), the D104 typed instances |

Command (both arms, 134 result lines = 133 unique shapes, one shape is listed twice):

```
HIP_VISIBLE_DEVICES=0 ./bin-<ARM>/test-backend-ops perf -o FLASH_ATTN_EXT -b ROCm0 \
    -p 'hsk=(128|256),hsv=(128|256),nh=(8|2)'
```

B's own console has 155 lines / 152 unique shapes: the newer base's `test-backend-ops` adds shapes and a
`mask_padded` field.  Comparison normalises that field away and intersects on the shape parameters; 133 shapes are
common.

**Control verdict — the recorded baseline was sound.**  A today vs the campaign's 2026-11-30 baseline
(`~/.cache/rdna-boosts/gates/a159/fa134-baseline-2ab780e9b.txt`): **124 of 133 shapes within +-2 %**, 8 faster, 1
slower (worst 1.039x, best 0.919x).  The box's day-to-day state is worth ~±3-4 % on this matrix, i.e. the original
single-run baseline could not have manufactured a 10 % reading.

## 2. The A/B today (`fa134-ab-261206.tsv`, committed beside this file)

**B (current) / A (pre-port), 133 common shapes:**

| | count |
|---|---|
| current tree faster > 2 % | **49** (best **0.798x**, a 20 % win) |
| within ±2 % | 66 |
| current tree slower > 2 % | 18 (worst 1.182x) |

Per K/V type (ratio B/A): `f16` n=70, best 0.798, median 0.991, 28 faster / 6 slower — the wins are f16 prefill at
hsk 256/128, exactly as the S9 read said.  `q8_0` n=57, best 0.929, median 0.997, 19 faster / 12 slower.  `bf16` n=3
and `q4_0` n=3, median 1.012 / 1.008 (noise).

**Two loss classes, and only one of them is a signal.**

* **NOT a signal — the hsk 128, `q8_0`, `nb` 1/4 shapes** (matrix ratios 1.182 / 1.167 / 1.133 / 1.109).  These are
  87-116 us ops and **both** arms scatter: the current tree's own 3-run spread on them is 15-19 %, and a focused
  rerun *reverses* the ordering (`[5,1] nb=4`: matrix A 93.66 / B 106.08 us, focused A 116.31 / B 106.46 us).  Do not
  quote a matrix ratio on these shapes; if one is ever wanted, use `scripts/textbasin.sh`-style repetition, not one
  matrix pass.
* **A signal — `q8_0`, hsk 256, GQA 8 (nh=2, `nr23=[8,1]`), kv 32768, `nb` 1024/2048.**  Focused reruns (two shapes
  per run, alternating, 3x each) are tight to <1 %:

| shape | pre-port A (ms) | current B (ms) | ratio |
|---|---|---|---|
| nb=1024 | 14.013 / 14.093 / 14.112 | 15.243 / 15.192 / 15.308 | **1.082x** |
| nb=2048 | 26.944 / 26.613 / 26.889 | 29.508 / 29.628 / 29.602 | **1.101x** |

That is the row's own number (1.08x / 1.10x at D104) reproducing on today's tree over a year-proof spread, in the
*opposite* sense to "the upstream form is better": the delivery's **pre-port** form is the faster one here, and it is
the slower one on ~50 other shapes.

## 3. Localisation — it is the generated code, not the structure (step 2 of the row)

`rocprofv3 --kernel-trace` on the nb=2048 shape, one profiled run per arm:

| | pre-port A | current B |
|---|---|---|
| kernel | `flash_attn_ext_f16<256,256,8,8,false,false,false,false,false>` | same template + `(ggml_type)8,(ggml_type)8` |
| dispatches / median | 38 / **26 596.8 us** | 35 / **29 032.4 us** |
| grid | (16384, 8) | (16384, 8) |
| workgroup | 32 | 32 |
| VGPR | **256** | **256** |
| LDS | 0 (static) | 0 (static) |
| scratch (spill) | **624 B** | **432 B** |
| the two mask kernels | 84.7 / 63.5 us | 81.5 / 63.6 us (within noise) |

So the FA kernel is ~100 % of the step (the only other kernels are the harness's own K/V dequant), and:

* **same kernel instance, same grid, same workgroup, same 256 VGPR, same LDS** — occupancy cannot explain it;
* the port spills **less** (432 vs 624 B), which is the opposite of the row's candidate 3 ("register pressure/occupancy
  of the one-arm instance") — **refuted**;
* `GGML_CUDA_FA_KV_NATIVE=0` keeps the loss (A 35 167.5 us vs B 37 829.0 us = 1.076x; native-on 26 727.8 vs
  29 577.2 = 1.107x), so it is **not** the `q8_0` native loader — **candidate 1 (loader placement) refuted**;
* the launch decision is identical: `launch_fattn`'s `parallel_blocks` / `pick_parallel_blocks` block is byte-identical
  between the trees and the observed grid says both picked `parallel_blocks = 8`; `mma_tile_sizes` for (256, 64) is
  identical; the `GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, ...)` row and the `ncols2` rule are identical (the only
  config-table differences between the trees are the RDNA3_0 head-256 gate and the 576 rows); the sched-fence /
  `iter_barrier` structure is identical;
* the compute loop's own source (`flash_attn_ext_f16_iter`) is line-identical apart from the staged-prefix select
  (`fattn_kv_row(KV, stage, n_stage, i_KV)`, which postdates D104 and is inert with `n_stage == 0`).

**Conclusion.**  Identical work decomposition and identical resources, ~8-10 % different wall time: the residual is
how the typed instantiation is **scheduled at the 256-VGPR cap** — i.e. a compiler outcome of the restructure, not a
dispatch, geometry, occupancy, loader, KV-split or launch-overhead defect.  There is no knob for it, and `if constexpr`
vs the runtime arm chain is not "the bug": the port's arm chain is the shorter of the two.

**The only remaining fix path** (recorded, not started) is a **tuning** change, not a repair: an A/B of the RDNA4
head-256 prefill row (`GGML_CUDA_FATTN_MMA_CONFIG_CASE(256, 256, 64, 256, 1, 64, 128, 128, 128, 1, true)` —
`nbatch_fa`, `nthreads`, `Q_in_reg`), the way r372 gave RDNA3_0 its own head-256 row.  That moves the prefill
arithmetic (per the same row's own precedent: KLD 0.000051 / 99.71 % same-top-p, and greedy text moved at some
prompts on gfx1100), so it owes `gate-prefill-logits.sh` plus same-seed greedy text on **each** arch it is cut for,
and it must not be judged by the one shape it fixes.  Re-entry: a head-256 RDNA4 prefill regression that a release
gate sees, or a session already tuning that table.

## 4. The dead instance sets — decided NOT to remove (this round)

The row also owned the sets `preserve.py` proved mechanically unreachable.  Verified again in today's tree, and there
are **two independent sources of unreachability** — only the second is this row's:

* **`V > K` in bits (already recorded elsewhere).**  A cache pair can only reach `-ctv` <= `-ctk`, so 31 of the 81
  emitted pairs are dead for *every* family.  That is `patches/README.md` block `0004`'s note and the emitted-file
  prune `TODO` #411 (closed at r401 with the smaller compiled-default change; the file prune stays a re-base-surface
  cleanup with no build-time effect).
* **The TILE family's single-type select (this row).**  `ggml_cuda_flash_attn_ext_tile()` selects one pair through
  `ggml_cuda_fattn_tile_type()` -> `ggml_cuda_fattn_native_ggml_type()`, which has **no `GGML_TYPE_F8_E4M3` case**
  (it returns F16), and its `FATTN_TILE_CASE(TK)` macro instantiates `<TK, TK>` only — so neither an `f8_e4m3` tile TU
  nor a mixed tile pair can ever be chosen, whatever the cache holds.  **`mma` and `vec` are NOT in this class**: their
  dispatchers enumerate mixed and `f8_e4m3` pairs (`FATTN_MMA_PAIRS_ROW(F8_E4M3)`, `FATTN_VEC_CASES_ALL_D(F8_E4M3,
  Q8_0)`, ...) and the host picks the instance from the real K/V types, so those TUs stay.
* **Cost of leaving them: build time only, and almost none of it shipped.**  1 TU at the shipped default (the typed
  tile TU carries every head size; the row's "12" was the pre-typed per-head form) and 72 TUs at
  `GGML_CUDA_FA_QUANTS=all` (a dev-only 13-20 h single-core configuration; ~82 min single-core / ~2.5 min at
  `-j32`).  Runtime cost **zero**: dead code is never selected, and the `f8_e4m3` cache keeps its correct F16-staging
  behaviour through the existing fallback.
* **Why not now.**  The `GGML_CUDA_FA_<TK>_<TV>` defines are **shared** by all three families, so dropping a tile TU
  while keeping mma/vec needs a tile-specific define split plus `ggml_cuda_fattn_instances()` tolerating a pair with no
  tile TU.  A mistake there does not fail loudly — the tile family silently falls back to F16 staging (a real quality
  and decode loss on the shapes the native tile read serves), and proving it needs several `FA_QUANTS`
  configurations built.  That is a release risk bought for seconds of build time.
* **Re-entry:** the next change that touches the FA instance generator / `ggml_cuda_fattn_instances()` (i.e. the next
  re-base that moves those files).  At that point the define split is free, because the generator is being edited
  anyway.  No `TODO` row is kept: this file is the record, and the re-entry condition is the trigger.

## 5. Verdict

The row is **CLOSED as measured and bounded**: the premise held, the loss is real, it is 2 of 133 shapes at
1.08-1.10x, it is localised to codegen at identical resources, ~50 shapes are materially faster (best 0.798x), and the
dead-weight half is a build-time-only tidy-up that is cheaper to do at the next generator touch than to prove now.
Nothing in the delivery changed for this work.

**Artifacts.**  `fa134-ab-261206.tsv` (this directory) — 133 rows: shape, A, B, B/A, and A against the 2026-11-30
baseline.  The raw six matrix runs stay in `~/.cache/rdna-boosts/gates/a159/fa134-{A,B}-run{1,2,3}.txt` (the gate cache
is not committed; the TSV is the derived record).
