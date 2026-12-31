> **CLOSED/ARCHIVED 2026-12-31** -- the campaign closed after session 2 (R1 shape-scoped gfx1151 route
> candidate and R2 MoE reach/co-launch residuals; see [`RESOLUTION.md`](RESOLUTION.md)).  The session-1 handover
> below is preserved as historical context; active work is complete and remaining items are maintainer decisions
> listed in RESOLUTION.md.

# rdna3-residuals — session handover (updated 2026-12-30, after session 1)

State at this checkpoint (release `v20-96585a55b-r707`, tree
`1174918da9fd52e1664c9b64548d4e37985e3d44`, build `41c967993`; all `~/llama.cpp` checkouts clean on r707):

## Closed in this session

* **R6 — CLOSED** (`results/r6-gate-calibration.md`, commit `e1bde5ae`): `scripts/gate-hc-fusions.sh` (BF16-hc
  pipe census scoped to the `pipe=` class, anchor class split `fusedmixer` Q8_0 vs `fusedmixer_bf16`),
  `scripts/gate-ple-conv.sh` (served-device enumeration, `MOE_EXPERT_HEATMAP=load` pin, PLE-only reference
  `GGML_CUDA_PLE_CONV_MIN_T=2147483647`).  Both gates PASS fingon+halo; Q8_0/FULL-pipe controls on soar;
  negative arms tested.  **Finding recorded (needs maintainer decision):** GDN conv decode/norm fold is not
  bit-identical (`KLD 0.000601 / 98.810 %` at `--ub 1`, Qwen3.5-4B gfx1201) and carries a coherent Flash-Next
  gfx1100 near-tie flip; the parent PLE PASS anchor `a753000294c9` was a degenerate `3333…` generation.
* **R8 — record work DONE** (`results/r8-record-closeout.md`, commit `6f149371`): stale owed notes annotated in
  `archive/work/rdna4-to-rdna3/{README,ITEMS,patches/README}.md`; 41/41 patch artifacts verified with
  matching sha256 rows; no `wip/` stub; only `TODO` referenced is **#507 (still OPEN — needs maintainer
  confirmation to close/re-scope)**.
* **R4a — CLOSED, not ported** (`results/r4a-iq1m-reach.md`, commit `26aaa863`): `IQ1_M` routed reach
  = 2 tensors (`blk.1.ffn_{gate,up}_exps`) of Qwen4 GSQ-RCO-IQ3_S/XXS only (1/40 GLU pairs), 0 elsewhere;
  stock MMQ/MMVQ serves it; value ceiling ~0.1 %.
* **R4b — candidate validated, NOT folded** (`results/r4b-routed-q4k-gfx1151-tuning.md`, commit `45eb4919`,
  patch `patches/2026-12-30-r4b-kquant-routed-gfx1151-tmin.diff`): clock-stabilised halo A/B found the loss is
  the T<=512 small-tile band (-0.3..-1.1 %), big tile (T>=1024) wins +0.4..1.3 %; candidate gates RDNA3_5
  k-quant routed exact to T>=1024 -> ub512 neutral, ub2048 +1.1..1.2 % retained, op matrix/text/KLD green,
  gfx1100 unchanged.  **Fold needs maintainer approval** (block `0016`).
* **R3b — CLOSED (unreachable)**, **R3d — CLOSED (docs)**; **R3a/R3c scoped + deferred** (`results/r3-q4kw-gfx11-breadth.md`,
  commit `e2af3e93`): Q4KW gfx11 is dense `mul_mat` Q4_K only (routed census 0 lines).
* **R5 — CLOSED parked** (`results/r5-gdn-bf16-parked.md`): default F32 gfx11 path already uses the
  single-pass BF16 gfx11 chunked kernel; exact hi/lo is RDNA4-WMMA only; TODO #507 untouched.
* **R7 — CLOSED** (`results/r7-verification-gaps.md`, `results/r7b-baselines.md`, commit `f496adc9`):
  R7a/R7c accepted hardware/placement bounds; R7b harness `harness/baseline-census.sh` + fresh baselines on
  both boxes for Qwen4 GSQ, Glimmer, Flash-Next, NemoChonk (all anchors reproduce the parent records).

## Still OPEN (next session)

* **R1 — gfx1151 dense-Q4_K hipBLASLt shape-scoped predicate**: parent measured blanket port refuted
  (gfx1151 Glimmer pp2048/4096 +14..16 % vs Qwen4 -1..-2 %, gfx1100 negative).  Needs a shape/type predicate
  measurement using `archive/work/rdna4-to-rdna3/patches/2026-12-30-i7-kquant-cublas-rdna3.diff` on halo (and
  gfx1100 check); no code folded.
* **R2 — MoE reach/co-launch residuals** (`R2a` NemoChonk router+shexp-down graph order; `R2b` MTP draft
  Q8_0 shexp down T=1 gfx1100 `small_m=1`; `R2c` gfx1151 Q8_0 down co-launch packing; `R2d` cat2/qkvz/HC
  reach; `R2e` MMB MXFP4 tail/compact/up-act): each closes with census evidence if no win; `R2e` already
  "closed/not justified" per README §5 — record it.
* **R3a/R3c deferred** (not ported, scoped evidence in `results/r3-q4kw-gfx11-breadth.md`).
* **R8 follow-up**: `TODO` #507 decision requested from the maintainer; no TODO edit without it.
* **Finding from R6** (GDN conv decode/norm fold non-bit-identical) — needs a maintainer decision (fix vs
  record as numeric arm; touches block `0012`).
* **R4b candidate** — maintainer fold decision (candidate patch in `patches/`).

## Rules / pins (unchanged)

`HIP_VISIBLE_DEVICES=0` on `fingon`; `ROCBLAS_USE_HIPBLASLT=0` + `MOE_EXPERT_HEATMAP=load` on fresh-process
A/Bs; never benchmarks in parallel; warm up both boxes (halo wakes at 600 MHz); no new env/option/block/
renumber/default flip/`TODO` row without maintainer approval.  At campaign close archive whole to
`archive/work/rdna3-residuals/` with `RESOLUTION.md` and leave no `wip/` stub (remove `wip/CAMPAIGNS.md` row
→ archived note).

## Suggested next commands

```bash
# state
git -C ~/llama-cpp-rdna-boosts log --oneline -6
# R1: rebase/apply the i7-kquant-cublas instrument on halo, measure per shape/type, decide a predicate or close
# R2: run the reach census arms on NemoChonk/Flash-Next/fingon+halo with MOE census envs (see parent results)
# close-out: update ITEMS/README/results, write RESOLUTION.md, move wip/rdna3-residuals -> archive/work/
```
