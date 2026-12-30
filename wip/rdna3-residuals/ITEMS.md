# rdna3-residuals — item register

Every item is a **measurement followed by a decision**; nothing here is approved delivery work.  IDs `R*` are
this campaign's; the parenthesised `I*` is the `rdna4-to-rdna3` item that left the residue.  Re-locate file/line
references on the current release before editing (the parent record's refs are from r700/r701).  File every
oracle and result in this directory as the work proceeds; at close, archive the campaign with `RESOLUTION.md`.

| id | item | source | kind |
|---|---|---|---|
| `R1` | gfx1151 dense-Q4_K hipBLASLt route: shape-scoped predicate | I7 | tuning / decision |
| `R2` | MoE reach + co-launch residuals (NemoChonk graph order, gfx1100 MTP draft, gfx1151 packing, concat/HC gaps) | I4/I6/I9 | reach / tuning |
| `R3` | Q4KW gfx11 breadth + `MMQ_FEW` gfx1151 loader gap | I8 | port / tuning |
| `R4` | routed `IQ1_M` coverage + gfx1151 routed Q4_K big-tile tuning | I3 | port / tuning |
| `R5` | GDN BF16 activation / gfx11 hi-lo chunked kernel (opt-in path) | I7 | port / parked |
| `R6` | gate/instrument calibration: `gate-hc-fusions.sh`, `gate-ple-conv.sh` | I9/I4 | tooling |
| `R7` | verification gaps: 2-device gfx1100 d64K QSA3, scripted baseline/census harness, fresh halo baselines | I0/I1/I9 | verification / tooling |
| `R8` | record close-out: reconcile stale "owed/open" notes in the archived campaign and `TODO` follow-ups | campaign | hygiene |

---

## R1 — gfx1151 dense-Q4_K hipBLASLt route (shape-scoped)

**Residue from I7 (E2).**  Widening the r483 RDNA4 dense k-quant hipBLASLt route predicate to RDNA3 was
refuted as a blanket port: at `-ub 2048`, gfx1100 Glimmer pp2048/4096 **-7.4 % / -7.0 %** and Qwen4 **-1.4 %**;
gfx1151 Qwen4 GSQ **-1.0..-2.0 %** (Q4_K-only still -1.5 %), Flash-Next +0.5..0.9 %; but gfx1151 Glimmer
pp2048 **+14..16 %** and pp4096 **+13..14 %**.  `ggml_cuda_should_use_mmq()` currently has no M/K shape
predicate to scope this to the Glimmer shape.  Instrument backup:
`archive/work/rdna4-to-rdna3/patches/2026-12-30-i7-kquant-cublas-rdna3.diff`.

**Question.**  Is there a stable shape predicate (weight rows / K / ncols / weight type) under which the gfx1151
route is a clean win without hurting Qwen4 or Flash-Next, on both single-device and 2+ device splits?

**Oracle / done.**  Measure per weight type and shape in both arms (`GGML_CUDA_RDNA4_CUBLAS_KQUANT` or the
route's existing kill switch); if a predicate wins, `gate-prefill-logits.sh --family-switch --ab` at a point
that reaches the route (`--ub 2048`) with a same-kernel control, width probe `RS=0`, `MUL_MAT` op matrix,
same-seed text, prefill A/B 1 and 2+ devices.  If no stable predicate exists, record the refutation with the
shape table and close.

## R2 — MoE reach + co-launch residuals

**Residue from I4/I6/I9.**  The RDNA3/RDNA3_5 MoE plumbing and exact fusions are shipped, but these reach gaps
remain as recorded:

* **R2a — NemoChonk router + shared-expert-down co-launch graph order.**  NemoChonk's shared down is not adjacent
  to the router node, so the co-launch matcher does not arm; the gates already admit RDNA3/RDNA4.  Requires a
  graph reorder (not a one-line gate), if worth it.  On Flash-Next the main-model IQ4_NL shared-expert down
  co-launches once the BF16 router is admitted.
* **R2b — MTP draft Q8_0 shared-expert down at T=1 on gfx1100.**  Declines via `small_m=1` in the co-launch
  matcher (main-model co-launch fires; draft does not).  Check whether a packing/narrow-block admit closes it.
* **R2c — gfx1151 Q8_0 down co-launch packing.**  The `nwarps=2` packing question remains conditional on
  co-launch arming on a gfx1151 config.
* **R2d — row-concat / qkvz / HC reach gaps.**  `cat2` mixed row concat and the `mmid` mark were unreached on
  NemoChonk (flash-next reaches `cat2`); `qkvz` Q6_K reorder unreached on tested packs; HC
  write / write+read fold only fires on F32-mix hc weights (MXFP4 `hc_*_mix` is BF16).
* **R2e — MMB MXFP4 tail/compact/up-act.**  Assessed not ported earlier (mostly <32-row experts; mode bits dead
  even on RDNA4); only revisit with a measured reach + win.

**Oracle / done.**  For any reach change: a census line proving the fold/co-launch fires (and the kill-switch
arm silences it), same-seed text, prefill-logit exact/family-switch where logits can move, `MUL_MAT_ID` op
matrix, `gate-host-pool.sh` / `gate-moe-*` where relevant, MTP four-axis + `llama-batched-bench -npl 1,4,8`
for decode-side work.  Close a reach gap as "unreachable / not justified" with the census evidence if no win.

## R3 — Q4KW gfx11 breadth + `MMQ_FEW` loader gap

**Residue from I8.**  Q4KW gfx11 is shipped **opt-in default OFF** (`GGML_CUDA_Q4KW=1`; RDNA4 stays default ON)
as a layout-preserving prefill-only path over the original `block_q4_K` layout (`T <= 32` stock exact decode).
Remaining surface:

* **R3a — gfx11 Q5_K / Q6_K prefill breadth** through the same Path B design (read original blocks, no repack).
* **R3b — routed / MoE Q4_K** reach of the gfx11 Q4KW prefill path.
* **R3c — gfx1151 `MMQ_FEW` Q4_K `2xint2` half-warp loader gap.**  The gfx12 `MMQ_FEW_WMMA_NE == 2` branch needs
  the full row in both half-warps on gfx11's mirrored fragment layout, so it did not port as-is.
* **R3d — tile differences / historical note.**  gfx1100 vs gfx1151 Q4KW tile differences were not split out;
  the old "RDNA4 repacked-decode re-measure" is historical — Path A repack is retired (PR #690 declined), only
  Path B is live.  Close as documentation if no new layout-preserving idea exists.

**Oracle / done.**  `test-backend-ops -o MUL_MAT` Q4_K/Q5_K/Q6_K + weighted multiple-of-16 fixture with the
Q4KW census; same-seed Glimmer text; prefill-logit family-switch KLD with control and decode-width ub1 exactness;
width probe; `llama-batched-bench -npl 1,4,8`; `check-gen-docs.sh`/`check-offline-tests.sh` if options change.
A lossy opt-in stays opt-in and priced; a new default-on would need the numeric policy row and approval.

## R4 — routed `IQ1_M` coverage + gfx1151 routed Q4_K big-tile tuning

**Residue from I3.**

* **R4a — `IQ1_M` routed-expert coverage on gfx11.**  Not covered by the gfx11 exact routed INT8-WMMA harness
  (RDNA4 does not cover it either); Qwen4 GSQ's file header lists `IQ1_M` routed types though pp512 census
  showed 0 on the measured shape.  First measure actual reach on the packs (census + load) before porting.
* **R4b — gfx1151 routed Q4_K big-tile tuning.**  gfx1151 routed Q4_K pp4096 was neutral/-1 % vs stock
  routed-compact MMQ (pp512 +0.9..+2.8 %); tune the tile/occupancy on gfx1151 without regressing gfx1100.

**Oracle / done.**  `test-backend-ops -o MUL_MAT_ID` per routed type (`GGML_CUDA_MMB_MIN_T=1`) and
`-o MUL_MAT_FUSION`; same-seed text; prefill-logit KLD exact (exact integer path) with control; prefill A/B on
both boxes; `llama-batched-bench -npl 1,4,8`; shlib + GPU-fault checks.  If `IQ1_M` has no reach, close with the
census.

## R5 — GDN BF16 activation / gfx11 hi-lo chunked kernel (opt-in path)

**Residue from I7 (GDN).**  Default GDN is F32.  `--act-type bf16` works on gfx11 via the sequential GDN
fallback (neutral/faster on halo end-to-end despite the fallback); the exact hi/lo kernel
(`gated_delta_net_chunked_hilo.cu`) is gfx12-WMMA-only and opt-in (`GGML_CUDA_GDN_HILO=1`).  An gfx11 hi/lo
chunked kernel would need a full gfx11 WMMA fragment rewrite for an opt-in-only path; `TODO` #507 tracks
cross-arch BF16 validation.

**Question / decision.**  Only open if BF16 activation becomes a supported/default target (or if the default
F32 path can use the gfx11 BF16 chunked file — verify the graph contract first).

**Oracle / done.**  If ported: chain-exact/KLD family-switch vs F32, same-seed text with `--act-type bf16`,
`test-backend-ops` GDN ops, width probe, MTP + batched bench.  If not pursued, record the parked decision and
do not remove `TODO` #507 without maintainer approval.

## R6 — gate / instrument calibration hygiene

**Residue from I9/I4.**  Two delivery gates have known calibration/labelling issues on gfx11/`fingon`:

* **R6a — `scripts/gate-hc-fusions.sh` BF16-hc class.**  The BF16 mixer's `hc up:` census has no `pipe=` field,
  so the pipe-census arm reads `pipe=- ...` and fails on Flash-Next BF16-hc; the BF16 class has no `HC_MIX`
  pipe decision.  Its built-in numeric anchors are IQ4_NL-class specific (needs `SOFT_EXPECT=""` for another
  model/EXTRA_ARGS, documented).  Fix the gate to scope the pipe arm to the class that has the decision and to
  accept/label BF16-hc anchors (or document the arm split, with a non-vacuous negative check).
* **R6b — `scripts/gate-ple-conv.sh` unserved iGPU labels.**  On `fingon` it counts an unserved iGPU in
  `/sys/class/drm/card*` and creates `0,1:tensor` / `0,1:layer` arms that the r401 filter collapses onto the one
  served gfx1100; harmless but misleading.  Make the device enumeration use the served-device filter/labels.

**Oracle / done.**  Re-run each gate on both boxes; existing PASS/FAIL claims preserved (BF16 HC arms identical
`4c3e25f4ca2b`; PLE conv PASS both boxes `a753000294c9`); negative-test the corrected arm so it cannot pass
vacuously; no delivery code change unless the gate itself is a delivery script (it is repo tooling — run
`check-offline-tests.sh` / relevant gate after).

## R7 — verification gaps and harness

**Residue from I0/I1/I9.**

* **R7a — 2-device gfx1100 d64K QSA3 arm.**  The original S1 loss claim was on 2x RX 7900 XTX d64K; only one
  served gfx1100 is on `fingon` (the iGPU is gfx1036 and not built), so the arm is still owed.  Either measure
  on a 2x gfx1100 box when available, or record it as an accepted hardware limitation with the single-device
  d64K evidence.
* **R7b — scripted baseline/census harness (`I0`).**  The campaign ran by hand; once arms settle, add a
  repo-side script (not in `patches/`) that captures baselines/censuses for the four model packs on both arches.
  Also capture fresh `halo` baselines for Qwen4/Glimmer/Flash-Next (and the remaining pack censuses) so a later
  session does not re-anchor ad hoc.
* **R7c — PLE host-gather on gfx1100.**  `gate-ple-advise-once.sh` has a halo PASS (13/13) but the fingon arm is
  unreachable at the current shape (26.8 GiB resident PLE + 40.9 GiB pinned > 57 GiB available); document the
  hardware/placement bound or measure on a larger-host gfx1100 shape.

**Oracle / done.**  A recorded baseline/census table with prompt hashes / builds / pins and a repeatable script;
no delivery code; if a gap is hardware-bound, record the bound in the README/ITEMS and close.

## R8 — record close-out / residual hygiene

**Residue from the whole campaign.**  Reconcile stale "owed/open" notes left in the archived campaign and
delivery records, without editing dated validation records in place:

* I1's old "gfx1100 Flash-Next arm owed" was completed in I9 (anchor `7a8734a9f1a6`, gfx1100 load shape
  recorded) — close the stale note in the appropriate current-state/register record, not in a dated result.
* I6's "gfx1100 Flash-Next arm owed" was completed in I9 — same.
* I8's old "RDNA4 repacked-decode re-measure" is superseded by Path A retirement / Path B (R3d) — close or
  re-scope via a note.
* Check `TODO` #507 / any `TODO` references left by the campaign; **ask the maintainer before adding, closing
  or renumbering a `TODO` item**.
* Confirm the r702 promotion archived `rdna4-to-rdna3` whole (no stub), left refuted instruments archived, and
  that no active campaign patch was accidentally left unfiled.

**Oracle / done.**  A short close-out note in `archive/work/rdna3-residuals/RESOLUTION.md` (or a WORKLOG entry
when the work lands) listing what was closed/deferred, with no broken paths and no lingering WIP stubs.
