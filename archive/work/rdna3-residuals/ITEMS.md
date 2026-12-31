# rdna3-residuals — item register

Every item is a **measurement followed by a decision**; nothing here is approved delivery work.  IDs `R*` are
this campaign's; the parenthesised `I*` is the `rdna4-to-rdna3` item that left the residue.  Re-locate file/line
references on the current release before editing (the parent record's refs are from r700/r701).  File every
oracle and result in this directory as the work proceeds; at close, archive the campaign with `RESOLUTION.md`.

| id | item | source | kind |
|---|---|---|---|
| `R1` | gfx1151 dense-Q4_K hipBLASLt route: shape-scoped predicate | I7 | tuning / decision — **candidate validated 2026-12-31 (`results/r1-kquant-cublas-gfx1151-shape.md`, `patches/2026-12-31-r1-kquant-cublas-gfx1151-shape.diff`), not folded** |
| `R2` | MoE reach + co-launch residuals (NemoChonk graph order, gfx1100 MTP draft, gfx1151 packing, concat/HC gaps) | I4/I6/I9 | reach / tuning — **CLOSED 2026-12-31 (`results/r2-moe-reach-residuals.md`); R2a/R2c/R2d/R2e closed with census; R2b candidate validated (not folded)** |
| `R3` | Q4KW gfx11 breadth + `MMQ_FEW` gfx1151 loader gap | I8 | port / tuning — **`R3b` CLOSED (unreachable), `R3d` CLOSED (docs) 2026-12-30; `R3a`/`R3c` scoped + deferred — `results/r3-q4kw-gfx11-breadth.md`** |
| `R4` | routed `IQ1_M` coverage + gfx1151 routed Q4_K big-tile tuning | I3 | port / tuning — **`R4a` CLOSED 2026-12-30 (not ported, `results/r4a-iq1m-reach.md`); `R4b` candidate validated 2026-12-30 (not folded, `results/r4b-routed-q4k-gfx1151-tuning.md`)** |
| `R5` | GDN BF16 activation / gfx11 hi-lo chunked kernel (opt-in path) | I7 | port / parked — **CLOSED parked 2026-12-30 (`results/r5-gdn-bf16-parked.md`, no port)** |
| `R6` | gate/instrument calibration: `gate-hc-fusions.sh`, `gate-ple-conv.sh` | I9/I4 | tooling — **CLOSED 2026-12-30 (r707)**: see `results/r6-gate-calibration.md` |
| `R7` | verification gaps: 2-device gfx1100 d64K QSA3, scripted baseline/census harness, fresh halo baselines | I0/I1/I9 | verification / tooling — **CLOSED 2026-12-30 (`results/r7-verification-gaps.md` + `results/r7b-baselines.md`)** |
| `R8` | record close-out: reconcile stale "owed/open" notes in the archived campaign and `TODO` follow-ups | campaign | hygiene — **record work DONE 2026-12-30 (r707)**; `TODO` #507 closure awaits maintainer confirmation — see `results/r8-record-closeout.md` |

---

## R1 — gfx1151 dense-Q4_K hipBLASLt route (shape-scoped)

**Result 2026-12-31 (`results/r1-kquant-cublas-gfx1151-shape.md`):** candidate validated on gfx1151, NOT folded.
Predicate: RDNA3_5 only, dense `Q4_K`/`Q6_K`, `n_experts == 0`, `ne11 >= 1536`, and **`K % 1024 == 512`** (the
`512 mod 1024` residue selects Glimmer `K=6656/19968` and Flash-Next `K=2560` wins and excludes Glimmer
`K=4096`, Qwen4 `K=2048/4096` and Flash-Next `K=6144` losses).  Halo candidate vs off: Glimmer pp2048/4096
**+15.4 % / +14.4 %** (544/525 vs 471/459 t/s), Flash-Next **+0.6 % / +1.1 %** (927.5 vs 917.1 pp4096),
Qwen4 neutral; family-switch KLD **0.000453 / 99.055 %** PASS with control 0.000000/100.000; text identical
on all three packs; width probe PASS maxdiff 0; `MUL_MAT` 4132/4132; gfx1100 route unchanged (RDNA3_5-only).
Patch `patches/2026-12-31-r1-kquant-cublas-gfx1151-shape.diff` sha256 `01c0e8f2…`; no new env/option/define.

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

## R2 — MoE reach + co-launch residuals — CLOSED 2026-12-31

**Result 2026-12-31 (`results/r2-moe-reach-residuals.md`):** R2a NemoChonk graph-order co-launch still
unreached on both packs (router topk-moe folded, zero `SHEXP_DOWN` events; graph reorder needed, no code);
R2b gfx1100 MTP draft Q8_0 shexp down T=1 declines `small_m=1` on clean r707, a 2-line `mmvq.cu` candidate
(`patches/2026-12-31-r2b-shexp-q8-small-m-co-launch.diff`, sha256 `e7176406…`) makes it co-launch with
`GGML_CUDA_ROUTER_TOPK_SHEXP_CHECK=1` 0 mismatches and identical greedy text `7a8734a9f1a6`, but no measurable
timing win -> validated candidate, not folded; R2c gfx1151 co-launch never arms on the available configs
(zero `SHEXP_DOWN` events on Flash-Next halo plain/MTP), so the Q8_0 `nwarps=2` packing remains conditional
and is closed unreached; R2d cat2 reached on Flash-Next halo (`row_concat_cat2: iq4_xs + q6_K tokens 1`),
qkvz Q6_K **now reached on Flash-Next fingon** (`qkvz_reorder: attn_qkv rows 10240 attn_gate rows 6144 tokens
2/4`), `glu_q8_1_mark: mmid` and MXFP4 BF16 HC write fold still unreached/root-caused, F32-mix HC write+read
fires (`82 fused writes, 82 with the read` halo NemoChonk GSQ); R2e closed/not justified per parent §5.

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

* **R4a — `IQ1_M` routed-expert coverage on gfx11. — CLOSED 2026-12-30 (`results/r4a-iq1m-reach.md`): measured reach = 2 tensors, `blk.1.ffn_{gate,up}_exps` of Qwen4 GSQ-RCO-IQ3_S/XXS only (1/40 GLU pairs, 2/120 executed routed tensors), 0 in every other pack; stock MMQ/MMVQ serves it (`MUL_MAT_ID type_a=iq1_m` 8/8 on all three arches), no exact/RDNA4 kernel exists; value ceiling ~0.1 % vs the exact path's +2.7..4.8 %; decision: not ported, stays on stock MMQ/MMVQ on both arches.**  Not covered by the gfx11 exact routed INT8-WMMA harness
  (RDNA4 does not cover it either); Qwen4 GSQ's file header lists `IQ1_M` routed types though pp512 census
  showed 0 on the measured shape.  First measure actual reach on the packs (census + load) before porting.
* **R4b — gfx1151 routed Q4_K big-tile tuning. — CANDIDATE VALIDATED 2026-12-30 (not folded, `results/r4b-routed-q4k-gfx1151-tuning.md`, patch `patches/2026-12-30-r4b-kquant-routed-gfx1151-tmin.diff`): clock-stabilised halo A/B shows the loss is the T<=512 small-tile band (-0.3..-1.1 %), not the big tile (T=2048 +1.3 %); candidate declines the k-quant routed exact path on RDNA3_5 for T<1024 -> ub512 neutral, ub2048 +1.1..1.2 % retained, op matrix/text/KLD exact, gfx1100 unchanged.  Fold is a maintainer decision.**  gfx1151 routed Q4_K pp4096 was neutral/-1 % vs stock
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

## R6 — gate / instrument calibration hygiene — CLOSED 2026-12-30

**Result: closed** — `results/r6-gate-calibration.md` (transcripts `results/r6-*.txt`).  Tooling only
(`scripts/gate-hc-fusions.sh`, `scripts/gate-ple-conv.sh`; no delivery patch, block, env, option or TODO).
* **R6a** fixed: the launch-pipelining census is now graded only where the `census` line carries a
  `pipe=` field (the Q8_0/IQ4_NL fused HC_MIX class); a BF16-hc class reports it as absent and checks
  only that `GGML_CUDA_HC_MIX_PIPE=0` is inert.  The anchor class splits `Q8_0 -> fusedmixer` vs
  `BF16 -> fusedmixer_bf16` (no built-in rows: the BF16 class is byte-identical to the chain and a
  diverging numeric arm reports unless `SOFT_EXPECT` pins it).  Verified PASS on fingon+halo (BF16-hc
  Flash-Next GSQ-IQ3_XXS: 444 `a512ee68c4b3` / 447 `3f049f67781c`, all 10 arms identical, up census
  `bf16-band320`), PASS on the Q8_0 default model 3-device gfx1201 (446 `2913056a7b48`, anchors
  enforced, pipe `ok (pipe=1, sub-paths 0)`), negative arm on Qwen4 UD-IQ4_XS (injected bad anchor
  FAILs only the reference; pipe reads `ok [pipe=1 2 1 256 1 1]`).
* **R6b** fixed: device arms count **served** devices from `llama-cli --list-devices` (r401 arch
  filter) instead of `/sys/class/drm/card*`, so fingon/halo derive `served=1`, arm `0` (soar 3-device
  negative arm derived the three splits).  Also found and fixed in the same gate: `MOE_EXPERT_HEATMAP=load`
  was not pinned (a host-expert model learns/writes its heatmap at exit, and the prior is an input to
  greedy text, §89), and the reference arm now uses the PLE-only off switch
  `GGML_CUDA_PLE_CONV_MIN_T=2147483647` instead of the shared `GGML_CUDA_DISABLE_CONV_FUSION=1`, which
  also stands the GDN conv fold down.  Verified PASS both boxes (fingon 290 `54048213a8d6`, halo 294
  `626492b2e479`; both PLE switches inert); vacuous-arm negative on Qwen3.5-4B FAILs as designed.
* **New finding recorded (not filed, maintainer decision):** the GDN conv decode/norm fold
  (`GGML_CUDA_FUSE_GDN_CONV_NORM` / the 1-token `GGML_CUDA_FUSE_GDN_CONV_DECODE` fold) is not
  bit-identical at the decode width: `gate-prefill-logits.sh --ub 1` on Qwen3.5-4B Q8_0 gfx1201 (r707)
  reads **mean KLD 0.000601 / same-top-p 98.810 %** against its chain (identical for
  `_DECODE=0`/`_NORM=0`/`DISABLE_CONV_FUSION=1`), and it carries a coherent greedy near-tie flip on
  Flash-Next GSQ-IQ3_XXS gfx1100 `-ncmoe 48`.  Also: the parent campaign's `gate-ple-conv.sh` PASS
  anchor `a753000294c9` was a degenerate `3333…` generation on the r702 candidate tree.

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

## R8 — record close-out / residual hygiene — record work DONE 2026-12-30

**Result:** `results/r8-record-closeout.md`.  The stale "owed/open" notes in the archived parent record
(`archive/work/rdna4-to-rdna3/README.md`, `ITEMS.md`, `patches/README.md`) are annotated with their
resolutions (gfx1100 Flash-Next arm completed in I9/r697; 2-device gfx1100 d64K hardware-bound -> R7a; I8
credit/fixtures closed at r696 and repack superseded by r700 Path A retirement / Path B -> R3d; I4
`write_read_norm` root-caused session 2; I2/I6/I7 folded-ready rows noted as shipped in r702).  Archive check:
`wip/rdna4-to-rdna3/` absent (no stub), 41/41 campaign patch files have a row and matching sha256 in
`patches/README.md`, no refuted instrument in the delivery, no active candidate unfiled.  Only `TODO` handle
referenced by the campaign is **#507** (OPEN): left OPEN — closing/re-scoping a `TODO` needs the maintainer's
confirmation.  No `TODO` row was added, renumbered or closed.

<!-- original register text kept below for reference -->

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
