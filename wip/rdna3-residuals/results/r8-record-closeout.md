# R8 — record close-out / residual hygiene — 2026-12-30

Reconciled against release `v20-96585a55b-r707` (tree `1174918da9fd52e1664c9b64548d4e37985e3d44`).

## Stale "owed/open" notes closed in the archived parent record

Edits are close-out annotations to the campaign's **register/status records** (`README.md`, `ITEMS.md` of
`archive/work/rdna4-to-rdna3/`), not to any dated `results/*.md` record (unchanged):

* **Top of `archive/work/rdna4-to-rdna3/README.md`** — added the `ARCHIVED 2026-12-30 (r702) — campaign
  complete` banner naming the r702 fold (I2/I6/I7 into blocks `0000`/`0003`/`0007`/`0012`/`0014`/`0016`;
  I1/I3/I4/I5/I8 earlier in r692/r696), the residual campaign pointer (`wip/rdna3-residuals/` `R1`-`R8`) and
  the close-out list below.  The old body text is kept as the historical r701 status; the banner supersedes
  its "OPEN"/"remains open" wording.
* **I1 "gfx1100 Flash-Next arm owed (70.62 GiB > 64 GiB host RAM)"** — annotated in `README.md` (§I1 residuals)
  and `ITEMS.md` (I1 residuals): completed in I9/session 9 (r697) with
  `-ncmoe 48 -ot per_layer_token_embd.*=CPU --load-mode dio --lazy-mode on`, peak 46 GiB RAM / 0 swap, anchor
  `7a8734a9f1a6` == halo; the RAM bound was refuted.  Only the 2-device gfx1100 d64K arm remains and it is
  hardware-bound (one served dGPU) -> `R7a`.  The README status-table rows for `I0`/`I1` also updated.
* **I6/I3 "gfx1100 Flash-Next arm still owed"** — annotated in `ITEMS.md` I3 ("Remaining I3 work"): measured
  in I9 (r697; `MUL_MAT_ID` 1805/1805, routed-compact MMQ all 7 Flash-Next routed types, `mmid_512_10`
  +1.2..1.5 %); remaining I3 items are `R4`.
* **I8 "RDNA4 repacked-decode re-measure" and "credit/op-matrix owed"** — annotated in `README.md` (I8 session-3
  block) and `ITEMS.md` (I8 session-3 residual): credit (`third_party/ruuts/`, `CONTRIBUTORS.md`) and the
  multiple-of-16 weighted `MUL_MAT q4_K` fixtures landed at r696; the old RDNA4 repack re-measure is closed by
  the r700 Path A retirement (PR #690 declined) with Path B the shipped design (`R3d`).
* **I4 session-1 "write_read_norm=0 ... root-cause owed"** — annotated in `README.md`: root-caused in session 2
  (MXFP4 BF16 `hc_*_mix` vs F32 on GSQ/Q8_K_XL, `results/r692-nemochonk-i4-session2-fingon.md`).
* **I9 model note "`fingon` gfx1100 arm is owed"** — annotated in `ITEMS.md` with the session-9 load shape and
  anchor that refuted it.

## Archive integrity checks (r702 promotion)

* `wip/rdna4-to-rdna3/` does **not** exist (no `wip/` stub): the campaign moved whole to
  `archive/work/rdna4-to-rdna3/` (`README.md`, `ITEMs.md`, `HANDOVER.md`, `patches/`, `results/`).
* `archive/work/rdna4-to-rdna3/patches/` has 41 patch artifacts; every one has a row in `patches/README.md`
  **and** a sha256 line matching the file's actual digest (verified programmatically: 0 missing, 0 mismatched).
  Refuted instruments are archived with their refuted status (e.g. `i5-q8-sparse-decode`, `i7-kquant-cublas`,
  `i7-mmvq-rdna35-two-rows`, `i9-mmvf-vb`, `q4kw-gfx11-port`, `qsa3-hi-lo-prob`) and none is in `patches/`.
* No active/validated campaign patch was left unfiled: the folded-ready candidates (`i2-qsa-indexer`,
  `i6-moe-plumbing`, `i7-mmvq-rdna35-verify-rpb5-noq8`) are recorded as folded into r702 in `patches/README.md`
  (their rows still read "NOT folded" from the pre-r702 session — the delivery `patches/` and the r702
  promotion records / `release.json` are the source of truth; the archive retains the pre-promotion text).
  *(Note for the record: those three rows' status text predates the r702 fold; the archive is frozen.)*
* The delivered set at `v20-96585a55b-r707` is 20 official + `0300` = 21 default blocks, 0 optional; no
  campaign-only artifact is in `patches/`.

## `TODO` handles referenced by the campaign

Grep of the parent campaign + `wip/rdna3-residuals/` for `TODO` handles: **only `#507`** (R5 / I7 GDN BF16
notes).  `#507` is **OPEN** in `TODO.md` (`cross-arch builds/tests for the released BF16 activation changes on
fingon (gfx1100) and halo (gfx1151)`), its §507 body asks for the r685-tree cross-arch arms.  Later releases
(r692/r696/r702/r707) record whole-set builds, shlib and coherence on gfx1100 and gfx1151, and the
rdna4-to-rdna3 campaign ran many gfx1100/gfx1151 arms, but the exact r685 `--act-type bf16` cross-arch arms
were not re-run on the r685 tree.  **Closing or re-scoping a `TODO` item requires the maintainer's
confirmation** (AGENTS.md) — left OPEN and flagged in the R8 close-out; no `TODO` row was added, renumbered or
closed here.

## Items left for other entries

* The `R6` finding (GDN conv decode/norm fold KLD 0.000601 / 98.810 % at `--ub 1`, not bit-identical) is
  recorded in `results/r6-gate-calibration.md`; it needs a maintainer decision (block `0012` code/record), not
  a record close-out.
