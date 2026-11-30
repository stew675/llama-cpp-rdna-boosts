# LEDGER — the hop ladder, newest at the bottom

One row per step.  Written **before** the next command, never after the session.  A cold session resumes at
the first row that is not `DONE`.  Column meanings are in [`PROCEDURE.md`](PROCEDURE.md) §6.

`step` = `A<ordinal>` (an upstream commit carry, ordinal from [`CONFLICT-MAP.tsv`](CONFLICT-MAP.tsv)) ·
`B<n>` (a re-cut) · `C<n>` (an artifact/validation step).
`preserved` = [`preserve.py`](preserve.py)'s verdict.
`gates` = the tier actually run, in the gate's own vocabulary — `PASS` / `FAIL <n>` / `VACUOUS` / `OWED`.

---

## Pre-flight — 2026-11-30 (done in the scoping session, no ladder progress)

| # | step | what | result |
|---|---|---|---|
| P1 | — | pinned the snapshot: `~/llama.cpp master` ff'd `db1165480` → **`81a22ceb7`** (`origin/master`) | done; `master` carries no delivery code |
| P2 | — | pristine delivery tree: `rebase-261130/carry` = `f584ff670`, tree `585cce84e` == `release.json.tree` | verified |
| P3 | — | scope measured (`scope.sh`): 269 upstream commits, 148 collide, 146 shared files, 287 s | `SCOPE.md`, `CONFLICT-MAP.tsv`, `BLOCK-SURFACE.tsv` |
| P4 | — | direction guard written and **negative-controlled** (`preserve.py`): a deleted `mmvq-rdna.cuh` is reported as 3 losses / exit 1; the r383 tree vs itself is PASS | done — the guard can fail |
| P5 | A001 | **probe** `b2e659ec2` (ggml-openvino CI triggers) merged into `carry` | **CLEAN**.  Probe only — reverted, `carry` is back at `f584ff670`.  Re-run it as the first real step |
| P6 | A002 | **probe** `e3c3f666a` (hip: RDNA1 MMVQ parameter table) merged into `carry` | **PORT**, 1 file `mmvq.cu`: upstream adds `MMVQ_PARAMETERS_RDNA1` + `get_vdr_mmvq()`; the delivery replaced both with `mmvq-rdna.cuh`.  Resolution = **add the RDNA1 row to the delivery's table** (T-1), not "take upstream's".  Probe only — aborted; re-run as the first real port |

**Nothing is landed.**  `rebase-261130/carry` is pristine at `f584ff670`; the ladder starts at `A001`.

---

## Hop 1 — from `919794500` toward `81a22ceb7`

Expected stops (from `SCOPE.md` §2): **ord 073** is the first genuine one.  Nothing between 001 and 072 is
classified structural, so the expectation is ~44 colliding commits of small ports before the first re-cut.

| hop | step | upstream | what | files | preserved | gates | notes |
|---|---|---|---|---|---|---|---|
| 1 | A001 | `b2e659ec2` | ggml-openvino CI triggers | — | `PASS` | — | clean; probe-only, re-run |
| 1 | A002 | `e3c3f666a` | RDNA1 MMVQ parameter table | 1 | `PASS` | H0 | T-1 archetype: add upstream's RDNA1 row to `mmvq-rdna.cuh`'s table |
| 1 | A003…A072 | | | | | | **to be filled in, one row per commit** |
| 1 | A073 | `239242322` | FA compact bias | 14 | | | **expected STOP — D101** |
| 1 | B1 | — | re-cut at ord 073 | — | | | tree must equal `carry^{tree}` at 073 |
| 1 | C1 | — | `make-patches` / `make-release` / `validate-set` | — | | | hop commit in the delivery repo |

## Hop 2 — …

---

## Carried-forward obligations register (a row here is a `TODO.md` debtor)

| what | why owed | owner |
|---|---|---|
| the `FLASH_ATTN_EXT` 134-shape op-level A/B of any loader change (T-30) | cannot be inferred from a gate | each hop that touches `fattn-*` |
| GQA-6 fold validation on **gfx1100** (`gate-gqa6-fold.sh` firing arm) | RDNA3_0 only; gfx1201 proves only the refusal | campaign end, or the remote box |
| RDNA2 / gfx1036 arms | no hardware attached | campaign end |
| `0300`'s disposition | a block decision (D108) | the maintainer, at the last hop |
