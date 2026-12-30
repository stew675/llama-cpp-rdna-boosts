# rdna4-to-rdna3 -- RESOLUTION (promoted at r702, archived 2026-12-30)

**Outcome: PROMOTED into release `v20-96585a55b-r702` (tree `115d4012fcba75285ce564fff159e22376ce2bbf`, derived
tip `4606b46ef`) and archived whole; no stub left in `wip/`.**

## What was promoted (r702)

From the validated end-of-campaign patch set (on top of r696/r692 shipments):

* **I2 QSA/indexer parity** (`patches/2026-12-30-i2-qsa-indexer-rdna3.diff`, sha256
  `a4e9450468339e9af80fcd170371772ddf74fd8b1ebbe0efd9c151de6b31f535`) -> blocks `0012`/`0016`.
* **I6 MoE plumbing** (`patches/2026-12-30-i6-moe-plumbing-rdna3.diff`, sha256
  `c1c87def4d60009c22fd504b7f1b756628a263112ad78186e24b94d96ca99e6f`) -> blocks `0000`/`0012`/`0016`.
* **I7 RDNA3_5 verify-width row-block rule** (`patches/2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff`, sha256
  `8b8518ce94e82e8360ffbe31f9da18c90ba50a4abc4146cd56b57f532df660a4`) -> blocks `0003`/`0014`; new kill switch
  `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` (default ON, `=0` off), catalogued in `DIAGNOSTIC.md`/`ENVIRONMENT.md` §83.
* **I9** had no new code (findings only); its refuted instrument stays archived.

Fold: last-touch `scripts/fold-into-blocks.py --fix-whitespace` with `mmq.cu` explicitly owned to `0016` for closure
(17, unchanged); no block added/renumbered/retired, `0300` untouched, no new TODO.  Full evidence:
[`results/r702-promotion.md`](results/r702-promotion.md), `WORKLOG.md` 261230.012, `INVARIANTS.md` r702,
`GREEDY-PURITY.md` §153, `patches/README.md` 261230.012, numeric rows `r702-*`.

## Not promoted (archived instruments / refutations)

* I5 C Q8_0 sparse-tile decode (decode-width KLD FAIL; instrument only).
* I7 `mul_mat_vec_f_vb` gfx11, `mmvf` F16 band, RDNA3_5 single-token `two_rows`, `hc_pipe` RDNA3_5, `exact_nw`
  RDNA3_0, small-M Q8_0 J=64, few-row narrow-tile fallback, blanket RDNA3 k-quant hipBLASLt route,
  `gdn-conv-store` reach probe (all measured and closed/refuted; backups preserved in `patches/`).
* I9 `2026-12-30-i9-mmvf-vb-gfx11.diff` (refuted; `c.bf16_dense` RDNA4 default refuted on RDNA3).
* Historical pre-r696 campaign patches/instruments remain in `patches/` with their `README.md` rows.

## Residuals -> `wip/rdna3-residuals/`

The follow-up cleanup campaign was seeded before r702 and remains in place at `wip/rdna3-residuals/` (R1 gfx1151
dense-Q4_K route, R2 MoE reach/co-launch gaps, R3 Q4KW breadth + `MMQ_FEW` loader gap, R4 `IQ1_M` + routed Q4_K
big-tile, R5 GDN BF16/hi-lo parked, R6 gate calibration, R7 verification gaps/harness, R8 record close-out).  Its
paths to this archive (`archive/work/rdna4-to-rdna3/`) are already correct; no residual cleanup was started here.

## Records

`results/r702-promotion.md`, `results/r702-*` evidence logs, `WORKLOG.md` 261230.012, `INVARIANTS.md` r702,
`GREEDY-PURITY.md` §153, `patches/README.md` 261230.012, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §83,
`scripts/numeric-defaults.tsv` rows `r702-*`, `wip/CAMPAIGNS.md` archived row.
