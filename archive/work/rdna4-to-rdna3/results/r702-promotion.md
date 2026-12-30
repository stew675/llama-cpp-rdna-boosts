# r702 -- rdna4-to-rdna3 promotion record (I2 QSA/indexer parity, I6 MoE plumbing, I7 RDNA3_5 verify-width row-block rule)

Date: 2026-12-30.  Delivery tree: `v20-96585a55b-r702` (base `96585a55b`, tree
`115d4012fcba75285ce564fff159e22376ce2bbf`, derived tip `4606b46ef`, 20 official + `0300` = 21 default blocks,
0 optional).  Folded with `scripts/fold-into-blocks.py --fix-whitespace` on r701 (old tip `4331694f2`); no block
added, renumbered or retired; `0300` untouched; no new TODO.

## Promoted items

* **I2 QSA/indexer parity** (`2026-12-30-i2-qsa-indexer-rdna3.diff`, sha256 `a4e94504…`): `0012` (`indexer-score.cu`,
  `nemochonk.cpp`), `0016` (`qwen4exp.cpp`).  RDNA3/RDNA3.5 always-QSA default (shortcut off; `=1` restores),
  auto `LLAMA_QSA_SCORE_WMMA` threshold 0 on RDNA3_0 (`_MB=N` restores), non-view relu + relu_sum matcher root resolve
  (fusion stays RDNA3_5-only), NemoChonk q8 dense decode/verify indexer admitted RDNA3/RDNA3_5
  (`GGML_CUDA_LIGHTNING_INDEXER4_Q8=0` restores filtered).
* **I6 MoE plumbing** (`2026-12-30-i6-moe-plumbing-rdna3.diff`, sha256 `c1c87def…`): `0000` (`mmid.cu`), `0012`
  (`topk-moe.cu` + `topk-moe-body.inc` comment), `0016` (`mmq.cu` explicitly owned to `0016`, `mmq.cuh` for closure).
  Routed-compact MMQ admits RDNA3_0 + IQ bands (`mmq_rdna3_id_iq_bands`), `mm_ids_helper_512_10` admits RDNA3_0,
  BF16-router 512-expert topk-moe verify fold admits RDNA3_0/RDNA3_5; existing kill switches only.
* **I7 RDNA3_5 verify-width row-block rule** (`2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff`, sha256 `8b8518ce…`):
  `0003` (`mmvq-rdna-params.cuh`), `0014` (`mmvq.cu` host-only `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` kill switch, default
  ON, `=0` restores single-row launch; template `rows_per_block=1` agreement; verify-band guard + row-concat matcher).
* **I9** no new code; refuted `2026-12-30-i9-mmvf-vb-gfx11.diff` stays archived, not promoted.  All other campaign
  patches/instruments (I5 C, I7 refutations, etc.) stay archived, not promoted.

## Validation evidence (tree `115d4012fcba75285ce564fff159e22376ce2bbf` / derived tip `4606b46ef`)

* Whole-set clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0 on `fingon` (gfx1100) and `halo` (gfx1151);
  `check-shlib-symbols.sh` 16/16 both; `check-gpu-faults.sh` clean both.
* `scripts/validate-set.sh` PASS (strict 21/21 fresh-tarball apply, tree match, closure 17 within ratchet 32, block
  syntax 73 within 76, rung 0 unexplained / 0 moved / 1 new env, whitespace OK, credit 67 handles / 270 rows / 0
  debt, numeric register 106 rows); `check-credit.sh --strict` PASS; `check-gen-docs.sh` OK;
  `check-numeric-policy.py` PASS.
* Op matrices both boxes: `LIGHTNING_INDEXER` 374/374, `MUL_MAT_ID` 1805/1805, `MUL_MAT` 4132/4132.
* I2 KLD: shortcut 0.013591 / 94.857 % vs control 0.015227 / 94.554 % (base PPL 5.8611 / control 5.8692);
  fused-indexer 0.013430 / 94.894 % vs control 0.015209 / 94.545 % (5.8566 / 5.8714), both PASS under
  `--allow-control-pass` (over absolute limits at the low-confidence 8192/10 wikitext point; registered as
  `exception` rows with the promotion decision); halo NemoChonk GSQ q8 decode indexer 0.000494 / 99.531 % vs control
  0.001977 / 98.124 % (6.0382 / 6.0572), PASS absolute.  `gate-qsa-multiseq-purity.sh` 12/12 PASS both boxes.
* I6 KLD: Qwen4 GSQ ub256 -0.000009 / 100.000 % vs `GGML_CUDA_DISABLE_MMQ_ROUTED=1 GGML_CUDA_DISABLE_MMID_512=1`
  (base PPL 5.5812); halo NemoChonk GSQ ub512 0.000002 / 100.000 % vs all three I6 switches off (base PPL 4.4292).
* I7: width probe Glimmer P=4096 ub=512 KV=q8_0 RS=0 PASS worst maxdiff 0 with identical W=1..8 arm hashes in both
  default and `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB=0`; halo `llama-batched-bench -npl 1,4,8` npl=8 TG default vs `=0`:
  Glimmer 88.85/88.79 vs 65.67/65.42 t/s (~+35 %), NemoChonk GSQ 166.47/163.76 vs 160.25/157.64, npl 1/4 flat;
  MTP four-axis Qwen4 halo acceptance R 0.48445 / P 0.46622 / C 0.58223 / K 0.65070 (draft > plain on all four).
* Text anchors (prose `-n 16`): fingon Qwen4 default 101 chars `0c2176f046ff`, shortcut=1 `97 01bd36d716b0`,
  score_wmma=0 `90 705847fd24a5`, RPB=0 `101 0c2176f046ff`; Glimmer `65 ffae1bf513fd`; NemoChonk GSQ/MXFP4
  `86 03538c6bf922`.  Halo Qwen4 `90 705847fd24a5`; Glimmer `65 ffae1bf513fd`; NemoChonk GSQ `86 03538c6bf922`
  (default == RPB=0 == Q8=0; the r696-recorded `5c2362c3baa6` near-tie move did not reproduce; `-lv 4` confirms the
  default takes the dense q8 decode path and Q8=0 the filtered path), NemoChonk MXFP4 `86 03538c6bf922`; Flash-Next
  `82 7a8734a9f1a6`.

## Records

`patches/README.md` 261230.012; `INVARIANTS.md` r702; `GREEDY-PURITY.md` §153; `DIAGNOSTIC.md` / `ENVIRONMENT.md`
§83; `scripts/numeric-defaults.tsv` rows `r702-*`; `MANIFESTS.md`; `WORKLOG.md` 261230.012; `release.json`.
Residual follow-up campaign stays at `wip/rdna3-residuals/` (not started here).
