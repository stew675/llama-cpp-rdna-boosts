# RESOLUTION — PR #607, NemoChonk / RDNA4 verify-width row concat + GDN verify folds, promoted r601

**Status: PROMOTED (2026-12-22, r601).**  Contributor PR #607 (`@briansp2020`) extends the dense row
concat to the MTP verify width (2..4 tokens) on RDNA4 for Q6_K and Q8_0, adds the Q6_K GDN
`attn_gate` -> `attn_qkv` graph reorder, and extends the NemoChonk direct-form GDN gate/beta epilogue
and q|k|v concat elision to the verify width.  All four new switches default on and `=0` restores the
one-token / one-token-fold paths.

**Assessment.**  Sound and accurate.  The three commits apply cleanly on r600 and build.  On this box
(2 × R9700 gfx1201 `-sm tensor`, NemoChonk UD-Q4_K_XL + Q8_0 MTP head, server MTP-3, greedy) the
default reads 126.85 t/s against 121.0 all-switches-off (**+4.8 %**), byte-identical text
(`1078 chars sha=84fbe95e4ca1`); the contributor's +4.8 % reproduced.  Exactness: ub-4 prefill-logit
A/B against all four switches off reads **0.000000 / 100.000 %** on Qwen3.8-27B Q6_K (where
`qkvz_reorder:` and `row_concat_verify: q6_K` fire) and Q8_0; canonical 0.000000 / 100.000 %;
`test-logits-width-probe` worst maxdiff 0; three-device spec purity PASS; MTP four-axis none ==
draft-mtp all axes.  The contributor's numbers remain theirs.

**Integration adaptations.**  (1) Folded by line ownership into existing blocks `0000`, `0003`,
`0005`, `0007`, `0011`, `0016`; no block added, renumbered or retired.  (2) Moved `<cstring>` to the
sorted system-include block and updated the `mm.cuh` comment for Q8_0.  (3) Added two census lines
under the existing `GGML_CUDA_GDN_EPI_LOG` (`row_concat_verify:` for Q6_K/Q8_0 verify row concats and
`qkvz_reorder:`) so each default-on mechanism is non-vacuous in the gate; added the four kill-switch
rows to `DIAGNOSTIC.md` (§7.4 and §64).  (4) Put the `GGML_MMVQ_RDNA4_WEIGHT_RPB == 4` static_assert
in block `0003` where the macro lands (and the field in block `0000`), so closure stays at the
pre-existing 4 rather than adding a new inversion.  (5) Extended `scripts/gate-nemochonk-tensor-split.sh`
(gate 74) with the verify-width census/kill-switch arms on UD-Q4_K_XL and the Qwen3.8-27B Q6_K
reorder/row-concat arm.  (6) Corrected gate 70's pre-existing `ng0` assertion to count verify-width
(`tokens > 1`) `gdn_ng:` lines: `GGML_CUDA_GDN_NG_REPLAY=0` governs the replay scan, so the decode
`tokens 1` line legitimately remains; the gate now passes with the verify line dropping to 0.

**Validation (Linux gfx1201 / ROCm 10.2, tree `2ee74f17d90fae648c1410a148828ae14ddc107f`).**  Whole-set
`all` build rc 0; `validate-set.sh` PASS (strict 21/21, tree match, rung 0 unexplained / 5 new env,
closure 4 within ratchet 32, syntax 63, hub churn 0, credit 0 debt); `check-shlib-symbols.sh` 16/16;
`check-gen-docs.sh` OK; `check-credit.sh` PASS; `check-offline-tests.sh` PASS (4 environment-exempt);
canonical `gate-prefill-logits.sh` 0.000000 / 100.000 %; ub4 A/B Q6_K -0.000000 and Q8_0 0.000000
(100.000 % both); width probe P=4096 PASS maxdiff 0; `gate-nemochonk-tensor-split.sh` PASS; gate 70
PASS; `gate-spec-purity.sh --no-probe --no-four-axis` PASS; MTP four-axis Protocol A none == draft
all axes; `llama-batched-bench -npl 1,4,8` rc 0; coherence 4B `7e6229b260f6`; cross-arch builds rc 0
on gfx1100 (`fingon`, 9B `0fcee4c7c9cb`) and gfx1151 (`halo`, 4B `7e6229b260f6`); GPU journal clean.
Record: `WORKLOG.md` 261222.038/.039, `INVARIANTS.md` r601, `patches/README.md` 261222.038,
`benchmarks/2026-12-22-pr607-nemochonk-verify-concat.md`.
