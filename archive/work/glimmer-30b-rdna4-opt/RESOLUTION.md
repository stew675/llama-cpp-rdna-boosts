# RESOLUTION — `glimmer-30b-rdna4-opt` archived at r690

**Archived 2026-12-29 (release `v20-96585a55b-r690`).**  The campaign directory moved whole from
`wip/glimmer-30b-rdna4-opt/` to `archive/work/glimmer-30b-rdna4-opt/` with no stub; its records, patch snapshots
and `scripts/quick.sh` are preserved as written.

## What was promoted

Two safe, bit-identical Glimmer candidates were promoted into the delivery by
`scripts/fold-into-blocks.py` (owner = the last old block touching `ggml/src/ggml-cuda/mmq-few.cu`, block
`0016`; block `0007` remains the few-row WMMA layer; `q8_1_cache_get` is block `0012`'s).  No block was added,
renumbered or retired; block closure stayed 17 within ratchet 32 and rung reconciliation read 0 unexplained /
0 moved / 0 new.

* `patches/0001-mmq-few-q4k-2xint2-q8-cache.patch` — RDNA4 Q4_K `2xint2` half-warp `qs` loader in
  `mmq_few_wmma_vec_dot_q45_K()` plus `q8_1_cache` (`layout=2`) reuse for the few-row WMMA `src1_q`
  quantisation.  Bit-identical; gfx1201 reporter quick f16 97.63 -> 98.66 t/s, op n=16 50.2 -> 46.5 us,
  n=9 57.4 -> 45.7 us, width probe PASS maxdiff 0.
* `patches/0002-mmq-few-multi-rdna4.patch` — extends `GGML_CUDA_MMQ_FEW_MULTI` from RDNA3_0-only to RDNA3_0 or
  RDNA4 (`ggml_cuda_rdna_few_waves()`), so Glimmer's Q/K/V (`n=3`) and FFN gate/up (`n=2`) share one wide
  few-row WMMA launch at 9..16 columns on gfx1201.  Bit-identical; gfx1201 reporter quick f16 default 98.11 ->
  99.09-99.24 t/s, fixed-width `p_cum=0` 96.69/96.51 -> 98.56/98.46 t/s, q8_0 fixed-width 89.56 -> 90.43 t/s,
  same-seed greedy text identical (`02b981f1f8ed`), width probe PASS; `llama-bench` pp9/16/512
  284.28/484.60/1451.49 -> 288.25/490.58/1452.56 t/s.  The old r640 gfx1201 trial did not reproduce with the
  current `max_waves=9` wide kernel.
* Credit: patch `0001` derives from ruuts' MIT `muse-glimmer-1.5-r9700` (Ruud Seydel) -> `CONTRIBUTORS.md`
  row (`register`), `third_party/ruuts/` licence copy, `NOTICE` scope.

**Release:** `v20-96585a55b-r690`, base `96585a55b`, tree
`a91d15143ad7abc6958643c849e45afbe385be2d`, derived tip `62296b893` (21 default patches: 20 official
`0000`-`0019` + temporary `0300`, 0 optional).  Delivery-repo records: `WORKLOG.md` 261229.012/.013,
`INVARIANTS.md` r690 + the corrected r640 scope note, `patches/README.md` 261229.012, `DIAGNOSTIC.md` /
`ENVIRONMENT.md` §67, `scripts/numeric-defaults.tsv` rows `r690-few-row-q4k-2xint2` and `r640-mmq-few-multi`,
gate 85 `scripts/gate-rdna-verify-step.sh` updated to expect `mmq_few_multi` on gfx1100 and gfx1201 (gfx1151
inert).

## What stayed WIP

* **Q4KW / `GGML_CUDA_Q4KW` was NOT promoted.**  It is not in `patches/` or `release.json`; it remains an
  opt-in default-OFF WIP arm in the live follow-up campaign
  [`wip/q4kw-rdna4-general/`](../../../wip/q4kw-rdna4-general/README.md), which also carries its cumulative
  snapshot (`2026-12-29-q4kw-prefill-optin.patch`, containing `0001` + `0002` + Q4KW) and `scripts/quick.sh`.
  It still owes decode T=1 parity (plain tg128 -3.2 %), a decode-width numeric gate, cross-arch/quant breadth
  and a maintainer numeric-policy / promotion decision; credit and `third_party/` attribution must travel with
  it before any promotion.
* The experimental `2026-12-29-experimental-few3wide-vdr4-sampling.patch` remains archived only (changes text /
  breaks W=1..2 width purity; not promoted).
* The f16 vs q8_0 KV finding is a user configuration result, not a delivery code change.

## Release actions (2026-12-29)

* Integration/release commit `b2c213565bacb76a22bbe44325786ccab50b50c6` on delivery `main`, annotated tag
  `v20-96585a55b-r690` (tag object `10ed67b5ff1917468bc8697d3b0e4a0dcf0cdfdb`), pushed to origin.
* Personal fork `rdna-boosts` refreshed and pushed to `62296b893d000daa55a06f5df730f144747cf053` (tree
  `a91d15143ad7abc6958643c849e45afbe385be2d`) via `scripts/fork-refresh.sh --build --gates --push --yes`;
  `gh api` and `git ls-remote` agree; never pushed to upstream.
* Cross-arch builds/coherence/gate 85 PASS on gfx1100 (`fingon`) and gfx1151 (`halo`); local gfx1201 ladder,
  width probe, MUL_MAT, prefill-logit exact points, coherence, MTP Protocol A and batched-bench PASS.
* Off-host worker `radiance` built and pushed the r690 images and reported `pushed` at 09:28
  (`build-v20-96585a55b-r690.log`): push-time `verify_published` verified all 6 tags resolve at
  `sha256:f97e2329d250` and `MODULE` covers the eleven-arch list; `WORKLOG.md` 261229.013 has the record.
