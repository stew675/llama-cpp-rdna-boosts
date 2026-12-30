# r696 — rdna4-to-rdna3 promotion record (I5 A+B + indexer4 default, I3 residual, I4 NemoChonk fusions, I8 Q4KW gfx11 + gfx1151 MMQ_FEW_MULTI)

Date: 2026-12-29.  Delivery tree: `v20-96585a55b-r696` (base `96585a55b`, tree
`481d50543e0e91e83045d4ad649e5815958977f1`, derived tip `a44257902`, 20 official + `0300` = 21 default
blocks, 0 optional).  Source candidate committed locally on `~/llama.cpp` as `a71f7338d` (tree
`481d50543e0e...`) over r695 (`6a9d56576`), folded with `scripts/fold-into-blocks.py` (last-touch; no block
added, renumbered or retired; no `TODO.md` change).  Both `fingon` (gfx1100) and `halo` (gfx1151) were built
on the candidate tree (whole-set `all` rc 0) and left for the release refresh step.

## Promoted items

* **I5 A+B + indexer4 default flip** — `wip/rdna4-to-rdna3/patches/2026-12-29-i5-direct-sparse-and-derived-indexer-rdna3.diff`
  (`84dfdde8…`) folded into blocks `0012` (`lightning-indexer.cu`, `src/models/nemochonk.cpp`), `0014`
  (`src/llama-graph.cpp`) and `0016` (`fattn.cu`) by last-touch; `indexer4_arch_enabled()` now defaults ON for
  RDNA3_0 (`GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=0` kill switch; RDNA3_5/RDNA4 already ON).  I5 C
  (`2026-12-29-i5-q8-sparse-decode-rdna3.diff`) is **not** folded — kept as instrument only (decode-width KLD
  gate failed `0.001494 / 97.997 %` vs control `0.001703 / 98.095 %`, marginal +0.56..0.77 % at 32K).
* **I3 residual** — `wip/rdna4-to-rdna3/patches/2026-12-29-routed-kquant-gfx11.diff` (`44974976…`) folded into
  block `0016` (`mmb.cu`): routed `Q4_K`/`Q5_K`/`Q6_K` exact INT8-WMMA `WTYPE 9..11`, no new env.
* **I4 NemoChonk exact fusions** — `wip/rdna4-to-rdna3/patches/2026-12-29-nc-i4-all-fusions-rdna3.diff`
  folded into blocks `0007`/`0011`/`0012`/`0014`/`0016`/`0019`; all existing kill switches preserved;
  residuals unchanged (HC write fold only on F32-mix packs; GDN direct-store refuted; shexp co-launch
  graph-order gap; cat2/mixed + mmid mark unreached; qkvz Q6_K unreached; MMB MXFP4 tail/compact/up-act not
  justified).
* **I8 Q4KW gfx11 prefill-only** — `wip/rdna4-to-rdna3/patches/2026-12-29-q4kw-gfx11-prefill-only.diff`
  rebased/merged into the r695 Path B `q4kw-rdna4.cuh` (blocks `0007`/`0012`/`0016`); **opt-in default OFF on
  gfx11** (`GGML_CUDA_Q4KW=1`, RDNA4 stays default ON), documented in `HIGH-SPEED.md`.  ruuts MIT credit/notice
  extended (`third_party/ruuts/`, `NOTICE`, `CONTRIBUTORS.md`).  The r695 multiple-of-16 weighted
  `MUL_MAT q4_K` test cases (`m=256,n=48,k=512`, `m=512,n=64,k=256`) already exercise the gfx11 path.
* **I8 gfx1151 MMQ_FEW_MULTI** — `wip/rdna4-to-rdna3/patches/2026-12-29-mmq-few-multi-gfx1151.diff`
  folded into block `0016` (`mmq-few.cu` one-line admit) with `scripts/gate-rdna-verify-step.sh` (gate 85).
* Full promotion source snapshot against r695: `../patches/2026-12-29-r696-promotion-source.diff`
  (historical campaign diffs against r692 remain kept; the delivery `patches/` are the source of truth).

## Validation evidence (tree `481d50543e0e91e83045d4ad649e5815958977f1` / candidate tree)

* **Builds**: whole-set `all` rc 0 on `fingon` (gfx1100) and `halo` (gfx1151); `check-shlib-symbols.sh` 16/16
  both boxes; `check-gpu-faults.sh` kernel/load clean both boxes.
* **Greedy text anchors** (no `-lv`, prose prompt `-n 16 --seed 42 --temp 0`): Qwen4 GSQ gfx1100
  `97 chars sha=01bd36d716b0` (default/off/on identical); NemoChonk GSQ & MXFP4 gfx1100+gfx1151
  `86 chars sha=03538c6bf922`; Glimmer Q4_K_XL gfx1100+gfx1151 `65 chars sha=ffae1bf513fd`
  (default/on/off identical); Flash-Next GSQ gfx1151 `82 chars sha=7a8734a9f1a6`.
* **I5**: gfx1100 combined sparse prefill + derived indexer family-switch KLD **0.001378 / 98.266 %** vs
  same-kernel ub256 control **0.001412 / 98.413 %** (base PPL 6.7986, control 6.7970, `r696-i5-combined-kld-8192-fingon.log`);
  gfx1151 **0.001282 / 98.486 %** vs control **0.001377 / 98.242 %** (base 6.7867, control 6.7888,
  `r696-i5-halo-kld.log`); NemoChonk census gfx1100 shows `NemoChonk indexer prefill: derived=1 tokens=8192 ...
  parts=16`, `sparse FA census ... ncols1=8 ncols2=8 ... derived=1`, plus I4 censuses
  (`r696-nemochonk-gsq-census-fingon.log`).  Qwen4 gfx1100 indexer4 default-flip family-switch KLD
  `-0.000007 / 100.000 %` ctx 16384 ub1024 vs env-off (control 0.019134 / 94.897 %, base 4.0130, control
  4.0231, `r696-i5-idx4-qwen4-16k-kld.log`) and `-0.000011 / 100.000 %` ctx 8192 ub2048
  (`r696-i5-idx4-qwen4-8k-ub2048-kld.log`); greedy text identical (`r696-qwen4-idx4-text-*.log`);
  `LIGHTNING_INDEXER` 374/374 and `FLASH_ATTN_EXT` 8129/8129 on both boxes.
* **I3**: `MUL_MAT_ID` with `GGML_CUDA_MMB_MIN_T=1`: q4_K 181/181, q5_K 24/24, q6_K 24/24 on gfx1100 and
  gfx1151; `MUL_MAT_FUSION -p type=q4_K` 170/170 gfx1100; prefill KLD exact vs `GGML_CUDA_MMB_ROUTED=0`:
  Qwen4 Q4_K_S gfx1100 `-0.000010 / 100.000 %` (`r696-routed-kquant-qwen4q4ks-kld-exact.log`), Qwen4 Q4_K_M
  gfx1151 `0.000000 / 99.995 %` (`r696-routed-qwen4q4km-kld-halo.log`).
* **I4**: prefill KLD vs all I4 RDNA3 kill switches off: gfx1100 `-0.000000 / 100.000 %`
  (`r696-i4-fingon-kld.log`), gfx1151 `0.000000 / 100.000 %` (`r696-i4-halo-kld.log`); census fires GDN
  front/tail/conv+front, `hc_read_norm_q8_1`, `STEP6_PREFILL_NORM`, `RMS_NORM narrow`, router fold T=2/4,
  `ffn_act_q8_1`, `qkv_direct_store`, etc.
* **I8**: Glimmer Q4KW prefill family-switch KLD gfx1100 **0.000389 / 99.153 %** (control 0.000001 / 100 %;
  `r696-q4kw-gfx11-kld-prefill.log`) and gfx1151 **0.000400 / 98.892 %** (control 0.000000 / 100 %;
  `r696-q4kw-kld-prefill-halo.log`); decode-width ub1 exact `0.000001 / 100.000 %` gfx1100
  (`r696-q4kw-gfx11-kld-ub1.log`) and `-0.000001 / 100.000 %` gfx1151 (`r696-q4kw-kld-ub1-halo.log`);
  weighted `MUL_MAT` q4_K fixture 3/3 on both boxes with `Q4KW CENSUS` (`r696-q4kw-weighted-halo.log`);
  `gate-rdna-verify-step.sh` (gate 85) **PASS** on halo (`r696-gate-rdna-verify-step-halo.log`), W16
  `rdna-few-waves: mmq_few_multi type=q4_K n=2 ncols=16/12`, DFlash text `9c7d38614880`.
* **Docs/registers**: `HIGH-SPEED.md`, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §10.12/§64/§70/§73/§75/§81,
  `scripts/numeric-defaults.tsv` rows `r696-*`, `patches/README.md` 261229.036, `CONTRIBUTORS.md`, `NOTICE`,
  `third_party/ruuts/README.md`, `GREEDY-PURITY.md` §148, `INVARIANTS.md` r696, `MANIFESTS.md`,
  `WORKLOG.md` 261229.036.
* **Not run / delegated here**: multi-device (`-sm tensor`/`-sm layer` 2+ devices) prefill KLD/text/server arms
  (1-GPU `fingon`; `halo` single iGPU) and the default-model `gate-host-pool.sh` / `gate-nemochonk-*.sh`
  default paths (their default Flash-Next/UD-Q4_K_XL models are absent or different on these boxes; the
  equivalent text/KLD/census/op-matrix arms were run above).  Static/delivery checks
  (`validate-set.sh`, `check-credit.sh`, `check-gen-docs.sh`, rung/closure/syntax/whitespace) are recorded in
  `WORKLOG.md` 261229.036.

## Backups / residuals

* I5 C instrument `../patches/2026-12-29-i5-q8-sparse-decode-rdna3.diff` (NOT promoted; decode-width KLD FAILED).
* Historical campaign diffs remain under `../patches/` against r692; promotion source snapshot against r695 is
  `../patches/2026-12-29-r696-promotion-source.diff`.
* Residuals for the next session: I6 MoE plumbing (routed-compact MMQ, `mm_ids_helper_512_10`, BF16-router
  512-expert topk-moe verify, router+shexp co-launch reach), I9 Flash-Next specifics (gfx1100 arm), I2
  QSA/indexer policy residuals, I7 tuning parity, I4/I8/I3 residuals as listed in `ITEMS.md`.
