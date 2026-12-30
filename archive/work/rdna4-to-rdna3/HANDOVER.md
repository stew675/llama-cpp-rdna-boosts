# rdna4-to-rdna3 — fresh-session handover prompt

Paste the following to continue this campaign in a fresh session:

---

Continue the `rdna4-to-rdna3` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo; read `AGENTS.md`
first, then `wip/rdna4-to-rdna3/README.md`, `ITEMS.md`, `HANDOVER.md`, `patches/README.md`,
`results/README.md`, `results/r696-promotion.md`, and `results/r701-i7-tuning-parity-rdna3.md`).  It ports/adapts RDNA4-only optimizations to RDNA3 —
gfx1100/RDNA3_0 on `fingon` and gfx1151/RDNA3_5 on `halo`.  Model scope: NemoChonk Nano-95B-A7B Preview (MXFP4,
GSQ-RCO-IQ3_S), Qwen4 35B-A3B GSQ-RCO-IQ3_S and other quants, Glimmer 1.5 30B Q4_K_XL
(`/llm/models/Glimmer-1.5/30B/Q4_K_XL/`), and Qwen3.8 Flash-Next GSQ-IQ3_XXS
(`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/`).

## Branch / release / working-tree state — read before touching git or the delivery set

* Published release: **`v20-96585a55b-r701`** (base `96585a55b`, tree
  `7ed5b6cbe27d723fe8076ea728c25735cc11c617`, derived tip `4331694f2`; 20 official blocks `0000`-`0019` +
  temporary `0300` = 21 default blocks, 0 optional).  Work continues on branch **`rdna4-to-rdna3`**, rebased
  onto `origin/main` r701 (`865654e1`; former r700 session-9 anchor `dcbe0a9a` is now `9a084159`; the
  session-10 I7 record commit plus the I7 wrap-up commit are the branch tip on `origin/rdna4-to-rdna3`).
* **`~/llama.cpp` must be left clean r701 `4331694f2` (tree `7ed5b6cbe27d723fe8076ea728c25735cc11c617`) and
  rebuilt (`build-rocm`) on BOTH `fingon` and `halo`** after any scratch experiment.  `~/llama.cpp`
  `rdna-boosts` branch is at `4331694f2`; the active campaign patches still apply cleanly to r701.
* **Do NOT commit/push/tag/fork-refresh/trigger containers without explicit maintainer permission for new
  work**, and check whether another campaign/session owns the next revision.  Do not touch delivery
  `patches/`, `release.json`, `WORKLOG.md`, block structure, or `TODO.md` without explicit approval.  Never push
  to upstream llama.cpp; only the personal fork / delivery repo per `AGENTS.md`.
* Raw result `.log` files under `wip/rdna4-to-rdna3/results/` remain untracked/gitignored; `.md`, `.meta`,
  summary timing `.txt`, op-matrix and probe `.txt` records are tracked.  Ask the maintainer before adding raw
  logs to git.

## Already done

* **Session 10 + I7 wrap-up (2026-12-30) — I7 tuning parity COMPLETE experimentally on r700; validated win
  env-wired and folded-ready (NOT folded):** record `results/r701-i7-tuning-parity-rdna3.md`, README §S14,
  patches backed up under `patches/2026-12-30-i7-*.diff`; campaign branch rebased onto r700 and pushed
  (`dcbe0a9a` then the I7 record + wrap-up commits), then rebased onto r701 (`origin/main` `865654e1`,
  anchor `9a084159`) after the r701 release; I7 validation was on the r700 tree, and all active patches
  (`I2`/`I6`/`I7`/`I9`) pass `git apply --check` on r701.  Both boxes were restored clean r700 and
  rebuilt at validation time (shlib 16/16 + GPU faults clean, anchors re-captured); both checkouts are
  now synced to r701 source (`4331694f2`, tree `7ed5b6cbe27d723fe8076ea728c25735cc11c617`), and the
  r701 build/checks are separate from this rebase
  (Qwen4 fingon `01bd36d716b0` / halo `705847fd24a5`, NemoChonk `03538c6bf922`, Glimmer `ffae1bf513fd`,
  Flash-Next `7a8734a9f1a6`).  **One validated win:** RDNA3_5 verify-width multi-row row-block rule at
  `ncols_dst 5..8` except Q8_0 (`patches/2026-12-30-i7-mmvq-rdna35-verify-rpb5-noq8.diff`, updated in place,
  sha256 `8b8518ce…`): **maintainer approved the kill-switch env `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB`** (default
  ON; `=0` restores the pre-E9c single-row launch), now wired host-side (`calc_rows_per_block_weight_host` +
  template `rpb=1` in `launch_ksplit`, including the verify-band guard and row-concat matcher; pure constexpr
  rule unchanged for device code; RDNA4/RDNA3_0 untouched).  Halo batched-bench default vs `=0` (2 interleaved
  rounds): Glimmer `npl=8` TG **89.35/89.01 vs 66.10/65.63 t/s (~+35 % retained)**, NemoChonk GSQ
  **167.47/166.31 vs 160.03/160.32 (+4.5/+3.7 %)**, `npl=4` flat all; width probe PASS maxdiff 0 in both arms
  (identical hashes), `MUL_MAT` 4132/4132 halo, halo text anchors identical both arms, MTP four-axis Qwen4 halo
  `-n 2000` healthy (R/P/C/K acceptance 0.484/0.466/0.582/0.651); fingon Qwen4 `01bd36d716b0` default/`=0`.
  Evidence `.txt` tracked as `results/r701-i7-e9c-env-rpb-*.txt`.  Both boxes restored clean r700 and rebuilt
  after wrap-up (shlib 16/16, GPU faults clean).  Everything else measured and refuted/closed with instruments:
  `mmvf` F16 band no reach (no F16
  MUL_MAT weights in scope; `mul_mat_vec_f_vb` already refuted session 9), `mmvq` MUL_MAT_ID band already
  tuned on r700 / cat2 Q6_K already RDNA3_5 (fires Flash-Next; RDNA3_0 nwarps mismatch) / RDNA3_5 single-token
  `two_rows` refuted, `mmq` small-M Q8_0 J=64 refuted / narrow-tile fallback mixed-refuted / k-quant hipBLASLt
  route blanket RDNA3 port refuted (gfx1100 Glimmer -7 %, gfx1151 Qwen4 -1.5 % vs Glimmer +14..16 % shape
  residual) / `mmvq_extended_rows` no quantized reach, GDN bf16/hilo closed (opt-in only), `hc_pipe` RDNA3_5
  and `exact_nw` RDNA3_0 retune refuted, `norm` narrow verified default-ON (`narrow=110/150`),
  `gdn-conv-store` unreachable on r700 (only `GDN_CONV_DIRECT T=2`).  No delivery patch/release/WORKLOG/TODO/
  tag/push/fork refresh touched.
* **Shipped in r692:** I1 — `GGML_CUDA_QSA3` packed-block QSA prefill default ON for RDNA3_0 (block `0012`);
  I3 IQ/Q2_0 family — exact gfx11 routed-expert INT8-WMMA kernels for `IQ3_S`/`IQ3_XXS`/`Q2_0`/`IQ2_S`/
  `IQ2_XS`/`IQ2_XXS` plus required pool-LIFO hoist (block `0016`).
* **Shipped in r696 (folded into existing blocks; no block added/renumbered; no new env; no TODO):**
  * **I5 A+B + indexer4 default flip** — direct head-256 sparse prefill on RDNA3/3.5 + derived-mask dense-parts
    prefill indexer on gfx11, and `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` default ON for RDNA3_0 (`=0` kill
    switch).  Blocks `0012`/`0014`/`0016`.  Family-switch KLD: gfx1100 combined `0.001378/98.266 %` vs control
    `0.001412/98.413 %`; gfx1151 `0.001282/98.486 %` vs `0.001377/98.242 %`; Qwen4 flip `-0.000007/100.000 %`
    (text unchanged `01bd36d716b0`); `LIGHTNING_INDEXER` 374/374, `FLASH_ATTN_EXT` 8129/8129 both boxes.
    **I5 C (Q8_0 sparse-tile decode) is an instrument ONLY, not promoted** (decode-width KLD FAIL
    `0.001494/97.997 %` vs control `0.001703/98.095 %`, marginal gain; backup kept in `patches/`).
  * **I3 residual** — routed `Q4_K`/`Q5_K`/`Q6_K` exact INT8-WMMA (`WTYPE 9..11`) on gfx11 in block `0016`
    (no new env; exact KLD Q4_K_S `-0.000010/100 %` gfx1100, Q4_K_M `-0.000000/99.993 %` gfx1100 and
    `0.000000/99.995 %` gfx1151; op matrix 181/24/24 + fusion 170/170 both boxes).
  * **I4** — NemoChonk/Qwen4 RDNA4-only exact fusions ported to RDNA3/RDNA3.5 across blocks
    `0007`/`0011`/`0012`/`0014`/`0016`/`0019`, all existing kill switches preserved; exact KLD
    `-0.000000/100.000 %` gfx1100 / `0.000000/100.000 %` gfx1151 vs all switches off.  Residuals preserved: HC
    write fold only on F32-mix packs (MXFP4 BF16 mix), GDN direct-store refuted, shexp co-launch graph-order
    gap, cat2/mixed + mmid mark unreached, qkvz Q6_K unreached, MMB MXFP4 tail/compact/up-act not justified.
  * **I8** — Q4KW **gfx11 prefill-only** Q4_K port (blocks `0007`/`0012`/`0016`), **opt-in default OFF on
    gfx11** (`GGML_CUDA_Q4KW=1`; RDNA4 default ON unchanged), documented in `HIGH-SPEED.md`; prefill KLD
    `0.000389/99.153 %` gfx1100 / `0.000400/98.892 %` gfx1151, decode-width ub1 exact; Glimmer text identical
    both boxes; ruuts MIT credit/NOTICE/third_party extended; weighted multiple-of-16 `MUL_MAT q4_K` fixtures
    present from r695 (3/3 + census both boxes).  **gfx1151 `MMQ_FEW_MULTI`** one-line admit in block `0016`
    + `scripts/gate-rdna-verify-step.sh` (gate 85) PASS on halo.
  * Records: `results/r696-promotion.md`, `WORKLOG.md` 261229.036, `patches/README.md` 261229.036,
    `INVARIANTS.md` r696, `GREEDY-PURITY.md` §148, `DIAGNOSTIC.md`/`ENVIRONMENT.md` §10.12/§64/§70/§73/§75/§81,
    `HIGH-SPEED.md`, `scripts/numeric-defaults.tsv` rows `r696-*`, campaign source snapshot
    `patches/2026-12-29-r696-promotion-source.diff`.  Builds rc 0 + `check-shlib-symbols.sh` 16/16 on both
    boxes; GPU journals clean; anchors Qwen4 `01bd36d716b0`, NemoChonk `03538c6bf922`, Glimmer `ffae1bf513fd`,
    Flash-Next `7a8734a9f1a6`.  Multi-device arms remain delegated/owed.
* **Session 9 (2026-12-30) — I9 Qwen3.8 Flash-Next specifics COMPLETE experimentally (NOT folded; no new code):**
  record `results/r697-i9-flashnext-rdna3.md`, README §S13; new instrument patch
  `patches/2026-12-30-i9-mmvf-vb-gfx11.diff` (sha256 `5ca672e6…`, refuted/not promoted).  gfx1100 Flash-Next arm
  NOW REACHABLE: `-ngl 99 -ncmoe 48 -ot 'per_layer_token_embd.*=CPU' --load-mode dio --lazy-mode on -ctk/-ctv q8_0
  -b/-ub 2048 -fa on -t 8` (pinned mirror pool 40925 MiB, arena 42.6 %, peak 46 GiB RAM / 0 swap, load ~33 s);
  anchor `7a8734a9f1a6` == halo (plain + MTP-3); clean-r696 baseline fingon pp512 337/339, pp2048 1030/1033,
  tg128 45.7/45.4 t/s; the "70.62 GiB > 64 GiB host RAM" note is refuted (PLE never resident).  RDNA4-only
  `c.bf16_dense` default REFUTED on RDNA3 (halo pp2048 -16.5 %, fingon -6.3 %, hipBLASLt-on -13.5 %).  BF16 HC
  `gate-hc-fusions.sh` Flash-Next both boxes (all 10 arms identical `4c3e25f4ca2b`, `[bf16-band320]` census,
  hc_gate_mix BF16 opt-in fires, DSV4 post-RMS fires, pipe-arm gate finding); PLE conv gate PASS both boxes
  (`a753000294c9`) + `gate-ple-advise-once.sh` halo PASS 13/13; q8_0 indexer path verified on both boxes
  (LIGHTNING_INDEXER 374/374 + q8 30/30, text `7a8734a9f1a6` default/fused/chain, halo +0.6..0.7 % deep, no gap);
  MoE plumbing: routed exact census 576 launches identical both boxes, `MUL_MAT_ID` per type 19/88/27/14/14/22/79,
  dense Q2_0 (30 shexp downs) stock MMQ/MMVQ (`MUL_MAT q2_0` 85/85), and with the I6 scratch patch on fingon
  `mmid_512_10` fires (+1.2..1.5 % pp2048), routed-compact MMQ fires all 7 routed types, BF16-router folds
  (tg128 +0.3..0.7 %) and the main-model IQ4_NL shexp down co-launches (`1 co-launched, 0 declined`; residual:
  MTP draft's Q8_0 shexp down declines via gfx1100 `small_m=1`); `gate-qsa-multiseq-purity.sh` halo Flash-Next
  GATE PASS 21/21 (GQA-12, qsa3 shapes); `mul_mat_vec_f_vb` gfx11 port tested and refuted (flat/unreachable —
  fused BF16 HC up kernel serves the eligible shapes).  Both boxes restored clean r696 and rebuilt; nothing
  folded/pushed/released.
* **Session 8 (2026-12-30) — I2 Qwen4/Flash-Next QSA/indexer parity COMPLETE experimentally (NOT folded):**
  patch `patches/2026-12-30-i2-qsa-indexer-rdna3.diff` (sha256 `a4e94504…`), record
  `results/r696-i2-qsa-indexer-rdna3.md`, README §S12.  gfx1100 dense-shortcut default OFF (always-QSA prefill,
  +2.20/+4.50/+2.10/+1.60 % pp512/2048/4096/8192), auto `LLAMA_QSA_SCORE_WMMA` threshold 0 (always fused WMMA
  indexer, parity/+0.5..0.6 % deep), gfx1100 decode crossover dense-always confirmed, `indexer_relu_sum` matcher
  fixed but RDNA3_0 admission reverted (flat/slightly slower; closed by fused default), RDNA3_5 q8 dense decode
  indexer (+0.1..0.7 %, KLD ctx-2560 ub7 0.000494/99.531 % PASS absolute).  Existing kill switches only; family
  KLD gates PASS under control calibration; `LIGHTNING_INDEXER` 374/374 both; shlib/faults clean; both boxes
  restored clean r696 and rebuilt.  No open I2 sub-items; nothing folded/pushed/released.
* **Session 7 (2026-12-30) — I6 MoE plumbing ported/validated experimentally on r696 (NOT folded):** patch
  `patches/2026-12-30-i6-moe-plumbing-rdna3.diff` (sha256 `c1c87def…`), record
  `results/r696-i6-moe-plumbing-rdna3.md`, README §S11.  Routed-compact MMQ admits RDNA3_0 (+ IQ bands via
  `mmq_rdna3_id_iq_bands`), `mm_ids_helper_512_10` admits RDNA3_0, BF16-router 512-expert topk-moe verify fold
  admits RDNA3_0+RDNA3_5; no new env (existing `GGML_CUDA_DISABLE_MMQ_ROUTED`, `_DISABLE_MMID_512`,
  `GGML_CUDA_ROUTER_TOPK_RDNA3_VERIFY`, `GGML_CUDA_ROUTER_TOPK`).  `MUL_MAT_ID` op matrix 1805/1805 both boxes;
  text anchors identical; censuses fire (temporary scratch prints removed; BF16 router census via existing env);
  timing Qwen4 GSQ ub256 pp512 +0.45 % / pp2048 +0.68 %, mmid helper-cost halo GPU-resident +0.28..0.83 %,
  Flash-Next halo BF16-router tg128 +0.45 %; shlib 16/16 + GPU faults clean both; both boxes restored clean
  r696 and rebuilt.  Residual: router+shexp co-launch graph-order reach on NemoChonk; gfx1151 Q8_0 down
  nwarps=2 packing if it arms.  No delivery patch/release/WORKLOG/TODO/tag/push/fork refresh touched.

## Next queued work (details/file/line refs/models/oracles in `ITEMS.md`)

1. **I6 — MoE plumbing on gfx1100/gfx1151:** session 7 ported/validated experimentally (see above / §S11):
   routed-compact MMQ + IQ bands, `mm_ids_helper_512_10`, BF16-router 512-expert topk-moe verify fold — awaiting
   the maintainer's fold decision.  Remaining I6 item: router+shexp co-launch reach/packing (graph-order gap on
   NemoChonk; gfx1151 Q8_0 down nwarps=2 packing if it arms).
2. **I9 — Flash-Next specifics: COMPLETE experimentally in session 9** (see above / §S13; nothing folded; no open
   I9 sub-items remain).  Residuals: MTP draft Q8_0 shexp down `small_m=1` co-launch decline on gfx1100;
   `gate-hc-fusions.sh` BF16-class pipe-census/anchors; `gate-ple-conv.sh` unserved-iGPU arm labelling.
3. **I2 — Qwen4 QSA/indexer policy residuals:** **COMPLETE experimentally in session 8** (see above / §S12;
   patch awaiting the maintainer's fold decision).  No open I2 sub-items remain.
4. **I7 — tuning parity: COMPLETE experimentally in session 10 + wrap-up** (see above / §S14; nothing folded).
   The RDNA3_5 verify-rpb win's approved env `GGML_CUDA_MMVQ_RDNA35_VERIFY_RPB` is wired and validated default/`=0`
   (patch sha256 `8b8518ce…`), so it is **folded-ready** and awaits the maintainer's fold decision; all other I7
   sub-items are closed/refuted with instruments.  Per the maintainer's plan, promotion of all patches we have
   now (I6 + I2 + I9 + I7) is the next step, then a separate campaign for the residuals.
5. **I4/I8/I3 residuals as recorded:** shexp-down co-launch reorder; RDNA3_5 Q8_0 co-launch packing; cat2/mixed/
   mmid reach; HC BF16-mix reach; MMB MXFP4 tail/up-act only with a measured win; Q4KW gfx11 Q5_K/Q6_K breadth,
   routed/MoE Q4_K and RDNA4 repacked-decode re-measure; gfx1151 MMQ_FEW Q4_K `2xint2` loader gap; routed
   `IQ1_M`; gfx1151 routed Q4_K big-tile tuning; gfx1100 Flash-Next arm (DONE in I9).

## Oracles / rules / standing preferences

* Declare the oracle before measuring: same-seed greedy text on/off on both boxes (`prompts/prose-rdna-boosts.txt
  -n 16 --seed 42 --temp 0 --single-turn --no-display-prompt`, no `-lv`), the existing census line proving the
  mechanism fired (do not add a new env without maintainer approval), prefill-logit KLD where logits can move,
  relevant existing gates (`gate-nemochonk-*.sh`, `gate-host-pool.sh`, `gate-moe-*.sh`, `gate-rdna-verify-step.sh`,
  `test-backend-ops`, `llama-batched-bench -npl 1,4,8`, `check-gpu-faults.sh`, `check-shlib-symbols.sh`).
* Pins: `HIP_VISIBLE_DEVICES=0` on `fingon`, `ROCBLAS_USE_HIPBLASLT=0` on every fresh-process A/B, and
  `MOE_EXPERT_HEATMAP=load` on every MoE arm.  Never run benchmarks in parallel.  For long decode timing arms on
  host-offload/GPU-resident shapes use long generations (e.g. `-n 1024`), interleaved rounds, `-r 1`, on
  `fingon` host-expert and `halo` GPU-resident shapes where applicable.
* Default-on policy: a faster, fidelity-clean (text + KLD family-switch/control, width purity, op matrix)
  mechanism is default ON with an env kill switch that only disables it; lossy/over-limit arms stay opt-in and
  priced (`HIGH-SPEED.md`).  Adapt gfx12 tiles/layouts/thresholds; keep other families intact and run shared
  code text checks (Qwen4/Flash-Next/Glimmer).
* Everything stays in `wip/rdna4-to-rdna3/` until explicit promotion.  Back up every new experimental patch in
  `wip/rdna4-to-rdna3/patches/` with a row + sha256 in its `README.md`; put result records/logs under
  `results/` and update `results/README.md`, `README.md` §findings/§S*`, `ITEMS.md`, `HANDOVER.md`,
  `wip/CAMPAIGNS.md`.
* **Report findings/open questions before any delivery-affecting commit/tag/push/fork refresh/container
  trigger.**  Check whether another session owns the next revision.  After scratch experiments restore clean
  r696 on both boxes (`fingon` + `halo`) and rebuild.  The `halo` delivery checkout is synced to the delivery
  scripts and `~/llama.cpp` at the r696 candidate (tree `481d50543e0e...`); Qwen4 GSQ-RCO-IQ3_S uses the scratch
  shard symlink dir `~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/`; NemoChonk uses `-ncmoe 40
  --host-experts auto -lm dio` on fingon (GSQ path `.../GSQ_RCO_IQ3_S/`) or GPU-resident on halo
  (`/llm/models/NemoChonk-Nano/95B-A7B-Preview/`); Flash-Next loads on `halo` with
  `-ot "per_layer_token_embd.*=CPU"`.
