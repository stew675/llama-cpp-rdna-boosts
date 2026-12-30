# rdna4-to-rdna3 — fresh-session handover prompt

Paste the following to continue this campaign in a fresh session:

---

Continue the `rdna4-to-rdna3` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo; read `AGENTS.md`
first, then `wip/rdna4-to-rdna3/README.md`, `ITEMS.md`, `HANDOVER.md`, `patches/README.md`,
`results/README.md`, and the newest result records under `results/`).  It ports/adapts RDNA4-only
optimizations to RDNA3 — gfx1100/RDNA3_0 on `fingon` and gfx1151/RDNA3_5 on `halo`.  Model scope:
NemoChonk Nano-95B-A7B Preview (MXFP4, GSQ-RCO-IQ3_S), Qwen4 35B-A3B GSQ-RCO-IQ3_S and other quants, Glimmer
1.5 30B Q4_K_XL (`/llm/models/Glimmer-1.5/30B/Q4_K_XL/`), and Qwen3.8 Flash-Next GSQ-IQ3_XXS
(`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/`).

## Branch / release / working-tree state — read before touching git or the delivery set

* Published release: **`v20-96585a55b-r692`** (tree `527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip
  `e0e7ee1df`, base `96585a55b`; 20 official blocks `0000`-`0019` + temporary `0300` = 21 default blocks, 0
  optional).  Work continues on local branch **`rdna4-to-rdna3`**.
* **`~/llama.cpp` is restored to clean r692 `e0e7ee1df` and rebuilt (`build-rocm`) on BOTH `fingon` and
  `halo`** after the last session's scratch experiments.
* **Branch `rdna4-to-rdna3` is up to date on `origin/rdna4-to-rdna3`** — session 3 (`562ab0ec`), the
  session-4 routed-kquant patch/docs/record (`4cf7bee4`), and the follow-up commits that untracked **all**
  raw result `.log` files under `wip/rdna4-to-rdna3/results/` and added `wip/rdna4-to-rdna3/results/*.log` to
  `.gitignore` (HEAD `372cd3bd`; log files remain on disk; records, op-matrix `.txt` and gate `.meta` stay
  tracked).  Raw logs are not pushed — ask the maintainer before re-adding any.  **Session 5 left its I5
  patches, result record, op-matrix `.txt`, gate `.meta` and README/ITEMS/HANDOVER/results/README edits
  UNCOMMITTED in the local working tree** (not committed/pushed per the rule below); the raw I5 `.log` files
  are on disk and gitignored.  Nothing is folded into delivery `patches/`, `release.json`, `WORKLOG.md` or
  `TODO.md`.
* **Do NOT commit/push/tag/fork-refresh/trigger containers without explicit maintainer permission for new
  work**, and check whether another campaign/session owns the next revision.  Do not touch delivery
  `patches/`, `release.json`, `WORKLOG.md`, block structure, or `TODO.md` without explicit approval.  Never push
  to upstream llama.cpp; only the personal fork / delivery repo per `AGENTS.md`.

## Already done

* **Shipped in r692:** I1 — `GGML_CUDA_QSA3` packed-block QSA prefill default ON for RDNA3_0 (block `0012`);
  I3 IQ/Q2_0 family — exact gfx11 routed-expert INT8-WMMA kernels for `IQ3_S`/`IQ3_XXS`/`Q2_0`/`IQ2_S`/
  `IQ2_XS`/`IQ2_XXS` plus required pool-LIFO hoist (block `0016`).  Details in README §S1/§S5, `ITEMS.md`.
* **Experimental, backed up, not folded** — all under `wip/rdna4-to-rdna3/patches/` with sha256s in its
  `README.md`; records in `results/`:
  * **NemoChonk I4 sessions 1 + 2** on gfx1100 + gfx1151: GDN front/tail/conv+front, HC read-norm + tiny-K +
    norm narrow; gfx1151 GDN gate/beta + row folds; mmvq decode folds; q/k/v direct store + qkvz reorder;
    router+topk-moe bias fold (512 F32 T=1/2/4); FFN-act Q8_1 decode + xsplit.  Full r692 combined diff:
    `2026-12-29-nc-i4-all-fusions-rdna3.diff` (also session-1/2 combined + six per-group diffs).  Text anchors
    identical across all switches, KLD PASS each, gfx1100 decode +3..8 % / prefill host-read bound, gfx1151
    GPU-resident pp/tg gains recorded in `results/r692-nemochonk-i4-session2-{fingon,halo}.md`.  Residuals:
    HC write/write+read fold only on F32-mix packs (MXFP4 `hc_*_mix` is BF16); GDN direct-store refuted;
    shexp-down co-launch graph-order reach gap on NemoChonk; cat2 mixed/mmid mark unreached; qkvz Q6_K
    unreached; up-act epilogue dead (`(mode & 9) == 9`); MMB MXFP4 tail/compact not justified.
  * **I8 session 3 — Q4KW gfx11 prefill-only (final)** — `patches/2026-12-29-q4kw-gfx11-prefill-only.diff`
    (sha256 `1a0d8bbc…`) + one-line gfx1151 `MMQ_FEW_MULTI` `patches/2026-12-29-mmq-few-multi-gfx1151.diff`
    (sha256 `e8aa4f7d…`); record `results/r692-q4kw-gfx11-port.md`, README §S7.
    - **Design:** gfx11 Q4KW is **prefill-only over the original `block_q4_K` layout (no repack)**; `T <= 32`
      runs the untouched stock exact decode path; FP16-WMMA prefill + fused SwiGLU read original blocks via
      `q4kw_w_hdr`/`q4kw_w_qs_half` with non-coop templates `<8,1,1,3>/<8,1,1,4>/<8,1,1,8>` and SwiGLU
      `<4,1,3>/<4,1,4>/<4,2,4>`; `q4kw_rdna3_prefill_weight` guards only prefill-competing fusions; census
      `Q4KW: gfx11 prefill-only: N Q4_K weight tensor(s) eligible (no repack)`.  Default OFF opt-in
      `GGML_CUDA_Q4KW=1` (`_GLU=0`, `_CACHE=0` A/B kills).  RDNA4 repacked arm unchanged (no RDNA4 box here).
    - **Results:** Glimmer text identical on/off both boxes (`65 chars sha=ffae1bf513fd`); prefill KLD
      gfx1100 `0.000396 / 99.022 %`, gfx1151 `0.000391 / 98.794 %` (PASS); decode-width `--ub 1` KLD **exact**
      `0.000001` / `-0.000001` (100 % top-p); ub32/48/64 PASS; Qwen4 GSQ control-pass `0.020691/94.412 %` vs
      control `0.024325/93.824 %`.  Timing (2 interleaved rounds, `-r 1`): gfx1100 pp512/2048/4096
      **+14.7..15.6 %**, tg128 **parity**; gfx1151 pp **+15.3..16.5 %**, tg128 **parity**.  The first
      repacked-decode port (`2026-12-29-q4kw-gfx11-port.diff`) is kept as instrument (it regressed tg128
      -13 % on gfx1100 and was superseded).
    - **Maintainer instructions already applied:** Q4KW stays default OFF and is documented in `HIGH-SPEED.md`
      (lossy prefill option); `scripts/gate-rdna-verify-step.sh` (gate 85) updated to expect
      `mmq_few_multi` on gfx1151 (staged, becomes effective when the one-line admit is folded).
    - **Owed before any promotion:** ruuts MIT credit/licensing (`third_party/ruuts/`, `CONTRIBUTORS.md`); a
      multiple-of-16 weighted `test-backend-ops MUL_MAT q4_K` case (current weighted case `m=6170` never
      fires the path); Q4KW breadth (`Q5_K`/`Q6_K`/`Q8_0`/`IQ4_NL`, routed/MoE Q4_K); RDNA4 decode-parity
      re-measure.  gfx1151 `MMQ_FEW_MULTI` census fires, text identical, op matrix 229/229, pp16 flat/noise;
      gfx1151 `MMQ_FEW` Q4_K `2xint2` loader gap remains (mirrored gfx11 fragment layout).
  * **I3 residual — routed k-quants on gfx11 (session 4, experimental, not folded; committed/pushed as `4cf7bee4`):**
    `patches/2026-12-29-routed-kquant-gfx11.diff` (sha256 `44974976…`) extends the gfx11 routed-exact harness
    with `Q4_K`/`Q5_K`/`Q6_K` (`WTYPE 9..11`) in both gemm and fused GLU, matching the dense gfx11 k-quant
    arithmetic (DS4 for Q4_K/Q5_K, D4 + per-16 scales for Q6_K); no new env (existing `GGML_CUDA_MMB_ROUTED=0`
    / `GGML_CUDA_MMB_TYPES` kill switches); census `q4k/q5k/q6k` fields.  Op matrix both boxes q4_K 181/181,
    q5_K 24/24, q6_K 24/24, fusion q4_K 170/170; Qwen4 Q4_K_S/M text identical on/off (`03b1af935ca0` /
    `6eb2f35ba14d` fingon, `711e2772efd3` halo); prefill KLD exact vs stock `-0.000010/100.000 %`,
    `-0.000000/99.993 %`, `0.000000/99.995 %`; fingon Q4_K_S prefill +0.8..+2.4 % / tg128 flat; halo Q4_K_M
    pp512 +0.9..+2.8 %, pp2048 +0.5..+0.6 %, pp4096 neutral/−1 %; batched S_PP +0.5..+3.5 %; shlib + GPU
    faults clean.  Record `results/r692-routed-kquant-gfx11.md`, README §S8.
  * **I5 session 5 — sparse prefill + derived indexer on gfx11 (experimental, not folded; local uncommitted):**
    record `results/r692-i5-sparse-and-indexer-rdna3.md`, README §S9, patches `patches/2026-12-29-i5-*.diff`.
    **A direct sparse prefill** (`i5-direct-sparse-prefill-rdna3.diff`, sha256 `7cb8d15b…`): graph
    `direct_sparse` + `fattn.cu` head-256 sparse MMA admit `gfx>=0x1100`; census fires, 8K/prose text and
    shared anchors identical, KLD PASS both boxes (fingon 0.001271/98.364 % vs control 0.001412/98.413 %;
    halo 0.001345/98.266 % vs 0.001377/98.242 %; combined halo 0.001282/98.486 % vs 0.001377/98.242 %); halo
    GPU-resident pp8192/16384/32768 **+9.3..11.1 / +24.3..25.6 / +53.8..54.1 %** (GSQ) and
    **+9.7..10.9 / +27.9..29.1 / +58.0..59.0 %** (MXFP4); fingon host-expert GSQ **+2.9..3.0 / +12.2..12.7 /
    +32.6..32.9 %**; decode unchanged.  **B derived-mask + dense-parts prefill indexer**
    (`i5-derived-indexer-rdna3.diff`, sha256 `add6f799…`): gfx11 WMMA4 keyreg derived branch, Q8_0 keys on
    RDNA3, model gates; RDNA3_5 default-on via existing indexer4 enablement, RDNA3_0 behind existing
    `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100=1`; census fires both boxes, text/anchors identical, KLD PASS
    (fingon env-on 0.000583/98.828 % vs control 0.001385/98.364 %; halo default 0.001320/98.559 % vs
    0.001374/98.242 %); halo pp **+1.0..2.8 %**, fingon env-on **+0.3..2.0 %**.  Recommended combination A+B:
    `i5-direct-sparse-and-derived-indexer-rdna3.diff` (sha256 `84dfdde8…`).  **C Q8_0 sparse-tile decode**
    (`i5-q8-sparse-decode-rdna3.diff`, applies on A) is **NOT recommended**: decode census fires but 8K `-n 64`
    text moved and the halo decode-width family-switch KLD gate FAILED (0.001494/97.997 % vs control
    0.001703/98.095 %), with only +0.56..0.77 % tg256@d32768 (8K flat).  `LIGHTNING_INDEXER` 373/373+374/374,
    `FLASH_ATTN_EXT` 8129/8129 both boxes, shlib 16/16, GPU faults clean; both boxes restored clean r692.
  * Validation on both boxes: `check-shlib-symbols.sh` 16/16, GPU journals clean; both boxes restored to
    clean r692 and rebuilt.  New campaign patches verified to apply cleanly to clean r692 individually and in
    sequence.

## Next queued work (details/file/line refs/models/oracles in `ITEMS.md`)

1. **I3 residual — routed k-quants on gfx11:** `Q4_K`/`Q5_K`/`Q6_K` are ported experimentally (session 4,
   §S8; `patches/2026-12-29-routed-kquant-gfx11.diff`), validated exact on both boxes with fingon +0.8..2.4 %
   prefill and halo pp4096 neutral/−1 % (gfx1151 big-tile tuning still owed).  Needs a maintainer fold
   decision before promotion; `IQ1_M` remains stock MMQ and the gfx1100 Flash-Next arm is still owed.
2. **I5 — NemoChonk sparse attention/indexer RDNA4 gates:** session 5 (S9) ported **A direct sparse prefill**
   and **B derived-mask + dense-parts prefill indexer** (recommended A+B patch
   `patches/2026-12-29-i5-direct-sparse-and-derived-indexer-rdna3.diff`, validated both boxes, not folded);
   **C Q8_0 sparse-tile decode** is kept as an instrument only (decode-width KLD gate FAILED, marginal win).
   Remaining I5/I2: the RDNA3_0 `GGML_CUDA_LIGHTNING_INDEXER4_GFX1100` default decision (also moves Qwen4's
   F16 WMMA4 indexer), RDNA3_5 q8 dense decode indexer, head-256 WMMA band decode/fetch-ahead rows, sparse
   thresholds at intermediate depths.
3. **I6 — MoE plumbing on gfx1100/gfx1151:** routed-compact MMQ, `mm_ids_helper_512_10` (gfx1100 lacks it),
   BF16-router/512-expert topk-moe verify, router+shexp co-launch (graph-order reach gap on NemoChonk;
   RDNA3_5 Q8_0 down nwarps=2 packing if it ever arms).
4. **I9 — Flash-Next specifics:** BF16 router/HC/PLE paths, q8_0 indexer keys, gfx1100 arm owed (Q2_0/IQ
   routed shipped r692; QSA3 GQA-12 covered by I1).
5. **I2 — Qwen4 QSA/indexer policy:** decode crossover (`qsa_dense_decode_until`), `indexer_relu_sum`
   RDNA3_5-only (gfx1100 gap), Q8_0-key WMMA4 (flat on Qwen4; test Flash-Next/NemoChonk).
6. **I7 — lower-priority tuning parity:** `mmvf`, `mmvq`/`mmq` J rows, FA band fetch-ahead/head-256 rows,
   GDN bf16/hilo, HC exact_nw.
7. **I4 residual follow-ups (only if worthwhile):** shexp-down co-launch graph reorder; RDNA3_5 Q8_0 co-launch
   packing; cat2 mixed/mmid reach; HC BF16-mix reach; MMB MXFP4 tail/up-act only with a measured win.
8. **I8 residuals:** Q4KW quant breadth + routed/MoE Q4_K, RDNA4 repacked-arm re-measure, gfx1151 MMQ_FEW
   Q4_K `2xint2` loader gap, plus promotion prerequisites (human credit/licensing, op-matrix case).  Promotion
   / folding any campaign patch into delivery `patches/` requires the maintainer's explicit approval first.

## Oracles / rules / standing preferences

* Declare the oracle before measuring: same-seed greedy text on/off on both boxes (`prompts/prose-rdna-boosts.txt
  -n 16 --seed 42 --temp 0 --single-turn --no-display-prompt`, no `-lv`), the existing census line proving the
  mechanism fired (do not add a new env without maintainer approval), prefill-logit KLD where logits can move,
  relevant existing gates (`gate-nemochonk-*.sh`, `gate-host-pool.sh`, `gate-moe-*.sh`, `test-backend-ops`,
  `llama-batched-bench -npl 1,4,8`, `check-gpu-faults.sh`, `check-shlib-symbols.sh`).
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
  r692 on both boxes (`fingon` + `halo`) and rebuild.  The `halo` delivery checkout is at r692 prep
  (`d0a59614`, scripts/models usable) — sync it before delivery/git work; its `~/llama.cpp` is clean r692
  `e0e7ee1df` + rebuilt.  Qwen4 GSQ-RCO-IQ3_S uses the scratch shard symlink dir
  `~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/`; NemoChonk uses `-ncmoe 40 --host-experts auto -lm dio`;
  Flash-Next loads on `halo` with `-ot "per_layer_token_embd.*=CPU"`.
