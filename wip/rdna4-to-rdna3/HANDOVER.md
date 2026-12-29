# rdna4-to-rdna3 — fresh-session handover prompt

Paste the following to continue this campaign in a fresh session:

---

Continue the `rdna4-to-rdna3` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo; read `AGENTS.md`
first, then `wip/rdna4-to-rdna3/README.md`, `ITEMS.md`, `HANDOVER.md`, and `patches/README.md`).  It ports/adapts
RDNA4-only optimizations to RDNA3 (both gfx1100/RDNA3_0 on `fingon` and gfx1151/RDNA3_5 on `halo`).  Model scope:
NemoChonk Nano-95B-A7B Preview (MXFP4, GSQ-RCO-IQ3_S), Qwen4 35B-A3B GSQ-RCO-IQ3_S and other quants, Glimmer 1.5
30B Q4_K_XL (`/llm/models/Glimmer-1.5/30B/Q4_K_XL/`), and Qwen3.8 Flash-Next GSQ-IQ3_XXS
(`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/`).

**Branch / release state — read before touching git or the delivery set.**
* The published release is `v20-96585a55b-r691` (`seqpar-gather-overlap`, `origin/main` `aea0447f`, tree
  `1359f80812c4031c73dd35a1143ca085b7c787fe`, derived tip `e1581863d`); `main` in this checkout is synced to it.
* Work continues on local branch **`rdna4-to-rdna3`** only.  It carries the I1 fold (below) on top of r691 as a
  **local candidate** draft `release.json` `v20-96585a55b-r692` (tree
  `78a5a0f94daa4931600115e300bbd6ac5aed4fea`, derived tip `36f57a32e`).
* **Do NOT commit/push/rebase origin, create tags, run `fork-refresh.sh`, or trigger the container watcher for
  this branch without explicit maintainer permission.**  The campaign is roughly 1/5 complete; r691 is another
  campaign's release, and an earlier accidental publication of our r691 attempt was fully reverted (`origin main`
  and tags, fork `rdna-boosts` at `e1581863d`, radiance watcher/build stopped and cleaned, no r691 tags from us in
  GHCR).  Only publish when the maintainer says the campaign is ready and confirms the revision.

**I1 status — folded locally, NOT published.**  `GGML_CUDA_QSA3` default ON for RDNA3_0 (matching the existing
RDNA3_5/RDNA4 default; `GGML_CUDA_QSA3=0` remains the kill switch) is folded into block `0012` on branch
`rdna4-to-rdna3` via `scripts/fold-into-blocks.py` on the r691 tree; `scripts/validate-set.sh` PASSes on candidate
tree `78a5a0f9` (87-row numeric register), `test-backend-ops -o FLASH_ATTN_QSA` is 53/53, and the QSA3
family-switch KLD point re-run on candidate build `36f57a32e` reads candidate 0.013602 / 94.786 % vs same-kernel
control 0.015607 / 94.449 % (base PPL 5.8650, PASS under §46 `--allow-control-pass`).  Maintainer decision
2026-12-29: default ON to match the other two RDNA arches, general QSA3 fidelity/numeric policy to revisit later;
numeric-register row `r692-qsa3-rdna3` is `class=exception`.  The greedy text flip was investigated and is a
genuine near-tie (VEC itself flips at `-ub 1024`; chat logprobs in `results/r691-qsa-flip-logprobs.txt`); a
hi/lo F16-probability repair matched VEC op NMSE but did not move text/KLD and was refuted and backed up.  The
candidate snapshots/diffs are in `wip/rdna4-to-rdna3/patches/`; the 2-device gfx1100 d64K arm and gfx1100
Flash-Next arm remain owed residuals.

**Next queued work (see `ITEMS.md` for file/line references, model coverage and oracles):**
1. **I3 (biggest port, start here)** — exact routed-expert INT8-WMMA IQ/Q2_0/k-quant kernels on gfx11
   (`mmq-moe-kq-f16.cu` / `mmq-moe-kq.cu`, RDNA4-only today; RDNA3 routed exact MMB covers only
   IQ4_NL/IQ4_XS/MXFP4, so Qwen4 GSQ/Q4_K_XL, NemoChonk GSQ and Flash-Next mostly take stock MMQ).
   `mmb.cu:60-120` has the gfx11/gfx12 WMMA fragment-shim pattern.  Oracle: `test-backend-ops -o MUL_MAT_ID` /
   `MUL_MAT_FUSION`, text, expected bit-identical KLD 0.000000 / 100 % vs stock MMQ, MTP/batched-bench.
2. **I8** — Glimmer dense Q4_K: port/adapt Q4KW (gfx12 WMMA -> gfx11; snapshot backed up at
   `patches/2026-12-29-q4kw-prefill-optin.patch`; baseline in `results/glimmer-q4kxl-fingon-baseline.md`;
   RDNA4 gave +21 % prefill, decode parity/KLD still owed), plus gfx1151 `MMQ_FEW_MULTI`/Q4_K gaps.
3. **I4** — NemoChonk/Qwen4/Flash-Next RDNA4-only exact fusion gates (GDN front/tail/conv+front/store, FFN-act
   q8_1/xsplit/up-act, HC read/write norm, mmvq decode folds, router+shexp co-launch, MMB MXFP4 tail tiling) —
   one group at a time with text + KLD/census.  Includes fixing `RDNA3_0 || RDNA4` gates that exclude gfx1151.
4. **I5** — NemoChonk sparse attention/indexer RDNA4 gates (direct sparse prefill, head-256 sparse MMA, Q8_0
   sparse tile decode, derived kq mask/dense-parts indexer).
5. **I6** — MoE plumbing on gfx1100/gfx1151: routed-compact MMQ, `mm_ids_helper_512_10` (Flash-Next/NemoChonk
   512/10; gfx1100 lacks it), BF16-router/512-expert topk-moe verify, router+shexp co-launch.
6. **I9** — Flash-Next specifics (Q2_0/IQ coverage, BF16 router/HC/PLE, q8_0 indexer keys, gfx1100 arm owed).
7. **I2** — Qwen4 QSA/indexer policy (decode crossover, `indexer_relu_sum` only RDNA3_5, q8-key WMMA4 — the
   one-line pilot was flat on Qwen4, still to test on Flash-Next/NemoChonk).
8. **I7** — lower-priority decode/prefill tuning parity (`mmvf`, `mmvq`/`mmq` J rows, FA band fetch-ahead,
   norm narrow, GDN bf16/hilo, HC nw).

**Rules and standing preferences:**
* Default-on mantra: if a mechanism is faster and fidelity-clean (text + KLD family-switch/control fidelity
  gates, width purity, op matrix), default ON with an env var that only disables it for A/B/bisect/debug;
  lossy/over-limit features stay opt-in and priced.  Numeric-register over-limit default-on rows need an
  explicit maintainer `exception` decision.
* Porting includes **adapting** RDNA4 items to work well on RDNA3 and RDNA3.5 (gfx12 WMMA fragment layouts /
  tiles / J tables / thresholds need gfx11 implementations or retunes; also fix `RDNA3_0 || RDNA4` gates that
  silently exclude gfx1151).
* Report findings/open questions before any delivery-affecting commit, tag, push, fork refresh or container
  trigger; wait for explicit maintainer permission for each.  Never push to upstream llama.cpp; check whether
  another campaign/session owns the next revision.
* Keep `~/llama.cpp` clean/restored to the working tree after scratch experiments; back up every
  campaign/experimental patch to `wip/rdna4-to-rdna3/patches/` with a note in its `README.md`; keep `WORKLOG.md`
  entries dated (`YYMMDD.VVV`, newest first) and update `wip/CAMPAIGNS.md`.
* `wip/` is never applied to the delivery/fork unless explicitly promoted.  Do not create a new block, renumber
  blocks, or add/close a `TODO` item without explicit maintainer approval.  Docs/wip-only changes owe no
  `validate-set.sh`; delivery patch/release.json changes do.

**Known state:** `fingon` (gfx1100, 24 GiB VRAM, 64 GiB RAM) has the delivery repo on local branch
`rdna4-to-rdna3` (candidate tip `36f57a32e`, tree `78a5a0f9`), with `~/llama.cpp` on local branch
`rdna4-to-rdna3` at the same tree and `build-rocm` built there; the local `rdna-boosts` branch stays at the
published r691 `e1581863d`.  `halo` (gfx1151, 123 GiB unified) has `~/llama.cpp` last at r690 `62296b893` and
its delivery checkout stale at `0b911a05` — update/rebuild it at the working tree before cross-arch work.  Qwen4 GSQ-RCO-IQ3_S needs the scratch shard symlink dir
`~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/` for `llama-bench`/perplexity, and its PLE second shard is the
shared Q8_0 ngram file.  NemoChonk uses `-ncmoe 40 --host-experts auto -lm dio` / `MOE_EXPERT_HEATMAP=load`;
Flash-Next loads on `halo` with `-ot "per_layer_token_embd.*=CPU"`.  Pin `ROCBLAS_USE_HIPBLASLT=0` on
fresh-process A/B comparisons and never run benchmarks in parallel.
