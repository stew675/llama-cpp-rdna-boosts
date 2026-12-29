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
* The published release is `v20-96585a55b-r692` (tree `527906a1f3115d23c46d4bb12416fec5a020eabd`, derived tip
  `e0e7ee1df`; 20 official + `0300` = 21 default blocks, 0 optional), built on the previous
  `v20-96585a55b-r691` seqpar release (`1359f80812c4031c73dd35a1143ca085b7c787fe`, tip `e1581863d`).  `main` in
  this checkout is synced to r692; `origin/main` + tag and the fork's `rdna-boosts` branch carry r692.
* Work continues on local branch **`rdna4-to-rdna3`** (fast-forwarded to the release and any later campaign
  commits).  **Do NOT publish/tag/push/fork-refresh/container for new work without explicit maintainer
  permission**, and check whether another campaign/session owns the next revision.

**I1 status — SHIPPED in r692 (block `0012`).**  `GGML_CUDA_QSA3` default ON for RDNA3_0 (matching the existing
RDNA3_5/RDNA4 default; `GGML_CUDA_QSA3=0` remains the kill switch) is folded into block `0012`;
`scripts/validate-set.sh` PASSes on the r692 release tree (89-row numeric register), `test-backend-ops -o
FLASH_ATTN_QSA` is 53/53, and the QSA3 family-switch KLD point reads candidate 0.013602 / 94.786 % vs
same-kernel control 0.015607 / 94.449 % (base PPL 5.8650, PASS under §46 `--allow-control-pass`).  Maintainer
decision 2026-12-29: default ON to match the other two RDNA arches, general QSA3 fidelity/numeric policy to
revisit later; numeric-register row `r692-qsa3-rdna3` is `class=exception`.  The greedy text flip is a genuine
near-tie (VEC itself flips at `-ub 1024`; chat logprobs in `results/r691-qsa-flip-logprobs.txt`); a hi/lo
F16-probability repair matched VEC op NMSE but did not move text/KLD and was refuted.  Residuals owed: the
2-device gfx1100 d64K arm and the gfx1100 Flash-Next arm.

**I3 pilot status — IQ/Q2_0 family SHIPPED in r692 (block `0016`).**  Exact routed-expert INT8-WMMA kernels on
gfx11 for `IQ3_S`/`IQ3_XXS`/`Q2_0`/`IQ2_S`/`IQ2_XS`/`IQ2_XXS` (WTYPE 3..8) with per-type default-ON
`GGML_CUDA_MMB_ROUTED_{IQ3S,IQ3XXS,Q20,IQ2S,IQ2XS,IQ2XXS}` kill switches, plus the required pool-LIFO fix in
`ggml_cuda_mul_mat_id_mmb_glu` (hoist `mmb_q80_i8_activation` before the plain pool temporaries).  Validated on
gfx1100 + gfx1151: op matrix with `GGML_CUDA_MMB_MIN_T=1` (27/14/79/14/19/88), greedy text identical on
Qwen4/Flash-Next/NemoChonk GSQ, prefill-logit KLD -0.000010 / -0.000000 and 100.000 % vs all-six-off (PASS),
Qwen4 GSQ prefill +2.7..+4.8 %, Flash-Next gfx1151 pp4096 **+16.3 %**, batched-bench S_PP +1.6..+3.9 %, decode
unchanged.  Records: `results/r692-routed-exact-iq-gfx11.md`, `DIAGNOSTIC.md` §10.12, `ENVIRONMENT.md` §10.11,
`scripts/numeric-defaults.tsv` `r692-routed-iq-gfx11` / `r692-routed-q20-rdna35`, `patches/README.md`
261229.021.  **Remaining I3:** routed `Q4_K`/`Q5_K`/`Q6_K` for gfx11 (Qwen4 UD-Q4_K_S/M/XL), `IQ1_M`, gfx1100
Flash-Next arm.

**Next queued work (see `ITEMS.md` for file/line references, model coverage and oracles):**
1. **I8 (Glimmer dense Q4_K, now the biggest open model-scope item)** — port/adapt Q4KW (gfx12 WMMA -> gfx11;
   snapshot backed up at `patches/2026-12-29-q4kw-prefill-optin.patch`; baseline in
   `results/glimmer-q4kxl-fingon-baseline.md`; RDNA4 gave +21 % prefill, decode parity/KLD still owed), plus
   gfx1151 `MMQ_FEW_MULTI`/Q4_K gaps.
2. **I3 residual: routed k-quants on gfx11** — `Q4_K`/`Q5_K`/`Q6_K` (Qwen4 UD-Q4_K_S/M/XL; 22 GiB Q4_K_S fits
   `fingon`): routed version of the gfx11 dense `mmb_kquant_exact_gemm_kernel` (DS4 activation half2(d,sum)
   for Q4_K/Q5_K, D4 + per-16 scales for Q6_K) with descriptors/bounds + GLU; `IQ1_M` if wanted.
3. **I4** — NemoChonk/Qwen4/Flash-Next RDNA4-only exact fusion gates (GDN front/tail/conv+front/store, FFN-act
   q8_1/xsplit/up-act, HC read/write norm, mmvq decode folds, router+shexp co-launch, MMB MXFP4 tail tiling) —
   one group at a time with text + KLD/census.  Includes fixing `RDNA3_0 || RDNA4` gates that exclude gfx1151.
4. **I5** — NemoChonk sparse attention/indexer RDNA4 gates (direct sparse prefill, head-256 sparse MMA, Q8_0
   sparse tile decode, derived kq mask/dense-parts indexer).
5. **I6** — MoE plumbing on gfx1100/gfx1151: routed-compact MMQ, `mm_ids_helper_512_10` (gfx1100 lacks it),
   BF16-router/512-expert topk-moe verify, router+shexp co-launch.
6. **I9** — Flash-Next specifics (BF16 router/HC/PLE, q8_0 indexer keys, gfx1100 arm owed; Q2_0/IQ routed now
   covered by r692).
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

**Known state:** `fingon` (gfx1100, 24 GiB VRAM, 64 GiB RAM) has both the delivery repo and `~/llama.cpp` on
`rdna-boosts` at the r692 release tip `e0e7ee1df` (tree `527906a1`), `build-rocm` built there (the delivery
local branch `rdna4-to-rdna3` is synced to it for further campaign work).  `halo` (gfx1151, 123 GiB unified)
has `~/llama.cpp` at r690 `62296b893` and its delivery checkout stale — update/rebuild it at the working tree
before cross-arch work.  Qwen4 GSQ-RCO-IQ3_S needs the scratch shard symlink dir
`~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/` for `llama-bench`/perplexity, and its PLE second shard is
the shared Q8_0 ngram file.  NemoChonk uses `-ncmoe 40 --host-experts auto -lm dio` / `MOE_EXPERT_HEATMAP=load`;
Flash-Next loads on `halo` with `-ot "per_layer_token_embd.*=CPU"`.  Pin `ROCBLAS_USE_HIPBLASLT=0` on
fresh-process A/B comparisons and never run benchmarks in parallel.
