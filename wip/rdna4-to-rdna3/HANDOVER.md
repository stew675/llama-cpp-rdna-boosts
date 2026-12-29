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

**NemoChonk sub-track progress (2026-12-29, r692, experimental — NOT folded/committed/published).**  Fresh
gfx1100 baselines/census (MXFP4 552.40/36.91, GSQ 801.44/52.68, both text `86 chars sha=03538c6bf922`).  Four I4
groups are ported as `RDNA4` → `RDNA3 || RDNA4` arch-gate relaxations and validated on `fingon`: **GDN front**,
**GDN tail**, **GDN conv+front**, and **HC read-norm + tiny-K** (text identical MXFP4/GSQ/Qwen4, group censuses
fire, prefill KLD `-0.000000 / 100.000 %` each, decode +3..8 %, prefill flat/host-read bound; `write_read_norm=0`
reach residual; GDN direct-store probe inert).  Per-group + combined diffs are in `patches/2026-12-29-nc-*.diff`,
record `results/r692-nemochonk-i4-fusions-fingon.md`, README §S6; nothing folded, no new block/env/TODO taken.
**RDNA3.5 (`halo`, gfx1151) validated too:** both NemoChonk packs are staged on `halo` under
`/llm/models/NemoChonk-Nano/95B-A7B-Preview/`; the combined patch builds on gfx1151, text is identical on/off
(`03538c6bf922`), all four censuses fire, GSQ KLD `0.000000 / 100.000 %`, and GPU-resident timing is MXFP4
pp512 +3.5..4.4 % / tg64 +3.1 %, GSQ pp512 +6.6..7.6 % / tg64 +6.4..6.8 % (`results/r692-nemochonk-i4-fusions-halo.md`).
Remaining NemoChonk work: FFN-act step6 xsplit/up-act (needs grouped MXFP4 path), mmvq decode folds, router+shexp
co-launch, qkv direct/qkvz (BF16-dense check), MMB MXFP4 tail tiling, norm narrow, gfx1151 `RDNA3_0 || RDNA4`
merge-gate/beta gaps, HC `write_read_norm=0` reach residual, I5/I6/I7.

**NemoChonk sub-track session 2 (2026-12-29, r692, experimental — NOT folded/committed/published).**  The
remaining I4 groups were ported/assessed and validated on both `fingon` and `halo` (records
`results/r692-nemochonk-i4-session2-{fingon,halo}.md`; six new per-group diffs + session-2 combined + full r692
combined in `patches/README.md`):
* HC `write_read_norm=0` root-caused: MXFP4 `hc_*_mix` is BF16 vs F32 on GSQ/Q8_K_XL; on F32-mix packs the
  write/write+read folds fire on RDNA3 (pack-type reach gap, identical on RDNA4).
* Norm narrow ported (RDNA3), Qwen4 default narrow=30, halo NemoChonk 96/128; text identical, KLD
  `-0.000009/100 %` (Qwen4 fingon) and `0.000000/100 %` (halo GSQ), halo pp512 flat.
* gfx1151 GDN gate/beta/row folds ported (q8gb 2-warp block on RDNA3_5); halo NemoChonk row folds 32/32,
  Qwen4 Q8_0+dflash2 q8gb 30 folded/30 batches copied; text identical.
* mmvq folds (GDN epi direct, row-concat cat/verify/cat2, GLU→Q8_1 mmid, verify band) admit RDNA3; MXFP4
  `gdn_epi: decode q8_0` and GSQ `row_concat_cat` fire both boxes; halo tg1024 +1.1 % MXFP4 / +0.15..0.23 % GSQ.
* q/k/v direct store + qkvz reorder: dense types verified (MXFP4 Q8_0, GSQ IQ3, Q8_K_XL BF16, Qwen4 Q4_K_M
  Q8_0/Q5_K); Q8_K_XL qkv direct reachable on RDNA3 with `GGML_CUDA_MMB_BF16_DENSE=1` (T>=512 floor), halo
  KLD `-0.000010/100 %`, pp512 +1.6..2.1 %; qkvz Q6_K reorder unreached.
* Router+topk-moe fold: selection-bias (`exp_probs_b`) support added; NemoChonk 512 F32 T=1/2/4 now folded on
  both boxes, text identical, halo tg1024 +0.26 % MXFP4 / +0.35..0.58 % GSQ.  Co-launch still not armed on
  NemoChonk (shared down not adjacent to router — graph-order reach gap; RDNA3_5 Q8_0 down nwarps=2 packing
  still owed if it arms).
* FFN-act Q8_1 decode admits RDNA3 and fires both packs/boxes (halo tg1024 +0.62 % MXFP4 / +0.96..1.04 % GSQ);
  cross-split xsplit admits RDNA3: fingon host-expert MXFP4 prefill 28/28 producers/consumers, KLD
  `-0.000000/100 %` PASS, halo GPU-resident 0 producers (no split pair).  Up-act epilogue still dead
  (`(mode & 9) == 9`, mode 0/1).
* MMB MXFP4 tail/compact/up-act assessed, not ported: T=512 buckets mostly <32 rows (0–11 in 64–95, 0–7 in
  96–127 per layer), `compact_x`/`nmx_act` dead bits, host-expert prefill I/O-bound.
* `check-shlib-symbols.sh` 16/16 both boxes, GPU journals clean, Qwen4/Flash-Next shared-code text identical.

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
