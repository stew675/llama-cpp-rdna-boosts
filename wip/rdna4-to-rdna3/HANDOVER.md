# rdna4-to-rdna3 — fresh-session handover prompt

Paste the following to continue this campaign in a fresh session:

---

Continue the `rdna4-to-rdna3` campaign in `/home/stew675/llama-cpp-rdna-boosts` (delivery repo; read
`AGENTS.md` first, then `wip/rdna4-to-rdna3/README.md`, `ITEMS.md`, `HANDOVER.md`, and `patches/README.md`).
It ports/adapts RDNA4-only optimizations to RDNA3 (both gfx1100/RDNA3_0 on `fingon` and gfx1151/RDNA3_5 on
`halo`).  Model scope: NemoChonk Nano-95B-A7B Preview (MXFP4, GSQ-RCO-IQ3_S), Qwen4 35B-A3B GSQ-RCO-IQ3_S and
other quants, Glimmer 1.5 30B Q4_K_XL (`/llm/models/Glimmer-1.5/30B/Q4_K_XL/`), and Qwen3.8 Flash-Next
GSQ-IQ3_XXS (`/llm/models/Qwen3.8/Flash-Next/GSQ-IQ3_XXS/`).

**First action — land I1: flip `GGML_CUDA_QSA3` default ON for RDNA3_0.**  Investigations are done; see
`README.md` §S1 and `ITEMS.md` §I1.  Summary: on gfx1100 Qwen4 GSQ-RCO-IQ3_S, `GGML_CUDA_QSA3=1` is
+6.6 / +9.9 / +8.9 / +8.0 % at pp4K/16K/32K/64K with identical greedy text (`90 chars sha=705847fd24a5`);
the prefill-logit family-switch gate PASSES with `--allow-control-pass` (candidate 0.013602/94.786 % vs
same-kernel control 0.015607/94.449 %, base PPL 5.8650); `test-backend-ops -o FLASH_ATTN_QSA` is 53/53 with
QSA3 on gfx1100; and on gfx1151 Qwen3.8 Flash-Next GQA-12 pp4096 is +14..16 % with QSA3 on vs `=0`.
The ready source diff is `wip/rdna4-to-rdna3/patches/2026-12-29-qsa3-rdna3-default.diff` — it removes the
`RDNA3_0 && qsa3_env != 1` rejection in `fattn-qsa3.cu` and keeps `GGML_CUDA_QSA3=0` as the kill switch.
It has **not** been folded into the delivery patch set yet.  Land it following the repo rules:
* apply the diff to a scratch checkout/release tree, fold it into the existing owning block (block `0012` is the
  last block touching `fattn-qsa3.cu`; use `scripts/fold-into-blocks.py`, not `recut-chain.py`), regenerate
  patches + `rdna-boosts-all.patch` + `release.json` (new revision r691, base `96585a55b`, current r690 tag is
  `v20-96585a55b-r690`), update `patches/README.md`, `DIAGNOSTIC.md`, `ENVIRONMENT.md`,
  `scripts/numeric-defaults.tsv` (new family-switch row with the gfx1100 point), `INVARIANTS.md` and
  `WORKLOG.md`; run `scripts/validate-set.sh`, the QSA3 gates (`gate-prefill-logits.sh --family-switch`,
  `test-backend-ops -o FLASH_ATTN_QSA`, `gate-qsa-multiseq-purity.sh` if feasible), and the relevant
  build/coherence checks.
* **Report the residual before shipping a delivery-affecting commit:** the old 2x RX 7900 XTX d64K loss could
  not be re-measured here (`fingon` has one served gfx1100 dGPU; the iGPU is gfx1036 and not built in).  Note
  it and the owed gfx1100 Flash-Next arm in the record; ask the maintainer if a 2-device arm or anything else is
  required before the delivery default flip/release commit.  Do not create a new block, renumber blocks, or
  add/close a `TODO` item without explicit approval.

**Rules and standing preferences from the maintainer:**
* Default-on mantra: if a mechanism is faster and does not hurt fidelity (text + KLD family-switch/control
  fidelity gates, width purity, op matrix), it should be default ON with an env variable that only disables it
  for A/B/bisect/debug.  Features that genuinely move numerics past limits stay opt-in and priced.
* Porting includes **adapting** RDNA4 items to work well on RDNA3 and RDNA3.5 (gfx12 WMMA fragment layouts /
  tiles / J tables / thresholds need gfx11 implementations or retunes; also fix `RDNA3_0 || RDNA4` gates that
  silently exclude gfx1151).
* Report findings/open questions before any delivery-affecting commit, release/tag or push; never push to
  upstream llama.cpp; the only push targets are this delivery repo (`origin main`) and, at release time,
  `git@github.com:stew675/llama.cpp.git` `rdna-boosts` per AGENTS.md.
* Keep `~/llama.cpp` clean/restored to the release tree after scratch experiments (build-rocm at r690 tree
  `62296b893`); back up every campaign/experimental patch to `wip/rdna4-to-rdna3/patches/` with a note in its
  `README.md`; keep `WORKLOG.md` entries dated (`YYMMDD.VVV`, newest first) and update `wip/CAMPAIGNS.md`.
* `wip/` is never applied to the delivery/fork unless explicitly promoted.  Docs/wip-only changes owe no
  `validate-set.sh`; delivery patch/release.json changes do.

**Next queued work after I1** (see `ITEMS.md` for file/line references, model coverage and oracles):
1. `I3` (biggest port) — exact routed-expert INT8-WMMA IQ/Q2_0/k-quant kernels on gfx11
   (`mmq-moe-kq-f16.cu` / `mmq-moe-kq.cu`, RDNA4-only today; RDNA3 routed MMB exact covers only
   IQ4_NL/IQ4_XS/MXFP4, so Qwen4 GSQ/Q4_K_XL, NemoChonk GSQ and Flash-Next mostly take stock MMQ).
   `mmb.cu:60-120` has the gfx11/gfx12 WMMA fragment-shim pattern.
2. `I8` — Glimmer dense Q4_K: port/adapt Q4KW (gfx12 WMMA -> gfx11; snapshot backed up at
   `patches/2026-12-29-q4kw-prefill-optin.patch`, baseline on fingon in `results/glimmer-q4kxl-fingon-baseline.md`;
   RDNA4 gave +21 % prefill, decode parity/KLD still owed), plus gfx1151 `MMQ_FEW_MULTI`/Q4_K gaps.
3. `I4` — NemoChonk/Qwen4/Flash-Next RDNA4-only exact fusion gates (GDN front/tail/conv+front/store,
   FFN-act q8_1/xsplit/up-act, HC read/write norm, mmvq decode folds, router+shexp co-launch, MMB MXFP4 tail
   tiling) — one group at a time with text + KLD/census.
4. `I5` — NemoChonk sparse attention/indexer RDNA4 gates (direct sparse prefill, head-256 sparse MMA, Q8_0
   sparse tile decode, derived kq mask/dense-parts indexer).
5. `I6` — MoE plumbing on gfx1100/gfx1151: routed-compact MMQ, `mm_ids_helper_512_10` (Flash-Next/NemoChonk
   512/10; gfx1100 lacks it), BF16-router/512-expert topk-moe verify, router+shexp co-launch.
6. `I9` — Flash-Next specifics (Q2_0/IQ coverage, BF16 router/HC/PLE, q8_0 indexer keys, gfx1100 arm owed).
7. `I2` — Qwen4 QSA/indexer policy (decode crossover, `indexer_relu_sum` only RDNA3_5, q8-key WMMA4 — the
   one-line Q8 indexer pilot was flat on Qwen4, still to test on Flash-Next/NemoChonk).
8. `I7` — lower-priority decode/prefill tuning parity (`mmvf`, `mmvq`/`mmq` J rows, FA band fetch-ahead,
   norm narrow, GDN bf16/hilo, HC nw).

Known state: `fingon` gfx1100 (24 GiB, 64 GiB RAM) and `halo` gfx1151 (123 GiB unified), both at r690 build
`62296b893`; Qwen4 GSQ-RCO-IQ3_S needs the scratch shard symlink dir
(`~/.cache/rdna-boosts/scratch/qwen4-gsq-rco-iq3-s/`) for `llama-bench`, and its PLE second shard is the shared
Q8_0 ngram file.  NemoChonk uses `-ncmoe 40 --host-experts auto -lm dio` / `MOE_EXPERT_HEATMAP=load`.  Flash-Next
loads on `halo` with `-ot "per_layer_token_embd.*=CPU"`.  Pin `ROCBLAS_USE_HIPBLASLT=0` on fresh-process A/B
comparisons and never run benchmarks in parallel.
