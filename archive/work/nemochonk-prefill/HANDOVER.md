# HANDOVER — start a fresh session here

> **ARCHIVED (2026-12-27).**  This campaign is closed; the record is preserved here (`RESOLUTION.md`, `MEASUREMENTS.md`,
> `results/`, `prompts/`, `tools/`).  The remaining NemoChonk work (STEP 6 leftovers + STEP 7 + FP4 leads L2-L6 +
> the r667 deep-context MTP follow-up) continues in the NEW campaign
> [`wip/nemochonk-step6-step7/`](../../../wip/nemochonk-step6-step7/HANDOVER.md).  Paths below are historical.

You are continuing the **NemoChonk prefill and decode campaign** for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).
The directory name is historical: prefill is STEP 0-7 in `PLAN.md`, decode/FP4 and host-expert leads are in
`FP4-LEADS.md`.  This is a self-contained campaign record.  Read `README.md`, `PLAN.md` and the newest sections of
`MEASUREMENTS.md` before changing anything.  Do not use or reference any external engine source code; this is an
independent implementation on the llama.cpp delivery tree.

## 2026-12-27 — PROMOTION DONE: r667 released

Both promotion candidates were approved, folded into existing blocks (no new/renumbered block) and released as
**`v20-9c6a37dab-r667`** (base `9c6a37dab`, tree `f4411e9b838023282f743e9da56e413d63f24a4a`, derived tip `65e5a193c`;
main `9c25d42c` tagged, fork `rdna-boosts` pushed; release record `WORKLOG.md` 261227.020/.021,
`benchmarks/2026-12-27-nemochonk-decode-promotion.md`).  `r666` was tagged at `origin/main` `9e96e1bd` first
(`WORKLOG.md` 261227.019); its container build was superseded by r667 before it finished.

- **A. covering host-pool partial repair** -> blocks `0008` (`devremap_partial_repair_locked`,
  `devremap_submirror_job_locked`, `devremap_ok_locked`) + `0012` (`devremap_prep_locked` map construction);
  kill switch `MOE_HOST_POOL_PARTIAL_REPAIR` (default 1); numeric row `r667-host-pool-partial-repair` (`exact`,
  -0.000000 / 100.000 % vs `=0`).  Gate 88 `scripts/gate-moe-devremap-partial.sh` gained `pool-*` arms (25 checks).
- **B. decode-width fused lightning indexer** -> block `0010` (`lightning-indexer-topk.cu`, CPU reference decode
  ordering in `ggml-cpu/ops.cpp`) + `0012` (`models/nemochonk.cpp` wiring); kill switch
  `LLAMA_NEMOCHONK_DECODE_INDEXER`; row `r667-nemochonk-decode-indexer` (`exact`, decode-width ub=1 point
  0.000000 / 100.000 %; op oracle decode cases committed in `wip/nemochonk-prefill/tools/indexer-topk-oracle.cpp`).
- **B. decode-width `kv_rows` sparse attention** -> block `0012` (`build_attn` `n_tokens <= 8` branch); kill switch
  `LLAMA_NEMOCHONK_DECODE_SPARSE`; row `r667-nemochonk-decode-sparse` (`family-switch`, decode-width ub=1 point
  0.000509 / 98.876 %, `GREEDY-PURITY.md` §133).  New gate 91 `scripts/gate-nemochonk-decode.sh` (23 checks).
- Review fixes folded in: CPU reference emits ascending key order at decode width (`q->ne[2] <= 7`) so the graph's
  skip-argsort contract holds on every backend; the forced-fallback decode arm initialises `row_flag`; the indexer
  census skips its host-side sync under graph capture (`ctx.capturing`).
- Validation: `validate-set.sh` PASS (tree `f4411e9b...`, numeric register 66 rows), gate 88 PASS, gate 91 PASS,
  `gate-host-pool.sh` PASS, `gate-moe-residency-repro.sh` PASS, canonical `gate-prefill-logits.sh` PASS, `check-shlib-symbols.sh`
  16/16, `test-recurrent-state-depth` PASS, cross-arch builds + coherence on `fingon` (gfx1100) and `halo` (gfx1151);
  evidence rows for tree `f4411e9b...`.  Campaign remains **OPEN** for STEP 6 leftovers + STEP 7.

## NEXT SESSION — PROMOTION SESSION (start here)

Current delivery `origin/main` at handover is **`9e96e1bd`** (`r666 prepared`: `release.json` is
`v20-9c6a37dab-r666`, base `9c6a37dab`, tree `576beb2e6702cc0319e239996ce0a6bc8eeb6e52`, tip
`fc82bdb10`; r666 landed host-expert-coverage steps 1-4 in blocks `0016` + `0019`).  NOTE: on this box
`refs/tags/v20-9c6a37dab-r666` was not yet present on `origin` at handover — `git fetch --tags` and inspect
`git log --oneline origin/main` / `release.json` / tags first; coordinate with the maintainer whether r666
release actions are still owed or a newer revision is the target.  The campaign branch `nemochunk-tuning`
was rebased onto `9e96e1bd` during this handover; `~/llama.cpp` is on delivery `rdna-boosts` r665
(`f610b2f7c`) and must be refreshed again to the target tree and rebuilt.

**Goal:** take the two validated-but-unpromoted WIP items through the delivery promotion ladder and the
normal release sequence back onto `main` (maintainer approval required for block edits, numeric decisions and
the release commit/tag/push — report findings first, per `AGENTS.md`).

1. **Sync first.** `git fetch origin --tags`; rebase `nemochunk-tuning` onto the latest `origin/main`; check
   whether a newer release than r666 exists.  Refresh `~/llama.cpp` to the target release tree with
   `scripts/fork-refresh.sh --build --yes` (no `--push`) and rebuild `build-rocm`; note r666 changed blocks
   `0016` + `0019` (host-expert cgroup coverage), so re-check both WIP ports against the new tree.
2. **Promotion candidates** (review both; decide/ask which are in scope):
   - **A. Host-pool partial-repair fix** — `~/llama.cpp` branch **`wip/nemochonk-decode-r665`** commit
     **`7a5c3201b`** (same one-file `moe-expert-cache.cu` change as `99b5a5cf9`): covering-pool partial
     tables take the sub-mirror current-routing repair path, map entries left at `-1`; kill switch
     `MOE_HOST_POOL_PARTIAL_REPAIR` (default 1, `=0` restores async cold map).  Ownership: blocks **0008**
     (`devremap_partial_repair_locked` / `devremap_submirror_job_locked`, beside r643's partial-pinned
     predicate) + **0012** (`devremap_prep_locked` map construction).  Class: **exact** (same bytes/text,
     no arithmetic change).  Evidence §30/§31: Q4_K_XL mirror plain 64.1 / MTP-3 79.4 vs baseline 62.6/73.9;
     MXFP4 62.5/79.6 vs 61.0/73.5; 8K anchors preserved.  Needs `DIAGNOSTIC.md`/`ENVIRONMENT.md` new
     section row and `scripts/numeric-defaults.tsv` exact row; run `validate-set.sh`,
     `gate-moe-devremap-partial.sh`, `gate-host-pool.sh`, `gate-moe-residency-repro.sh`,
     `gate-prefill-logits.sh`, text/logit oracles, cross-arch builds.
   - **B. Decode-width fused lightning indexer + `kv_rows` sparse decode attention** — branch
     **`wip/nemochonk-indexer-r665`** commit **`710f774b5`** (`lightning-indexer-topk.cu`, `llama-graph.cpp`,
     `nemochonk.cpp`): decode-width (`tokens <= 7`) warp-cooperative score/filter + parallel merge + sorted
     select, and `n_tokens <= 8` routed through the existing `kv_rows` + compact-mask attention form,
     skipping the 2048-element argsort when sorted rows are available.  Kill switches
     `LLAMA_NEMOCHONK_DECODE_INDEXER=0` and `LLAMA_NEMOCHONK_DECODE_SPARSE=0` (both default 1).  Ownership
     likely blocks **0010** (indexer op decode path / model wiring) + **0012** (`build_attn` decode sparse
     branch + env helpers) — confirm line ownership against `patches/`.  Class: the fused indexer is
     **exact**; the decode sparse rows attention is a **family-switch** numeric change (same class as the
     existing r656 sparse-attention row) and needs a decode-width numeric record / `GREEDY-PURITY.md` §46
     evidence (the existing 8K/32K KLD point is prefill and does not reach decode width), plus maintainer
     decision and `scripts/numeric-defaults.tsv` update.  Evidence §32: 131K plain 59.2 vs 54.9 (+7.8 %),
     131K MTP-3 63.1 vs 52.6 (+20 %), 262K plain 56.4 vs 47.8 (+18 %), 262K MTP-3 61.4 vs 42.1 (+45.8 %);
     fused indexer parity with dense reference (59.2 vs 59.1, 63.1 vs 62.9); op oracle ALL PASS; anchors
     `77e8cc853f26` / `c9756d944848` / `271c568b23d5`; prefill 8K/32K logits `0.000000`.  Owed:
     `gate-prefill-logits.sh`, `test-recurrent-state-depth`, decode numeric record, cross-arch builds,
     `validate-set.sh`, `check-offline-tests.sh` if any policy/option surface changes.
3. **Promotion ladder / records.** Cut a clean canonical chain from the target `release.json.base` with
   `scripts/apply-all.sh`; fold each approved change into its owning blocks (`git commit --amend`/re-cut — **ask
   before adding/renumbering any block**); update `patches/README.md`, `DIAGNOSTIC.md`/`ENVIRONMENT.md` new
   sections (same section numbers), `scripts/numeric-defaults.tsv`, `INVARIANTS.md`, `GREEDY-PURITY.md` (if
   family-switch), `benchmarks/` dated record, `WORKLOG.md` entry, `CONTRIBUTORS.md` only if credit changes.
   Regenerate with `scripts/make-patches.sh` / `scripts/make-release.sh`, then run `scripts/validate-set.sh` and
   the named gates/evidence ledger (`scripts/gate-evidence.sh`), including gfx1100/gfx1151 cross-arch builds.
4. **Release sequence.** Commit on `main`, tag the next revision (take the number from existing tags with
   `git tag --list 'v*-r*' | sed 's/.*-r//' | sort -n | tail -1`, checking whether r666 itself still needs
   tagging/pushing), push `main` + tag, run `scripts/fork-refresh.sh --push --yes` (personal fork ONLY — never
   push `~/llama.cpp` upstream), let the off-host worker publish containers and verify with
   `scripts/build-containers.sh --verify-only`; record release actions in `WORKLOG.md`.  Campaign remains
   OPEN for STEP 6 leftovers + STEP 7 unless the maintainer closes it (then move to `archive/work/` and update
   `wip/CAMPAIGNS.md`, no stub).

## 2026-12-27 continuation addendum 3 — decode-width lightning indexer + sparse attention fix (§32)

- **WIP branch / state.** New branch `~/llama.cpp` **`wip/nemochonk-indexer-r665`** at **`710f774b5`**
  (cut from delivery `rdna-boosts` r665 `f610b2f7c`; three files:
  `ggml/src/ggml-cuda/lightning-indexer-topk.cu`, `src/llama-graph.cpp`, `src/models/nemochonk.cpp`).
  `~/llama.cpp` is back on `rdna-boosts` r665 with `build-rocm` rebuilt there.  Two default-on WIP kill
  switches: **`LLAMA_NEMOCHONK_DECODE_INDEXER=0`** (restore dense reference indexer below 64 tokens) and
  **`LLAMA_NEMOCHONK_DECODE_SPARSE=0`** (restore r657 dense top-k mask + dense FA at n_tokens <= 8).
  Nothing promoted; no delivery patch/TODO/DIAGNOSTIC/ENVIRONMENT change.
- **What was actually slow (§32.1).** r665 plain 131K decode profile: dense **`flash_attn_tile` over all n_kv
  = 1.85 ms/token (11.9 %)** was the depth cost (MTP-3 verify width: 3.20 ms/accepted token), while the
  dense indexer path was ~1.01 ms/token (score 0.43 + radix top-k 0.58).  r657 had disabled the fused
  filtered indexer below 64 tokens (token-row grid collapsed to one block) and fallen back to a dense
  top-k mask + dense attention because the RDNA4 sparse MMA needs ncols >= 16.
- **Fix (§32.2).** Decode-width (tokens <= 7) fused indexer path in `lightning-indexer-topk.cu`:
  warp-cooperative score/filter arithmetic identical to `lightning_indexer_kernel_vec`, one block per
  64-key tile/row, per-tile candidate lists + parallel block-scan merge, 4-bit ballot radix select emitting
  sorted `top_k` for VALID rows (rare invalid rows sorted by a guard kernel), external multi-block radix
  for the sample threshold.  `build_attn` routes `n_tokens <= 8` to the existing `kv_rows` + compact-mask
  sparse attention form; when the fused sorted select is active the graph skips the 2048-element argsort.
- **Measured wins (§32.4, Q4_K_XL `-lme mirror -c 262144 -n 512`, production default):**
  131K plain **59.2 vs 54.9** (+7.8 %), 131K MTP-3 **63.1 vs 52.6** (+20.0 %), 262K plain **56.4 vs
  47.8** (+18.0 %), 262K MTP-3 **61.4 vs 42.1** (+45.8 %).  Indexer-only parity: default 59.2 vs
  indexeroff 59.1 plain / 63.1 vs 62.9 MTP-3; short decode unchanged (62.6, text `6ef84c3c8334`).
  Attention profile: dense 1.85 -> `flash_attn_ext_vec` 0.103 ms/token.
- **Oracles green (§32.3):** op oracle ALL PASS (+ temp random Q8_0 decode cases), Q8_K_XL 8K
  `77e8cc853f26`, Q4_K_XL 8K `c9756d944848` plain/MTP, 131K pinned `-n 64` default == kill0
  `271c568b23d5`, 8K/32K prefill logits vs r656 dumps `0.000000` (`results/wip-r665-idx6-logits-*`).
  Owed before promotion: KLD gate, rs-depth, decode-width numeric family-switch record (sparse rows
  attention changes decode arithmetic; the prefill KLD point does not reach it), `validate-set.sh`, and a
  maintainer decision.  Do **not** promote without review; the host-pool partial-repair WIP decision from
  §31 is still separate and open.

## 2026-12-27 continuation addendum 2 — r665 refresh, WIP validation, deep-context decode/MTP (§31)

- **Delivery / fork state.** `origin/main` advanced to **r665** (`806e185a`, release
  `v20-9c6a37dab-r665`, tree `0fe53d25116996fc944bab6c54f8cc39840997c0`, tip `f610b2f7c`, same base
  `9c6a37dab`; r665 carries PR #670 in block `0016` plus the campaign audit docs).  `nemochunk-tuning` was
  rebased onto `806e185a` (no conflicts).  `~/llama.cpp` was refreshed with `scripts/fork-refresh.sh --build
  --yes` to `rdna-boosts` `f610b2f7c` and rebuilt; it is back on `rdna-boosts` r665 with `build-rocm` at
  that tree.  The §30.4 WIP was re-cut onto r665 as branch **`wip/nemochonk-decode-r665`** at **`7a5c3201b`**
  (only `moe-expert-cache.cu`; cherry-pick of `99b5a5cf9`), and reproduces the short-prompt gains on r665
  (Q4_K_XL mirror plain 63.9 / MTP-3 79.1 n=128, 64.1 / 79.4 n=512; MXFP4 MTP-3 79.4; 8K pinned anchor
  `110 chars sha=c9756d944848`).  Nothing promoted; maintainer decision still pending.
- **Deep-context decode/MTP (§31.2).** On Q4_K_XL `-lme mirror -c 262144 -b/-ub 8192` at **`-n 512`**
  (n=64 was discarded as warm-up-skewed): 65K plain 56.2 / MTP-3 **63.2**; 131K plain 52.8 / MTP-3 52.5 /
  MTP-1 **56.8** / adaptive **56.4**; 262K plain **46.3** / MTP-3 42.4 / MTP-1 **47.6** / adaptive **47.5**
  (all same greedy text per prompt).  Fixed `draft-mtp --spec-draft-n-max 3` loses 8.4 % vs plain at 262K;
  MTP-1 or `draft-mtp-adaptive --spec-draft-n-max 3 --spec-draft-n-min-adaptive 1` recovers it
  (adaptive keeps a small short-prompt cost: 75.6 vs 79.4 at n=512, 79.0 with `--spec-draft-n-start 3`).
- **Why (§31.3).** Both main DSA layers and the MTP draft block use sparse top-2048 attention; what is
  O(N) per query row is the **indexer**, and at decode/verify width (`tokens < 64`) it has fallen back to
  the dense reference `ggml_lightning_indexer` + `ggml_top_k` (r657).  Verify width 4 multiplies that
  indexer/FA query work on 8 DSA layers, exceeding MTP-3's acceptance benefit at depth.  Limiting the
  **draft** context to 8192 (`--spec-draft-kv-window 8192`, `LLAMA_MTP_INGEST_TAIL=8192`, or both) does NOT
  fix generation (42.0-42.2 vs 42.4 at 262K); ingest tail only restores prompt speed (2003 -> 2230 t/s).
  Candidate follow-up: a decode-width KV-parallel filtered indexer (chunk keys across blocks, reduce top-k)
  to attack both plain deep decode and the verify-width multiplier.  New prompt file
  `prompts/prompt-261000.txt` (261,091 tokens, prefix of `prompt-299008.txt`, sha256 `855486c9…`) added for
  depth arms that leave room for `-n 512` inside `-c 262144`; logs `results/wip-r665-*`.

## 2026-12-27 continuation addendum — r664 rebase, Q4_K_XL pack and the host-pool cold-map WIP (§30)

- **Rebase / fork state.** `nemochunk-tuning` was rebased onto `origin/main` `d8787639` (r664, delivery
  `v20-9c6a37dab-r664`, base `9c6a37dab`, tree `5387577617c48b9819f453cb226ede5f13277d10`, tip `1bc750ab7`)
  and force-pushed.  r664 carries issue #669's fix: block `0012` requires the first wide graph to reach 2048
  tokens before STEP3 stage-first, and block `0019`'s `GGML_SCHED_SPLIT_AFTER_DOWN` uses the `ffn_down` name and
  is restricted to non-pool-backed (pinned) host masters.  `~/llama.cpp` is on `rdna-boosts` `1bc750ab7` with
  `build-rocm` built at r664.  The campaign branch after this session's docs commit is the continuation point.
- **New Q4_K_XL pack** `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q4_K_XL/`: two shards
  (`NemoChonk-...-UD-Q4_K_XL-00001/00002-of-00002.gguf`), MTP `mtp-...-Q8_0.gguf`; 1048 tensors, 56 MXFP4
  routed, 394 Q8_0 dense, 598 F32 (F32 hc_*_mix, no BF16), same routed-MXFP4/dense-Q8_0 shape as the MXFP4
  pack.  8K anchor `110 chars sha=c9756d944848` (pinned, default, MTP-3); short prompt plain 62.6 / MTP-3 73.9
  on `-lme mirror`, 65.0 / 81.6 on deprecated `--host-experts pinned`, short text `593 chars sha=6ef84c3c8334`;
  `llama-bench tg128` (pinned) 66.00 (`-ub 512`) / 70.92 (`-ub 8192`) t/s.  Heatmap sidecar exists; pin `load`.
- **Decode finding (§30.3):** on this box `-lme mirror`, `-lme auto` and `-lme N` all resolve to a pool-backed
  covering mirror, while only deprecated `--host-experts pinned` uses the pinned whole master.  The covering
  pool's async cold map seeded non-resident experts with pool cold ids, suppressing the miss sentinel, so the
  MoE GEMM read cold experts in place over PCIe: `mul_mat_vec_q_moe<MXFP4,2,false>` 161.3 ms pinned vs 304.9 ms
  mirror (paired n=64 MTP trace), MTP-3 81.3 -> 73.5 t/s (MXFP4) and 81.6 -> 73.9 (Q4_K_XL).  `MOE_HOST_POOL_COLD=0`
  bypasses it (79.2 t/s) but changes the admission policy; `MOE_HOST_POOL_H2D`/`BUFS`/`SIZE_AT_PRIME` are not it.
- **WIP fix (§30.4):** branch `~/llama.cpp` **`wip/nemochonk-decode-r664`** commit **`99b5a5cf9`** (one file,
  `ggml/src/ggml-cuda/moe-expert-cache.cu`; delivery patches untouched) extends the partial-pinned repair path
  (issue #653) to partial covering pools and leaves their non-resident map entries at `-1` so the sub-mirror
  repair runs on the current routing; `MOE_HOST_POOL_PARTIAL_REPAIR=0` restores the old path.  Mirror
  short-prompt MXFP4 plain 61.0 -> 62.5, MTP-3 73.5 -> 79.6 (+8.3 %); Q4_K_XL plain 62.6 -> 64.0, MTP-3
  73.9 -> 79.5 (+7.6 %); kill switch =0 reproduces 73.5; short and 8K pinned text anchors unchanged; `-lv 4`
  census `submirror_hits=624 submirror_repairs=1896 fallbacks=0`.  Residual ~2 % vs pinned (79.6 vs 81.3) is the
  pool fill path itself.  **Not promoted** — needs maintainer review; candidate spans blocks `0008`
  (`devremap_partial_repair_locked` / `devremap_submirror_job_locked`, beside r643's partial-pinned predicate)
  and `0012` (`devremap_prep_locked`'s map construction), exact class, with the new
  `MOE_HOST_POOL_PARTIAL_REPAIR` diagnostic row and the
  `gate-prefill-logits.sh` + pool/multi-device gates on the promoted tree.
- **Do not apply** `wip/nemochonk-decode` (`78b161d82`, refuted FP4-L1) — the new WIP branch is separate.
- Result logs: `results/baseline-q4kxl-*`, `results/tune-{MXFP4,Q4KXL}-*`, `results/wip2-*`, `results/wip3-*`;
  paired MTP traces `~/.cache/rdna-boosts/nemochonk-prefill/profiles/nemochonk-mtp64-{pinned,mirror}-r664/`.

## 2026-12-27 addendum — MXFP4 pack + decode baseline (§27)

- **Second model pack:** `/llm/models/NemoChonk/Nano-95B-A7B-Preview/MXFP4/` (`NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`,
  single file, sha256 `ddd9c24d...`; draft `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, sha256 `36ce093d...`).
  It has the same 56 MXFP4 routed-expert tensors, but **dense trunk matrices are Q8_0** (394 Q8_0, 80 BF16,
  518 F32) where Q8_K_XL has BF16 dense.  Its 8K anchor is `110 chars sha=c9756d944848` in pinned, default
  and MTP-3 arms; old Q8_K_XL pin `77e8cc853f26` does not apply.  Use `MXFP4/runme`'s server shape
  (`-ncmoe 40 -lme mirror --load-mode dio --no-kv-unified --b/-ub 8192 --spec-type draft-mtp n-max 3`).
- **Decode baseline (§27):** `llama-bench -p 0 -n 128` ~63.7 (`-ub 512`) / ~68.8 (`-ub 8192`) t/s; short-prompt
  plain 61.7 vs MTP-3 81.7 t/s.  `MOE_CPU_MISS_POOL=auto` does not arm (MXFP4 unsupported).
- **Decode profiles (§27):** plain decode = dense Q8_0 MMVQ 63 % of kernel time, routed MXFP4 14 %; MTP-3
  **decode-only** = dense Q8_0 MMVQ 55.9 %, routed MXFP4 26.8 %, everything else 17.3 % (the 144.7 ms
  `moe_cache_gather_kernel` + 17 ms `mul_mat_q<MXFP4,16>` in the full MTP trace is short-prompt prefill,
  not decode).  Dense multi-token verify is already effectively weight-stationary (6.8 ms/step for 4 tokens).  Use one fresh process per timing arm, `-r >= 2`, pin `MOE_EXPERT_HEATMAP=load`.
- Campaign directory doc pointers: `MEASUREMENTS.md` §27 has commands/tables; logs `results/baseline-mxfp4-*`;
  traces `~/.cache/rdna-boosts/nemochonk-prefill/profiles/mxfp4-{decode,mtp-decode}-baseline*`.
- **FP4-L1 refuted on this shape (§28):** MXFP4 support was implemented as WIP on branch
  `~/llama.cpp` `wip/nemochonk-decode` (`78b161d82`; unit tests PASS, pool arms `qtype=6`, no faults) but
  every pool arm is slower (plain 63.2 -> 60.7 t/s auto, 52.8-58.2 forced; MTP-3 81.3 -> 79.5).  The
  heatmap-pinned decode cache hits ~84 %, so host fills (~143 MiB/token) are already hidden behind dense Q8_0
  compute while the per-MoE-op publish/wait kernels add exposed latency.  Do not re-try the pool on this
  shape unless the architecture changes.
- **Decode knob sweep (§29):** `-ncmoe 24-28` buys ~+4 % short-ctx decode but yields the slab transport/wrecks
  prefill (`ncmoe 32` crashes `pp32768`, `ncmoe 25` at `-c 262144` turns staging off), so keep
  `-ncmoe 40 -lme mirror`.  `GGML_CUDA_MMVQ_ROW_CONCAT=0` costs -5.5 % decode (keep it on);
  `GGML_SCHED_SPLIT_AFTER_DOWN=0`, `LLAMA_NEMOCHONK_STEP3=0` and `DISABLE_MMVQ_DENSE_BAND=1` are flat.
  MTP `n-max` 3 is best (2: 79.2, 3: 80.6, 4: 76.7, 5: 70.3 t/s).  **`-md` auto-enables draft-mtp even with
  `--spec-type none`**; omit `-md` for a plain arm.
- At the time of §27, `~/llama.cpp` was on delivery branch `rdna-boosts` at `c0df3ced6` (r661); it is now at `1bc750ab7` (r664) — see the continuation addendum above.

## Current state (2026-12-26, after r656 release)

- **Delivery repo** (`~/llama-cpp-rdna-boosts`, branch `main` at **`f046b583`**, pushed): release
  **`v20-9c6a37dab-r656`** is tagged/pushed (tag object `6c03892a`, commit `f046b583`; base `9c6a37dab`,
  derived tip `73de104ef`, tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`, 20 official + 1 temporary = 21
  default blocks).  The validated campaign subset was promoted into blocks
  `0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016` with **no new block, no renumbering, no new CLI
  option and no `TODO.md` change**.
- **Promoted subset:** STEP 1 sparse top-k attention, STEP 2 filtered/streamed indexer + exact top-k, STEP 3
  prompt-pass staging fixes, STEP 4/4b RDNA4 MXFP4 grouped experts + tail tiling, STEP 5 bits 0+2 (prefill GDN
  front fold + q|k|v direct-store), STEP 6 bits 0-12, and the derived causal kq mask (+2 % host compute-buffer
  margin).  **Refuted / NOT promoted:** STEP 4 bits 2/3 and STEP 5 bit 1.
- **Defaults:** every promoted mechanism is default ON behind a named `FEATURE=0` kill switch
  (`DIAGNOSTIC.md`/`ENVIRONMENT.md` §70; numeric register `scripts/numeric-defaults.tsv` rows
  `r656-nemochonk-*`; the old WIP bitmask names are retired/unread):
  `LLAMA_NEMOCHONK_SPARSE_ATTN`, `LLAMA_NEMOCHONK_FILTERED_INDEXER`, `LLAMA_NEMOCHONK_STEP3`,
  `GGML_CUDA_MMB_ROUTED_RDNA4`, `GGML_CUDA_FUSE_GDN_FRONT_PREFILL`, `GGML_CUDA_GDN_QKV_DIRECT`,
  `GGML_CUDA_MMB_ACT_Q8_XSPLIT`, `LLAMA_NEMOCHONK_INDEXER_MASK_SKIP`, `GGML_CUDA_GDN_FRONT_128T`,
  `GGML_CUDA_FUSE_HC_PREFILL_NORM`, `LLAMA_NEMOCHONK_DERIVED_MASK`, `LLAMA_NEMOCHONK_INDEXER_FILTER_OPT`,
  `GGML_SCHED_SPLIT_AFTER_DOWN`, `GGML_CUDA_RMS_NORM_NARROW`, `GGML_CUDA_GDN_SCAN_BV32`,
  `GGML_CUDA_GDN_TAIL_PREFILL`, `GGML_CUDA_GDN_KKT_STAGE_K`, `GGML_CUDA_FFN_ACT_BF16_PRODUCER`,
  `GGML_CUDA_GDN_CONV_FRONT_FUSE`.  The sparse-attention/filtered-indexer path is the one `family-switch`
  numeric row (`r656-nemochonk-sparse-attn`, `GREEDY-PURITY.md` §132/§46); the other 17 promoted mechanisms
  are `exact` rows.
- **Fork checkout** (`~/llama.cpp`): `fork-refresh.sh --push --yes` re-cut `rdna-boosts` at base `9c6a37dab`,
  tree `a597...` matches `release.json.tree`, applied tip **`73de104ef`** == `release.json.tip`, pushed to the
  personal fork only (`git@github.com:stew675/llama.cpp.git`).  `build-rocm` is built at that tree (whole-set
  `all` build rc 0).  Never push `~/llama.cpp` to upstream.  (`promote-temp-chain` / `promote/nemochonk-r655`
  may still exist locally; they are disposable.)
- **What this campaign directory now holds:** documentation/evidence of what was done (`README.md`,
  `HANDOVER.md`, `MEASUREMENTS.md` §§1-24, `results/`, `benchmarks/2026-12-26-nemochonk-prefill-promotion.md`)
  and material for the remaining work (`PLAN.md`, `HANDOVER.md`, `FP4-LEADS.md`, `prompts/`, `tools/`).  The historical WIP
  patch backups and the spent promotion prompt were removed at release; the old WIP cuts are recoverable from
  git history at commits `5402d8124` / `24202254` (campaign WIP branch `backup/nemochonk-r655-wip`).
- **Release actions:** `WORKLOG.md` 261226.024 (promotion) and 261226.025 (merge/tag/push/fork refresh; container
  publish owed at that point — verify with `scripts/build-containers.sh --verify-only`).

## What remains (campaign still OPEN)

- **STEP 6 leftovers (shipping-default 32K profile ~7.16 s kernel):** indexer side kernels (`cap_cols` 6144 vs
  32K observed cand_max 4625 / mean 3817; 131K candidate distribution untested; radix over ~38 % `-INF`
  padding), `ffn_act_f32` BF16-only path when its F32 output has no other consumer (~16 GB F32 stores ~= 29 ms),
  MoE output add `k_bin_bcast` (67 ms) folded into the latent-up GEMM epilogue, routed MXFP4/down dense
  geometry/tails, attention FA, hc norm.  Re-assess the biggest fish every session and judge perf on the
  shipping default first.
- **STEP 7:** long-context residency / prefetch / expert-cache interaction at large `-ub`, deep-context
  decode/MTP, long-context tuning and final gate ladder.
- **FP4/decode leads (added 2026-12-27, no measurements yet):** see `FP4-LEADS.md` for `FP4-L1`..`FP4-L6`:
  (L1) add MXFP4 to `MOE_CPU_MISS_POOL` (currently Q4_K/Q6_K/Q8_0/IQ3_S/IQ2_S only) with AVX2/VNNI/AVX-512
  multi-token row kernels for the `-ncmoe 40 -lme mirror` host-expert shape; (L2) weight-stationary multi-token
  MXFP4 MMVQ for the MTP width-4 verify band; (L3) decode-width grouped NemoChonk up -> relu2 + Q8_1 -> down
  chain; (L4) opt-in FP8-WMMA W4A8 prompt arm; (L5) NVFP4 plane layout / calibrated rounding for future packs;
  (L6) FP4 KV later.  L1 is the highest-priority fit for this model/run; treat all as leads, not validations.
- **Open points carried from §21-§22:** the +580.8 MiB 299K compute-buffer growth from the conv+front alloc deps
  stands (arena 17502.6 MiB > 8225.3 MiB floor); 64K A/B is noisy; 131K indexer candidate distribution is still
  unmeasured; unreachable refuted STEP 4 compact/fixed-tiling dead code remains compiled in `mmb.cu`/`mmb.cuh`
  and is documented as unreachable; some inline comments retain campaign-era "WIP/default off" wording (actual
  defaults are in `DIAGNOSTIC.md` §70 / `numeric-defaults.tsv`).
- **Do not redo (refuted):** stacked GDP six-projection GEMM; rectangular scan alone; in-place Q8_1 into the SQR
  buffer (the up output aliases it); up-epilogue fusion in split A (absorbed by staging exposure);
  `GGML_SCHED_PIPELINE_BUFS=3`; front-fold zero-pad write elision alone (sequential tail/decode reads padded
  width); further scan BV tuning after BV=32; STEP 4 bits 2/3 (compact-order gather / fixed tiling) and STEP 5
  bit 1.

## Biggest fish now (32K shipping default, post-§22 r655 profile)

Profile: `~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-prod-step22-convfront-s8191-r655/` (real
`prompt-32768.txt`, rocprofv3 kernel trace, **7164.4 ms**; paired base
`profiles/32k-prod-step22-base-s4095-r655/` 7362.1 ms; run-to-run profile variance ~1 %).

| bucket | ms | % |
|---|---:|---:|
| routed MXFP4/MoE (`mmb_routed_exact` ~1447 incl. tails, `ffn_act_q8_1` 345, `mul_mat_vec_q_moe` tails 144, `moe_weighted_reduction` 54) | ~2020 | ~28 |
| dense hipBLASLt (`Cijk_...`, incl. ~870 ms GDP 6 projections) | ~1760 | ~24.5 |
| GDP conv+front fused (371.7 = qk 256.3 + v 115.4) + scan 272 + kkt 177 + tail 43 | ~864 | ~12 |
| indexer (`li_topk_filter` 593 + sample 52.5 + radix ~106 + fallback/map/special ~35) | ~800 | ~11 |
| attention FA (+ sparse indices ~27) | ~553 | 7.7 |
| fused hc read/write + norm + BF16 copy (`nmx_hc_read_norm_prefill_f32<true>` 453 + `<false>` 90) | ~542 | 7.5 |
| `ffn_act_f32` 86 / MoE output add `k_bin_bcast` 67 / fillBuffer 81 / concat 43 / convert 24 / norm 25 | ~326 | 4.5 |
| other / staging / fills | ~450 | ~6 |

## Oracles and anchors to honour

- Pinned 8K same-seed text `117 chars sha=77e8cc853f26`; production-default 8K text `110 chars sha=c9756d944848`.
  Pinned arm: `HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`.
- Final-token logits via `tools/logits-dump` + `tools/compare-logits.py` vs dumps in `results/` (latest §23
  dumps `results/step23-promote-logits-{8192,32768}.bin`; earlier §22/§21 dumps also work).
- 32K prefill-logit KLD gate against `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`
  (`0.000570 / 98.968 %` PASS); §46 family-switch bases in the same dir (`kld` gate PASS at 8K:
  `0.000589 / 98.852 %`).
- MTP 8K plain `--spec-type none` == `--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.05`
  (with `-md mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`) -> `77e8cc853f26`.
- `test-recurrent-state-depth` with the model, `-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0
  -b 8192 -ub 8192 -c 4096` must PASS (`total failures = 0`).
- 299K pinned (`-c 300032 -ub 8192 -lv 4`): compute buffer `4420.72 MiB`, host `491.09 MiB`, arena floor
  `8225.3 MiB`, final arena `17502.6 MiB`; prompt eval `1222.9 tok/s`.
- Non-vacuity censuses under `-lv 4` with `LLAMA_NEMOCHONK_STEP3_CENSUS=1 LLAMA_NEMOCHONK_STEP5_CENSUS=1
  LLAMA_NEMOCHONK_STEP6_CENSUS=1 LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1
  LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1 LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1`; never set the indexer census
  or `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` on timing arms (they sync).
- Model / box: `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`,
  MTP head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`; one R9700 gfx1201, `build-rocm`, ROCm 10.2.
- Large artifacts under `~/.cache/rdna-boosts/nemochonk-prefill/`, never `/tmp`.

## Reading order

1. `wip/nemochonk-prefill/README.md` — scope, model/box, rules, priority summary, current state.
2. `wip/nemochonk-prefill/PLAN.md` — STEP 0–7 plan with oracles/exit criteria (remaining work = STEP 6
   leftovers + STEP 7).
3. `wip/nemochonk-prefill/MEASUREMENTS.md` — §27 is the MXFP4-pack decode baseline + profiles (2026-12-27);
   §23-§24 are the promotion/release/cleanup records; §22 is the r655 full re-validation; §21 is STEP 6 bit 12;
   §§1-20 are the STEP 0-6 evidence; §26 points at the FP4/decode investigation leads.
4. `wip/nemochonk-prefill/FP4-LEADS.md` — FP4/decode and host-expert leads (`FP4-L1`..`FP4-L6`), with
   delivery file pointers, proposed measurement order, oracles and negative lessons (no measurements yet).
5. `AGENTS.md` — delivery policy (WIP rules, default-on policy, report findings before delivery changes, no new
   TODO/block without maintainer approval; `llama-cli --single-turn`, `timeout`, `HIP_VISIBLE_DEVICES=0`).

## Rules / hygiene reminder

- One GPU job at a time; `HIP_VISIBLE_DEVICES=0`; `timeout` every run; never run benchmarks in parallel.
- `llama-cli` text/hash arms use **no `-lv`**; census/mechanism arms use `-lv 4`.
- Fresh-process text/logits/KLD/MTP comparisons pin `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`;
  production-default perf arms have no `ROCBLAS_USE_HIPBLASLT` pin.
- Keep the default path bit-identical where arithmetic-neutral; an arithmetic change is a family-switch with a
  recorded KLD point (§46) and the maintainer's decision.  A census always; kill switches are `FEATURE=0`.
- Do not import/copy external engine source; do not add/modify a delivery block or `TODO.md` item without
  maintainer approval; record commands/results in a new dated section of `MEASUREMENTS.md` and update
  `README.md`/`HANDOVER.md` for the next session.  There are no WIP patch backups in this directory any more —
  the promoted code lives in delivery `patches/`; if a later experiment is promoted, the maintainer decides the
  block structure.

## Continuation prompt for a fresh session

> Continue the NemoChonk prefill + decode campaign in `~/llama-cpp-rdna-boosts` (campaign directory
> `wip/nemochonk-prefill/`, campaign branch `nemochunk-tuning`, delivery `origin/main` at r665 `806e185a`,
> release `v20-9c6a37dab-r665`).
> Read first: `wip/nemochonk-prefill/README.md`, `wip/nemochonk-prefill/HANDOVER.md` (top addenda 2 and 1),
> `MEASUREMENTS.md` §31, §30, §27-§29, and (as needed) §21-§24; `PLAN.md`; `FP4-LEADS.md`.
> `~/llama.cpp` is on delivery `rdna-boosts` at r665 (`f610b2f7c`, tree `0fe53d25…`) with `build-rocm` built
> there.  Unpromoted WIP branches: `wip/nemochonk-decode-r665` (`7a5c3201b`, host-pool partial-repair) and
> `wip/nemochonk-indexer-r665` (`710f774b5`, decode-width fused lightning indexer + kv_rows sparse decode
> attention, switches `LLAMA_NEMOCHONK_DECODE_INDEXER=0` / `LLAMA_NEMOCHONK_DECODE_SPARSE=0`; §32; 131K
> plain 59.2 vs 54.9, 262K MTP-3 61.4 vs 42.1).  Both need the maintainer's decision; the indexer/WIP
> changes decode arithmetic via the sparse rows attention and needs a numeric family-switch record too.
> `wip/nemochonk-decode` (`78b161d82`, refuted FP4-L1) must not be applied.
>
> Established in §32: the depth cost was dense attention over all KV at decode/verify width (1.85 ms/token
> plain, 3.20 MTP-3 at 131K), not only the dense indexer (~1.01 ms/token).  The decode-width fused indexer
> is exact and at parity with the dense reference (59.2 vs 59.1 plain, 63.1 vs 62.9 MTP-3); sparse rows
> attention removes the depth drop (262K plain 56.4 vs 47.8, MTP-3 61.4 vs 42.1).
>
> Established in §31: deep-context decode/MTP at `-n 512` on Q4_K_XL `-lme mirror -c 262144` reads 65K plain
> 56.2 / MTP-3 63.2, 131K plain 52.8 / MTP-3 52.5 / MTP-1 56.8 / adaptive 56.4, 262K plain 46.3 / MTP-3 42.4
> / MTP-1 47.6 / adaptive 47.5 t/s, same greedy text per prompt.  Fixed `draft-mtp --spec-draft-n-max 3` loses
> 8.4 % at 262K; `draft-mtp-adaptive --spec-draft-n-max 3 --spec-draft-n-min-adaptive 1` recovers it at a
> small short-prompt cost.  The O(N) depth cost is the decode-width **indexer** (dense reference fallback at
> `tokens < 64`), multiplied by verify width 4 on 8 DSA layers; limiting the draft context to 8192 does not fix
> generation (only ingest tail improves prompt speed).  Do not measure depth with `-n 64` (warm-up skewed).
>
> Remaining work: decide on/validate the §32 indexer+sparse-decode WIP (owed: KLD gate, rs-depth,
> decode-width numeric family-switch record, cross-arch build, validate-set.sh on a promoted tree) and the
> §31 host-pool WIP; further indexer headroom (combined part struct, multi-block decode select); STEP 6
> leftovers + STEP 7 residency/deep-context tuning/final gate ladder.
> `FP4-L1` is refuted; `FP4-L2/L3` only if expert overlap justifies it.  Do not redo the refuted items in
> `HANDOVER.md`.  Honour anchors (pinned 8K `77e8cc853f26`, production 8K `c9756d944848`, Q4_K_XL/MXFP4 short
> text hashes, 8K/32K logits 0.000000, 32K KLD 0.000570 / 98.968 % PASS, MTP plain == draft-mtp, rs-depth,
> 299K reserve/arena floor, non-vacuity censuses).
>
> Work on a separate `~/llama.cpp` branch; never push `~/llama.cpp` upstream.  Record commands/results in a
> new dated section of `MEASUREMENTS.md`; report findings/open questions before any delivery-affecting change;
> do not add/modify delivery `patches/` or `TODO.md` without maintainer approval.
