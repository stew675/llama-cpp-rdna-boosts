# HANDOVER — NemoChonk STEP 6 leftovers + STEP 7 (start here)

You are continuing the **remaining NemoChonk** work for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).  This is
a fresh campaign opened 2026-12-27; its predecessor is closed and archived at
[`archive/work/nemochonk-prefill/`](../../archive/work/nemochonk-prefill/README.md) (read its `RESOLUTION.md`
and `MEASUREMENTS.md` §§21-§33 for the evidence behind everything below).  Do not use or reference any external
engine source code; this is an independent implementation on the llama.cpp delivery tree.

## Delivery state at handover (2026-12-27)

- `origin/main` is **`a8d44f98`** (`r670` release actions; `release.json` = `v20-9c6a37dab-r670`, base
  `9c6a37dab`, tree `f415707fb23657526116e97435e3bfabcad4edc9`, tip `c71283b2f`).  r668/r669/r670 landed after
  the NemoChonk r667 release: PR #671 (block `0012`, unified-KV scattered compaction reads cells in windows),
  issue #675 (block `0006`, dense k-quant INT8-WMMA declined on RDNA4), and the `mtp-vocab-oracle` archive/
  integration.  **Re-check the profile and anchors on the current tree** before trusting the r655-era 32K
  profile numbers below (blocks `0006`/`0012` moved since).
- The NemoChonk promotions already in the delivery: `v20-9c6a37dab-r656` (prefill subset, blocks
  `0000`/`0004`/`0005`/`0006`/`0007`/`0010`/`0012`/`0016`), `r657` decode-indexer collapse fix, and
  `v20-9c6a37dab-r667` (covering host-pool partial repair `0008`+`0012`, decode-width fused lightning indexer
  `0010`+`0012`, decode/verify-width `kv_rows` sparse attention `0012`).  Kill switches and censuses:
  `DIAGNOSTIC.md`/`ENVIRONMENT.md` §70 (r656), §71 (r667).  Numeric register: `scripts/numeric-defaults.tsv`
  rows `r656-nemochonk-*`, `r667-*`.  Gates: `scripts/gate-nemochonk-decode.sh` (gate 91),
  `scripts/gate-moe-devremap-partial.sh` (gate 88, `pool-*` arms),
  `scripts/gate-nemochonk-tensor-split.sh` (gate 74), plus the general release ladder.
- `~/llama.cpp` should be put on the current delivery `rdna-boosts` via `scripts/fork-refresh.sh --build --yes`
  before measuring; `~/bin/build-llama-rocm` builds `build-rocm` (ROCm 10.2, gfx1201).  Never pass
  `EXTRA_CMAKE_FLAGS=-DCMAKE_HIP_FLAGS=...` (include-order guard).  Keep one long-lived source path
  (`scripts/scratch-tree.sh`) — ccache keys on the absolute path.
- Campaign branch: none yet for this campaign (the old `nemochunk-tuning` was merged into `main` and is kept
  for history).  Work on a separate `~/llama.cpp` branch for WIP code; keep delivery changes on `main` with the
  maintainer's approval.

## What remains — the work list

### 1. STEP 6 leftovers (P6, shipping-default 32K profile ~7.16 s kernel)

Reference profile (r655-era, pre-r667; regenerate with rocprofv3 on the current tree):
`~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-prod-step22-convfront-s8191-r655/`, real
`prompt-32768.txt`, **7164.4 ms** (paired base `32k-prod-step22-base-s4095-r655` 7362.1 ms; run-to-run profile
variance ~1 %).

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

Candidate items (re-assess the biggest fish every session; judge perf on the shipping default first):

- **indexer side kernels**: `cap_cols` 6144 vs 32K observed `cand_max` 4625 / mean 3817; 131K candidate
  distribution unmeasured; radix over ~38 % `-INF` padding; decode-path follow-ups from §32.5 (combined
  `part_scores`/`part_idx` candidate struct, multi-block decode select).
- **`ffn_act_f32` BF16-only path** when its F32 output has no other consumer (~16 GB F32 stores ≈ 29 ms).
- **MoE output add `k_bin_bcast`** (67 ms) folded into the latent-up GEMM epilogue.
- **routed MXFP4/down dense geometry and tails, attention FA, hc norm**.
- PLAN STEP 6's own list: **exact fast dense BF16 prefill** (pinged comparison shows 393 BF16 tensors / 7.9 GiB
  taking the exact-order FP32-FMA path when `ROCBLAS_USE_HIPBLASLT=0`; keep the exact path, do not default the
  lossy WMMA legacy path), **shared-expert / routed overlap**, **dense / wide-residual / HC fusions** (prefer
  bit-identical fusions already in the fork), **router `topk_moe` at prefill widths**, **wide residual / latent
  projections** (`ffn_latent_down`, `ffn_latent_up`, `shared_w1/w2`).
- Carried open points: the +580.8 MiB 299K compute-buffer growth from the conv+front alloc deps (arena 17502.6
  MiB > 8225.3 MiB floor); 64K A/B is noisy; unreachable refuted STEP 4 compact/fixed-tiling dead code remains
  compiled in `mmb.cu`/`mmb.cuh` (documented unreachable); some inline comments retain campaign-era
  "WIP/default off" wording (actual defaults are `DIAGNOSTIC.md` §70/§71).

### 2. STEP 7 — residency, long-context tuning and closeout (P7)

1. **Memory / expert residency at large context** (`-ctx 262144`, `-kv q8_0`, `-ub` 8192/12288/16384): measure
   VRAM use (dense + KV + masks + expert cache/arena); check that the slab/expert arena stays sized for decode
   when prefill uses a large ubatch (`bimodal-slab` findings, `MOE_EXPERT_CACHE_STEADY_REARM`); `--fit` /
   `--kv-window` / `MOE_EXPERT_CACHE_MIB` interactions; host-expert placement (`-lme auto`/`mirror`) and copy
   bandwidth on this 93 GiB box.
2. **Prefetch**: next-layer likely-expert prefetch from the heat prior / prompt routing share — only if host
   copies still serialize; keep simple if overlapped by wide ubatch.
3. **Full long-context benchmark** vs the STEP 0 baseline (`archive/work/nemochonk-prefill/MEASUREMENTS.md` §2):
   131K/297K prompt reading, short chat decode, deep-context decode, MTP-3 with fixed prompts/seeds; both
   production-default and comparison-pin arms.  Note the new versioned prompt `prompts/prompt-261000.txt`
   (261,091 tokens, prefix of `prompt-299008.txt`, sha256 `855486c9…`) for depth arms that leave room for
   `-n 512` inside `-c 262144`.
4. **Promotion preparation** (maintainer's go-ahead first; no new/renumbered block without it): cut validated
   items into owning blocks, add/update gates/records (`validate-set.sh`, `gate-prefill-logits.sh`,
   `gate-nemochonk-decode.sh`, same-seed text, `INVARIANTS.md`, `WORKLOG.md`, `patches/README.md`,
   `benchmarks/`, `DIAGNOSTIC.md`/`ENVIRONMENT.md` + `numeric-defaults.tsv` for any switch/arithmetic change),
   cross-arch builds (gfx1100 `fingon` / gfx1151 `halo`).
5. **Closeout**: archive to `archive/work/nemochonk-step6-step7/` with a resolution record, update
   `wip/CAMPAIGNS.md`, no stub.

### 3. r667 follow-up — deep-context MTP / adaptive draft tuning

The old campaign's §31 recommendation (`draft-mtp-adaptive --spec-draft-n-max 3 --spec-draft-n-min-adaptive 1`
recovers the 262K loss; fixed MTP-3 lost 8.4 % vs plain) **predates r667** and the server `runme` uses fixed
`draft-mtp --spec-draft-n-max 3`.  §32.4 (unpromoted, pre-partial-repair) measured 262K MTP-3 61.4 vs plain
56.4 on Q4_K_XL.  Re-measure on the current tree at `-n 512` (131K and 262K, pinned and production arms):
fixed MTP-3 vs plain vs adaptive, same greedy text per prompt; then decide the server `runme` / documented
recommendation.

### 4. FP4 / decode leads (`FP4-LEADS.md`)

- `FP4-L1` (MXFP4 in `MOE_CPU_MISS_POOL`) is **refuted** for this shape — do not retry unless the architecture
  changes.
- `FP4-L2` weight-stationary multi-token MXFP4 decode/verify, `FP4-L3` decode-width grouped up→relu2→Q8_1→down
  chain: unmeasured; only if the routed share justifies it (decode profile: plain dense Q8_0 MMVQ 63 % / routed
  MXFP4 14 %; MTP-3 decode-only dense Q8_0 55.9 % / routed MXFP4 26.8 % — §27).
- `FP4-L4` opt-in FP8-WMMA W4A8 prefill arm (stay opt-in if over limits), `FP4-L5` NVFP4 planes/calibration
  (future packs), `FP4-L6` FP4 KV (later, optional).
- Decode knob sweep facts (§29): keep `-ncmoe 40 -lme mirror` (`-ncmoe 24-28` buys ~+4 % short decode but wrecks
  prefill/262K); `GGML_CUDA_MMVQ_ROW_CONCAT=0` costs -5.5 % decode; `GGML_SCHED_SPLIT_AFTER_DOWN=0`,
  `LLAMA_NEMOCHONK_STEP3=0`, `DISABLE_MMVQ_DENSE_BAND=1` are flat; MTP `n-max` 3 is best at short prompt;
  **`-md` auto-enables draft-mtp even with `--spec-type none`** — omit `-md` for a plain arm.

## Oracles and anchors to honour

- Pinned 8K same-seed text (`prompt-8192.txt`, `-n 20`): Q8_K_XL `117 chars sha=77e8cc853f26`, Q4_K_XL/MXFP4
  `110 chars sha=c9756d944848`.  Pinned arm:
  `HIP_VISIBLE_DEVICES=0 MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`.
- Short-prompt decode text (Q4_K_XL `-lme mirror`, `-n 128`): `593 chars sha=6ef84c3c8334`; MXFP4 `591 chars
  sha=bf979aeb58c4`.
- 131K `n=64` pinned (`prompt-131072.txt`): `329 chars sha=271c568b23d5`; 131K `n=512` pinned plain
  default `efaa7f631349` (sparse off `09e9ab7224e3`); MTP-3 default `f493353e8e60`.
- Final-token logits: `tools/logits-dump.cpp` + `tools/compare-logits.py` vs dumps in
  `archive/work/nemochonk-prefill/results/` (latest §23 `step23-promote-logits-{8192,32768}.bin`).
- 32K prefill-logit KLD gate against `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`
  (`0.000570 / 98.968 %` PASS); §46 family-switch bases in the same dir.
- `test-recurrent-state-depth` with the model, `-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0
  -b 8192 -ub 8192 -c 4096` must PASS (`total failures = 0`).
- 299K pinned (`-c 300032 -ub 8192 -lv 4`): compute buffer `4420.72 MiB`, host `491.09 MiB`, arena floor
  `8225.3 MiB`, final arena `17502.6 MiB`; prompt eval `1222.9 tok/s`.
- Non-vacuity censuses under `-lv 4` with `LLAMA_NEMOCHONK_STEP3_CENSUS=1 LLAMA_NEMOCHONK_STEP5_CENSUS=1
  LLAMA_NEMOCHONK_STEP6_CENSUS=1 LLAMA_NEMOCHONK_SPARSE_TOPK_CENSUS=1
  LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1 LLAMA_NEMOCHONK_MXFP4_EXPERT_CENSUS=1`; never set the indexer census or
  `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` on timing arms (they sync).  For a decode-width indexer census take
  `GGML_CUDA_DISABLE_GRAPHS=1` (the census skips its host sync under capture).
- Gates for any delivery change: `scripts/validate-set.sh`, `gate-prefill-logits.sh` (plus a decode-width
  `--ub 1` point for decode-width arithmetic), `gate-nemochonk-decode.sh` (gate 91),
  `gate-moe-devremap-partial.sh` (gate 88), `gate-host-pool.sh`, `gate-moe-residency-repro.sh`,
  `check-shlib-symbols.sh`, cross-arch builds/coherence on `fingon` (gfx1100) and `halo` (gfx1151), and
  `scripts/gate-evidence.sh record` against the tree.
- Model / box: `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`
  (MTP head in `Q8_K_XL/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`), `Q4_K_XL/` (MTP head in
  `Q4_K_XL/mtp-...-Q8_0.gguf`), `MXFP4/` (+ its draft head); one R9700 gfx1201, `build-rocm`, ROCm 10.2.
  Prompts in `prompts/` (copies of the archived campaign's prompt files; hashes in the archive's
  `MEASUREMENTS.md` §1 and §31).  Large artifacts under `~/.cache/rdna-boosts/nemochonk-prefill/`, never `/tmp`.

## Do not do (negative lessons from the archived campaign)

- Do not redo: stacked GDP six-projection GEMM; rectangular scan alone; in-place Q8_1 into the SQR buffer (the
  up output aliases it); up-epilogue fusion in split A; `GGML_SCHED_PIPELINE_BUFS=3`; front-fold zero-pad write
  elision alone; further scan BV tuning after BV=32; STEP 4 bits 2/3; STEP 5 bit 1; **FP4-L1**.
- Do not measure deep-context decode/MTP with `-n 64` (warm-up skewed — use `-n 512`).
- Do not import external engine source; do not add/modify a delivery block or `TODO.md` item without the
  maintainer's approval; report findings/open questions before any delivery-affecting commit; never push
  `~/llama.cpp` upstream (personal fork only, via `scripts/fork-refresh.sh`).
- Keep the default path bit-identical where arithmetic-neutral; an arithmetic change is a `family-switch` with a
  recorded numeric point and the maintainer's decision.  A census always; kill switches are `FEATURE=0`.

## Reading order

1. This file.
2. `PLAN.md` — STEP 6/7 plan with oracles/exit criteria.
3. `FP4-LEADS.md` — L2-L6 leads + refuted L1 record.
4. `archive/work/nemochonk-prefill/README.md`, `RESOLUTION.md`, `MEASUREMENTS.md` §§21-§33 (the evidence for what
   is already promoted and the profile/benchmark history), `HANDOVER.md`, `PLAN.md`.
5. `AGENTS.md` — delivery policy (WIP rules, default-on policy, report findings before delivery changes, no new
   TODO/block without maintainer approval, hygiene).

## Continuation prompt for a fresh session

> Continue the NemoChonk STEP 6 leftovers + STEP 7 campaign in `~/llama-cpp-rdna-boosts` (campaign directory
> `wip/nemochonk-step6-step7/`; delivery `origin/main` at `a8d44f98`, release `v20-9c6a37dab-r670`, base
> `9c6a37dab`).  Read first `wip/nemochonk-step6-step7/README.md`, `HANDOVER.md`, `PLAN.md`, `FP4-LEADS.md`, then
> `archive/work/nemochonk-prefill/RESOLUTION.md` and `MEASUREMENTS.md` §§21-§33 (r656 prefill promotion, r657
> fix, r667 decode promotion).  The NemoChonk prefill and decode promotions are already in the delivery (blocks
> `0000`/`0004`/`0005`/`0006`/`0007`/`0008`/`0010`/`0012`/`0016`; kill switches `DIAGNOSTIC.md` §70/§71;
> numeric rows `r656-*`/`r667-*`; gates 88/91).  Remaining: STEP 6 leftovers (re-profile the shipping default
> on the CURRENT r670 tree first; indexer side kernels, `ffn_act_f32` BF16-only path, MoE output add
> `k_bin_bcast`, routed MXFP4/down tails, FA, hc norm, exact fast dense BF16, shared-expert/routed overlap,
> HC/router/latent items), STEP 7 (residency at 262K large `-ub`, prefetch if copies serialize, full 131K/297K
> long-context benchmark vs the STEP 0 baseline, promotion prep), the r667 deep-context MTP follow-up
> (fixed MTP-3 vs adaptive at 131K/262K `-n 512` and the server `runme` decision), and FP4 leads L2-L6
> (`FP4-L1` refuted).  Refresh `~/llama.cpp` with `scripts/fork-refresh.sh --build --yes` first; keep WIP code
> on its own `~/llama.cpp` branch; never push upstream.  Honour the anchors/oracles and hygiene in `HANDOVER.md`;
> report findings before any delivery-affecting change; do not add/modify delivery blocks or `TODO.md` without
> maintainer approval.
