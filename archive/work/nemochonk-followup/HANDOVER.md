# HANDOVER — NemoChonk STEP 6 leftovers + STEP 7 (start here)

> **ARCHIVED (2026-12-28, r686): this campaign is CLOSED and preserved as the record.**  The seven W2 WIP
> candidates were squashed and promoted into existing blocks `0007`/`0011`/`0012`/`0016` in
> `v20-96585a55b-r686` (tree `018ea339f5ad3ca5cbe64a345e356daf2dcb45a5`, derived tip `8ae973615`); the directory
> moved whole from `wip/nemochonk-followup/` to `archive/work/nemochonk-followup/` (no stub).  See
> [`RESOLUTION.md`](RESOLUTION.md) for what shipped, gates, measurements and open limitations; the WIP backup
> patches under `patches/` are the historical r684-based handover state (the promotion fold also fixed two census
> dedup flags, see RESOLUTION).
>

You are continuing the **remaining NemoChonk** work for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).  This is
a fresh campaign opened 2026-12-27; its predecessor is closed and archived at
[`archive/work/nemochonk-prefill/`](../nemochonk-prefill/README.md) (read its `RESOLUTION.md`
and `MEASUREMENTS.md` §§21-§33 for the evidence behind everything below).  Do not use or reference any external
engine source code; this is an independent implementation on the llama.cpp delivery tree.

## UPDATE 2026-12-28 — current state on r684 (read this first)

- **Delivery:** `v20-96585a55b-r684`, base `96585a55b`, tree
  `f4c5770791f208be505f9009efb1f0f67ad87397`, derived tip `dc4e2bfc4`.  `~/llama.cpp` is on `rdna-boosts` at
  `dc4e2bfc4` and `build-rocm` is rebuilt at that tree.  The delivery moved past the r670 handover below, most
  importantly with PR #682 (`register` @briansp2020, folded into blocks `0000`/`0001`/`0004`/`0007`/`0012`/`0016`: long-row top-k filter,
  derived-mask indexer + token slices, bitmap sparse lists, Q8_0 prefill WMMA indexer, 8-head sparse-tile
  threshold).  That removed the old context-proportional mask/score materialisation and the long-row radix cost,
  so the r655-era profile table below is historical only.
- **Measured this session (r684, full detail + commands + log paths in `MEASUREMENTS.md` §§1-§8):**
  - anchors verified: Q8_K_XL 8K pinned `77e8cc853f26`, Q4_K_XL 8K pinned `c9756d944848`, Q4_K_XL short
    `6ef84c3c8334`, Q8_K_XL 8K production default `c9756d944848`;
  - shipping-default profiles at 32K (6637.9 ms kernel, 4373.3 t/s) and 131K (28108.2 ms, 4339.3 t/s),
    decomposed into buckets (§2);
  - long-context prefill vs STEP 0 baseline: production default pp32768/131072/299008 = 4795.94 / 4353.41 /
    3824.59 tok/s vs 2936.17 / 1867.92 / 1069.56 (+63.3 % / +133.1 % / +257.6 %); comparison pin 1755.98 /
    1695.99 / 1620.79 vs 1438.69 / 1130.19 / 777.25 (+22.1 % / +50.1 % / +108.5 %) (§3);
  - r667 deep-context MTP follow-up (§4): fixed MTP-3 beats plain at 131K (74.0 vs 60.6 t/s, +22.1 %) and 261K
    (66.8 vs 58.9, +13.4 %); adaptive is +1.0 %/+2.7 % at depth but -4.5 % at the short prompt (71.8 vs 75.2);
    **fixed MTP-3 stays the server `runme` recommendation**; greedy text is `2300 chars sha=e5fc36247ad8`
    (131K) / `a7203bbb804a` (261K) across plain/fixed/adaptive, short still `6ef84c3c8334`;
  - residency at `-c 262144` / `-kv q8_0` (§5): KV 1088.01 + 272.00 MiB; compute buffer depth-flat 4420.63 MiB
    at `-ub 8192` (grown from the old 16.7 GiB), 5494.36 MiB at 12288, 7324.90 MiB at 16384; settled arena
    16689.8 / 15618.8 / 13833.8 MiB (36.5 / 34.2 / 30.3 % residency); runme (`--kv-window 65536 -ub 2048`,
    headroom 512) compute 1815.62 MiB, arena 20616.8 MiB (45.1 %); transport buffers 3->2 (1632 MiB) in every arm;
    host tier is the full 45696.0 MiB pinned mirror (56/56 sources); the old +580.8 MiB 299K compute-buffer
    growth is moot on r684;
  - STEP 6 decomposition and closures (`MEASUREMENTS.md` §6): dense hipBLASLt 25.0/23.6 %, routed MXFP4 23.2/22.0 %,
    GDN 12.8/11.8 %, FA 8.3/11.4 %, HC norm 8.2/7.8 %, routed act 5.9/5.7 %, indexer 4.0/8.3 %, all others <= 1.7 %.
    Items 6A/6C/6D/6E are closed with reasons; 6B (`ffn_act_f32` F32-store elision) is implemented WIP on local
    branch `wip/nemochonk-followup-r684` (commit `e0f521f1f`, backup
    `patches/0001-ffn-act-f32-elide-on-bf16-producer.patch`), exact on the anchors, `ffn_act_f32_kernel`
    86.6 -> 66.9 ms at 32K; not in delivery, promotion is the maintainer's decision;
  - FP4-L2..L6 remain unmeasured leads (L1 still refuted); no delivery patch/TODO changed.
- **Continuation:** `NEXT-SESSION-PROMPT.md` is the optimization pass for a fresh session (maintainer wants more
  gains before promoting anything); 6B WIP is saved at
  `patches/0001-ffn-act-f32-elide-on-bf16-producer.patch` (see `patches/README.md`).
- **Remaining to close the campaign:** maintainer decision on the 6B WIP promotion (and its owed gates:
  `gate-prefill-logits.sh`, `gate-host-pool.sh`, `gate-nemochonk-decode.sh`, cross-arch, `validate-set.sh`), any
  FP4-L2/L3 decode-profile experiment, and the close/archive move to `archive/work/nemochonk-followup/`.
- **Note on the anchors below:** old `n=64`/`-n 512` 131K/262K hashes from r667 (`271c568b23d5`,
  `efaa7f631349`, `f493353e8e60`, `09e9ab7224e3`, `8e2cac08f38f`) are historical (pre-r680/r684 decode changes); re-check
  with `scripts/gate-nemochonk-decode.sh` on the current tree before quoting any of them.

## UPDATE 2026-12-28 (W2 — later session) — WIP optimization candidates on r684

- **Nothing promoted; delivery untouched.**  `~/llama.cpp` was restored to `rdna-boosts` at `dc4e2bfc4`
  and `build-rocm` rebuilt at the end.  Work is on local branch `wip/nemochonk-followup-r684` at
  `86a152b43` (r684 + 6B + six new exact WIP commits), backed up as
  `patches/0001-...` through `patches/0007-...` (each sequential; see `patches/README.md` and
  `MEASUREMENTS.md` §9).
- **Measured gains (all exact, `FEATURE=0` kill switch + census each):**
  - `0002/0006/0007` top-k filter tuning: coalesced warp-block sample (+margin corr=4x), gather 8 blocks/row,
    float4 gather.  Top-k filter trio (sample/gather/select): 1270.6 -> 913.4 ms @131K (-28 %, -357 ms);
    117.9 -> 95.2 ms @32K (-19 %).  Sample alone 533.6 -> 161.2 ms @131K.
  - `0004` balanced concat tree for indexer parts (+ `0003` uint4 `concat_cont`): `concat_cont<u32,1>`
    62.4 -> 22.7 ms @32K (-64 %), 255.2 -> ~87 ms @131K (-66 %, ~-168 ms).
  - `0005` HC norm F32-store elision when BF16 `bf16_src1_cache` serves every consumer:
    `nmx_hc_read_norm_prefill_f32` 541.7 -> 498.1 ms @32K (-8 %), 2181.6 -> 1981.1 ms @131K (-9.2 %);
    256/400 launches elided (the rest have an extra RMS_NORM or F32 router MUL_MAT reader).
  - 6B (`0001`) re-measured: `ffn_act_f32_kernel` 86.6 -> 62.0 ms @32K, 345.9 -> 240.7 ms @131K.
  - Paired `llama-bench` A/B (production shape, heatmap pinned, no hipBLASLt pin; on = 0001-0007, off =
    all switches off): pp32768 +3.14 % / +2.77 % (two pairs); pp131072 +3.16 %.
- **Oracles verified on the WIP build:** 8K Q8 pinned `77e8cc853f26`, 8K Q4 `c9756d944848`, short Q4
  `6ef84c3c8334`; 32K Q8 pinned n=20 default == all-off `126 chars sha=a72574d9fb01`; 131K Q8 pinned n=20
  default == all-off `131 chars sha=8b1fde871b3a`; 131K Q4 mirror n=64 `329 chars sha=271c568b23d5`
  (gate 91 anchor); patches apply cleanly to r684; GPU journal clean (`check-gpu-faults.sh --since "2 hours ago"`).
- **Decode profile correction (`MEASUREMENTS.md` §9):** the §7 decode percentages included startup/prefill
  (`fillBuffer` and `moe_cache_gather` are not decode kernels); decode-only shares are dense Q8_0 ~67 %
  plain / 55 % MTP-3 and routed MXFP4 17.5 % / 31.3 %, both at ~550-600 GB/s HBM roofline.  No large
  decode-side lever remains without reducing bytes (duplicate-expert grouping ~3 % of routed max).
- **Next:** maintainer decision on promoting any/all of 0001-0007 (owed gates listed in §9: `validate-set.sh`,
  `gate-nemochonk-prefill.sh` gate 93, `gate-prefill-logits.sh`, `gate-nemochonk-decode.sh`, `gate-host-pool.sh`,
  cross-arch, numeric/env docs), or continue with structural prefill items (FA sparse 11 %, GDN scan 3.7 %,
  routed tail 1.6 %, router F32 1.6 %).  `NEXT-SESSION-PROMPT.md` still describes the pre-W2 state; read
  `MEASUREMENTS.md` §9 for the current numbers.

## Delivery state at campaign open (2026-12-27; historical, pre-r684)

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
5. **Closeout**: archive to `archive/work/nemochonk-followup/` with a resolution record, update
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
> `wip/nemochonk-followup/`; delivery `v20-96585a55b-r684`, base `96585a55b`, tree
> `f4c5770791f208be505f9009efb1f0f67ad87397`, tip `dc4e2bfc4`).  Read first `wip/nemochonk-followup/README.md`,
> `HANDOVER.md` (UPDATE 2026-12-28), `MEASUREMENTS.md` §§1-§8, then the historical `PLAN.md`, `FP4-LEADS.md`
> and `archive/work/nemochonk-prefill/MEASUREMENTS.md` §§21-§33.  Done on r684: anchors verified, 32K/131K
> shipping-default profiles decomposed, long-context prefill vs STEP 0 measured (+63 %/+133 %/+258 % production
> default; +22 %/+50 %/+109 % comparison pin), the r667 deep-context MTP follow-up settled (fixed MTP-3 beats
> plain at 131K/261K and stays the `runme` default; adaptive is a minor depth-only option), 262144 residency at
> ub 8192/12288/16384 + runme shape recorded (depth-flat compute buffer, 36.5/34.2/30.3/45.1 % arena), and the
> STEP 6 leftovers closed with reasons except 6B (`ffn_act_f32` F32-store elision), which is WIP on `~/llama.cpp`
> branch `wip/nemochonk-followup-r684` (commit `e0f521f1f`, backup
> `wip/nemochonk-followup/patches/0001-ffn-act-f32-elide-on-bf16-producer.patch`; exact on anchors, op-level
> 86.6 -> 66.9 ms at 32K).  Remaining: ask the maintainer about promoting the 6B WIP (owes `gate-prefill-logits.sh`,
> `gate-host-pool.sh`, `gate-nemochonk-decode.sh`, cross-arch, `validate-set.sh`), any FP4-L2/L3 decode-profile
> experiment, and the close/archive move to `archive/work/nemochonk-followup/`.  Never push upstream; keep one
> GPU job at a time with `HIP_VISIBLE_DEVICES=0`, `timeout`, no `-lv` on text arms and `-lv 4` only on census arms;
> report findings before any delivery-affecting change; no new delivery block or `TODO.md` item without the
> maintainer's approval.
