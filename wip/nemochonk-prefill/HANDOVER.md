# HANDOVER — start a fresh session here

You are continuing the **NemoChonk prefill campaign** for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).
This is a self-contained WIP campaign. Read `README.md`, `PLAN.md`, the newest section of
`MEASUREMENTS.md` and `patches/README.md` before changing anything. Do not use or reference any external
engine source code; this is an independent implementation on the llama.cpp delivery tree.

## Current state (2026-12-26, after §18)

- **Delivery repo** (`~/llama-cpp-rdna-boosts`): branch `wip/nemochonk-prefill` rebased onto `origin/main`
  r646 (`fc7ccb01`; release `v20-9c6a37dab-r646`, base `9c6a37dab`, delivery tip `980a905a3`, tree
  `6cc48f23d5198bdef67a78c743e401f9415978cf`) and pushed with lease.  Nothing is in the delivery `patches/`,
  no delivery default changed, no `TODO.md` item opened/changed, no block proposed.  All campaign records
  are under `wip/nemochonk-prefill/`.
- **Fork checkout** (`~/llama.cpp`): branch `wip/nemochonk-prefill`, tip **`8a80aefdb`** (tree
  `1f6e658b56f9e9b776c592fb9bc8e841acd0197a`), delivery tree base **`980a905a3`** (applied from base commit
  `9c6a37dab`). `build-rocm` is built at that tip (build targets: `ggml llama-cli llama-bench
  llama-perplexity test-recurrent-state-depth -j 14`). Never push `~/llama.cpp` to upstream; the only
  permitted fork remote is the personal fork (`git@github.com:stew675/llama.cpp.git`) and only for a release
  refresh.
- **WIP code backups** (`wip/nemochonk-prefill/patches/`): commits `0001`–`0013` (`git format-patch`) plus
  net diffs, latest `nemochonk-prefill-step1-6-net.patch` (`980a905a3..8a80aefdb`); the r637 net diff is
  preserved as `nemochonk-prefill-step1-6-r637-net.patch`.  `0007` is the STEP 5 rectangular scan
  (refuted/neutral, bit 1), `0008` is the STEP 5 q|k|v direct-store fusion (win, bit 2), `0009` is the
  STEP 6 bit 0 fused routed activation + cross-split Q8_1 cache (win, bit 0), `0010` is STEP 6 bit 1 indexer
  masked-key skip (win, bit 1), `0011` is STEP 6 bit 2 GDN front 128-thread fold (win, bit 2), `0012` is
  STEP 6 bit 3 prefill hc read/write + RMS_NORM + BF16 src1 copy fusion (win, bit 3), `0013` is the derived
  causal kq mask for the sparse direct path (win, `LLAMA_NEMOCHONK_DERIVED_MASK=1`).  `patches/README.md`
  has the full map.  `0001`–`0011` applied sequentially reproduce `db4574c98ab8b6db8a651c228ff0b2e2945f186a`;
  `0012` is `d096ecce0` and `0013` is the current tip `8a80aefdb` (tree
  `1f6e658b56f9e9b776c592fb9bc8e841acd0197a`).
- **Recommended WIP configuration (shipping default):**
  ```
  LLAMA_NEMOCHONK_SPARSE_TOPK=3
  LLAMA_NEMOCHONK_INDEXER_TOPK=1
  LLAMA_NEMOCHONK_STEP3=3
  LLAMA_NEMOCHONK_MXFP4_EXPERT=3
  LLAMA_NEMOCHONK_STEP5=5        # bit 0 front fold + bit 2 qkv direct-store; bit 1 is neutral/omitted
  LLAMA_NEMOCHONK_STEP6=15       # bit 0 routed act + Q8_1 xsplit | bit 1 indexer mask skip | bit 2 front 128t | bit 3 hc/norm/BF16 fusion
  LLAMA_NEMOCHONK_DERIVED_MASK=1 # derived causal kq mask for the sparse direct path + 2 % host compute margin (§18)
  ```
  All switches remain default-off in the delivery.
- **Shipping-default headline (hipBLASLt enabled, `-b 8192 -ub 8192`, clean interleaved pairs):**
  - **§18 derived mask (current):** 32K 2 pairs (4 runs, r=2) `DERIVED_MASK=0` 4105.69/4097.66 ->
    `DERIVED_MASK=1` 4206.20/4203.84 (median **4205.0** vs 4101.7, **+2.52 %**); 64K 2 pairs 3625.03/3618.61
    -> 3738.58/3735.35 (median **3737.0** vs 3621.8, **+3.18 %**); 131K 2 pairs 3006.41/2920.21 ->
    3099.98/3107.32 (median **3103.7** vs 2963.3, **+4.74 %**).
  - Earlier §17 STEP6=7 -> STEP6=15: 32K clean 4-pair median **3981.5 -> 4092.6 (+2.79 %)**; 64K/131K
    positive.  The box's run-to-run drift/noise is ~1–3 %.
  - 32K kernel profile **7.585 s** (`profiles/32k-prod-step6b3-r646/`, SQLite `trace_results.db`), down
    from 7.823 s (-238.1 ms, -3.04 %) for bit 3; the §18 profile
    (`profiles/32k-prod-step6b4-derived-margin-r646/`) is **7.5666 s** total kernel with profiled idle
    1446 -> 801 ms and prompt eval 3966 vs 3630.9 tok/s (the profiler inflates CPU-side gaps; the
    shipping-default bench delta is the +2.5–4.7 % above).
- **Pinned comparison / oracle arm** (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): 32K **1588.18**,
  64K **1514.03**, 131K **1398.42** tok/s (r637 baseline; the pin forces the exact-order dense BF16 path;
  use it for deterministic text/logits/KLD/MTP/rollback, not as the headline throughput).  The pinned dense
  path does not convert F32 src1 to BF16, so the bit-3 BF16-copy producer does nothing there.
- **Latest oracles (STEP6=15 + DERIVED_MASK=1, all green):** pinned 8K text `117 chars
  sha=77e8cc853f26`; production-default 8K text `110 chars sha=c9756d944848`; final-token logits 8K/32K
  `mean_KLD=0.000000 same_top1=True maxabs=0.000000` vs the STEP 6 bit 3 dumps; 32K prefill-logit KLD gate
  **0.000570 / 98.968 % PASS** against the re-recorded r646 base
  `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld` (build `980a905a3`, base PPL 6.2072,
  sha256 `41d8b4ac...`, byte-identical to the r637 base); MTP 8K plain == draft-mtp
  (`sha=77e8cc853f26`); `test-recurrent-state-depth` PASS (`total failures = 0`); BF16-copy verify
  `mismatches 0` (`step6b3-bf16verify-prod-8k.log`); census 8K
  `mask_skipped=35273984 (51.0 %)`, `sparse FA census ... mask=0.0 MiB derived=1`,
  `gdn_front_b128 nt=2 ... nthreads=128`, `producers=28 consumers=28 pending=0 skipped=28 buf=359.8 MiB`,
  `NEMOCHONK_STEP6_PREFILL_NORM dev=0 write_read_norm=72 read_norm=29 bf16_writes=101`; decode unchanged
  (`38.57` vs `38.74` t/s).  299K pinned with the derived mask: `sched_reserve` ROCm0 compute buffer
  **3839.92 MiB** + ROCm_Host **491.09 MiB** (down from 8995.39 / 5168.25: the dense mask and its GPU
  copy are gone), final `arena_resident` **17661.9 MiB** > floor 8225.3 MiB, prompt eval **1214.15 tok/s**
  (vs 1116.79 baseline, **+8.7 %**; `results/step18-derived-299k-lv4-pin.log`).
- **Model / box:** `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/`
  `NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf` (+ `-00002`, MTP head
  `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`); one R9700 gfx1201, `build-rocm`, ROCm 10.2.

## Step status

- **STEP 0** baseline/instruments/profiles: done (`MEASUREMENTS.md` §§1–5).
- **STEP 1** sparse top-k attention: done (mode 3 = 1B-direct; §§6–7).
- **STEP 2** filtered/streamed indexer + exact top-k: done (`INDEXER_TOPK=1`; §8).
- **STEP 3** staging / prompt-pass fixes: done (`STEP3=3`; §9).
- **STEP 4 / 4b** RDNA4 MXFP4 grouped expert + tail-aware tiling: done (`MXFP4_EXPERT=3`; §§10–11).
- **STEP 5** GDP/recurrent: front fold bit 0 and qkv direct-store bit 2 landed; rectangular scan bit 1
  refuted; stacked six-projection GEMM refuted by per-shape measurement; §12 and §13.
- **STEP 6** remaining shipping-default graph overhead: **bits 0/1/2/3 landed** — bit 0 fused routed
  activation + cross-split Q8_1 cache (`STEP6` bit 0; §14), bit 1 indexer masked-key skip (`STEP6` bit 1;
  §16, 32K filter -12.1 %), bit 2 GDN front 128-thread fold (`STEP6` bit 2; §16, 32K front -20.0 %), bit 3
  prefill hc read/write + RMS_NORM + BF16 src1 copy fusion (`STEP6` bit 3; §17, 32K kernel -3.04 %), plus
  **§18** derived causal kq mask (`LLAMA_NEMOCHONK_DERIVED_MASK=1`: removes the packed `[n_kv,
  n_tokens]` kq mask from the graph/host/GPU buffers and CPU fill, exact; +2.52 % 32K / +3.18 % 64K /
  +4.74 % 131K shipping default, +8.7 % pinned 299K, ~5.1 GiB GPU + ~4.7 GiB host compute buffer gone).
  Recommended config adds `DERIVED_MASK=1`.  Remaining STEP 6 items open: indexer filter K-loop range
  limit / wider shared-K tile, staging overlap / split-A coverage, routed MXFP4/dense, GDP
  scan/conv/kkt, attention, remaining norm/convert — §17–§18.  Refuted / do not redo: writing the Q8_1
  cache in place into the SQR tensor (the up output aliases it); the STEP 4 up-epilogue `MXFP4_EXPERT=8`
  fusion in split A is mostly absorbed by staging exposure (neutral on llama-bench, ~+2–3 % on real text);
  `GGML_SCHED_PIPELINE_BUFS=3` (arena shrinks, noisy +1–2 %); front-fold zero-pad write elision alone is
  unsafe while the sequential GDN tail/decode still reads the padded width.
- **STEP 7** residency / long-context tuning / closeout: open.

## Biggest fish now (32K shipping default, 7.585 s kernel, post-STEP6-bits-1/2/3 profile)

Profile: `~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-prod-step6b4-derived-margin-r646/` (real
`prompt-32768.txt`, SQLite `trace_results.db`, 7.5666 s); earlier: `profiles/32k-prod-step6b3-r646/`
(7.5846 s), `profiles/32k-prod-step6b12-r646/` (7.8227 s) and `profiles/32k-prod-step6-xsplit/` (8.072 s).

| bucket | ms | % |
|---|---:|---:|
| routed MXFP4/MoE (`mmb_routed_exact` variants ~1476, `ffn_act_q8_1` 366, `moe_weighted_reduction`, `mul_mat_vec_q_moe` tails) | ~2050 | ~27 |
| dense hipBLASLt (`Cijk_…`, incl. ~870 ms GDP 6 projections) | ~1667 | ~22 |
| GDP front fold + conv + scan + kkt (`nc_gdn_front` 317, scan 309, conv 253, kkt 181) | 1060 | 14.0 |
| indexer (`li_topk_filter` 637 + sample/map/radix) | ~780 | 10.3 |
| attention FA (+ sparse indices) | ~565 | 7.4 |
| fused hc read/write + norm + BF16 copy (`nmx_hc_read_norm_prefill_f32`) | 520 | 6.9 |
| `rms_norm_f32<256>` / remaining convert / shared act | ~260 | 3.4 |
| other / staging | ~690 | ~9 |

Reaching 5000 tok/s at 32K means cutting ~1.8 s more from this kernel. **Re-assess the biggest fish every
session and judge perf on the shipping default first**, keeping the pinned arm for determinism oracles.
Near-term candidates: routed MXFP4 dense geometry/tails, dense hipBLASLt, GDP conv/scan/kkt (scan occupancy),
indexer filter/radix (now that `DERIVED_MASK=1` supplies `tok_hi`/`cell_pos`, the filter's K loop can be
bounded to each block's visible key range — ~20 % of the 637 ms filter at 32K — or the shared-K query tile
widened), attention FA, staging/split-A+B overlap (the 816 MiB down-table H2D stage is 16.4 ms vs the 10 ms
up split; the exposed staging is ~0.7–1.2 s at 32K), the remaining width-4096/12288/1536/768 conversions
and `rms_norm_f32<256>`.  Do not redo the refuted items (stacked GDP GEMM, rectangular scan alone,
in-place Q8_1 into the SQR buffer, up-epilogue fusion in split A, pipeline depth 3) or front-fold zero-pad
write elision alone (the sequential GDN tail/decode still reads the padded width).

## Reading order

1. `wip/nemochonk-prefill/README.md` — scope, model/box, rules, priority summary.
2. `wip/nemochonk-prefill/PLAN.md` — STEP 0–7 plan with oracles/exit criteria.
3. `wip/nemochonk-prefill/MEASUREMENTS.md` — §18 is the newest state (derived causal kq mask,
   `LLAMA_NEMOCHONK_DERIVED_MASK=1`); §17 is STEP 6 bit 3 and the post-bits-1/2/3 profile; §16 is STEP 6
   bits 1/2; §15 is the r646 rebase and re-validation; §14 is STEP 6 bit 0; §13 is STEP 5c and the
   shipping-default re-assessment.
4. `wip/nemochonk-prefill/patches/README.md` — WIP commit/patch map.
5. `AGENTS.md` — delivery policy (WIP rules, default-on policy, report findings before delivery changes,
   no new TODO/block without maintainer approval; `llama-cli --single-turn`, `timeout`,
   `HIP_VISIBLE_DEVICES=0`).

## Rules / hygiene reminder

- One GPU job at a time; `HIP_VISIBLE_DEVICES=0`; `timeout` every run; never run benchmarks in parallel.
- `llama-cli` text/hash arms use **no `-lv`**; census/mechanism arms use `-lv 4`; never set
  `LLAMA_NEMOCHONK_INDEXER_TOPK_CENSUS=1` or `LLAMA_NEMOCHONK_MXFP4_EXPERT_DEBUG=1` on timing arms (they
  sync per call).
- Fresh-process text/logits/KLD/MTP comparisons: pinned `MOE_EXPERT_HEATMAP=load
  ROCBLAS_USE_HIPBLASLT=0`; production-default perf arms have no `ROCBLAS_USE_HIPBLASLT` pin.
- Text anchor: pinned 8K same-seed sha `77e8cc853f26`; production-default 8K same-seed sha
  `c9756d944848`. Large artifacts under `~/.cache/rdna-boosts/nemochonk-prefill/`, never `/tmp`.
- `tests/test-backend-ops/common.h` still has `GGML_OP_COUNT == 110` while the STEP 2 op makes it 111;
  build target binaries directly (`cmake --build build-rocm --target ggml llama-cli llama-bench
  llama-perplexity -j 14`) unless you fix that WIP assert.
- Do not import/copy external engine source; do not add/modify a delivery block or `TODO.md` item without
  maintainer approval; record commands/results in a new dated section of `MEASUREMENTS.md`, back up new WIP
  commits into `wip/nemochonk-prefill/patches/`, update `patches/README.md`, and commit/push the delivery
  repo `wip/nemochonk-prefill` branch.

## Continuation prompt for a fresh session

> Continue the NemoChonk prefill campaign in `~/llama-cpp-rdna-boosts` on branch `wip/nemochonk-prefill`.
> Read first in this order: `wip/nemochonk-prefill/README.md`, `wip/nemochonk-prefill/PLAN.md`,
> `wip/nemochonk-prefill/HANDOVER.md`, the newest sections of `MEASUREMENTS.md` (§17–§18), and
> `wip/nemochonk-prefill/patches/README.md`.
>
> Current state: delivery repo `wip/nemochonk-prefill` is rebased on r646 (`origin/main` fc7ccb01,
> release `v20-9c6a37dab-r646`, base `9c6a37dab`, delivery tip `980a905a3`, tree
> `6cc48f23d5198bdef67a78c743e401f9415978cf`) and pushed; nothing in delivery `patches/`, no delivery
> default or TODO change. `~/llama.cpp` is on `wip/nemochonk-prefill` at commit `8a80aefdb` (tree
> `1f6e658b56f9e9b776c592fb9bc8e841acd0197a`, `build-rocm` built); never push `~/llama.cpp` upstream. WIP
> backups are `patches/0001`–`0013` plus `nemochonk-prefill-step1-6-net.patch` (`980a905a3..8a80aefdb`);
> the r637 net diff is `nemochonk-prefill-step1-6-r637-net.patch`. Recommended WIP config:
> `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3
> LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5 LLAMA_NEMOCHONK_STEP6=15
> LLAMA_NEMOCHONK_DERIVED_MASK=1` (all switches default off in delivery; STEP6 bit0 routed act + Q8_1 xsplit,
> bit1 indexer mask skip, bit2 GDN front 128-thread fold, bit3 prefill hc read/write + RMS_NORM + BF16 src1
> copy; DERIVED_MASK derived causal kq mask for the sparse direct path + 2 % host compute margin). Shipping
> default medians with the derived mask: 32K 4205.0 vs 4101.7 (+2.52 %), 64K 3737.0 vs 3621.8 (+3.18 %),
> 131K 3103.7 vs 2963.3 (+4.74 %); pinned 299K 1214.2 vs 1116.8 tok/s (+8.7 %). The r646 KLD base was
> re-recorded from clean `980a905a3` and is byte-identical to the r637 base.
>
> Re-assess the biggest fish on the **shipping default (hipBLASLt enabled)** using the profile in
> `profiles/32k-prod-step6b4-derived-margin-r646/` and `MEASUREMENTS.md` §18, then attack the top item(s)
> measurement-first (candidates: indexer filter K-loop range limit from the derived positions, routed
> MXFP4/dense, GDP conv/scan/kkt, attention, staging overlap, remaining norm/convert).  Do not redo: in-place Q8_1 into the SQR buffer (the up output aliases it),
> the up-epilogue fusion in split A (absorbed by staging exposure), pipeline depth 3, rectangular scan
> alone, or front-fold zero-pad write elision alone (sequential tail reads padded width).  Keep the pinned
> arm (`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`) for determinism oracles only.
>
> Oracles to honor: pinned 8K same-seed text `sha=77e8cc853f26`; production-default 8K text
> `sha=c9756d944848` (off/on A/B); final-token logits via `tools/logits-dump` + `tools/compare-logits.py`
> vs dumps in `results/`; 32K prefill-logit KLD gate against the r646 base
> `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld` (mean KLD <= 0.005, same-top-p >= 98 %;
> current 0.000570 / 98.968 %); MTP 8K plain `--spec-type none` vs `draft-mtp` (`--spec-draft-n-max 3
> --spec-draft-p-min 0.05`) must match; `test-recurrent-state-depth` with the model and
> `-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 4096` must PASS;
> 299K pinned `sched_reserve` ROCm0 compute buffer 3839.92 MiB + ROCm_Host 491.09 MiB (from 8995.39 /
> 5168.25 with the dense mask gone) and final arena 17661.9 MiB > 8225.3 MiB floor; non-vacuity censuses
> (`sparse FA census ... mask=0.0 MiB derived=1`); 32K/64K/131K shipping-default perf (and pinned where
> useful), decode unaffected.
>
> Hygiene: one R9700, `HIP_VISIBLE_DEVICES=0`, one GPU job at a time, `timeout` every run, no `-lv` on
> text/hash arms, `-lv 4` on census arms, never set the indexer census or MXFP4 debug env on timing arms;
> model `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`,
> MTP head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`; large artifacts under
> `~/.cache/rdna-boosts/nemochonk-prefill/`; build targets `ggml llama-cli llama-bench llama-perplexity`
> (`test-backend-ops` has the known GGML_OP_COUNT static-assert caveat).
>
> Record commands/results in a new dated section of `MEASUREMENTS.md` (§19+), back up new WIP commits into
> `wip/nemochonk-prefill/patches/` (0014+ and a new net diff), update `patches/README.md`, then commit and
> push the delivery repo `wip/nemochonk-prefill` branch. Report findings/open questions before any
> delivery-affecting change; do not add/modify delivery `patches/` or `TODO.md` without maintainer approval.
