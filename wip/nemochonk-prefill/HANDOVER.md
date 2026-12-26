# HANDOVER — start a fresh session here

You are continuing the **NemoChonk prefill campaign** for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).
This is a self-contained WIP campaign. Read `README.md`, `PLAN.md`, the newest section of
`MEASUREMENTS.md` and `patches/README.md` before changing anything. Do not use or reference any external
engine source code; this is an independent implementation on the llama.cpp delivery tree.

## Current state (2026-12-26, after §16)

- **Delivery repo** (`~/llama-cpp-rdna-boosts`): branch `wip/nemochonk-prefill` rebased onto `origin/main`
  r646 (`fc7ccb01`; release `v20-9c6a37dab-r646`, base `9c6a37dab`, delivery tip `980a905a3`, tree
  `6cc48f23d5198bdef67a78c743e401f9415978cf`) and pushed with lease.  Nothing is in the delivery `patches/`,
  no delivery default changed, no `TODO.md` item opened/changed, no block proposed.  All campaign records
  are under `wip/nemochonk-prefill/`.
- **Fork checkout** (`~/llama.cpp`): branch `wip/nemochonk-prefill`, tip **`24db37467`** (tree
  `db4574c98ab8b6db8a651c228ff0b2e2945f186a`), delivery tree base **`980a905a3`** (applied from base commit
  `9c6a37dab`). `build-rocm` is built at that tip (build targets: `ggml llama-cli llama-bench
  llama-perplexity test-recurrent-state-depth -j 14`). Never push `~/llama.cpp` to upstream; the only
  permitted fork remote is the personal fork (`git@github.com:stew675/llama.cpp.git`) and only for a release
  refresh.
- **WIP code backups** (`wip/nemochonk-prefill/patches/`): commits `0001`–`0011` (`git format-patch`) plus
  net diffs, latest `nemochonk-prefill-step1-6-net.patch` (`980a905a3..24db37467`); the r637 net diff is
  preserved as `nemochonk-prefill-step1-6-r637-net.patch`.  `0007` is the STEP 5 rectangular scan
  (refuted/neutral, bit 1), `0008` is the STEP 5 q|k|v direct-store fusion (win, bit 2), `0009` is the
  STEP 6 bit 0 fused routed activation + cross-split Q8_1 cache (win, bit 0), `0010` is STEP 6 bit 1 indexer
  masked-key skip (win, bit 1), `0011` is STEP 6 bit 2 GDN front 128-thread fold (win, bit 2).
  `patches/README.md` has the full map.  `0001`–`0011` applied sequentially reproduce the tip tree
  `db4574c98ab8b6db8a651c228ff0b2e2945f186a`.
- **Recommended WIP configuration (shipping default):**
  ```
  LLAMA_NEMOCHONK_SPARSE_TOPK=3
  LLAMA_NEMOCHONK_INDEXER_TOPK=1
  LLAMA_NEMOCHONK_STEP3=3
  LLAMA_NEMOCHONK_MXFP4_EXPERT=3
  LLAMA_NEMOCHONK_STEP5=5        # bit 0 front fold + bit 2 qkv direct-store; bit 1 is neutral/omitted
  LLAMA_NEMOCHONK_STEP6=7        # bit 0 routed act + Q8_1 xsplit | bit 1 indexer mask skip | bit 2 front 128t
  ```
  All switches remain default-off in the delivery.
- **Shipping-default headline (hipBLASLt enabled, `-b 8192 -ub 8192`, clean interleaved 32K pairs):**
  - 32K clean 4-pair (orders alternated): STEP6=1 median **3908.4** (3909.20/3907.66/3914.06/3907.44) ->
    STEP6=7 median **3978.8** (3990.95/3981.61/3871.79/3975.92), **+1.80 %** (`step6b12-bench2-*`).
  - Component pairs earlier in the session: STEP6=1 -> 3 +0.90 % median (3913.9 -> 3949.1); STEP6=3 -> 7
    +0.46 % median (3965.8 -> 3984.1).
  - 8K 2 pairs: STEP6=1 4110/4232 -> STEP6=7 4315/4317 (+3.5 % median, clock-ramp suspicion; r646 baseline
    4224.5). 64K 3 pairs median 3488.5 -> 3560.7 (+2.1 %, noisy; reversed pair ties 3488 vs 3483). 131K 2
    pairs median 2910.6 -> 2926.7 (+0.55 %, within noise).  Treat only 32K as clean; 64K/131K positive-or-
    neutral within noise.
  - 32K kernel profile **7.823 s** (`profiles/32k-prod-step6b12-r646/`): indexer filter 726.9 -> 638.6 ms
    (-12.1 %), GDN front 396.1 -> 316.9 ms (-20.0 %, 128-thread `gdn_front_b128` confirmed in the trace).
    Earlier profile `profiles/32k-prod-step6-xsplit/` 8.072 s is the STEP 6 bit 0 cut.
  - Note the box's run-to-run drift/noise is ~1–3 %; judge deltas only within one session's interleaved pairs.
- **Pinned comparison / oracle arm** (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): 32K **1588.18**,
  64K **1514.03**, 131K **1398.42** tok/s (r637 baseline; the pin forces the exact-order dense BF16 path;
  use it for deterministic text/logits/KLD/MTP/rollback, not as the headline throughput).
- **Latest oracles (STEP6=7, all green):** pinned 8K text `117 chars sha=77e8cc853f26`; production-default 8K
  text `110 chars sha=c9756d944848`; final-token logits 8K/32K `mean_KLD=0.000000 same_top1=True
  maxabs=0.000000` vs the r646 base dumps; 32K prefill-logit KLD gate **0.000570 / 98.968 % PASS** against the
  re-recorded r646 base `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld` (build `980a905a3`, base
  PPL 6.2072, sha256 `41d8b4ac...`, byte-identical to the r637 base); MTP 8K plain == draft-mtp
  (`sha=77e8cc853f26`); `test-recurrent-state-depth` PASS (`total failures = 0`); census 8K STEP6=7
  `mask_skipped=35273984 (51.0 %)`, `gdn_front_b128 nt=2 ... nthreads=128` (32K profile confirms nt=8192),
  `producers=28 consumers=28 pending=0 skipped=28 buf=359.8 MiB`; 299K startup reserve **8995.39 MiB**
  unchanged, final arena **18222.9 MiB** > floor 8225.3 MiB, prompt eval 1104.5 tok/s.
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
- **STEP 6** remaining shipping-default graph overhead: **bits 0/1/2 landed** — bit 0 fused routed
  activation + cross-split Q8_1 cache (`STEP6` bit 0; §14), bit 1 indexer masked-key skip (`STEP6` bit 1;
  §16, 32K filter -12.1 %), bit 2 GDN front 128-thread fold (`STEP6` bit 2; §16, 32K front -20.0 %).
  Combined recommended `STEP6=7`, clean 32K +1.80 % over STEP6=1.  Remaining STEP 6 items open: staging
  overlap / split-A coverage, routed MXFP4/dense, GDP scan/conv/kkt, attention, norm/convert, `hc_write_f32`
  — §16.  Refuted / do not redo: writing the Q8_1 cache in place into the SQR tensor (the up output aliases
  it); the STEP 4 up-epilogue `MXFP4_EXPERT=8` fusion in split A is mostly absorbed by staging exposure
  (neutral on llama-bench, ~+2–3 % on real text); `GGML_SCHED_PIPELINE_BUFS=3` (arena shrinks, noisy
  +1–2 %); front-fold zero-pad write elision alone is unsafe while the sequential GDN tail/decode still
  reads the padded width.
- **STEP 7** residency / long-context tuning / closeout: open.

## Biggest fish now (32K shipping default, 7.823 s kernel, post-STEP6-bits-1/2 profile)

Profile: `~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-prod-step6b12-r646/` (real `prompt-32768.txt`);
the earlier post-bit-0 profile is `profiles/32k-prod-step6-xsplit/` (8.072 s).

| bucket | ms | % |
|---|---:|---:|
| routed MXFP4/MoE (`mmb_routed_exact` variants 1475, up-input quant 3.6, `moe_weighted_reduction`, `mul_mat_vec_q_moe` tails) | ~1800 | ~23.0 |
| dense hipBLASLt (`Cijk_…`, incl. ~870 ms GDP 6 projections) | ~1650 | ~21.1 |
| GDP front fold + conv + scan + kkt (`nc_gdn_front` 316.9, scan 309.7, conv 253.1, kkt 171.6) | 1051.3 | 13.4 |
| indexer (`li_topk_filter` 638.6 + sample/map/radix) | ~780 | ~10.0 |
| attention FA | 530.6 | 6.8 |
| shared/dense activation `ffn_act_f32_kernel` (routed gone) | 70.6 | 0.9 |
| norm/convert/RMS misc | ~480 | 6.1 |
| `hc_write_f32<3>` | 393.2 | 5.0 |
| other / staging | ~900 | ~11.5 |

Reaching 5000 tok/s at 32K means cutting ~2.0 s more from this kernel. **Re-assess the biggest fish every
session and judge perf on the shipping default first**, keeping the pinned arm for determinism oracles.
Near-term candidates: routed MXFP4 dense geometry/tails, dense hipBLASLt, GDP conv/scan/kkt (scan occupancy),
indexer filter/radix, attention FA, staging/split-A+B overlap (the 816 MiB down-table H2D stage is 16.4 ms vs
the 10 ms up split; the exposed staging is ~0.7–1.2 s at 32K), `hc_write_f32`, norm/convert.  Do not redo the
refuted items (stacked GDP GEMM, rectangular scan alone, in-place Q8_1 into the SQR buffer, up-epilogue fusion
in split A, pipeline depth 3) or front-fold zero-pad write elision alone (the sequential GDN tail/decode
still reads the padded width).

## Reading order

1. `wip/nemochonk-prefill/README.md` — scope, model/box, rules, priority summary.
2. `wip/nemochonk-prefill/PLAN.md` — STEP 0–7 plan with oracles/exit criteria.
3. `wip/nemochonk-prefill/MEASUREMENTS.md` — §16 is the newest state (STEP 6 bits 1/2); §15 is the r646
   rebase and re-validation; §14 is STEP 6 bit 0; §13 is STEP 5c and the shipping-default re-assessment.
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
> `wip/nemochonk-prefill/HANDOVER.md`, the newest sections of `MEASUREMENTS.md` (§15–§16), and
> `wip/nemochonk-prefill/patches/README.md`.
>
> Current state: delivery repo `wip/nemochonk-prefill` is rebased on r646 (`origin/main` fc7ccb01,
> release `v20-9c6a37dab-r646`, base `9c6a37dab`, delivery tip `980a905a3`, tree
> `6cc48f23d5198bdef67a78c743e401f9415978cf`) and pushed; nothing in delivery `patches/`, no delivery
> default or TODO change. `~/llama.cpp` is on `wip/nemochonk-prefill` at commit `24db37467` (tree
> `db4574c98ab8b6db8a651c228ff0b2e2945f186a`, `build-rocm` built); never push `~/llama.cpp` upstream. WIP
> backups are `patches/0001`–`0011` plus `nemochonk-prefill-step1-6-net.patch` (`980a905a3..24db37467`);
> the r637 net diff is `nemochonk-prefill-step1-6-r637-net.patch`. Recommended WIP config:
> `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3
> LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5 LLAMA_NEMOCHONK_STEP6=7` (all switches default off
> in delivery; STEP6 bit0 routed act + Q8_1 xsplit, bit1 indexer mask skip, bit2 GDN front 128-thread fold).
> Clean interleaved 32K shipping-default median is 3978.8 tok/s at STEP6=7 vs 3908.4 at STEP6=1 (+1.80 %);
> 64K/131K are positive-or-neutral within noise. The r646 KLD base was re-recorded from clean `980a905a3`
> and is byte-identical to the r637 base.
>
> Re-assess the biggest fish on the **shipping default (hipBLASLt enabled)** using the post-STEP6-bits-1/2
> 32K profile in `profiles/32k-prod-step6b12-r646/` and `MEASUREMENTS.md` §16, then attack the top item(s)
> measurement-first (candidates: routed MXFP4/dense, GDP conv/scan/kkt, indexer, attention, staging overlap,
> `hc_write_f32`, norm/convert).  Do not redo: in-place Q8_1 into the SQR buffer (the up output aliases it),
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
> 299K reserve 8995.39 MiB and arena > 8225.3 MiB floor; non-vacuity censuses; 32K/64K/131K shipping-default
> perf (and pinned where useful), decode unaffected.
>
> Hygiene: one R9700, `HIP_VISIBLE_DEVICES=0`, one GPU job at a time, `timeout` every run, no `-lv` on
> text/hash arms, `-lv 4` on census arms, never set the indexer census or MXFP4 debug env on timing arms;
> model `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`,
> MTP head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`; large artifacts under
> `~/.cache/rdna-boosts/nemochonk-prefill/`; build targets `ggml llama-cli llama-bench llama-perplexity`
> (`test-backend-ops` has the known GGML_OP_COUNT static-assert caveat).
>
> Record commands/results in a new dated section of `MEASUREMENTS.md` (§17+), back up new WIP commits into
> `wip/nemochonk-prefill/patches/` (0012+ and a new net diff), update `patches/README.md`, then commit and
> push the delivery repo `wip/nemochonk-prefill` branch. Report findings/open questions before any
> delivery-affecting change; do not add/modify delivery `patches/` or `TODO.md` without maintainer approval.
