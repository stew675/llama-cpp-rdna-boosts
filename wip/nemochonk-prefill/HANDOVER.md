# HANDOVER — start a fresh session here

You are continuing the **NemoChonk prefill campaign** for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).
This is a self-contained WIP campaign. Read `README.md`, `PLAN.md`, the newest section of
`MEASUREMENTS.md` and `patches/README.md` before changing anything. Do not use or reference any external
engine source code; this is an independent implementation on the llama.cpp delivery tree.

## Current state (2026-12-26, after §23 — promotion landed in r656)

- **Delivery repo** (`~/llama-cpp-rdna-boosts`): branch `wip/nemochonk-prefill` carries the promotion commit
  on top of r655.  The promoted subset is in the delivery as release **`v20-9c6a37dab-r656`** (base
  `9c6a37dab`, derived tip `73de104ef`, tree `a597a4b88d26eccda3db9ce0f240b45127350ee9`, 20 official + 1
  temporary = 21 default blocks, no new block, no new CLI option, no `TODO.md` change).  All promoted
  mechanisms are **default ON** with named `FEATURE=0` kill switches (`DIAGNOSTIC.md`/`ENVIRONMENT.md` §70;
  numeric register `scripts/numeric-defaults.tsv` rows `r656-nemochonk-*`): the old WIP bitmask configuration
  above is RETIRED/unread in the delivery (the promoted chain is the same code with named switches, all
  default on).  Campaign records stay under `wip/nemochonk-prefill/`; the campaign stays OPEN for the remaining
  STEP 6 leftovers + STEP 7.
- **Fork checkout** (`~/llama.cpp`): `promote/nemochonk-r655` **`342a1c9a4`** and `promote-temp-chain`
  **`97dfba761`**, both tree `a597a4b88d26eccda3db9ce0f240b45127350ee9` (the promoted tree); `build-rocm` is
  built at that tree (targets include `llama-cli`, `llama-bench`, `llama-perplexity`,
  `test-recurrent-state-depth`, `test-backend-ops`, `llama-gen-docs`).  Never push `~/llama.cpp` to upstream.
  Campaign WIP backup remains branch `backup/nemochonk-r655-wip` **`5402d8124`** (r655 base) and
  `backup/nemochonk-prefill-r646` `fb2137072`.
- **WIP code backups** (`wip/nemochonk-prefill/patches/`): `0001`-`0019` and
  `nemochonk-prefill-step1-6-net.patch` (`b03bdd0ac..5402d8124`) are **historical WIP backups** now that the
  promoted subset lives in the delivery (`0001`-`0019` are on the r655 base, not the r656 delivery tree; do not
  apply them to the delivery).  `0014` = STEP 6 bits 4+5, `0015` = bit 6, `0016` = bit 7, `0017` = bits 8+10,
  `0018` = bits 9+11, `0019` = bit 12.  `patches/README.md` has the full map and the promotion note.
- **Promoted defaults (delivery r656; all ON unless `=0`):**
  ```
  LLAMA_NEMOCHONK_SPARSE_ATTN, LLAMA_NEMOCHONK_FILTERED_INDEXER, LLAMA_NEMOCHONK_STEP3,
  GGML_CUDA_MMB_ROUTED_RDNA4, GGML_CUDA_FUSE_GDN_FRONT_PREFILL, GGML_CUDA_GDN_QKV_DIRECT,
  GGML_CUDA_MMB_ACT_Q8_XSPLIT, LLAMA_NEMOCHONK_INDEXER_MASK_SKIP, GGML_CUDA_GDN_FRONT_128T,
  GGML_CUDA_FUSE_HC_PREFILL_NORM, LLAMA_NEMOCHONK_DERIVED_MASK, LLAMA_NEMOCHONK_INDEXER_FILTER_OPT,
  GGML_SCHED_SPLIT_AFTER_DOWN, GGML_CUDA_RMS_NORM_NARROW, GGML_CUDA_GDN_SCAN_BV32,
  GGML_CUDA_GDN_TAIL_PREFILL, GGML_CUDA_GDN_KKT_STAGE_K, GGML_CUDA_FFN_ACT_BF16_PRODUCER,
  GGML_CUDA_GDN_CONV_FRONT_FUSE
  ```
  Refuted STEP 4 bits 2/3 and STEP 5 bit 1 are NOT promoted (recorded in the WIP backups / §10-§12/§14-§22);
  unreachable STEP 4 compact/fixed-tiling dead code remains compiled and documented as unreachable.
- **Shipping-default headline (hipBLASLt enabled, `-b 8192 -ub 8192 --host-experts auto`, interleaved
  same binary, all include DERIVED_MASK=1):**
  - **§22 `STEP6=8191` vs `4095` (r655 re-validation):** 32K 4346.69/4412.68 -> 4449.69/4573.27 tok/s
    (median **4379.7 -> 4511.5**, **+3.01 %**); 131K 3250.82/3240.67 -> 3276.16/3327.85 (median
    **3245.7 -> 3302.0**, **+1.73 %**); 64K flat within run noise across 6 interleaved pairs
    (3961.2 vs 3976.6, +0.39 %).
  - **§22 kernel deltas at 32K (paired profiles, same binary):** conv+front 586.3 -> 371.6 ms
    (**-214.7 ms**; `gdn_conv_direct` 260.1 + `nc_gdn_front` 326.2 -> `conv_front_qk` 256.4 +
    `conv_front_v` 115.2), total kernel **7362.1 -> 7164.4 ms (-197.7 ms, -2.69 %)**.  Profiles
    `profiles/32k-prod-step22-base-s4095-r655/` and `profiles/32k-prod-step22-convfront-s8191-r655/`.
  - **§21 (r646 session, for comparison):** `STEP6=8191` vs `4095` 32K median **4439.5 -> 4549.6
    (+2.48 %)**, 131K **3213.5 -> 3285.7 (+2.25 %)**, 64K flat; paired 32K profile 7362.0 -> 7173.4 ms
    (-2.56 %).
  - **§20 retained:** `STEP6=4095` vs `255` 32K 4360.0 -> 4465.1 (+2.41 %), 64K 3864.3 -> 3907.1
    (+1.11 %), 131K 3222.5 -> 3254.9 (+1.01 %); tail fusion 132.4 -> 43.5 ms, BV=32 scan
    316.9 -> 270.6 ms, KKT staging ~199.6 -> 170.9 ms, FFN-act BF16 producer net -48.6 ms; bit 6
    split-after-down +2.9 %/+3.4 %/+1.6 %; bit 7 narrow rms 107.7 -> 27.7 ms; §18 derived mask
    +2.5-4.7 % and ~5.1 GiB GPU + ~4.7 GiB host compute buffer removed.  Keep `-b 8192 -ub 8192`
    (ub12288 ties after split-after-down; ub16384 drops auto arena below floor).
    §21's alloc deps grow the 299K compute buffer 3839.92 -> 4420.72 MiB (+580.8 MiB, the held
    `x_root`); host 491.09 MiB unchanged, arena 17473.9 MiB > 8225.3 MiB floor.
- **Pinned comparison / oracle arm** (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): 32K **1588.18**,
  64K **1514.03**, 131K **1398.42** tok/s (r637 baseline; the pin forces the exact-order dense BF16 path;
  use it for deterministic text/logits/KLD/MTP/rollback, not as the headline throughput).  The pinned dense
  path does not convert F32 src1 to BF16, so the BF16-copy producers are unused there (F32 outputs are
  always still written).
- **Latest oracles on r655 (§22, STEP6=8191 + DERIVED_MASK=1, all green):** pinned 8K text `117 chars
  sha=77e8cc853f26`; production-default 8K text `110 chars sha=c9756d944848`; final-token logits 8K/32K
  `mean_KLD=0.000000 same_top1=True maxabs=0.000000` vs the §21 dumps (new dumps
  `results/step22-r655-logits-{8192,32768}.bin`); 32K prefill-logit KLD gate **0.000570 / 98.968 %
  PASS** against the r646 base `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`; MTP 8K
  plain == draft-mtp (`sha=77e8cc853f26`); `test-recurrent-state-depth` PASS (`total failures = 0`);
  299K pinned `sched_reserve` ROCm0 compute buffer **4420.72 MiB** + ROCm_Host **491.09 MiB**, final
  `arena_resident` **17502.6 MiB** > 8225.3 MiB floor, prompt eval **1225.7 tok/s** (vs 1116.79
  baseline +9.8 %); decode unchanged (`-n 1024`: base 46.86/46.97 vs WIP 46.97/47.03 t/s); censuses
  unchanged (`conv_front_fused C=16896 T=8188 nh=24 r=3 nv=64 qk_blocks=12 v_blocks=9 snaps=1`,
  `sparse FA census ... mask=0.0 MiB derived=1`, `gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`,
  `kkt_stage_k hg=1 H=24 n_tokens=26 chunks=1`, `TAIL_PREFILL calls=32 bf16_writes=32`,
  `ffn_act_bf16 k=24576`, `filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9%)
  k_half_predequant=1`, `split-after-down prefetch: 28 ... graph has 86 splits`,
  `gdn_front_b128 ... nthreads=128`, `PREFILL_NORM write_read_norm=71 read_norm=29 bf16_writes=100`).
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
- **STEP 6** remaining shipping-default graph overhead: **bits 0-12 landed** — bit 0 fused routed
  activation + cross-split Q8_1 cache (§14), bit 1 indexer masked-key skip (§16), bit 2 GDN front
  128-thread fold (§16), bit 3 prefill hc read/write + RMS_NORM + BF16 src1 fusion (§17), §18 derived
  causal kq mask (`DERIVED_MASK=1`), bit 4 filter K-tile bound + bit 5 filter K half2 pre-dequant
  (§19), bit 6 split-after-down staging prefetch (§19), bit 7 narrow RDNA4 rms_norm (§19), bit 8
  BV=32 rectangular GDN scan + bit 10 KKT K LDS staging (§20), bit 9 prefill GDN tail fusion + bit 11
  FFN-activation BF16 producer (§20), bit 12 fused NemoChonk prefill GDN conv + front (§21).
  Recommended `STEP6=8191`.  Remaining STEP 6 items open: indexer radix/sample side kernels and
  filter arithmetic (at FP32 peak), `ffn_act_f32` F32 store elision, the MoE output add (`k_bin_bcast`),
  routed MXFP4/down, attention, hc norm, remaining convert (~23 ms fwht path) — §21.
  Refuted / do not redo: writing the Q8_1 cache in place into the SQR tensor (the up output aliases
  it); the STEP 4 up-epilogue `MXFP4_EXPERT=8` fusion in split A is mostly absorbed by staging
  exposure (neutral on llama-bench, ~+2–3 % on real text); `GGML_SCHED_PIPELINE_BUFS=3` (arena
  shrinks, noisy +1–2 %); stacked GDP six-projection GEMM; rectangular scan alone; front-fold
  zero-pad write elision alone (unsafe while the sequential GDN tail/decode still reads the padded
  width); tuning BV of the scan alone further (P/sA staging dominates).
- **STEP 7** residency / long-context tuning / closeout: open.

## Biggest fish now (32K shipping default, ~7.16 s kernel, post-§22 r655 profile)

Profile: `~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-prod-step22-convfront-s8191-r655/` (real
`prompt-32768.txt`, rocprofv3 kernel trace, **7164.4 ms**; paired base
`profiles/32k-prod-step22-base-s4095-r655/` 7362.1 ms; run-to-run profile variance is ~1 %).

| bucket | ms | % |
|---|---:|---:|
| routed MXFP4/MoE (`mmb_routed_exact` ~1447 incl. tails, `ffn_act_q8_1` 345, `mul_mat_vec_q_moe` tails 144, `moe_weighted_reduction` 54) | ~2020 | ~28 |
| dense hipBLASLt (`Cijk_…`, incl. ~870 ms GDP 6 projections) | ~1760 | ~24.5 |
| GDP conv+front fused (371.7 = qk 256.3 + v 115.4) + scan 272 + kkt 177 + tail 43 | ~864 | ~12 |
| indexer (`li_topk_filter` 593 + sample 52.5 + radix ~106 + fallback/map/special ~35) | ~800 | ~11 |
| attention FA (+ sparse indices ~27) | ~553 | 7.7 |
| fused hc read/write + norm + BF16 copy (`nmx_hc_read_norm_prefill_f32<true>` 453 + `<false>` 90) | ~542 | 7.5 |
| `ffn_act_f32` 86 / MoE output add `k_bin_bcast` 67 / fillBuffer 81 / concat 43 / convert 24 / norm 25 | ~326 | 4.5 |
| other / staging / fills | ~450 | ~6 |

Reaching 5000 tok/s at 32K means cutting ~1.4 s more from this kernel (at ~4500 tok/s the wall is
~7.2 s).  **Re-assess the biggest fish every session and judge perf on the shipping default first**,
keeping the pinned arm for determinism oracles.  Near-term candidates: indexer side kernels
(`cap_cols` 6144 vs 32K observed cand_max 4625 / mean 3817, 131K distribution untested, and the radix
over ~38 % -INF padding), an `ffn_act_f32` BF16-only path when its F32 output has no other consumer
(~16 GB F32 stores ≈ 29 ms), folding the MoE output add `k_bin_bcast` (67 ms) into the latent-up GEMM
epilogue, routed MXFP4 dense geometry/tails, attention FA, hc norm.  Do not redo the refuted items
(stacked GDP GEMM, rectangular scan alone, in-place Q8_1 into the SQR buffer, up-epilogue fusion in
split A, pipeline depth 3), front-fold zero-pad write elision alone (the sequential GDN tail/decode
still reads the padded width), or further scan BV tuning (P/sA staging dominates after BV=32).
## Reading order

1. `wip/nemochonk-prefill/README.md` — scope, model/box, rules, priority summary.
2. `wip/nemochonk-prefill/PLAN.md` — STEP 0–7 plan with oracles/exit criteria.
3. `wip/nemochonk-prefill/MEASUREMENTS.md` — §22 is the newest state (r655 rebase and full
   re-validation, including the §21 bit-12 result); §21 is STEP 6 bit 12 (fused NemoChonk prefill GDN
   conv + front); §20 is bits 8-11; §19 is bits 4-7; §18 is the derived causal kq mask
   (`LLAMA_NEMOCHONK_DERIVED_MASK=1`); §17 is bit 3; §16 is bits 1/2; §15 is the r646 rebase and
   re-validation; §14 is bit 0; §13 is STEP 5c and the shipping-default re-assessment.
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
> `wip/nemochonk-prefill/HANDOVER.md`, the newest sections of `MEASUREMENTS.md` (§20-§22), and
> `wip/nemochonk-prefill/patches/README.md`.
>
> Current state: delivery repo `wip/nemochonk-prefill` is rebased on r655 (`origin/main` 75abc0d7,
> release `v20-9c6a37dab-r655`, base `9c6a37dab`, delivery tip `b03bdd0ac`, tree
> `de2ca0be3fd4a010c9e234e7c6e64129886b31a2`) and pushed; nothing in delivery `patches/`, no delivery
> default or TODO change; the promotion plan is awaiting maintainer approval. `~/llama.cpp` is on
> `wip/nemochonk-prefill` at commit `5402d8124` (tree
> `790d8352f8c000a17706ef5b013adcba779b9bcc`, `build-rocm` built); never push `~/llama.cpp` upstream.
> WIP backups are `patches/0001`–`0019` plus `nemochonk-prefill-step1-6-net.patch`
> (`b03bdd0ac..5402d8124`); the r646 net diff is `nemochonk-prefill-step1-6-r646-net.patch` and the r637
> net diff `nemochonk-prefill-step1-6-r637-net.patch`. Recommended WIP config:
> `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3
> LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5 LLAMA_NEMOCHONK_STEP6=8191
> LLAMA_NEMOCHONK_DERIVED_MASK=1` (all switches default off in delivery; STEP6 bits 0-3, bit4 filter
> K-tile bound, bit5 filter K pre-dequant, bit6 split-after-down, bit7 narrow RDNA4 rms_norm, bit8 BV=32
> rectangular scan, bit9 prefill GDN tail fusion, bit10 KKT K staging, bit11 FFN-act BF16 producer, bit12
> fused GDP conv+front; DERIVED_MASK derived causal kq mask + 2 % host compute margin). Final
> shipping-default 32K 4379.7 -> 4511.5 tok/s (+3.01 % vs STEP6=4095), 131K 3245.7 -> 3302.0 (+1.73 %),
> 64K flat within run noise (6 pairs); paired 32K profile 7362.1 -> 7164.4 ms (-2.69 %, conv+front
> 586.3 -> 371.6 ms); pinned 299K 1225.7 vs 1116.8 tok/s (+9.8 %). The r646 KLD base is unchanged
> (0.000570 / 98.968 % PASS).
>
> Re-assess the biggest fish on the **shipping default (hipBLASLt enabled)** using
> `profiles/32k-prod-step22-convfront-s8191-r655/` (7164 ms kernel; paired base
> `profiles/32k-prod-step22-base-s4095-r655/` 7362 ms) and `MEASUREMENTS.md` §21-§22, then attack the top
> item(s) measurement-first (candidates: indexer cap_cols/radix/sample, ffn_act F32 store elision, MoE
> output add `k_bin_bcast` folded into the latent-up GEMM epilogue, routed MXFP4/dense, attention, hc
> norm).  Do not redo: in-place Q8_1 into the SQR buffer (the up output aliases it), the up-epilogue
> fusion in split A (absorbed by staging exposure), pipeline depth 3, stacked GDP GEMM, rectangular scan
> alone, front-fold zero-pad write elision alone (sequential tail reads padded width), or further scan BV
> tuning.  Keep the pinned arm (`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`) for determinism
> oracles only.
>
> Oracles to honor: pinned 8K same-seed text `sha=77e8cc853f26`; production-default 8K text
> `sha=c9756d944848`; final-token logits via `tools/logits-dump` + `tools/compare-logits.py` vs dumps
> in `results/` (latest §22 dumps `results/step22-r655-logits-{8192,32768}.bin`; §21 dumps also work);
> 32K prefill-logit KLD gate against the r646 base
> `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld` (mean KLD <= 0.005, same-top-p >= 98 %;
> current 0.000570 / 98.968 %); MTP 8K plain `--spec-type none` vs `draft-mtp` (`--spec-draft-n-max 3
> --spec-draft-p-min 0.05`) must match; `test-recurrent-state-depth` with the model and
> `-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 4096` must PASS;
> 299K pinned `sched_reserve` ROCm0 compute buffer 4420.72 MiB + ROCm_Host 491.09 MiB and final arena
> 17502.6 MiB > 8225.3 MiB floor; non-vacuity censuses (`NEMOCHONK_STEP6 conv_front_fused`, `sparse FA
> census ... mask=0.0 MiB derived=1`, `gdn_scan_bv32`, `TAIL_PREFILL`, `ffn_act_bf16`, `kkt_stage_k`);
> 32K/64K/131K shipping-default perf (and pinned where useful), decode unaffected.
>
> Hygiene: one R9700, `HIP_VISIBLE_DEVICES=0`, one GPU job at a time, `timeout` every run, no `-lv` on
> text/hash arms, `-lv 4` on census arms, never set the indexer census or MXFP4 debug env on timing arms;
> model `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`,
> MTP head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`; large artifacts under
> `~/.cache/rdna-boosts/nemochonk-prefill/`; build targets `ggml llama-cli llama-bench llama-perplexity
> test-recurrent-state-depth` (`test-backend-ops` has the known GGML_OP_COUNT static-assert caveat).
>
> Record commands/results in a new dated section of `MEASUREMENTS.md` (§22+), back up new WIP commits into
> `wip/nemochonk-prefill/patches/` (0020+ and a new net diff), update `patches/README.md`, then commit and
> push the delivery repo `wip/nemochonk-prefill` branch. Report findings/open questions before any
> delivery-affecting change; do not add/modify delivery `patches/` or `TODO.md` without maintainer approval.
