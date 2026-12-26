# HANDOVER — start a fresh session here

You are continuing the **NemoChonk prefill campaign** for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).
This is a self-contained WIP campaign. Read `README.md`, `PLAN.md`, the newest section of
`MEASUREMENTS.md` and `patches/README.md` before changing anything. Do not use or reference any external
engine source code; this is an independent implementation on the llama.cpp delivery tree.

## Current state (2026-12-26, after §20)

- **Delivery repo** (`~/llama-cpp-rdna-boosts`): branch `wip/nemochonk-prefill` rebased onto `origin/main`
  r646 (`fc7ccb01`; release `v20-9c6a37dab-r646`, base `9c6a37dab`, delivery tip `980a905a3`, tree
  `6cc48f23d5198bdef67a78c743e401f9415978cf`).  Nothing is in the delivery `patches/`, no delivery
  default changed, no `TODO.md` item opened/changed, no block proposed.  All campaign records are under
  `wip/nemochonk-prefill/`.
- **Fork checkout** (`~/llama.cpp`): branch `wip/nemochonk-prefill`, tip **`b3f54e041`** (tree
  **`bd34c2eb60bec44921959e64e920ed09d4d88418`**), delivery tree base **`980a905a3`** (applied from base
  commit `9c6a37dab`).  `build-rocm` is built at that tip (targets: `ggml llama-cli llama-bench
  llama-perplexity test-recurrent-state-depth -j 14`).  Never push `~/llama.cpp` to upstream.
- **WIP code backups** (`wip/nemochonk-prefill/patches/`): `0001`-`0018` (`git format-patch`) plus the net
  diff `nemochonk-prefill-step1-6-net.patch` (`980a905a3..b3f54e041`); the r637 net diff stays as
  `nemochonk-prefill-step1-6-r637-net.patch`.  `0014` = STEP 6 bits 4+5, `0015` = bit 6, `0016` = bit 7,
  `0017` = bits 8+10 (BV=32 rectangular GDN scan + KKT K LDS staging, `bb287e204`), `0018` = bits 9+11
  (prefill GDN tail fusion + FFN-activation BF16 producer, `b3f54e041`).  `patches/README.md` has the full
  map.
- **Recommended WIP configuration (shipping default):**
  ```
  LLAMA_NEMOCHONK_SPARSE_TOPK=3
  LLAMA_NEMOCHONK_INDEXER_TOPK=1
  LLAMA_NEMOCHONK_STEP3=3
  LLAMA_NEMOCHONK_MXFP4_EXPERT=3
  LLAMA_NEMOCHONK_STEP5=5        # bit 0 front fold + bit 2 qkv direct-store; bit 1 neutral/omitted
  LLAMA_NEMOCHONK_STEP6=4095     # bits 0-7 + bit 8 BV=32 scan + bit 9 prefill GDN tail + bit 10 KKT K staging + bit 11 FFN-act BF16 producer
  LLAMA_NEMOCHONK_DERIVED_MASK=1 # derived causal kq mask for the sparse direct path + 2 % host compute margin (§18)
  ```
  All switches remain default-off in the delivery.
- **Shipping-default headline (hipBLASLt enabled, `-b 8192 -ub 8192`, interleaved same binary):**
  - **§20 final `STEP6=4095` vs `255` 32K:** 4341.14/4378.93 -> 4494.96/4435.33 tok/s (median
    **4360.0 -> 4465.1**, **+2.41 %**).
  - **§20 64K:** 3887.28/3841.28 -> 3911.80/3902.45 (median **3864.3 -> 3907.1**, **+1.11 %**);
    131K 3228.23/3216.67 -> 3274.61/3235.11 (median **3222.5 -> 3254.9**, **+1.01 %**).
  - **§20 kernel deltas at 32K:** prefill GDN tail fusion 132.4 -> 43.5 ms (-88.9 ms incl. removed
    `wo` convert), BV=32 scan 316.9 -> 270.6 ms (-46.3 ms), KKT K LDS staging ~199.6 -> 170.9 ms
    (~-14 to -30 ms), FFN-act BF16 producer (convert 86.7 -> 23.5 ms with ffn_act 71.1 -> 85.7 ms,
    net -48.6 ms).  Final profile `profiles/32k-prod-step20-all-s64095-r646/` total **7245.3 ms** (vs §19
    `32k-prod-step19-s6255-r646` 7611.3 ms; profile-to-profile comparison includes run variance).
  - **§19 retained:** bit 6 split-after-down +2.9 % 32K / +3.4 % 64K / +1.6 % 131K; bit 7 narrow rms
    `rms_norm_f32` 107.7 -> 27.7 ms; §18 derived mask +2.5-4.7 % and ~5.1 GiB GPU + ~4.7 GiB host
    compute buffer removed.
  - Ubatch check: with split-after-down hidden, `-ub 12288` no longer wins (4358.8 vs 4362.4, tie); keep
    `-b 8192 -ub 8192`.  `-ub 16384` still drops auto arena to 3837.8 MiB (below floor) and regresses.
    §20's changes do not alter the 299K reserve (`ROCm0` 3839.92 / host 491.09 MiB, arena 17524.9 MiB).
- **Pinned comparison / oracle arm** (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): 32K **1588.18**,
  64K **1514.03**, 131K **1398.42** tok/s (r637 baseline; the pin forces the exact-order dense BF16 path;
  use it for deterministic text/logits/KLD/MTP/rollback, not as the headline throughput).  The pinned dense
  path does not convert F32 src1 to BF16, so the BF16-copy producers are unused there (F32 outputs are
  always still written).
- **Latest oracles (STEP6=4095 + DERIVED_MASK=1, all green):** pinned 8K text `117 chars
  sha=77e8cc853f26`; production-default 8K text `110 chars sha=c9756d944848`; final-token logits 8K/32K
  `mean_KLD=0.000000 same_top1=True maxabs=0.000000` vs the §19 dumps; 32K prefill-logit KLD gate
  **0.000570 / 98.968 % PASS** against the r646 base
  `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`; MTP 8K plain == draft-mtp
  (`sha=77e8cc853f26`); `test-recurrent-state-depth` PASS (`total failures = 0`); 299K pinned
  `sched_reserve` ROCm0 compute buffer **3839.92 MiB** + ROCm_Host **491.09 MiB**, final
  `arena_resident` **17524.9 MiB** > 8225.3 MiB floor, prompt eval **1216.4 tok/s** (vs 1116.79
  baseline +8.9 %); decode unchanged (38.64 vs 38.82 t/s); census
  `gdn_scan_bv32 nv=64 S_v=128 blocks=48 threads=256`, `TAIL_PREFILL calls=32 bf16_writes=32`,
  `ffn_act_bf16 k=24576`, `kkt_stage_k hg=1 H=24 n_tokens=26 chunks=1`,
  `filter_opt ktile_bound=1 k_tile_skipped=68864/135168 (50.9%) k_half_predequant=1`,
  `split-after-down prefetch: 28 down-table split(s) closed ... graph has 86 splits`,
  `sparse FA census ... mask=0.0 MiB derived=1`, `gdn_front_b128 ... nthreads=128`,
  `producers=28 consumers=28 pending=0 buf=359.8 MiB`, `PREFILL_NORM write_read_norm=71 read_norm=29
  bf16_writes=100`.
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
- **STEP 6** remaining shipping-default graph overhead: **bits 0-11 landed** — bit 0 fused routed
  activation + cross-split Q8_1 cache (§14), bit 1 indexer masked-key skip (§16), bit 2 GDN front
  128-thread fold (§16), bit 3 prefill hc read/write + RMS_NORM + BF16 src1 fusion (§17), §18 derived
  causal kq mask (`DERIVED_MASK=1`), bit 4 filter K-tile bound + bit 5 filter K half2 pre-dequant
  (§19), bit 6 split-after-down staging prefetch (§19), bit 7 narrow RDNA4 rms_norm (§19), bit 8
  BV=32 rectangular GDN scan + bit 10 KKT K LDS staging (§20), bit 9 prefill GDN tail fusion + bit 11
  FFN-activation BF16 producer (§20).  Recommended `STEP6=4095`.  Remaining STEP 6 items open:
  indexer radix/sample side kernels and filter arithmetic (at FP32 peak), GDP conv+front structural
  fusion, routed MXFP4/down, attention, hc norm, remaining convert (~23 ms fwht path) — §20.
  Refuted / do not redo: writing the Q8_1 cache in place into the SQR tensor (the up output aliases
  it); the STEP 4 up-epilogue `MXFP4_EXPERT=8` fusion in split A is mostly absorbed by staging
  exposure (neutral on llama-bench, ~+2–3 % on real text); `GGML_SCHED_PIPELINE_BUFS=3` (arena
  shrinks, noisy +1–2 %); stacked GDP six-projection GEMM; rectangular scan alone; front-fold
  zero-pad write elision alone (unsafe while the sequential GDN tail/decode still reads the padded
  width); tuning BV of the scan alone further (P/sA staging dominates).
- **STEP 7** residency / long-context tuning / closeout: open.

## Biggest fish now (32K shipping default, ~7.25 s kernel, post-§20 profile)

Profile: `~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-prod-step20-all-s64095-r646/` (real
`prompt-32768.txt`, rocprofv3 kernel trace, **7245.3 ms**; pre-§20 baseline
`profiles/32k-prod-step19-s6255-r646/` 7611.3 ms; run-to-run profile variance is ~1 %).

| bucket | ms | % |
|---|---:|---:|
| routed MXFP4/MoE (`mmb_routed_exact` variants ~1420, `ffn_act_q8_1` 341, `moe_weighted_reduction` 57, `mul_mat_vec_q_moe` tails 150) | ~1970 | ~27 |
| dense hipBLASLt (`Cijk_…`, incl. ~870 ms GDP 6 projections) | ~1700 | ~23 |
| GDP front fold + conv + scan + kkt (`nc_gdn_front` 324, scan 268, conv 259, kkt 169) | 1020 | 14 |
| indexer (`li_topk_filter` 581 + sample 52 + radix ~92 + fallback/map/special ~70) | ~795 | 11 |
| attention FA (+ sparse indices ~27) | ~550 | 7.6 |
| fused hc read/write + norm + BF16 copy (`nmx_hc_read_norm_prefill_f32<true>` 443 + `<false>` 88) | ~531 | 7.3 |
| GDP tail fused (`nc_gdn_tail_prefill` 43) / `ffn_act_f32` 86 / remaining convert 23 / norm 25 | ~177 | 2.4 |
| other / staging / fills | ~500 | ~7 |

Reaching 5000 tok/s at 32K means cutting ~1.4 s more from this kernel (at ~4465 tok/s the wall is
~7.34 s).  **Re-assess the biggest fish every session and judge perf on the shipping default first**,
keeping the pinned arm for determinism oracles.  Near-term candidates: fused GDP conv+front to remove
the `mixed` F32 round-trip (front 324 + conv 259 ms, both at VRAM bandwidth peak; estimated 200-300 ms
but complex — the conv channels are head-major and the front l2 norms reduce over d=128), indexer side
kernels (`cap_cols` 6144 -> 5120; 32K cand_max 4625, 131K untested) and filter arithmetic, an
`ffn_act_f32` BF16-only path when its F32 output has no other consumer, routed MXFP4 dense geometry/tails,
attention FA, hc norm.  Do not redo the refuted items (stacked GDP GEMM, rectangular scan alone,
in-place Q8_1 into the SQR buffer, up-epilogue fusion in split A, pipeline depth 3), front-fold
zero-pad write elision alone (the sequential GDN tail/decode still reads the padded width), or further
scan BV tuning (P/sA staging dominates after BV=32).
## Reading order

1. `wip/nemochonk-prefill/README.md` — scope, model/box, rules, priority summary.
2. `wip/nemochonk-prefill/PLAN.md` — STEP 0–7 plan with oracles/exit criteria.
3. `wip/nemochonk-prefill/MEASUREMENTS.md` — §20 is the newest state (STEP 6 bits 8-11: BV=32
   rectangular scan, KKT K staging, prefill GDN tail fusion, FFN-act BF16 producer); §19 is bits 4-7;
   §18 is the derived causal kq mask (`LLAMA_NEMOCHONK_DERIVED_MASK=1`); §17 is bit 3; §16 is bits 1/2;
   §15 is the r646 rebase and re-validation; §14 is bit 0; §13 is STEP 5c and the shipping-default
   re-assessment.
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
> `wip/nemochonk-prefill/HANDOVER.md`, the newest sections of `MEASUREMENTS.md` (§19-§20), and
> `wip/nemochonk-prefill/patches/README.md`.
>
> Current state: delivery repo `wip/nemochonk-prefill` is rebased on r646 (`origin/main` fc7ccb01,
> release `v20-9c6a37dab-r646`, base `9c6a37dab`, delivery tip `980a905a3`, tree
> `6cc48f23d5198bdef67a78c743e401f9415978cf`) and pushed; nothing in delivery `patches/`, no delivery
> default or TODO change. `~/llama.cpp` is on `wip/nemochonk-prefill` at commit `b3f54e041` (tree
> `bd34c2eb60bec44921959e64e920ed09d4d88418`, `build-rocm` built); never push `~/llama.cpp` upstream. WIP
> backups are `patches/0001`–`0018` plus `nemochonk-prefill-step1-6-net.patch` (`980a905a3..b3f54e041`);
> the r637 net diff is `nemochonk-prefill-step1-6-r637-net.patch`. Recommended WIP config:
> `LLAMA_NEMOCHONK_SPARSE_TOPK=3 LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3
> LLAMA_NEMOCHONK_MXFP4_EXPERT=3 LLAMA_NEMOCHONK_STEP5=5 LLAMA_NEMOCHONK_STEP6=4095
> LLAMA_NEMOCHONK_DERIVED_MASK=1` (all switches default off in delivery; STEP6 bits 0-3, bit4 filter
> K-tile bound, bit5 filter K pre-dequant, bit6 split-after-down, bit7 narrow RDNA4 rms_norm, bit8 BV=32
> rectangular scan, bit9 prefill GDN tail fusion, bit10 KKT K staging, bit11 FFN-act BF16 producer;
> DERIVED_MASK derived causal kq mask + 2 % host compute margin). Final shipping-default 32K 4465.1
> tok/s (+2.41 % vs STEP6=255 4360.0); 64K 3907.1 (+1.11 %), 131K 3254.9 (+1.01 %); pinned 299K 1216.4
> vs 1116.8 tok/s (+8.9 %). The r646 KLD base is unchanged.
>
> Re-assess the biggest fish on the **shipping default (hipBLASLt enabled)** using
> `profiles/32k-prod-step20-all-s64095-r646/` (7245 ms kernel) and `MEASUREMENTS.md` §20, then attack
> the top item(s) measurement-first (candidates: fused GDP conv+front, indexer filter/radix/cap,
> routed MXFP4/dense, attention, hc norm, ffn_act F32 skip).  Do not redo: in-place Q8_1 into the SQR
> buffer (the up output aliases it), the up-epilogue fusion in split A (absorbed by staging exposure),
> pipeline depth 3, stacked GDP GEMM, rectangular scan alone, front-fold zero-pad write elision alone
> (sequential tail reads padded width), or further scan BV tuning.  Keep the pinned arm
> (`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`) for determinism oracles only.
>
> Oracles to honor: pinned 8K same-seed text `sha=77e8cc853f26`; production-default 8K text
> `sha=c9756d944848`; final-token logits via `tools/logits-dump` + `tools/compare-logits.py` vs dumps
> in `results/`; 32K prefill-logit KLD gate against the r646 base
> `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld` (mean KLD <= 0.005, same-top-p >= 98 %;
> current 0.000570 / 98.968 %); MTP 8K plain `--spec-type none` vs `draft-mtp` (`--spec-draft-n-max 3
> --spec-draft-p-min 0.05`) must match; `test-recurrent-state-depth` with the model and
> `-ngl 99 -ncmoe 40 --host-experts auto -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 8192 -c 4096` must PASS;
> 299K pinned `sched_reserve` ROCm0 compute buffer 3839.92 MiB + ROCm_Host 491.09 MiB and final arena
> 17524.9 MiB > 8225.3 MiB floor; non-vacuity censuses (`sparse FA census ... mask=0.0 MiB derived=1`,
> `gdn_scan_bv32`, `TAIL_PREFILL`, `ffn_act_bf16`, `kkt_stage_k`); 32K/64K/131K shipping-default perf
> (and pinned where useful), decode unaffected.
>
> Hygiene: one R9700, `HIP_VISIBLE_DEVICES=0`, one GPU job at a time, `timeout` every run, no `-lv` on
> text/hash arms, `-lv 4` on census arms, never set the indexer census or MXFP4 debug env on timing arms;
> model `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q8_K_XL-00001-of-00002.gguf`,
> MTP head `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`; large artifacts under
> `~/.cache/rdna-boosts/nemochonk-prefill/`; build targets `ggml llama-cli llama-bench llama-perplexity
> test-recurrent-state-depth` (`test-backend-ops` has the known GGML_OP_COUNT static-assert caveat).
>
> Record commands/results in a new dated section of `MEASUREMENTS.md` (§20+), back up new WIP commits into
> `wip/nemochonk-prefill/patches/` (0019+ and a new net diff), update `patches/README.md`, then commit and
> push the delivery repo `wip/nemochonk-prefill` branch. Report findings/open questions before any
> delivery-affecting change; do not add/modify delivery `patches/` or `TODO.md` without maintainer approval.
