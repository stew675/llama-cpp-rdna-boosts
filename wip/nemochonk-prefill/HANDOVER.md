# HANDOVER — start a fresh session here

You are continuing the **NemoChonk prefill campaign** for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).
This is a self-contained WIP campaign. Read `README.md`, `PLAN.md`, the newest section of
`MEASUREMENTS.md` and `patches/README.md` before changing anything. Do not use or reference any external
engine source code; this is an independent implementation on the llama.cpp delivery tree.

## Current state (2026-12-25, after §13)

- **Delivery repo** (`~/llama-cpp-rdna-boosts`): branch `wip/nemochonk-prefill` (pushed; `main` untouched).
  Nothing is in the delivery `patches/`, no delivery default changed, no `TODO.md` item opened/changed, no
  block proposed. All campaign records are under `wip/nemochonk-prefill/`.
- **Fork checkout** (`~/llama.cpp`): branch `wip/nemochonk-prefill`, tip **`318b72de4`**, base deliveries
  `795825b6c`; `build-rocm` is built at that tip. Never push `~/llama.cpp` to upstream; the only permitted
  fork remote is the personal fork (`git@github.com:stew675/llama.cpp.git`) and only for a release refresh.
- **WIP code backups** (`wip/nemochonk-prefill/patches/`): commits `0001`–`0008` (`git format-patch`) plus
  net diffs, latest `nemochonk-prefill-step1-5c-net.patch` (`795825b6c..318b72de4`). `0007` is the STEP 5
  rectangular scan (refuted/neutral, bit 1), `0008` is the STEP 5 q|k|v direct-store fusion (win, bit 2).
  `patches/README.md` has the full map.
- **Recommended WIP configuration (shipping default):**
  ```
  LLAMA_NEMOCHONK_SPARSE_TOPK=3
  LLAMA_NEMOCHONK_INDEXER_TOPK=1
  LLAMA_NEMOCHONK_STEP3=3
  LLAMA_NEMOCHONK_MXFP4_EXPERT=3
  LLAMA_NEMOCHONK_STEP5=5        # bit 0 front fold + bit 2 qkv direct-store; bit 1 is neutral/omitted
  ```
  All switches remain default-off in the delivery.
- **Shipping-default headline (hipBLASLt enabled, `-ub 8192 -r 1`):**
  - 32K: **3668.2 tok/s** (3 repeats 3665–3671), STEP 0 baseline 2936.17 (+25 %)
  - 64K: **3282.26 tok/s**; 131K: **2763.68 tok/s** (STEP 0 baseline 1867.92, +48 %)
  - the qkv direct-store fusion alone gave +4.19 % / +3.56 % / +3.20 % at 32K / 64K / 131K over STEP5=3.
- **Pinned comparison / oracle arm** (`ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load`): 32K **1588.18**,
  64K **1514.03**, 131K **1398.42** tok/s (the pin forces the exact-order dense BF16 path; use it for
  deterministic text/logits/KLD/MTP/rollback, not as the headline throughput).
- **Latest oracles (STEP5=5, all green):** pinned 8K text `117 chars sha=77e8cc853f26`; production-default 8K
  text off/on bit 2 both `110 chars sha=c9756d944848`; final-token logits 8K/32K `mean_KLD=0.000000
  same_top1=True maxabs=0.000000` vs STEP 5 bit-0 dumps; 32K prefill-logit KLD gate **0.000570 / 98.968 %
  PASS** (existing base `~/.cache/rdna-boosts/nemochonk-prefill/kld-32768-ub8192.kld`); MTP 8K plain ==
  draft-mtp; `test-recurrent-state-depth` PASS (`total failures = 0`); 299K startup reserve **8995.39 MiB**
  unchanged, final arena **18076.3 MiB** > floor 8225.3 MiB.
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
- **STEP 6** remaining shipping-default graph overhead: **open — this is the main next target.**
- **STEP 7** residency / long-context tuning / closeout: open.

## Biggest fish now (32K shipping default, 8.545 s kernel, post-fusion profile)

Profile: `~/.cache/rdna-boosts/nemochonk-prefill/profiles/32k-prod-step5c-qkv/`.

| bucket | ms | % |
|---|---:|---:|
| routed MXFP4/MoE (`mmb_routed_exact`, quant-act, MoE kernels) | 1964.6 | 23.0 |
| dense hipBLASLt (`Cijk_…`, incl. ~870 ms GDP 6 projections) | 1654.7 | 19.4 |
| GDP front fold + conv + scan + kkt | 1158.5 | 13.6 |
| indexer (`li_topk_*`) | 826.0 | 9.7 |
| `ffn_act_f32_kernel` | 631.5 | 7.4 |
| attention FA | 578.2 | 6.8 |
| norm/convert/RMS misc | 481.0 | 5.6 |
| `hc_write_f32<3>` | 398.5 | 4.7 |
| other | 777.8 | 9.1 |
| remaining small `concat_cont` | 37.9 | 0.4 |
| host-expert staging | 36.1 | 0.4 |

Reaching 5000 tok/s at 32K means cutting ~2.4 s from this kernel. **Re-assess the biggest fish every
session and judge perf on the shipping default first**, keeping the pinned arm for determinism oracles.
Near-term candidates: routed MXFP4 / activation quantisation / `ffn_act_f32` traffic (29 % combined), GDP
`nc_gdn_front` (396 ms) + conv/scan/kkt, indexer 826 ms, attention 578 ms, `hc_write_f32` (399 ms) and the
unfired/adapted HC read+norm fusion, norm/convert 481 ms. Do not redo the refuted pinned-heavy items
(stacked GDP GEMM, rectangular scan).

## Reading order

1. `wip/nemochonk-prefill/README.md` — scope, model/box, rules, priority summary.
2. `wip/nemochonk-prefill/PLAN.md` — STEP 0–7 plan with oracles/exit criteria.
3. `wip/nemochonk-prefill/MEASUREMENTS.md` — §13 is the newest state; §§11–12 are STEP 4b/5 history.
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
> `wip/nemochonk-prefill/HANDOVER.md`, the newest section of `MEASUREMENTS.md` (§13), and
> `wip/nemochonk-prefill/patches/README.md`.
>
> Current state: delivery repo `wip/nemochonk-prefill` is pushed; nothing in delivery `patches/`, no delivery
> default or TODO change. `~/llama.cpp` is on `wip/nemochonk-prefill` at commit `318b72de4` (`build-rocm`
> built); never push `~/llama.cpp` upstream. WIP backups are `patches/0001`–`0008` plus
> `nemochonk-prefill-step1-5c-net.patch`. Recommended WIP config: `LLAMA_NEMOCHONK_SPARSE_TOPK=3
> LLAMA_NEMOCHONK_INDEXER_TOPK=1 LLAMA_NEMOCHONK_STEP3=3 LLAMA_NEMOCHONK_MXFP4_EXPERT=3
> LLAMA_NEMOCHONK_STEP5=5` (all switches default off in delivery).
>
> Re-assess the biggest fish on the **shipping default (hipBLASLt enabled)** using the post-fusion 32K
> profile in `profiles/32k-prod-step5c-qkv/` and the bucket table in `MEASUREMENTS.md` §13.5, then attack
> the top item(s) measurement-first (candidates: routed MXFP4 / activation quant / `ffn_act_f32`, GDP
> `nc_gdn_front` + conv/scan/kkt, indexer, attention, `hc_write_f32`/HC read+norm fusion, norm/convert).
> Keep the pinned arm (`MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`) for determinism oracles only.
>
> Oracles to honor: pinned 8K same-seed text `sha=77e8cc853f26`; production-default 8K text
> `sha=c9756d944848` (off/on A/B); final-token logits via `tools/logits-dump` + `tools/compare-logits.py`
> vs existing dumps in `results/`; 32K prefill-logit KLD gate against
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
> Record commands/results in a new dated section of `MEASUREMENTS.md` (§14+), back up new WIP commits into
> `wip/nemochonk-prefill/patches/` (0009+ and a new net diff), update `patches/README.md`, then commit and
> push the delivery repo `wip/nemochonk-prefill` branch. Report findings/open questions before any
> delivery-affecting change; do not add/modify delivery `patches/` or `TODO.md` without maintainer approval.
