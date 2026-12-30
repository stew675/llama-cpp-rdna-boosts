# 2026-12-30 -- PR #689: few-row WMMA Q8_1 cache key layout + 2-rank seqpar gather scratch cap (r698)

Contributor PR #689 (`@briansp2020`, `register`) reports two r690-r694 regressions and a host-test
portability fix.  Accepted and folded into existing blocks `0006` + `0016` + `0019` by last-touch ownership;
no block added/renumbered; submission archived at `archive/work/pr-689-two-fixes-r690-r694/`.

## Claims and independent reproduction (gfx1201, ROCm 10.2)

| claim | contributor evidence | delivery reproduction / result |
|---|---|---|
| few-row WMMA Q8_1 cache key ignored DS4 vs D4 layout | Qwen4-35B-A3B Q4_K_M wrote `3333...` at ~20/55/33-token prompts on r692/r693; normal at 7 prompts 5..14857 tokens with the key fix | r697, Qwen3.8-27B Q4_K_M (mixed Q4_K DS4 / Q6_K D4 dense projections), 16-token raw prompt `The capital of France is the city of`: **`3333333333333333`** pre-fix; fixed text == `GGML_CUDA_RDNA_FEW_WAVES=0` (`The user is asking a simple factual question: ...`, 147 chars). Local Qwen4 Q4_K_M has Q4_K only on `_exps` (no mixed dense pair), so the failure is file-driven. |
| 2-rank all_gather grew the single-round scratch though direct-write gather reads none | 2x R9700 Flash-Next UD-IQ4_XS `-ub 4096`: r693 OOM at 260K prompt; 228 MiB/GPU less with fix; 3 ranks unchanged | r697, 2x R9700 Flash-Next GSQ-IQ3_XXS `-ub 4096` (`-c 8192`, prompt head 8000): all_gather scratch grew **13.39 -> 53.55 MiB** per buffer per device while the direct-write F32 census fired; fixed stays **13.39 MiB** (3 buffers, retired old buffers avoided), direct-write census intact. |
| `tests/test-moe-kq-i8-q50-q80.cpp` uses non-standard `std::expf` | fails to compile on contributor's toolchain | `std::exp` builds and the oracle passes (`PASS: test-moe-kq-i8-q50-q80 ...`). |

## Delivered changes (tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308`, tip `6bf43c317`)

* `ggml/src/ggml-cuda/mmq-few.cu` (`0016`): `q8_layout = 2 + (int) mmq_few_ds_layout(src0->type)` (2 = D4,
  3 = DS4) passed to `q8_1_cache_get`; `src1` feeds Q4_K/Q5_K (DS4) and Q6_K/IQ4_NL (D4) in one graph.
* `ggml/src/ggml-cuda/ggml-cuda.cu` (`0019`): full-scratch growth condition `n > 2`; the 2-rank F32 gather uses
  `ggml_cuda_ar_ce_all_gather_direct_raw` and no receive scratch.  3+ ranks keep the single-round growth.
* `tests/test-moe-kq-i8-q50-q80.cpp` (`0006`): `std::expf` -> `std::exp` (4 sites).

## Gate additions

* Gate 85 `scripts/gate-rdna-verify-step.sh`: mixed-layout cache-key arm (Qwen3.8-27B Q4_K_M raw 16-token
  text default == `GGML_CUDA_RDNA_FEW_WAVES=0`; pre-fix `3333...`).  Model/binary overridable
  (`MODEL_MIX`, `LLAMA_COMPLETION`); SKIP with a note if absent.
* Gate 12 `scripts/gate-seqpar.sh` arm 4b: at `-ub 4096`, the 2-rank all_gather scratch must stay at the
  24 MiB base cap and the direct-write census must fire; pre-fix grew 13.39 -> 53.55 MiB.

The gate-seqpar prefill-logit OFF base was re-recorded from the pre-change r697 tree (base PPL 2.8518,
`build=1dce914f4`) because the cached base dated 2026-12-29 11:56 was recorded at r688 and r695/r696's
default-on prefill changes moved the OFF arm (stale-base read 0.011507).  With the r697 base, both
`LLAMA_SEQPAR=0` and the default exact F32 wire read 0.000000 / 100.000 %.

## Release validation (tree `c30d3940cdb851deff81baa6ac8f6ba10e88c308`)

`validate-set.sh` PASS (strict 21/21, whitespace, closure 17/32, syntax 73/76, rung 0 unexplained / 0 moved /
0 new, hub churn 0, credit 67 handles / 268 rows / 0 debt, numeric 97 rows, tree match); `check-credit.sh
--strict` PASS; `check-gen-docs.sh` OK; `check-shlib-symbols.sh` 16/16; `check-offline-tests.sh` PASS (4
environment-exempt); `gate-optional-build.sh` SKIP; clean `~/bin/build-llama-rocm` (`CLEAN=1`) rc 0; canonical
`gate-prefill-logits.sh` 0.000000 / 100.000 %; coherence Qwen3.5-4B Q8_0 `111 chars sha=7e6229b260f6` (1 GPU
and 3-GPU tensor); `gate-seqpar.sh` PASS (OFF/ON 0.000000 / 100.000 %, ON==OFF `91ef8940d66e`, arm 4b
13.39 MiB, BF16 wire == round control 0.011538 / 96.716 %); gate 85 PASS (mixed-layout arm PASS); gate 80
PASS (q4_K/q5_K/q6_K/iq4_nl op matrix, width probe, DFlash `9c7d38614880`); gate 82 PASS on local Qwen4
GSQ-RCO-Q4_K_S (PPL 3.7950, hashes `0c07985c4e22`, offset-view 24/24); `MUL_MAT` q4_K/q5_K/q6_K/iq4_nl PASS;
`test-moe-kq-i8-q50-q80` PASS; MTP four-axis Protocol A `none == draft-mtp` all axes (R `8910 2410a21f3f75`,
P `5910 4ee8cc6513e5`, C `12666 cc067c8ccfd9`, K `2167 5ebd156073f6`); `llama-batched-bench -npl 1,4,8` rc 0;
GPU journal clean for the session window.  Cross-arch gfx1100/gfx1151 builds/coherence not run (`fingon` and
`halo` unavailable).
