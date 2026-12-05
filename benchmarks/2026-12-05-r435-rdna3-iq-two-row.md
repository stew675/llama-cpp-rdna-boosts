# r435 (PR #432) — the RDNA3_0 two-row verify-band policy extended to IQ3_S / IQ3_XXS / IQ2_S

**Date** 2026-12-05 · **release** `v18-81a22ceb7-r435` · **box** `fingon` (gfx1100, 1× RX 7900 XTX 24 GiB, RDNA3_0) ·
**build** `~/bin/build-llama-rocm` (`all`, `AMDGPU_TARGETS=gfx1100`), ROCm 10.2.0-gfx1100, Clang 24, kernel driver as
shipped · **models** `/llm/models/Qwen3.8/27B/IQ3_S/Qwen3.8-27B-UD-IQ3_S.gguf` (127 IQ3_S / 77 IQ3_XXS / 21 IQ2_S
tensors) and `/llm/models/Qwen3.8/27B/GQS-RCO-IQ3_S/Qwen3.8-27B-GSQ-RCO-IQ3_S-mtp.gguf` (in-model MTP head, includes
1024-row IQ3_S/XXS/S tensors) · **prompts** `prompts/prose-rdna-boosts.txt` (`fabdec65…`) and the fixed string
`The capital of France is` (`--seed 42 --temp 0 --single-shot --no-display-prompt`)

## 0. What was asked, and what the submission got right and wrong

`@icocoon`'s PR #432 (six lines, `calc_rows_per_block_weight()`) adds **IQ3_S, IQ3_XXS and IQ2_S** to the RDNA3_0
two-rows-per-block verify-band rule that the delivery already carries for Q4_K / Q5_K / IQ4_XS / Q6_K.

| claim in the PR | verdict |
|---|---|
| the rule covers those four types and leaves the three IQ types at one row | **correct** (read from the table) |
| `vecdotq.cuh` has `_vdr4_dense` for Q4_K / Q5_K / Q6_K only, so no dense-counterpart win here | **correct**, and it is the reason the *mechanism* differs — not the reason the win is small |
| "rows are a row-block decomposition, W = 1..8 bit-identical" | **correct**, and measured here (worst maxdiff **0**, identical text) |
| the patch applies at `81a22ceb7` and the r422 default tree | **correct**, and it also applies to the r434 tree (`git apply --check` clean) |
| "expect little or nothing … the halved y loads … may be none at all" | **wrong in the safe direction**: **-18..-28 %** per affected launch. A block reads its two weight **rows** once as well as the q8_1 columns |
| "test it with a type-restricted `llama-bench` `-p`/`-n` across 2..8 tokens" | **wrong instrument**: `llama-bench`'s decode step is one token per step at every `-n`, so `ncols_dst` never leaves 1 and the rule never fires. That sweep reads flat in *both* arms |
| "carried since r235, re-applied and compiled across seven re-bases, never measured" | the honest statement that made this worth an arm at all |

## 1. The op-level instrument (the sweep the review ran)

`test-backend-ops perf -o MUL_MAT -p 'type_a=(iq3_s|iq3_xxs|iq2_s)'` on `ROCm0`, with the model's own shapes added to
`make_test_cases_perf()` for the duration of the measurement (m = the weight's rows, k = K, n = 2..8; the temporary
cases are **not** part of the delivery):

| type | shape | n=2 | n=4 | n=8 |
|---|---|---|---|---|
| IQ3_S | 10240×5120 | 30.50 → **24.80** (-18.7 %) | 42.10 → **31.78** (-24.5 %) | 65.42 → **47.67** (-27.1 %) |
| IQ3_S | 17408×5120 | 49.28 → **40.08** (-18.7 %) | 70.65 → **52.26** (-26.0 %) | 111.52 → **80.31** (-28.0 %) |
| IQ3_S | 5120×17408 | 49.80 → **40.67** (-18.3 %) | 69.59 → **52.56** (-24.5 %) | 114.15 → **83.41** (-26.9 %) |
| IQ2_S | 10240×5120 | 29.75 → **25.02** (-15.9 %) | 40.83 → **33.29** (-18.5 %) | 64.84 → **51.77** (-20.2 %) |
| IQ2_S | 17408×5120 | 47.53 → **40.36** (-15.1 %) | 68.38 → **54.36** (-20.5 %) | 110.53 → **88.50** (-19.9 %) |
| IQ3_XXS | 10240×5120 | 29.54 → **26.86** (-9.1 %) | 40.98 → **34.80** (-15.1 %) | 64.58 → **52.78** (-18.3 %) |
| IQ3_XXS | 17408×5120 | 47.88 → **43.54** (-9.1 %) | 67.48 → **56.46** (-16.3 %) | 109.91 → **87.82** (-20.1 %) |

us/call, one row → two rows; `n = 1` is flat in every row (e.g. IQ3_S 10240×5120 23.93 → 23.88), which is the
non-vacuity control: the rule is gated on `ncols_dst >= 2`.  IQ3_XXS is the weakest of the three — its dot product is
the most expensive, so the weight-row traffic is a smaller share of the launch.

## 2. Bit-identity

* `test-logits-width-probe`, `RS=0`, `KV=f16`, the UD-IQ3_S 27B: **worst maxdiff 0** at P = 8 / 32 / 1024 in the
  two-row build (and 0 in the one-row build), i.e. W = 1..8 logits are width-pure.
* Same-seed greedy text (`--seed 42 --temp 0 --single-turn --no-display-prompt`, no `-lv`), one-row vs two-row build:
  the short prompt reads `142 chars sha=37d23b4253ec` in both, the 900-byte prose prompt `262 chars sha=746d616a4ee9`
  in both, and the merged MTP model plain reads `141 chars sha=d01f4cd4167a` in both.
* MTP draft acceptance counts are **identical** in both builds: `16/22` at `n_max 2`, `20/28` at `n_max 4` (mean
  accepted length 3.86 at `n_max 4`), which is the sharpest per-token oracle available without a byte compare.
* Plain == draft-mtp on the merged model in both builds (`d01f4cd4167a`), the speculator purity point.
* `test-backend-ops test -b ROCm0 -o MUL_MAT` over the new shapes (3 types × 3 shapes × n = 1..8) against the CPU
  backend: **72/72 OK**.

## 3. End-to-end (interleaved arms, one measurement at a time)

`llama-batched-bench`, UD-IQ3_S, `-ctk q8_0 -ctv q8_0 -npp 16 -ntg 32 -npl 1,2,4,8`, 3 rounds — S_TG t/s:

| B | one row (control) | two rows | Δ |
|---|---|---|---|
| 1 | 52.88 / 52.88 / 52.83 | 52.83 / 52.83 (+ a 49.63 first-run outlier) | flat |
| 2 | 94.75 / 94.52 / 94.65 | 96.56 / 96.39 | **+1.9 %** |
| 4 | 153.25 / 152.93 / 152.96 | 166.00 / 165.92 | **+8.4 %** |
| 8 | 202.83 / 202.69 / 202.53 | 224.16 / 227.02 | **+10.4..12.0 %** |

MTP decode, GQS-RCO-IQ3_S-mtp, `--spec-type draft-mtp`, `-n 400`, 3 alternating rounds — Generation t/s:

| `n_max` (verify width) | one row | two rows | Δ |
|---|---|---|---|
| 2 (3) | 82.4 / 82.6 / 82.5 | 85.0 / 84.2 / 84.7 | **+2.5 %** |
| 4 (5) | 99.2 / 99.0 / 98.6 | 105.4 / 105.3 / 105.2 | **+6.5 %** |

Controls unchanged: `llama-bench` tg128 54.70-54.81 vs 54.60 (n = 1 path), pp512 1127.9 vs 1127.7.

## 4. Census (the non-vacuity line the review added)

`GGML_MMVQ_RDNA3_TWO_ROWS_TRACE=1`, `-lv 4`, one MTP run on the merged 27B IQ3_S model — one line per process per
shape, `MMVQ_RDNA3_WEIGHT_RPB type=.. nrows=.. cols=.. K=.. rpb=2`, covering IQ3_S / IQ3_XXS / IQ2_S (and the model's
Q4_K/Q5_K/Q6_K/IQ4_XS tensors, which the rule already covered).  Printed counts and the exact lines are in the WORKLOG
entry (`261205.005`).  Without this line a build whose rule stopped firing is indistinguishable from one that runs it.

## 5. Reproduce

```bash
# op level (needs the temporary make_test_cases_perf() entries described in §1)
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/test-backend-ops perf -b ROCm0 -o MUL_MAT -p 'type_a=(iq3_s|iq3_xxs|iq2_s)'
# width purity
HIP_VISIBLE_DEVICES=0 ROCBLAS_USE_HIPBLASLT=0 RS=0 ./build-rocm/bin/test-logits-width-probe \
  /llm/models/Qwen3.8/27B/IQ3_S/Qwen3.8-27B-UD-IQ3_S.gguf ../llama-cpp-rdna-boosts/prompts/prose-rdna-boosts.txt 1024 512
# verify widths
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-batched-bench -m <UD-IQ3_S> -ngl 99 -t 8 -ctk q8_0 -ctv q8_0 \
  -npp 16 -ntg 32 -npl 1,2,4,8
# MTP (in-model head: no -md)
HIP_VISIBLE_DEVICES=0 ./build-rocm/bin/llama-cli -m <GQS-RCO-IQ3_S-mtp> -ngl 99 -t 8 --spec-type draft-mtp \
  --spec-draft-n-max 4 -p "The capital of France is" -n 400 --seed 42 --temp 0 --no-display-prompt --single-turn
```

Never run two of these at once: the two arms' processes on one 24 GiB card OOM (a 12 GiB model each), and that OOM
looks like a change-specific abort — it happened once during this measurement and is why the plain-on-merged-model arm
was re-run alone.
