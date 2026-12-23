# r612 — MoE identity no-split extended to `-sm tensor`

Follow-up to PR #612 / r611.  Baseline arm is `GGML_SCHED_MOE_IDENTITY_NOSPLIT=0`; default arm is the prototype
now folded into blocks `0012` + `0016` + `0019`.  No arithmetic change (canonical prefill-logit `0.000000 /
100.000 %`); the change removes the scheduler's split-input copy and per-layer split boundaries for identity-
resident host-expert tables under `-sm tensor`, with all-or-nothing Meta agreement and stable zero-copy slice
descriptors.  Fused tables are explicitly declined.

All measurements Linux gfx1201 (3 x R9700 / 2 x R9700), ROCm 10.2.0, pins `ROCBLAS_USE_HIPBLASLT=0`,
`MOE_EXPERT_HEATMAP=load`, `--load-mode dio --lazy-mode on --lazy-size 2048` (`dio` used because `mmap` on the
94 GB model thrashed the page cache).  Never run in parallel.

## Flash-Next STEW675-IQ4_NL, 3 x R9700, `-sm tensor -fa on -ctk q8_0 -ctv q8_0`

`llama-bench -p 512 -n 1024 -r 2 -b 2048 -ub 512 --host-experts auto`:

| shape | arm | pp512 t/s | tg1024 t/s | notes |
|---|---|---:|---:|---|
| `-ncmoe 47 -lme auto` | off | 1070.71 ± 12.51 | 62.52 ± 0.11 | ~49 decode splits |
| same | default | 1069.21 ± 5.10 | 62.54 ± 0.18 | 140/141 weights uncopied, graph 3 splits; flat |
| `-ncmoe 10 -lme auto` | off | 1076.16 ± 15.32 | 61.16 ± 0.06 | |
| same | default | 1083.57 ± 15.30 | 65.28 ± 0.12 | +6.7 % tg |

`llama-cli --single-turn --no-display-prompt` greedy text on the `-ncmoe 47` shape: `156 chars sha=83d058e8af9c`
identical across arms (and with `--ignore-eos -n 1000` runs); MTP n3 (`--spec-type draft-mtp --spec-draft-n-max 3
--ignore-eos -n 1024`): off prompt 48.9 / generation 142.7 t/s -> default 48.7 / 148.1 t/s (+3.8 %), identical
`531 chars sha=57d4d45639a6`.  Split-collapse census (`-lv 4`): `MoE identity no-split: 140 routed host weight(s)
uncopied, graph has 3 splits` (vs 49 baseline), `get_ok` identity hits and `takeover=57`, arena 61,100 MiB at
100 % residency.  Early prototype regressions found and fixed during measurement (documented in the blocks):
unstable descriptor pointers caused CUDA-graph property churn; per-token model-callback geometry re-derivation
cost ~7 % decode until cached.

## Qwen3.6-35B-A3B, `-sm tensor`, `llama-bench -p 512 -n 1024 -r 2 -b 2048 -ub 512`

| model / devices / shape | arm | pp512 t/s | tg1024 t/s | notes |
|---|---|---:|---:|---|
| UD-Q4_K_M, 2 x R9700, `-ncmoe 30` | off | 6158.95 ± 351.48 | 104.84 ± 0.08 | |
| same | default | 6202.21 ± 360.19 | 112.31 ± 0.08 | +7.1 % tg |
| Q8_0, 3 x R9700, `-ncmoe 20` | off | 4765.19 ± 213.68 | 100.75 ± 0.27 | |
| same | default | 4696.27 ± 312.83 | 101.41 ± 0.10 | +0.65 % tg (flat) |

UD-Q4_K_M 2-device greedy text `271 chars sha=8d733a56c740` identical across arms.  (UD-Q4_K_M on 3 devices is a
pre-existing degenerate tensor split and refuses at load; the 3-device arm used Q8_0.)

## Verdict

Split collapse confirmed (141/140 routed host weights uncopied; decode graphs drop to ~3 splits).  Decode gain is
shape-dependent and flat-to-positive: +6.7 % (Flash-Next ncmoe 10), +7.1 % (Qwen3.6 2-device), +3.8 % (Flash-Next
MTP n3), +0.65 %/flat (Qwen3.6 3-device Q8_0), flat on Flash-Next ncmoe 47; prefill flat.  No regression remains;
per the maintainer's decision (2026-12-23) it ships default ON under the existing
`GGML_SCHED_MOE_IDENTITY_NOSPLIT` switch.
