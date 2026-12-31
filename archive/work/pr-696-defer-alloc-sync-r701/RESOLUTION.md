# PR #696 resolution -- opt-in `-sm layer` multi-device alloc-sync deferral (r705, 2026-12-30)

**Outcome:** accepted and integrated into existing block `0019` (`ggml/src/ggml-backend.cpp`), shipped **opt-in,
default OFF** (`GGML_SCHED_DEFER_ALLOC_SYNC=1`).  No block added, renumbered or retired; `0300` tree unchanged;
one new environment variable and one new `TODO` (#512).  PR #696 (`@briansp2020`, branch
`wip/defer-alloc-sync-r701`) was merged into `main` (`b4e71d35`) for the formal merged-PR acknowledgement, then
the submission directory was moved whole here (no stub).

## What the PR proposed

`GGML_SCHED_DEFER_ALLOC_SYNC=1` (opt-in, default off) makes `ggml_backend_sched_alloc_splits()` skip the full
multi-device synchronize when `buffers_grown == false` and the scheduler is not Meta (`-sm layer`), so device 0
can start ubatch N+1 while device 1 finishes ubatch N.  The two blocking split-input copy fallbacks in
`ggml_backend_sched_copy_input()` synchronize their whole destination backend instead of only the current
copy-slot event.  The PR measured 2x R9700 gfx1201/ROCm 10.2 Flash-Next IQ3_XXS `-sm layer -ub 2048 -b 2048
-c 131072`: pp 8K/31K/100K +19/+22/+21 %, decode 70.1 -> 68.8 t/s at 8K (-1-2 %), greedy text identical, no
faults.  It explicitly disclosed that 3 GPUs, other models, several slots and experts in RAM were untested.

## Independent assessment (ROCm 10.2; gfx1201 `soar`, gfx1100 `fingon`, gfx1151 `halo`)

The 2-GPU claims reproduce and the patch applies cleanly to r704.  Measured (pins `ROCBLAS_USE_HIPBLASLT=0
MOE_EXPERT_HEATMAP=load`, interleaved):

- **2x R9700, `-sm layer`**: Flash-Next IQ3_XXS `-b/-ub 2048 -c 131072` `llama-bench -p 8192 -n 128`: pp8192
  2346.75/2361.59 -> **2921.67/2932.00 t/s (+24 %)**; tg128 51.00/50.99 -> 49.88/49.85 (-2.2 %); greedy
  8K/31K/100K identical (`b2942a391920` / `4e8c5b3d4d89` / `acd9f217ea61`), no faults.  Dense Qwen3.8-27B Q8_0:
  pp8192 1890.40/1878.21 -> **2492.83/2503.74 (+32 %)**, tg128 18.98 -> 18.85.  Qwen4-35B-A3B UD-Q4_K_XL
  `-ncmoe 40`: pp3141.8 -> **3789.3 (+21 %)**, tg flat, text identical.
- **3x R9700, `-sm layer`** (the untested case the PR asked about): Flash-Next IQ3_XXS pp8192 2478.34/2495.70
  -> 2560.39/2572.34 (+3 %), but tg128 **48.27 -> 38.43/40.07 t/s (-17..-20 %)** (`llama-cli` 8K decode
  46.2 -> 38.5); greedy text identical on 8K/31K/100K and no GPU faults.  Dense 27B: pp +8 %, tg -1 %; Qwen4
  host experts: pp +3 %, tg flat.
- **`-sm tensor` / 1 device inert**: gate 95's census is absent on both and the text is unchanged.

The 3-GPU decode regression is reported to the contributor and filed as `TODO` #512 (fix for 3+ devices or gate
to 2 devices; the full-backend sync in the two `copy_input` fallbacks is the prime suspect).

## Adaptations made during integration

- Shipped **opt-in default OFF** per the maintainer's decision (the bypassed wait is the multi-device race
  guard; the usual default-on policy flip is deliberately not taken until #512 is resolved).
- Gated the two `copy_input` full-backend synchronizations on a scheduler flag set only when the skip actually
  ran, so one device and `-sm tensor` are truly unchanged (the submitted patch changed them whenever the env
  was set).
- Used `GGML_ENV_STR` and added a one-time `-lv 4` activation census naming the async device count; added gate
  95 `scripts/gate-sched-defer-alloc.sh` and docs `ENVIRONMENT.md`/`DIAGNOSTIC.md` §84.
- Also fixed `scripts/gate-sched-prefetch.sh`'s `KEEPOUT` default expansion (a literal `(mktemp -d)` directory
  name), which the validation run hit.
- See `benchmarks/2026-12-30-pr696-defer-alloc-sync.md` for the full measurement and validation record.

## Submission files preserved

* `0001-sched-optionally-do-not-wait-for-every-device-before.patch`
* `README.md`, `logs/speed.txt`
