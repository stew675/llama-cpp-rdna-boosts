# HANDOVER — start a fresh session here

You are starting the **NemoChonk prefill campaign** for `llama-cpp-rdna-boosts` on `gfx1201` (RDNA4).
This is a self-contained WIP campaign.  Read `README.md` and `PLAN.md` in this directory, then run STEP 0.
Do not use or reference any external engine source code; this is an independent implementation on the
llama.cpp delivery tree.

## Current state

- Campaign branch: `wip/nemochonk-prefill` (this delivery repo).  `main` is untouched.
- Campaign directory: `wip/nemochonk-prefill/` (`README.md`, `PLAN.md`, this handover).
- Nothing is in `patches/`; no block is proposed; no `TODO.md` handle is taken.
- `~/llama.cpp` is at the delivery tree (`build-rocm` is the current build).  Start your own work branch in
  `~/llama.cpp` (for example `wip/nemochonk-prefill`) and never commit WIP code to `main`/delivery patches
  without the maintainer's go-ahead.
- Baseline already recorded (short context): see `README.md` "Baseline already measured".  Key facts:
  - model `/llm/models/NemoChonk/Nano-95B-A7B-Preview/Q8_K_XL/...` is 54 GiB: 47.92 GB of **MXFP4** routed
    experts, dense BF16/F32 trunk, 28 MoE layers, 32 GDP layers, 8 DSA/MQA layers (top_k=2048);
  - `pp8192` default: `-ub 2048` 1,919 tok/s, `-ub 8192` 2,789 tok/s;
  - `pp32768` default: `-ub 2048` 1,748 tok/s, `-ub 8192` 2,480 tok/s;
  - `ROCBLAS_USE_HIPBLASLT=0` (comparison pin only) drops `pp8192 -ub 8192` to 1,412 tok/s because 393 dense
    BF16 tensors take the exact-order FP32-FMA path; `GGML_CUDA_MMB_BF16_LEGACY=1` is lossy and is diagnostic
    only;
  - the 131K/297K baseline is **not yet recorded** — that is STEP 0.

## Reading order

1. `wip/nemochonk-prefill/README.md` — scope, model/box, baseline, rules, priority summary.
2. `wip/nemochonk-prefill/PLAN.md` — STEP 0–7, with oracles and exit criteria.
3. `AGENTS.md` — delivery policy (WIP rules, default-on policy, reporting findings, no new blocks without
   approval; `llama-cli --single-turn`, `timeout`, `HIP_VISIBLE_DEVICES`, no parallel benchmarks).
4. `src/models/nemochonk.cpp`, `src/llama-graph.cpp`, `src/llama-context.cpp`, `ggml/src/ggml-cuda/`
   for the current NemoChonk path; inspect before proposing code.

## First task (STEP 0) — do this before any code

Record the missing measurements and profile, in a new `MEASUREMENTS.md` in this directory:

1. **131K and 297K prompt baseline** with the exact model and production-default flags;
   - `-ngl 99 -ncmoe 40 -fa on -ctk q8_0 -ctv q8_0 -b 8192 -ub 2048` and `-ub 8192`;
   - one arm with `ROCBLAS_USE_HIPBLASLT=0 MOE_EXPERT_HEATMAP=load` as the comparison pin;
   - use a deterministic prompt file/generated token sequence; record its hash/token count;
   - one GPU job at a time, `HIP_VISIBLE_DEVICES=0`, `timeout` on every run, raw logs saved.
2. **Per-op / per-phase profile** at 8K and 32K/131K (`rocprofv3` or the repo's existing tracing recipe):
   attention/mask, indexer/top-k, GDP/recurrent, routed experts, dense/shared/wide-residual, host-expert
   staging copies.
3. **Censuses**: `GGML_SCHED_DEBUG=2` / `-lv 4` on a short prefill, the MoE prefill/staging census lines,
   `MOE_EXPERT_CACHE_MIB`/arena/slots startup lines, and a check of which kernels/splits fire for NemoChonk.
4. **Short same-seed text anchor** (greedy, `llama-cli --single-turn --no-display-prompt --seed 42 --temp 0`,
   pinned `MOE_EXPERT_HEATMAP=load ROCBLAS_USE_HIPBLASLT=0`) so later steps have a text reference.

Then write a short status note at the top of `MEASUREMENTS.md` (or a dated entry in `WORKLOG.md` if you are
recording campaign work in the delivery repo) and proceed to **STEP 1 (sparse top-k attention)** only after
the profile says where the long-context time goes.  Ask the maintainer before changing any delivery block or
default; report findings early.

## First-session prompt (copy/paste)

> Read `wip/nemochonk-prefill/README.md`, `PLAN.md` and `HANDOVER.md` in `~/llama-cpp-rdna-boosts` (branch
> `wip/nemochonk-prefill`).  Start STEP 0 of the NemoChonk prefill campaign on this one-R9700 box: record the
> controlled 131K/297K prefill baseline with the Q8_K_XL model (production default and comparison pin), run
> the per-op/per-phase profile and censuses at 8K/32K/131K, and write `MEASUREMENTS.md` in the campaign
> directory.  Do not write production code or change `patches/` yet; report the profile and proposed STEP 1
> entry point before implementing sparse top-k attention.  Follow the repo hygiene rules: one GPU job at a
> time, `HIP_VISIBLE_DEVICES=0`, `timeout`, `-lv 4` only for census arms, and no external engine source code.
