# `q8ce` 2-rank single exchange — and the `fp8ce` head-to-head that refuted its own direction (PR #493)

**Status: PROMOTED (r504, block `0016`).**  Closed as a campaign; the code, its gate and its records are in the
delivery.  Nothing here is applied by `scripts/apply-all.sh` — this directory is the record.

Contributor: `@zhq445078388` (`yikuaier <445078388@qq.com>`), PR
[#493](https://github.com/stew675/llama-cpp-rdna-boosts/pull/493), branch `wip/q8ce-2rank-single-exchange-r500` on
their fork, payload commit `f2e71b92` under the doubled path `wip/wip/q8ce-2rank-single-exchange-r500/`
(`0001-comm-add-2-rank-single-exchange-fast-path-to-GGML_CU.patch` + `README.md`).  The doubled `wip/wip/` path is
theirs and is left as they wrote it; the material is reproduced here in the form the record needs.

## What was asked, and what came back

The r496 ruling on their PR B asked for a `GGML_CUDA_ALLREDUCE=fp8ce` wire on the copy-engine chain **with** the
Hadamard rotation, graded against the shipped `q8ce` wire.  PR #493 answers that question negatively: their `fp8ce`
(34 B per 32 values, one E4M3 scale per 32-point rotated block) **loses** to `q8ce` at the identical wire width —

| wire (34 B / 32 values) | mean KLD, equal RS+AG | mean KLD, equal single exchange |
|---|---:|---:|
| `fp8ce` + 32-point Hadamard | 0.005115 | 0.002718 |
| `q8ce` (shipped) | **0.001047** | **0.000970** |

— 4.9x and 2.8x worse.  **That closes the `fp8ce` direction as a negative result**, which is worth more than the
feature would have been: E4M3 keeps three mantissa bits and a 32-point rotation does not buy them back, so no tuning
of that wire is going to reach the shipped 8-bit one.

## What was substituted, and why it is right

`q8ce` had no 2-rank single-exchange form, though `ce` has had one since r272 (`TODO` #461).  The general n-rank
phases therefore made a 2-rank reduction pay **two** q8_0 roundings per element (phase 0 quantizes, phase 1b
re-quantizes the reduced chunk) and **two** peer transfers.  The substituted form quantizes each rank's whole
contribution once, moves it in one peer transfer, and both ranks dequantize own + peer and sum in FP32 before one
inverse Hadamard — one rounding, one transfer, and an fp32 sum is commutative, so cross-rank bit-identity holds.
`GGML_CUDA_AR_CE_SINGLE=0` restores the two-phase wire, and `n >= 3` is untouched.

## Measured here, not taken from the PR

2 devices `0,2`, `-sm tensor`, 27B Q8_0, ctx 512 / 10 chunks, `ROCBLAS_USE_HIPBLASLT=0`, every arm repeatable to
6 dp; bases recorded from the **pre-change** build with `scripts/gate-q8ce-single.sh --record`:

| arm | mean KLD | same top p | pp2048 (2 dev) |
|---|---:|---:|---:|
| vs `ce`: `q8ce`, two-phase wire | 0.000583 | 98.196 % | 2511 t/s |
| vs `ce`: `q8ce`, 2-rank single exchange | **0.000569** | **98.549 %** | **2544 t/s** |
| vs its own pre-change `q8ce` base: the patched wire | 0.000564 | 98.235 % | -- |
| vs its own pre-change switch-off base: `AR_CE_SINGLE=0` | -0.000000 | 100.000 % | -- |
| 3-rank `q8ce`, default and switch-off | -0.000000 | 100.000 % | -- |
| default chain / `GGML_CUDA_ALLREDUCE=ce` (2 ranks) | 0.000000 | 100.000 % | 2446 t/s (`ce`) |

**The direction reproduces; the contribution's magnitudes do not.**  Their mean-KLD delta (0.001047 -> 0.000970) is
-7 %; the same change here is -2.4 % (0.000583 -> 0.000569) with +0.35 pp of same-top-p, which *does* match their
+0.31 pp.  Their pp2048 win (+13.4 % standalone, +20.9 % with `MMB_FP8=1`) is not an arithmetic result: a WDDM peer
round trip is a display-driver round trip, which is the same story as their #465/#473/#475 series — the same
mechanism reads +1.3 % over the form it replaces on this line.  Both forms stay **below** the 98.0 % same-top-p
floor, so `q8ce` remains an opt-in approximation and can never be a default.

## What the delivery did with it

* Folded as a **block `0016` amendment**, not block `0002` (the all-reduce layer): the hunk calls
  `ggml_cuda_ar_ce_single_applies()`, which is `0016`'s symbol, so a `0002` placement inverts the closure ratchet.
  `check-block-closure.py` reads **11 before, 11 after**.
* Wrote the instrument the wire never had — **`scripts/gate-q8ce-single.sh`** (no script in `scripts/` had ever
  mentioned `q8ce`): the two forms' KLD against pre-change bases, the `-lv 4` form line as the only non-vacuity
  evidence, 3-rank/default/`ce` bit-identity, and the publishable pp2048 per arm.  The gate FAILS when the form line
  is absent, and it names every base file after the arm it was recorded with (the base arm is part of the point:
  `q8ce` reads 0.000583 against the default chain and 0.000569 against `ce`).
* Records: `INVARIANTS.md` r504, `patches/README.md` 261212.023, `DIAGNOSTIC.md` §6 (the `AR_CE_SINGLE` row now says
  it governs the `q8ce` wire too), `CONTRIBUTORS.md` (PR #493, `register`), `WORKLOG.md` 261212.023, `MANIFESTS.md`
  gate 01.

## The one thing that is owed and could not be measured here

The gate has no arch-specific arm (the form is rank-count gated, not arch gated), so there is no non-RDNA4 arm to
run: `halo` is a single-device APU (no 2-rank split exists there) and `fingon` carries two gfx1100 cards but sits one
release behind the tree this change was cut against.  A gfx1100 2-device arm is therefore **not measured**, and the
change's cross-arch claim is a compile-level one (58 lines of arch-neutral code in `ggml-cuda.cu`).
