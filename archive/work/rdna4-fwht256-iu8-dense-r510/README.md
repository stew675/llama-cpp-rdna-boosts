# `rdna4-fwht256-iu8-dense` — RDNA4 FWHT-256 / signed-int8 dense prefill (contributor PR #497) — PROMOTED at r510

**Status: promoted into block `0006` as a second opt-in arm** (`GGML_CUDA_MMB_I8=1`, default off) at release
`v19-8e821c729-r510`.  The campaign arrived as `wip/rdna4-fwht256-iu8-dense-r504/` in PR #497 and left `wip/`
when it was folded, per the no-stub rule.  The live references are:

| what | where |
|---|---|
| the block note | `patches/README.md` 261213.019 amendment |
| the env contract | `ENVIRONMENT.md` §10.4 |
| the kill switches, census and gate | `DIAGNOSTIC.md` §10.5 |
| the cost-record gate | `scripts/gate-mmb-i8.sh`, `scripts/README.md` |
| the measured record | `benchmarks/2026-12-13-pr497-mmb-i8.md` |
| the contributor | `CONTRIBUTORS.md` (@zhq445078388, PR #497, `register`) |
| the engineering facts | `INVARIANTS.md` r510 |

## What was submitted

PR #497 (`@zhq445078388`, the same contributor as #488/#492, i.e. the author of the E4M3 arm this one sits
beside): one file, `ggml/src/ggml-cuda/mmb.cu`, +669/−12, adding an opt-in dense prefill path that rotates both
operands along `K` with an orthogonal in-register wave32 256-point Walsh-Hadamard transform, quantizes `1x256`
symmetric signed `int8`, and runs RDNA4 `v_wmma_i32_16x16x16_iu8`, plus a fused dense `gate+up+SwiGLU` tile.

Their dissection is the part worth keeping, because it is what makes the arm *decidable* rather than merely
fast (all on `gfx1201`, `Qwen3.8-27B`):

1. block-wise `1x64` E4M3 moved KLD only from 0.0084-0.0107 to 0.0063-0.0093 — E4M3's 3-bit mantissa is the
   floor, whatever the block size;
2. a silicon microbenchmark of the three 16x16x16 WMMA forms: `iu8` 317.7 TOPS, fp8 262.6, f16 174.4;
3. an **exact-integer `1x32` `iu8`** arm (weight error removed) cleared the gate but was VALU-bound at
   92.5 TOPS — *slower than the delivery's default* — and, crucially, still read **98.00 % on `Q8_0`**;
4. a plain per-row `iu8` arm hit 275 TOPS and was destroyed by activation outliers (`Q4_K_M` KLD 0.0289);
5. the submitted arm: `FWHT-256` + `1x256` scaling, one rescale per 256 K-elements.

## What this repo measured, and the verdict

Reproduced on gfx1201 / ROCm 10.2 at ctx 512 / 10 chunks / `-ub 2048`, every arm against the same exact base:
the arm is **8.7x / 8.2x / 3.2x closer to exact than `MMB_FP8`** on `Q8_0` / `Q6_K` / `UD-Q4_K_M`
(0.000833 / 0.000915 / 0.002775 KLD, 97.569 / 98.000 / 97.804 % same-top-p), and it is still under the
`98.0 %` **default** floor at two of three points.  So the verdict is the same shape as #488's, with a better
number: **a documented-lossy opt-in, never a default.**  Their step-3 arm is why "tune it until it clears" was
not offered as a follow-up — with the weight error removed entirely the arm still reads 98.00 %, so the
residual is the 8-bit *activation* quantization and coarser/finer rescaling only trades wall-clock.

Default-path neutrality was measured, not assumed: logits byte-identical to the pre-amendment build, census
silent, every fusion decision unchanged (`benchmarks/2026-12-13-pr497-mmb-i8.md`).

## The re-cut

The submission was cut against `r504` (tree `087e6633`).  It applied to the r510 tree with a one-line offset
(r508's `common-rdna-host.cuh` include moved every line in `mmb.cu` by one) and was folded into **block `0006`
alone**: it adds lines only to `mmb.cu`, and every symbol it introduces is `0006`'s own, so no later block's
hunk moved and `scripts/check-block-closure.py` stays clean.  Reviewed and changed by the delivery:

* the gate (`scripts/gate-mmb-i8.sh`) is new and is a *cost-record* gate, the sibling of `gate-mmb-fp8.sh`;
* two instrument rules the review paid for: read every census field from the `MMB_I8_CENSUS` line and never
  from the whole log (`MMB_CFG` carries its own `glu=1` for the block's fuser, which made `I8_GLU=0` look like
  it had not stood down), and delegate the `--kl-divergence` arms to `gate-prefill-logits.sh` rather than
  keeping a second copy of that instrument;
* the env/diagnostic pair (`ENVIRONMENT.md` §10.4, `DIAGNOSTIC.md` §10.5), which the submission did not carry
  (correctly — a `wip/` campaign does not owe delivery docs).

## What was NOT taken

Nothing was refused.  Two submission numbers are file/platform facts and are recorded as theirs: the `+55.5 %`
`Q4_K_M` row (a pure `Q4_K`+`Q6_K` file; this box's `UD-Q4_K_M` is a dynamic quant this arm routes *more* of,
so the mix moves the delta) and the Windows same-top-p offset.  No `TODO` item was filed: the open question
this campaign raises — whether an int8-WMMA *prefill* tile with per-32 rescales and **no** rotation (integer
arithmetic is exact, so it would not touch purity, only the reduction order) beats the delivery's VALU MMQ — is
a different experiment than this PR and is the maintainer's to schedule.
