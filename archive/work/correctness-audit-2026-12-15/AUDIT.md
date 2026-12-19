# Correctness-divergence audit — 2026-12-15

**Branch:** `correctness-audit-2026-12-15`  
**Base:** `main` at `4c391996` (`v19-8e821c729-r527`)  
**Scope:** documented numeric/correctness divergences only. This is a documentation audit of the
existing records; no kernel was rebuilt, no gate was re-run, and no delivery file was changed.

**Sources inspected:** `AGENTS.md`, `ENVIRONMENT.md`, `DIAGNOSTIC.md`, `GREEDY-PURITY.md`,
`INVARIANTS.md`, `MANIFESTS.md`, `patches/README.md`, `TODO.md`, `benchmarks/`, and the dated
`WORKLOG.md` / `archive/worklog/` records.

---

## 1. Executive summary

The repo does **not** have a binary "bit-identical or opt-in" rule in practice. Its records use five
different classes:

1. **bit-identical** — same arithmetic, proved by text/logit identity or by construction;
2. **gate-passing numeric change** — non-bit-identical but inside the documented prefill-logit limits
   (mean KLD <= 0.005, same-top-p >= 98.0%);
3. **kernel-family switch / reordering** — judged by `gate-prefill-logits.sh --family-switch`
   against a same-kernel `-ub` control, sometimes with `--allow-control-pass`, and allowed to miss
   the absolute limits when the control misses them too;
4. **numeric arm / re-baseline** — e.g. a fused op or precision choice that is documented as its own
   arithmetic, with a reported KLD/anchored arm rather than a hard pass;
5. **lossy opt-in** — a deliberately approximate path kept default-off because it exceeds the limits.

That taxonomy has produced a real gap: **several default-on mechanisms are documented above the
0.005 / 98% limits and are shipped by default** because they were classified as family switches,
re-baselines, or numeric arms rather than as failed gates. The clearest current example is the
Q6_K hc-up fused mixer (`LLAMA_HC_MIX_Q6K`, r514), which is default-on at 0.0225–0.0239 mean KLD /
~93.8% same-top-p and is explicitly recorded as "re-baselined, not gate-passing".

This is not limited to Q6_K. The same audit finds at least these default-on items over the absolute
limits or with an unresolved/conflicting numeric record:

| ID | Mechanism | Default | Documented result | Status |
|---|---|---|---|---|
| A1 | `LLAMA_HC_MIX_Q6K` — Q6_K hc-up fused mixer | **on** (`=0` chain) | KLD 0.0225–0.0239 / 93.8% | Over limits; numeric arm/re-baseline (r514) |
| A2 | `LLAMA_FUSED_HC_MIX` — Q8_0 fused hc mixer | **on** (`=0` chain) | documented 0.0226 / 93.9% on UD-Q4_K_XL (also 0.000000/100% on another class — see §5) | Over limits; older numeric arm |
| A3 | `LLAMA_FUSED_DSV4_HC_PRE` / `_POST` | **on** / **on for Meta (tensor split)** | 0.0132–0.0215 KLD / ~96% (class-dependent) | Over limits; numeric arm/re-baseline |
| A4 | `GGML_CUDA_MOE_KQ_F16` — f16 routed-expert GEMM | **on** since r494 (`=0` int8 MMQ) | default flip A/B 0.024373 / 94.941% at an unconfident point | Over limits at the measured flip point; accepted via control-pass + PPL direction |
| A5 | `LLAMA_SEQPAR` — sequence-parallel prefill | **on** (Linux/non-Windows; off Windows) | 0.014184 / 96.373% with default BF16 gather wire | Over limits; family switch/control-pass + documented wire trade |
| A6 | `GGML_CUDA_MMB_TINY_BF16_XH` / `GGML_CUDA_MMB_BF16_DENSE` | **on** in RDNA4 pinned mode (`ROCBLAS_USE_HIPBLASLT=0`) | TINY_BF16_XH 0.014143 / 96.402%; pinned family switch 0.013781 / 96.427% | Over limits; pinned-mode family switch |
| A7 | `GGML_CUDA_MMB_ROUTED` | **off** on RDNA3_0/RDNA4, **on** elsewhere | IQ4_XS MoE point 0.007396 / 96.667% (over limits; no worse than control) | Conditional default-on |

The repo also contains **properly default-off** lossy/numeric arms, including `GGML_CUDA_MMB_FP8`,
`GGML_CUDA_MMB_I8`, `GGML_CUDA_ALLREDUCE=q8ce`, `GGML_CUDA_MOE_KQ_F16_IQ`, and
`GGML_CUDA_MMB_HC16`. `DIAGNOSTIC.md` records the policy for the last one as a divergent-numerics
feature never being a default. That policy is directly contradicted by A1–A7.

**Bottom line:** these divergences did not go unseen by every instrument. The gates and records
measure them, but the classification (`--family-switch --allow-control-pass`, `re-baseline`,
"reported" hc arms, anchored numeric arms) lets them ship default-on. The automated review failed to
treat "over the absolute limits" as a blocker once that classification was applied.

---

## 2. The documented policy baseline

- **Prefill-logit limits** (`benchmarks/prefill-logit-methodology.md`): mean KLD `<= 0.005` and
  same-top-p `>= 98.0%`. The methodology also states that a default-on approximate path is allowed
  only when the exact-fallback A/B passes those thresholds; otherwise it stays opt-in.
- **Purity invariants** (`GREEDY-PURITY.md`): purity outranks raw non-MTP throughput; a prefill-logit
  shift is a purity failure even when decode text is clean; "bit-identical to stock" is a
  reproducibility requirement, not a correctness claim.
- **Family switches** (`GREEDY-PURITY.md` §46): a kernel-family switch may be judged at a calibrated
  point against a same-kernel control, with `--family-switch --allow-control-pass`. This is intended
  for reorderings where the absolute limits are missed by *every* reordering at that point.
- **Default-on policy** (`AGENTS.md`): a beneficial feature that passes the relevant gates is enabled
  by default; env vars exist to disable it. The default-on policy and the divergent-numerics-never-
  default rule in `DIAGNOSTIC.md` §10.2 are the two statements the Tier A findings test.

A numeric change is therefore only a genuine policy violation if it is an approximation/lossy arm
under the "never default" rule, or if a default-on change fails the gate that owns its class. The
audit will show that several current defaults sit in the gap between those two statements.

---

## 3. Findings register

### 3.1 Tier A — default-on, documented outside the absolute limits

#### A1. `LLAMA_HC_MIX_Q6K` — Q6_K hc-up fused mixer (r514, PR #516)

- **Default:** on (`LLAMA_HC_MIX_Q6K` unset or `1`); `=0` keeps the unfused chain. Confirmed in
  `patches/0012-...patch`: the static initializer returns true when the env is unset.
- **Reach:** Qwen4-35B-A3B `UD-IQ4_XS` shape — Q8_0 down/inject, Q6_K up at low rank 256, weights in
  GPU buffers, `nt <= 8`; prefill `ub > 8` stays the exact chain.
- **Documented result:** at `ub = 8`, mean KLD 0.022543 / 93.817% (gfx1201), 0.023572 / 93.836%
  (gfx1100), 0.023945 / 93.824% (gfx1151), over the 0.005 / 98% limits. PPL stock -> fused:
  7.1738 -> 7.2054 (gfx1201, worse), 7.2054 -> 7.1888 (gfx1100), 7.1932 -> 7.1863 (gfx1151).
  Width probe W=1..8 maxdiff 0.
- **Record:** `DIAGNOSTIC.md` §59, `GREEDY-PURITY.md` §123, `INVARIANTS.md` r514,
  `patches/README.md` 261214.001, `benchmarks/2026-12-14-hc-mix-q6k-up.md`. The record itself calls
  it a **numeric arm / re-baseline, not gate-passing**.
- **Verdict:** the direct trigger for this audit. Default-on over-limit numeric arm.

#### A2. `LLAMA_FUSED_HC_MIX` — Q8_0 fused hc mixer

- **Default:** `cparams.fused_hc_mix = true` in the delivered graph builder (`patches/0012`); the
  env var overrides it. `LLAMA_FUSED_HC_COMBINE` is also default true; the combine op itself is
  recorded exact on the tested classes, while the mixer is the numeric arm.
- **Documented result:** `GREEDY-PURITY.md` §123 and `DIAGNOSTIC.md` §59 cite the shipped Q8_0 fused
  mixer at **0.0226 / 93.9%** against its chain on `UD-Q4_K_XL`. `GREEDY-PURITY.md` §61 also records
  the fused mixer's inject half as rounding-level (0.000000 / 100%) against the chain on the
  BF16-hc class while still flipping a greedy near-tie on a tensor split. The two point/class
  numbers are not reconciled in the docs (see §5).
- **Record:** r148/issue #228, r309 (`TODO` #341), `GREEDY-PURITY.md` §61/§123, `INVARIANTS.md`
  r309/r328, `ENVIRONMENT.md` §7.4.
- **Verdict:** default-on numeric arm of the same class as A1. If A1 is a mistake, this older
  shipped default needs the same decision, not just the Q6_K one.

#### A3. `LLAMA_FUSED_DSV4_HC_PRE` / `LLAMA_FUSED_DSV4_HC_POST`

- **Default:** `cparams.fused_dsv4_hc_pre = true`; `cparams.fused_dsv4_hc_post = meta_split_active`
  (on when a Meta/tensor-split device is present, off on one device / `-sm layer`). Both env-
  overridable. Source: `patches/0012` (`fused_dsv4_hc_pre`, `fused_dsv4_hc_post`).
- **Documented result:**
  - `GREEDY-PURITY.md` §61 / `WORKLOG` 261027.007–008: default `DSV4_HC_PRE` against its F32 chain on
    Flash-Next `IQ4_NL` reads **0.021542 / 95.814%** at the standard 40-chunk point and
    **0.027936 / 96.471%** at 10 chunks.
  - `INVARIANTS.md` r309 / `WORKLOG` 261121.001: the pre/post pair on the BF16-hc class is a
    documented re-baseline at **0.013217 / 96.392%** and **0.013198 / 96.186%**, and
    **0.015568 / 96.451%** over 20 x 512 wikitext.
  - `scripts/gate-hc-fusions.sh` treats `dsv4_pre_chain` and `dsv4_post_op` as **reported** arms,
    not hard byte-identity arms (`WORKLOG` 261027.008); the gate prints their KLD and fails only on
    a change in their divergence, not on being over the absolute limits.
- **Record:** `GREEDY-PURITY.md` §61, `INVARIANTS.md` r157/r309/r328, `MANIFESTS.md` gate 9,
  `WORKLOG` 261027.008 / 261121.001.
- **Verdict:** default-on numeric arms over limits on the classes they reach; the split-dependent
  `POST` default also means the default arithmetic changes with split mode.

#### A4. `GGML_CUDA_MOE_KQ_F16` — routed-expert f16 GEMM default (r494, PR #486)

- **Default:** unset = **on** since r494; `=0` restores the pre-r494 int8 MMQ chain. The f16 kernel
  and fusion are RDNA4-only; the worklog records them inert on gfx1151/gfx1100 (`f16=0` census).
- **Documented result:**
  - The four submitted hunks are bit-identical: greedy text unchanged in both configurations, and
    the r494 benchmark records `gate-prefill-logits` `-0.000000 / 100.000%` for the hunks.
  - The **default flip** is different: `WORKLOG` 261212.001 records
    `gate-prefill-logits.sh --ab "GGML_CUDA_MOE_KQ_F16=0" --family-switch --allow-control-pass`
    at **0.024373 / 94.941%**, against a same-kernel `-ub` control of **0.028083 / 93.882%**, at a
    point with base PPL **8.04**, explicitly called an unconfident point in the record.
  - PPL direction: 6.4835 (f16) vs 6.5028 (int8) on Qwen4-35B-A3B UD-Q4_K_XL wikitext, delta 0.019
    inside the ±0.17 standard error; the record calls it "not worse, closer to f32 by construction",
    not a measured accuracy win.
  - Cross-build MTP four-axis texts differ at every axis; only within-build purity and flat decode
    rate are decidable (`WORKLOG` 261212.001).
- **Record:** `INVARIANTS.md` r494, `DIAGNOSTIC.md` §53, `ENVIRONMENT.md` §53, `benchmarks/r494-...`,
  `WORKLOG` 261212.001.
- **Verdict:** default-on value-changing kernel accepted via `--family-switch --allow-control-pass` +
  construction/PPL direction, not by an absolute-limit pass. The only KLD point in the record is over
  the limits and explicitly unconfident. This is a second major "judgement call" default that the
  audit flags for a confident-point re-measurement.

#### A5. `LLAMA_SEQPAR` — sequence-parallel prefill (r291/r485)

- **Default:** on Linux and every non-Windows platform; off on `_WIN32`; `LLAMA_SEQPAR=0` off. The
  default gather wire is BF16 (`LLAMA_SEQPAR_GATHER_BF16` default 1); F32 wire is `=0`.
- **Documented result:** on the family-switch point (Flash-Next GSQ-RCO IQ3_XXS, 2 devices
  `-sm tensor`, `-ncmoe 47 -ot per_layer_token_embd.*=CPU`, `ROCBLAS_USE_HIPBLASLT=0`):
  - default BF16 wire: **0.014184 / 96.373%**;
  - same-kernel `-ub 256` control: **0.013587 / 96.225%**;
  - F32 wire: 0.010644 / 96.833% but **-2.1%** against the default chain where the gather bytes are
    the cost;
  - 3-device arm: 0.014133 / 96.147% vs control 0.013662 / 96.235%.
  The record explicitly says the feature misses the absolute limits, is 4% above the control on KLD
  (better on top-p), and "can never be quoted as rounding-level"; the BF16 wire is a documented
  trade because the F32 wire loses ~2% throughput.
- **Record:** `GREEDY-PURITY.md` §92, `INVARIANTS.md` r291/r485, `ENVIRONMENT.md` §21,
  `benchmarks/2026-11-15-seqpar.md`.
- **Verdict:** default-on family switch + lossy default wire, over absolute limits; accepted as a
  documented trade. This is the strongest counterexample to a strict "lossy must never be default"
  statement if accepted deliberately.

#### A6. `GGML_CUDA_MMB_TINY_BF16_XH` and the pinned-mode BF16 dense family switch

- **Default:** `GGML_CUDA_MMB_TINY_BF16_XH` is **on**; `GGML_CUDA_MMB_BF16_DENSE` is **on** on RDNA4
  while `ROCBLAS_USE_HIPBLASLT=0` (the determinism pin), and can be forced otherwise with `=1`.
- **Documented result:** r336:
  - `TINY_BF16_XH` alone moves numerics to **0.014143 / 96.402%** against the F32-read arm, because
    it reads the BF16 copy of the activation; the other three pieces (`SMALL_TILE`,
    `PRODUCER_BF16`, `HC16` reverted slot write) are bit-identical.
  - The pinned-mode family switch as a whole reads **0.013781 / 96.427%** vs r334-pinned; r334 and
    r336 default-vs-pinned pairs read 0.015033 / 96.24% and 0.014772 / 96.41%.
  - Docs say to judge it with the prefill-logit gate, not a text diff, and treat it as a
    pinned-mode family switch.
- **Record:** `INVARIANTS.md` r336, `DIAGNOSTIC.md` §10.2, `ENVIRONMENT.md` §10.2.
- **Verdict:** conditional default-on numeric divergence over limits whenever the user sets the
  determinism pin. Note that `DIAGNOSTIC.md` §10.2 also has `GGML_CUDA_MMB_HC16` default **off** with
  the explicit rationale that a divergent-numerics feature is never a default — a direct
  inconsistency with this on-by-default BF16 activation read.

#### A7. `GGML_CUDA_MMB_ROUTED` (conditional)

- **Default:** `0` on RDNA3_0 and RDNA4, `1` elsewhere (r376). So on other HIP arches the routed MoE
  prefill path is on unless overridden.
- **Documented result:** the RDNA3_0 IQ4_XS MoE point (where it was turned off) reads
  **0.007396 / 96.667%** (over 0.005 / 98%) against a same-kernel `-ub 256` control of
  0.010867 / 93.333%; on IQ4_NL it reads 0.001836 / 99.216% and the text is unchanged. It is a
  kernel-family switch; `GGML_CUDA_MMB_ROUTED=1` reads 0.000001 / 100.000% against the r375 base.
- **Record:** `INVARIANTS.md` r376, `DIAGNOSTIC.md` §10.1, `GREEDY-PURITY.md` §46.
- **Verdict:** conditional default-on over-limit family switch wherever the `1` default applies;
  the RDNA3_0/RDNA4 default of 0 is the correct direction for the measured loss.

---

### 3.2 Tier B — default-on, non-bit-identical, but inside the limits or explicitly a calibrated/exact family switch

These are not "mistakes" on the same footing as Tier A, but they are part of the documented
divergence surface and should be visible in the audit.

| ID | Mechanism / switch | Default | Evidence | Status |
|---|---|---|---|---|
| B1 | `GGML_CUDA_GDN_CHUNKED_BF16` (RDNA3/RDNA4) | **on** (`=0` fp32 chunked) | After the r30 bug fix (issue #113): 0.000707 / 98.8% gfx1201, 0.000052 / 99.7% gfx1100, 0.000150 / 99.7% gfx1151 vs fp32 chunked; within limits. Pre-r30 it caused 0.03–0.62 KLD due an `A_sc` indexing alias with multi-sequence batches, found and fixed. | Default-on, near-lossless, passes limits. |
| B2 | `GGML_CUDA_RDNA4_CUBLAS_KQUANT` (route `Q4_K`/`Q6_K` at `ne11 >= 1536` to BF16 hipBLASLt) | **on** RDNA4 | KLD 0.000486 / 99.022% vs MMQ base at the measured point, same-kernel control 0.000392 / 99.316%; greedy text identical route-on/off at `-ub 512` and `-ub 2048`; `test-logits-width-probe` worst maxdiff 0; `MUL_MAT` op tests pass. | Default-on route, inside limits at its point; type/line-specific (r483). |
| B3 | Default all-reduce wire (`GGML_CUDA_ALLREDUCE=auto` internal pipeline / CE; mixed-arch `mixedce`; `GGML_CUDA_AR_LARGE_KERNEL`) | **auto**; mixedce BF16 wire default; `AR_LARGE_KERNEL` on in its reach | Internal pipeline BF16-round-trips and is not bit-identical to NCCL (`GREEDY-PURITY` §11); mixedce BF16 wire KLD 0.000460 vs FP32 wire (FP32 wire costs -17% prefill); `AR_LARGE_KERNEL` 2-rank bit-identical, 3-rank 0.000040 / 100%. `q8ce` lossy 8-bit wire is opt-in. | Default-on precision reduction, inside limits; `q8ce` correctly opt-in. |
| B4 | `GGML_CUDA_MMF32` (own exact F32 skinny GEMM) | **on** RDNA4/RDNA3_5; off RDNA3 | Exact F32, deterministic fixed tree. Family-switch A/B: wikitext 0.005787 / 96.480% vs control 0.006017 / 96.588%; in-domain 0.014646 / 98.045% vs control 0.018100 / 97.808% — both miss absolute limits at their points; op NMSE 6.1e-14 vs rocBLAS 6.9e-13 against CPU, threshold 5e-4. | Default-on exact reordering, accepted by §46/§47 family-switch protocol. |
| B5 | FA WMMA/band family switches (`GGML_HIP_FA_BAND_WMMA_H128/H256` auto; RDNA3_0 head-256/head-512 WMMA rows; `GGML_CUDA_FA_RDNA3_WMMA_512`) | **auto/on** where their gates allow | §46 calibrated point: head-512 0.001778 / 98.967% (PASS), head-256 0.005994 / 98.324% (KLD over limit), whole set 0.006150 / 98.227%; unconfident wikitext head-512 0.029285 / 92.588% vs same-kernel control. | Default-on kernel-family switches, §46 calibrated control. |
| B6 | `GGML_CUDA_FA_TILE_GQA6_FOLD` (RDNA3_0, head 256/256, GQA 6, q8_0 K/V, `n_q <= 8`) | **on** RDNA3_0 | Not bit-identical by construction; measured KLD 0.000000 / 100.000% at decode width, text unchanged in all measured cells (gfx1100/gfx1201). | Default-on, measured zero at its width; gate 50. |
| B7 | RDNA3_0 dense Q5_K VDR-4 and Q6_K/RDNA3_0 head-256 row build defaults | **on** with build-time escapes | r405: not bit-identical (association/partition change); greedy text moves once on some prompts; escapes `-DGGML_HIP_RDNA3_Q5K_DENSE_VDR2` and `-DGGML_HIP_FA_RDNA3_Q256_REG`. | Default-on re-baselines with reproducibility escape; not a quality-loss claim. |
| B8 | `GGML_CUDA_MMB_Q80_I8` (Q8_0 exact INT8-WMMA dense) and `GGML_CUDA_MOE_KQ_I8_IQ` (exact integer IQ routed) | **on** | Both bit-identical to stock MMQ on the prefill-logit gate: 0.000000 / 100.000%; one greedy text across switch arms. | Exact controls — not divergences; listed to delimit the class. |

**Also recorded but not a numeric divergence:** `GGML_CUDA_MOE_KQ_F16_GLU` (triple fusion) and the
MMB f32split/J tile rules are bit-identical by construction/measurement; `GGML_CUDA_MMB_BF16_DENSE`
is Tier A's pinned family switch; `GGML_CUDA_FA_RDNA3_WMMA_512` is in B5.

---

### 3.3 Tier C — default-off / opt-in arms (the policy working as intended)

| ID | Mechanism / switch | Default | Documented cost | Note |
|---|---|---|---|---|
| C1 | `GGML_CUDA_MMB_FP8` | **off** (`=1` opt-in) | KLD 0.0084–0.0103 / 92.4–93.8% on 27B rows; 0.047–0.049 / ~88% on MoE; 0.0066 / 94.6% phi-4; exceeds limits. | Deliberately lossy; never default. |
| C2 | `GGML_CUDA_MMB_I8` | **off** (`=1` opt-in) | 0.000833–0.002775 / 97.57–98.00% on 27B rows; 0.030049 / 93.098% on 35B MoE; still fails 98% floor at measured points. | Second lossy opt-in; never default. |
| C3 | `GGML_CUDA_ALLREDUCE=q8ce` | **off** (not default; opt-in by name) | lossy 8-bit wire; ~0.000569–0.000583 KLD vs `ce`; docs call it an approximation. | Correctly opt-in; see doc contradiction §5. |
| C4 | `GGML_CUDA_MOE_KQ_F16_IQ` | **off** (r505; `=1` opt-in) | KLD 0.022948 / 96.235%, PPL 2.7355 vs 2.7238 (no closer to f32); over limits. | Correctly opt-in; explicitly kept out of the r494 default flip. |
| C5 | `GGML_CUDA_MMB_HC16` | **off** every arch | KLD 0.015575 / 95.259% vs F32 chain on pinned point; measured to be one RNE rounding; +4.4% prompt eval at 73k tokens. | Explicitly cites the rule that a divergent-numerics feature is never default — the contrast with A6. |
| C6 | `GGML_CUDA_WMMA_MMVQ` / `--wmma-verify` | **off** | Same real number, different accumulation order (~3.2e-7 relative); greedy text moves; breaks W=1 vs verify-width purity. | Correctly opt-in; width-split purity exception. |
| C7 | `GGML_CUDA_RMS_NORM_VEC=1` | **off** | float4 reduction is a reduction-order change; ~0.0005 KLD, MTP acceptance moved; default is strided. | Correctly opt-in. |
| C8 | `GGML_CUDA_ENABLE_RDNA3_5_SINGLE_TOKEN_FUSIONS=1` (`-of rdna35-single-token-fuse`) | **off** | Documented not decode/verify bit-identical; oracle is that greedy text moves. | Correctly opt-in. |
| C9 | `LLAMA_TP_FFN_EVEN=1` (`-of tp-ffn-even`) | **off** | Family switch: 0.013963 / 96.467% vs control 0.015248 / 96.516%, over limits, but no-worse-than-control; +7% decode on the affected 2-device shape. | Correctly opt-in because it is a reduction-order change. |
| C10 | `LLAMA_KV_ROWS_DISABLE=0` / rows form (upstream var) | **rows off** (delivery default dense mask) | Measured loss at every shape reachable (issue #365); opt-in only. | Correctly off; not purely numeric but correctness/speed policy. |
| C11 | `GGML_CUDA_MMB_ROUTED=1` on RDNA3_0/RDNA4 | **off** there (on elsewhere; see A7) | 0.007396 / 96.667% on IQ4_XS, a loss on that arch/type; restore opt-in. | The on-default-elsewhere part is A7. |

Additional default-off numeric opt-ins documented elsewhere: `LLAMA_QSA_PREFILL_POOL=1` (measured
0.0040/0.0055/0.0061 KLD vs chain at 8192 ctx; later fixed to 0.000000 by r462 but still not a
default), `GGML_CUDA_HC_NT_STORE=1` (bit-identical, accepted off), `GGML_CUDA_MMB_HC16=1`,
`GGML_CUDA_MMB_FP8/I8`, and the `GGML_HIP_*` RDNA3_0 escapes.

---

## 4. Process / gate observations — why these shipped

1. **The canonical release gate does not reach most of these models.** The default
   `gate-prefill-logits.sh` point is dense Qwen3.8-27B Q8_0, f16 KV. It never builds qwen4exp's
   hc mixer, never runs the Q6_K/Q8_0 hc-up path, never runs DSV4 HC pre/post, and never runs the
   RDNA4 routed rowwise f16 kernel. The reaching points are feature gates (`gate-hc-fusions.sh`,
   per-feature `--ab` points), which can classify the result as a reported/numeric arm.
2. **`--family-switch --allow-control-pass` turns an over-limit change into a pass.** This is
   legitimate for a kernel-family reorder (the control itself misses the absolute limits), but it
   was also used for **`GGML_CUDA_MOE_KQ_F16`** (a default-on value-changing kernel) at a point with
   base PPL 8.04 and for `LLAMA_SEQPAR`; the documented output then reads "PASS" even though the
   absolute KLD/top-p limits are missed.
3. **`gate-hc-fusions.sh` grades numeric arms as reported/anchored, not hard.** DSV4 pre/post and
   the fused hc mixer are explicitly non-hard arms (`WORKLOG` 261027.008, r309/r328). That is
   documented, but it means the release gate can go green on a default whose own recorded KLD is
   over the limits.
4. **Re-baselining moves the reference instead of resolving the failure.** A default-on value change
   causes the prefill-logit base to be re-recorded from the new default (r494 did this for the
   canonical 35B point). A later run against that base reads 0.000000 and can look green; only the
   old -> new divergence record preserves the actual cost. The r494 benchmark's purity table shows
   0.000000 / 100% for the submitted hunks while the worklog records 0.024373 / 94.941% for the
   default flip; a reader who sees only the first table misses the flip's cost.
5. **Two documented policy statements conflict.** `AGENTS.md`'s default-on policy says beneficial
   features ship on after gate; `DIAGNOSTIC.md` §10.2 (`GGML_CUDA_MMB_HC16`) records that a
   divergent-numerics feature is never a default. Tier A mechanisms were decided under the first
   interpretation (or under a re-baseline/family-switch exception) while A6/C5 show the second is
   still applied to another BF16-activation arm.

---

## 5. Documentation contradictions / open questions found by the audit

These are not code findings; they are record-quality findings that make the audit harder and can
hide a regression:

1. **DSV4 HC pre/post numbers do not agree across records.**
   - `GREEDY-PURITY.md` §61 / `WORKLOG` 261027.008: `DSV4_HC_PRE` vs F32 chain on Flash-Next `IQ4_NL`
     is 0.021542 / 95.814% (40 chunks) and 0.027936 / 96.471% (10 chunks).
   - `INVARIANTS.md` r309 / `WORKLOG` 261121.001: pre/post pair on BF16-hc is 0.013217 / 96.392% and
     0.013198 / 96.186%; 0.015568 / 96.451% over 20 x 512 wikitext.
   - Both are labelled numeric arms/re-baselines; the audit cannot tell which point is the shipped
     default cost for which class. Needs one table by (model class, point, arm).
2. **Q8_0 fused mixer numbers are reported two ways.** `GREEDY-PURITY.md` §123 and
   `DIAGNOSTIC.md` §59 cite **0.0226 / 93.9%** against its chain on `UD-Q4_K_XL`; `GREEDY-PURITY.md`
   §61 / r309 record the mixer op as **0.000000 / 100.000%** against the chain on the BF16-hc class
   (while still flipping a greedy near-tie on `-sm tensor`). The class/arm distinction is not
   explicit in the 0.0226 citation.
3. **`GGML_CUDA_MOE_KQ_F16` has two different "purity" readings in the same release.** The r494
   benchmark says the four hunks and the f16/GLU switches are bit-identical at
   `gate-prefill-logits` 0.000000 / 100%; `WORKLOG` 261212.001 records the **default flip** A/B as
   0.024373 / 94.941% via `--family-switch --allow-control-pass`. The benchmark's table does not
   carry the flip's A/B number, so the two records look contradictory unless read together.
4. **`DIAGNOSTIC.md` §6 `q8ce` row wording is internally inconsistent:** it says the wire is "still
   BELOW the 98.0% same-top-p floor either way" while giving `98.196 -> 98.549%` against `ce`. Either
   the floor comparison or the numbers are misstated; resolve before quoting the row.
5. **`GGML_CUDA_MMB_TINY_BF16_XH` default-on vs `GGML_CUDA_MMB_HC16` default-off.** Both are BF16-
   activation-read paths documented as numerics-changing/over-limit on the same kind of point; one
   ships on (inside the pinned-mode family switch), one is kept off with the explicit never-default
   rule. The distinction ("pinned-mode family switch" vs "HC16 numerics arm") may be intentional, but
   the records do not state why one is exempt.
6. **`LLAMA_SEQPAR` Windows default differs from Linux/non-Windows** (off on `_WIN32`). A consumer
   comparing default numerics across platforms can get different answers; the record explains the
   Windows reason in `ENVIRONMENT.md` §21, but the audit notes the default is platform-dependent.
7. **`GGML_CUDA_MOE_KQ_F16` default is RDNA4-only in reach** (census inert on gfx1151/gfx1100), but
   the `ENVIRONMENT.md`/`DIAGNOSTIC.md` rows do not make the "RDNA4-only default" as prominent as
   the switch; state the reach beside the default in any future policy table.

---

## 6. Recommendations

1. **Set one explicit policy for default-on numeric changes**, e.g.:
   - an *approximate/lossy* path that exceeds 0.005 / 98% on its reaching point must be default-off,
     regardless of `--allow-control-pass`;
   - an *exact reordering* / kernel-family switch may be default-on only with the §46 family-switch
     record (confident point + same-kernel control + no PPL/top-p regression);
   - a *numeric arm* (own arithmetic, e.g. a fused mixer or DSV4 HC op) needs an explicit maintainer
     decision recorded as an exception, plus a confident-point KLD/PPL table and a visible switch.
2. **Triage Tier A explicitly** — decide for each whether it becomes opt-in or is deliberately
   accepted with a decision record:
   - A1 `LLAMA_HC_MIX_Q6K` (default off, `=1` opt-in, would match the Q6_K fix in the same class);
   - A2 `LLAMA_FUSED_HC_MIX` (the older Q8_0 mixer has the same class of cost and is default-on);
   - A3 `LLAMA_FUSED_DSV4_HC_PRE` / `_POST` (default arm depends on split mode today);
   - A4 `GGML_CUDA_MOE_KQ_F16` (needs a confident-point KLD A/B or an explicit decision; the current
     record only has the unconfident 0.024373 point and the PPL-direction argument);
   - A5 `LLAMA_SEQPAR` (BF16 gather wire; F32 wire is closer but costs ~2.1% on the default chain);
   - A6 `GGML_CUDA_MMB_TINY_BF16_XH` / `MMB_BF16_DENSE` (pinned-mode family switch; decide whether
     the pinned mode is a supported default whose numerics are allowed to move);
   - A7 `GGML_CUDA_MMB_ROUTED` (already off on RDNA3_0/RDNA4; check the `1` default on other arches
     against the IQ4_XS loss).
3. **Re-measure at confident points** for A2/A3/A4 and reconcile the contradictory records in §5.
   For A4, re-run the flip A/B with a point inside the calibrated PPL domain and record the absolute
   limits beside the same-kernel control.
4. **Gate instrumentation**: record the exact command, base PPL, control PPL, gate mode
   (`--family-switch`/`--allow-control-pass`), and whether each arm is hard or reported in the same
   table for every numeric arm. Add a check that a default-on mechanism whose recorded reaching
   point exceeds 0.005 / 98% must name its exception (maintainer decision) — otherwise the automated
   review will keep passing it.
5. **Keep the default-off list enforced**: C1–C11 show the policy works when the classification is
   "lossy opt-in". The contradiction is not the existence of those arms; it is the use of
   "numeric arm / re-baseline / family-switch" to let comparable arms ship default-on.

---

## 7. What was not changed / audit boundary

- No file under `patches/`, `rdna-boosts-all.patch`, `release.json`, `optional/`, `beta/`,
  `benchmarks/`, `ENVIRONMENT.md`, `DIAGNOSTIC.md`, `GREEDY-PURITY.md`, `INVARIANTS.md`,
  `MANIFESTS.md`, `TODO.md`, `WORKLOG.md`, or `wip/CAMPAIGNS.md` was modified.
- Only this `archive/work/correctness-audit-2026-12-15/AUDIT.md` file was created.
- Findings are based on the repository's own written records; no live measurement was re-run for
  this audit. Where the records disagree, that is recorded in §5 rather than resolved by guess.
